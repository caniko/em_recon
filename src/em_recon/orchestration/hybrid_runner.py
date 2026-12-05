"""Bounded inference, durable chunk receipts, and globally welded final products."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from dataclasses import replace as replace_dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib import import_module
from itertools import chain
from json import dumps, loads
from logging import getLogger
from os import O_DIRECTORY, environ, fsync, replace
from os import close as close_fd
from os import open as open_fd
from pathlib import Path
from sys import modules
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import time
from typing import Any, BinaryIO, Literal, cast

import numpy as np
from blake3 import blake3
from numpy.typing import NDArray

from em_recon.config import HardwareConfig, Index3, IOConfig, PipelineConfig
from em_recon.io.gpu_direct import KvikIOStore
from em_recon.io.manifest import TREE_ALGORITHM, ReleaseManifest, Visibility, _directory_fingerprint
from em_recon.io.prefetch import PinnedPrefetcher
from em_recon.io.staging import INPUT_RECEIPT, fingerprint_tree
from em_recon.io.store import Chunk, TileBatch, VolumeStore, array_module
from em_recon.meshing.cpu_surfacenets import SurfaceNetsOptions, mesh_volume_store
from em_recon.meshing.cpu_zmesh_lod import mesh_lod_pyramid
from em_recon.meshing.mesh_types import export_ply
from em_recon.postproc.cpu_agglom import (
    AgglomerationSolver,
    ChunkLocalFile,
    ChunkLocalOutput,
    agglomerate_to_store,
)
from em_recon.postproc.gpu_local import (
    FaceName,
    LocalPostProcessor,
    SeamFace,
    SeamPacket,
    TransferTelemetry,
    init_unified_gpu_allocator,
)
from em_recon.qc.profiler import StageProfiler
from em_recon.segmentation.defect_mask import compute_slice_defect_flags, detect_defects
from em_recon.segmentation.inference import SlidingWindowInferer
from em_recon.segmentation.models import (
    AnalyticalEMPredictor,
    FloatArray,
    ResidualUNet3D,
    build_torch_residual_unet3d,
)
from em_recon.skeleton.kimimaro_skel import export_swc, skeletonize_labels

_LOG = getLogger(__name__)
CheckpointStatus = Literal["completed", "skipped"]
OutputKind = Literal["shard", "global"]
PredictorFactory = Callable[[], Any]


def _atomic_write(path: Path, writer: Callable[[BinaryIO], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as target:
        partial = Path(target.name)
        try:
            writer(cast(BinaryIO, target.file))
            target.flush()
            fsync(target.fileno())
            target.close()
            replace(partial, path)
            directory = open_fd(path.parent, O_DIRECTORY)
            try:
                fsync(directory)
            finally:
                close_fd(directory)
        finally:
            partial.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    content = (dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()

    def write(target: BinaryIO) -> None:
        target.write(content)

    _atomic_write(path, write)


def _chunk_key(origin: Index3) -> str:
    return "_".join(map(str, origin))


class ChunkCheckpointStore:
    """One atomic receipt per chunk. Artifacts are durable before receipt publication."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()

    def _receipt(self, origin: Index3) -> Path:
        return self.path / "chunks" / f"{_chunk_key(origin)}.json"

    def status(self, origin: Index3) -> CheckpointStatus | None:
        try:
            record = loads(self._receipt(origin).read_text())
        except FileNotFoundError:
            return None
        if record["chunk_origin_zyx"] != list(origin) or record["status"] not in (
            "completed",
            "skipped",
        ):
            raise ValueError(f"invalid checkpoint for {origin}")
        return cast(CheckpointStatus, record["status"])

    def mark(self, origin: Index3, status: CheckpointStatus) -> None:
        current = self.status(origin)
        if current == status:
            return
        if current is not None:
            raise ValueError(f"checkpoint {origin} already records {current}")
        write_json(self._receipt(origin), {"chunk_origin_zyx": origin, "status": status})

    @contextmanager
    def lock(self, name: str) -> Iterator[None]:
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / f"{name}.lock").open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"another worker holds checkpoint lock {name}") from exc
            yield

    def bind(self, identity: dict[str, Any], shard_count: int | None = None) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        path = self.path / "pipeline.json"
        # Many indexed pods may arrive together; this lock is held for one small write.
        with (self.path / "pipeline.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            normalized = loads(dumps(identity))
            if path.exists():
                previous = loads(path.read_text())
                if previous.get("input_tree_blake3") != normalized["input_tree_blake3"]:
                    raise ValueError(
                        "checkpoint directory belongs to a different input_tree_blake3"
                    )
                if previous != normalized:
                    raise ValueError(
                        "checkpoint directory belongs to a different input, model, configuration, or release"
                    )
            else:
                if (self.path / "chunks").exists():
                    raise ValueError("checkpoint chunks exist without a bound pipeline identity")
                write_json(path, normalized)
            if shard_count is not None:
                layout = self.path / "shard-layout.json"
                if layout.exists() and loads(layout.read_text()) != shard_count:
                    raise ValueError(
                        "checkpoint directory was initialized with a different shard count"
                    )
                if not layout.exists():
                    write_json(layout, shard_count)

    def save(self, chunk: ChunkLocalOutput) -> CheckpointStatus:
        origin = chunk.chunk_origin_zyx
        current = self.status(origin)
        if current is not None:
            return current
        if not np.any(chunk.local_labels):
            self.mark(origin, "skipped")
            return "skipped"
        labels = self.path / "chunks" / f"{_chunk_key(origin)}.npy"
        packet = self.path / "chunks" / f"{_chunk_key(origin)}.npz"
        payload: dict[str, Any] = {"quantile": chunk.seam_packet.quantile}
        for name, face in chunk.seam_packet.faces.items():
            for key in (
                "labels",
                "label_pairs",
                "mean_affinity",
                "quantile_affinity",
                "cross_boundary",
                "outgoing_samples",
            ):
                value = getattr(face, key)
                if value is not None:
                    payload[f"{name}_{key}"] = value
        _atomic_write(
            labels, lambda target: np.save(target, chunk.local_labels, allow_pickle=False)
        )
        _atomic_write(packet, lambda target: np.savez(target, **payload))
        self.mark(origin, "completed")
        return "completed"

    def load(self, origin: Index3) -> ChunkLocalOutput | None:
        status = self.status(origin)
        if status is None:
            raise ValueError(f"missing checkpoint at {origin}")
        if status == "skipped":
            return None
        stem = self.path / "chunks" / _chunk_key(origin)
        labels = np.load(stem.with_suffix(".npy"), allow_pickle=False)
        z, y, x = labels.shape
        return ChunkLocalOutput(origin, labels, self._load_seam(stem, origin, (z, y, x)))

    def label_file(self, origin: Index3, shape: Index3) -> ChunkLocalFile | None:
        status = self.status(origin)
        if status is None:
            raise ValueError(f"missing checkpoint at {origin}")
        if status == "skipped":
            return None
        stem = self.path / "chunks" / _chunk_key(origin)
        return ChunkLocalFile(
            origin, stem.with_suffix(".npy"), self._load_seam(stem, origin, shape)
        )

    @staticmethod
    def _load_seam(stem: Path, origin: Index3, shape: Index3) -> SeamPacket:
        faces: dict[FaceName, SeamFace] = {}
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as packet:
            for axis in "zyx":
                for side in ("min", "max"):
                    name = cast(FaceName, f"{axis}_{side}")
                    faces[name] = SeamFace(
                        packet[f"{name}_labels"],
                        packet[f"{name}_label_pairs"],
                        packet[f"{name}_mean_affinity"],
                        packet[f"{name}_quantile_affinity"],
                        bool(packet[f"{name}_cross_boundary"]),
                        packet.get(f"{name}_outgoing_samples"),
                    )
            return SeamPacket(origin, shape, faces, float(packet["quantile"]))

    def save_continuous(self, origin: Index3, field: FloatArray) -> CheckpointStatus:
        current = self.status(origin)
        if current is not None:
            return current
        path = self.path / "chunks" / f"{_chunk_key(origin)}.field.npy"
        _atomic_write(path, lambda target: np.save(target, field, allow_pickle=False))
        self.mark(origin, "completed")
        return "completed"

    def load_continuous(self, origin: Index3) -> FloatArray:
        path = self.path / "chunks" / f"{_chunk_key(origin)}.field.npy"
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def shard_count(self) -> int | None:
        layout = self.path / "shard-layout.json"
        return (int(loads(layout.read_text())) or None) if layout.exists() else None


def partition_chunks(
    chunks: Iterable[Chunk], shard_index: int, shard_count: int
) -> Iterator[Chunk]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("require 0 <= shard_index < shard_count")
    for number, chunk in enumerate(chunks):
        if number % shard_count == shard_index:
            yield chunk


@dataclass(frozen=True, slots=True)
class PipelineRelease:
    dataset_id: str
    revision: str
    license: str
    visibility: Visibility = "private"
    layer_name: str | None = None
    layer_uri: str | None = None


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    output_dir: Path
    manifest: ReleaseManifest | None
    telemetry: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _GPUWork:
    origin: Index3
    data: ChunkLocalOutput | FloatArray
    voxels: int
    transfers: TransferTelemetry
    upload_bytes: int
    device: str
    start_utc_s: float
    telemetry: dict[str, Any]


def _inference_halo(config: PipelineConfig) -> Index3:
    # A seam voxel sits one step outside the core on its positive face.
    # Include every global window containing that voxel as well as the core.
    z, y, x = (
        max(h, w)
        for h, w in zip(
            config.segmentation.halo_zyx,
            config.segmentation.model_window_shape,
            strict=True,
        )
    )
    return z, y, x


def _intensity_scale(dtype: np.dtype[np.generic]) -> float:
    if dtype.kind == "u":
        return int(np.iinfo(cast(np.dtype[np.unsignedinteger[Any]], dtype)).max) / 255
    return 1 / 255


def _require_cuda() -> None:
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as exc:
        raise RuntimeError("hardware.device=cuda requires a CUDA-enabled PyTorch install") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("hardware.device=cuda but torch.cuda.is_available() is False")


class GPUStageActor:
    def __init__(
        self,
        hardware: HardwareConfig,
        architecture: ResidualUNet3D,
        predictor: PredictorFactory,
        config: PipelineConfig,
    ) -> None:
        self.halo = _inference_halo(config)
        self._source: KvikIOStore | None = None
        if hardware.device == "cuda":
            _require_cuda()
        if hardware.device != "cpu":
            allocation = init_unified_gpu_allocator(hardware)
            _LOG.info(dumps({"stage": "allocator", **asdict(allocation)}))
        self.predictor = predictor()
        torch = modules.get("torch")
        self.device_reads = False
        self.cuda_device_index: int | None = None
        if torch is not None and isinstance(self.predictor, torch.nn.Module):
            self.device_reads = hardware.device != "cpu" and torch.cuda.is_available()
            if self.device_reads:
                index = next(
                    (
                        p.device.index
                        for p in chain(self.predictor.parameters(), self.predictor.buffers())
                        if p.is_cuda
                    ),
                    None,
                )
                self.cuda_device_index = torch.cuda.current_device() if index is None else index
                torch.cuda.set_device(self.cuda_device_index)
            if config.segmentation.use_torch_compile:
                device = f"cuda:{self.cuda_device_index}" if self.device_reads else "cpu"
                self.predictor = torch.compile(self.predictor.to(device).eval())
        wz, wy, wx = config.segmentation.model_window_shape
        hz, hy, hx = config.segmentation.halo_zyx
        overlap = (min(max(1, hz), wz // 2), min(max(1, hy), wy // 2), min(max(1, hx), wx // 2))
        self.infer = SlidingWindowInferer(
            architecture,
            (wz, wy, wx),
            overlap,
            device=hardware.device,
            cuda_device_index=self.cuda_device_index,
        )
        self.post_process = LocalPostProcessor(
            config.anisotropy.voxel_resolution_nm,
            affinity_threshold=config.agglomeration.affinity_threshold,
        )

    def read_and_process(
        self, path: Path, chunk: Chunk, io: IOConfig, slice_defect_flags: NDArray[np.bool_] | None
    ) -> _GPUWork:
        if self._source is None:
            self._source = KvikIOStore.open(path, io=io, cuda_device_index=self.cuda_device_index)
        tile = self._source.read_halo_tile(*chunk, self.halo, pad_mode="clip")
        return self.process(tile, self._source.shape, slice_defect_flags)

    def process(
        self, tile: TileBatch, volume_shape: Index3, slice_defect_flags: NDArray[np.bool_] | None
    ) -> _GPUWork:
        started = time()
        defect_upload = 0
        with StageProfiler() as profiler, profiler.stage("inference_postproc", lane="gpu"):
            z, y, x = (o - h for o, h in zip(tile.core_origin, tile.halo_zyx, strict=True))
            infer = replace_dataclass(
                self.infer, tile_origin_zyx=(z, y, x), volume_shape_zyx=volume_shape
            )
            result = infer(tile.data, self.predictor)
            on_cuda = result.telemetry.device != "cpu"
            if result.mode == "organelle_continuous":
                core = result.prediction[(slice(None), *tile.core_slices)]
                data: ChunkLocalOutput | FloatArray
                data = np.ascontiguousarray(
                    core if isinstance(core, np.ndarray) else core.cpu().numpy()
                )
                transfers = TransferTelemetry(
                    0, 0, 0, 0, 0, 0, 0, data.nbytes if on_cuda else 0, 1.0
                )
            else:
                # Only scalar EM is intensity data. Multichannel model inputs
                # are not subject to raw-intensity defect thresholds.
                raw = tile.data[0] if tile.data.ndim == 4 and tile.data.shape[0] == 1 else tile.data
                defect = None
                if slice_defect_flags is not None:
                    xp = array_module(raw)
                    scale = _intensity_scale(raw.dtype)
                    defect = detect_defects(
                        raw,
                        96 * scale,
                        250 * scale,
                        scale,
                        slice_defect_flags=slice_defect_flags[z : z + raw.shape[0]],
                    )
                    if on_cuda and xp is np:
                        defect_upload = defect.nbytes
                local = self.post_process.process(
                    result.prediction,
                    affinity_offsets=result.affinity_offsets,
                    chunk_origin_zyx=tile.core_origin,
                    defect_mask=defect,
                    core_slices=tile.core_slices,
                    valid_slices=tile.valid_slices,
                )
                data = ChunkLocalOutput(tile.core_origin, local.local_labels, local.seam_packet)
                transfers = local.telemetry
        z, y, x = tile.core_shape
        return _GPUWork(
            tile.core_origin,
            data,
            z * y * x,
            transfers,
            result.telemetry.upload_bytes + defect_upload,
            result.telemetry.device,
            started,
            profiler.to_json_dict(),
        )


class CPUAgglomActor:
    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint = ChunkCheckpointStore(checkpoint_dir)

    def persist(self, work: _GPUWork) -> tuple[dict[str, Any], int]:
        start_utc_s = time()
        with StageProfiler() as profiler, profiler.stage("cpu_checkpoint"):
            if isinstance(work.data, ChunkLocalOutput):
                status = self.checkpoint.save(work.data)
            else:
                status = self.checkpoint.save_continuous(work.origin, work.data)
        cpu_stats = profiler.to_json_dict()
        transfer = work.transfers
        telemetry = {
            "stage": "chunk",
            "origin_zyx": work.origin,
            "status": status,
            "device": work.device,
            "gpu_seconds": work.telemetry["wall_seconds"],
            "cpu_seconds": cpu_stats["wall_seconds"],
            "cpu_started_utc_s": start_utc_s,
            "gpu_started_utc_s": work.start_utc_s,
            "cpu_peak_rss_bytes": cpu_stats["peak_rss_bytes"],
            "peak_rss_bytes": work.telemetry["peak_rss_bytes"],
            "peak_vram_bytes": work.telemetry["peak_vram_bytes"],
            "dense_affinity_bytes_crossed_pcie": transfer.dense_affinity_bytes_crossed_pcie,
            "seam_affinity_payload_bytes": transfer.seam_affinity_payload_bytes,
            "seam_affinity_pcie_bytes": transfer.seam_affinity_pcie_bytes,
            "continuous_bytes_crossed_pcie": transfer.continuous_bytes_crossed_pcie,
            "affinity_bytes_in_vram": transfer.affinity_bytes_in_vram,
            "pcie_bytes_transferred": transfer.pcie_bytes_transferred
            + work.upload_bytes
            + transfer.continuous_bytes_crossed_pcie,
        }
        return telemetry, work.voxels

    def agglomerate(
        self,
        chunks: Iterable[Chunk],
        source_shape: Index3,
        config: PipelineConfig,
        output: Path,
        release: PipelineRelease,
    ) -> ReleaseManifest:
        payloads = (
            chunk
            for origin, shape in chunks
            if (chunk := self.checkpoint.label_file(origin, shape)) is not None
        )
        solver = AgglomerationSolver(
            merge_threshold=config.agglomeration.affinity_threshold,
            mutex_threshold=config.agglomeration.affinity_threshold,
        )
        agg = agglomerate_to_store(
            payloads,
            output,
            resolution_nm=config.anisotropy.voxel_resolution_nm,
            dataset_id=release.dataset_id,
            layer_name=release.layer_name or "segmentation",
            revision=release.revision,
            license=release.license,
            visibility=release.visibility,
            voxel_offset=config.anisotropy.voxel_offset,
            volume_shape=source_shape,
            solver=solver,
            io=config.io,
        )
        assert agg.manifest is not None
        return agg.manifest

    def assemble_continuous(
        self,
        chunks: Iterable[Chunk],
        shape: Index3,
        config: PipelineConfig,
        output: Path,
        release: PipelineRelease,
        channels: int,
        *,
        is_complete_global: bool,
    ) -> ReleaseManifest:
        io = config.io
        frame = config.anisotropy
        single_precomputed = io.format == "precomputed" and channels == 1
        store = VolumeStore.create(
            output,
            shape if single_precomputed else (channels, *shape),
            np.float32,
            resolution_nm=frame.voxel_resolution_nm,
            voxel_offset=frame.voxel_offset,
            io=io,
        )
        written_chunks = []
        for origin, _ in chunks:
            data = self.checkpoint.load_continuous(origin)
            store.write_region(origin, data[0] if single_precomputed else data)
            if not is_complete_global:
                written_chunks.append(origin)
        write_json(output / "field.json", {"field_kind": config.segmentation.organelle_kind})
        write_json(
            output / "coverage.json",
            {
                "is_complete_global": is_complete_global,
                "chunk_shape_zyx": io.chunk_shape,
                "written_chunks": written_chunks,
            },
        )
        return store.build_release_manifest(
            dataset_id=release.dataset_id,
            layer_name=release.layer_name or "continuous",
            revision=release.revision,
            license=release.license,
            visibility=release.visibility,
            io=io,
        )


class CPUMeshActor:
    def export(self, volume_path: Path, output: Path, config: PipelineConfig) -> None:
        volume = VolumeStore.open(volume_path)
        tiled = mesh_volume_store(
            volume, config.io.chunk_shape, options=SurfaceNetsOptions(extract_contacts=False)
        )
        meshes = output / "meshes"
        meshes.mkdir()
        for label, mesh in tiled.meshes.items():
            export_ply(mesh, meshes / f"{label}.ply")
        del tiled
        dense = volume.read_region((0, 0, 0), volume.shape).astype(np.uint64, copy=False)
        fraction = config.meshing.target_face_fraction
        mesh_lod_pyramid(
            dense,
            output / "lod",
            volume.resolution_nm,
            voxel_offset=volume.voxel_offset,
            num_lods=1 if fraction == 1 else 3,
            face_fraction=0.5 if fraction == 1 else fraction,
        )
        skeletons = output / "skeletons"
        skeletons.mkdir()
        for label, skeleton in skeletonize_labels(
            dense, volume.resolution_nm, voxel_offset=volume.voxel_offset
        ).items():
            if skeleton.morphometrics.cable_length_nm >= config.skeleton.min_branch_length_nm:
                export_swc(skeleton, skeletons / f"{label}.swc")


class HybridPipelineRunner:
    def __init__(
        self,
        config: PipelineConfig,
        *,
        predictor_factory: PredictorFactory | None = None,
        architecture: ResidualUNet3D | None = None,
        model_revision: str | None = None,
        ray_local_fallback: bool = False,
    ) -> None:
        self.config = config
        self.architecture = architecture or ResidualUNet3D(
            mode=config.segmentation.mode, organelle_channels=config.segmentation.organelle_channels
        )
        if self.architecture.mode == "neurite_aff_lsd" and min(config.segmentation.halo_zyx) < 1:
            raise ValueError(
                "hybrid segmentation requires >=1 halo voxel on each axis for seam affinities"
            )
        self.predictor_factory = predictor_factory
        self.model_revision = model_revision
        self.ray_local_fallback = ray_local_fallback

    def _gpu_args(self) -> tuple[HardwareConfig, ResidualUNet3D, PredictorFactory, PipelineConfig]:
        if self.predictor_factory is None:
            raise ValueError("run requires a trained model or an explicit reference predictor")
        return (self.config.hardware, self.architecture, self.predictor_factory, self.config)

    def _prefetch(self, source: VolumeStore, pending: Iterable[Chunk]) -> PinnedPrefetcher:
        cfg = self.config
        return PinnedPrefetcher(
            source,
            pending,
            _inference_halo(cfg),
            max_in_flight=cfg.hardware.max_in_flight_chunks,
            num_workers=cfg.io.prefetch_workers,
            hold_slots=True,
            pad_mode="clip",
            pin_memory=cfg.io.pin_memory and cfg.hardware.device != "cpu",
        )

    @staticmethod
    def _record(
        profiler: StageProfiler, result: tuple[dict[str, Any], int], *, remote: bool = False
    ) -> None:
        telemetry, voxels = result
        profiler.record_work(
            voxels=voxels,
            pcie_bytes=telemetry["pcie_bytes_transferred"],
            affinity_bytes_in_vram=telemetry["affinity_bytes_in_vram"],
            dense_affinity_bytes_crossed_pcie=telemetry["dense_affinity_bytes_crossed_pcie"],
            seam_affinity_payload_bytes=telemetry["seam_affinity_payload_bytes"],
            seam_affinity_pcie_bytes=telemetry["seam_affinity_pcie_bytes"],
            continuous_bytes_crossed_pcie=telemetry["continuous_bytes_crossed_pcie"],
            worker_peak_vram=telemetry["peak_vram_bytes"],
            worker_peak_rss=max(telemetry["peak_rss_bytes"], telemetry["cpu_peak_rss_bytes"]),
        )
        if remote:
            profiler.record_remote_stage(
                "inference_postproc",
                lane="gpu",
                start_utc_s=telemetry["gpu_started_utc_s"],
                duration_s=telemetry["gpu_seconds"],
                peak_rss_bytes=telemetry["peak_rss_bytes"],
                peak_vram_bytes=telemetry["peak_vram_bytes"],
            )
            profiler.record_remote_stage(
                "cpu_checkpoint",
                lane="cpu",
                start_utc_s=telemetry["cpu_started_utc_s"],
                duration_s=telemetry["cpu_seconds"],
                peak_rss_bytes=telemetry["cpu_peak_rss_bytes"],
            )
        _LOG.info(dumps(telemetry, sort_keys=True))

    def _local(
        self,
        source: VolumeStore,
        pending: Iterable[Chunk],
        cpu: CPUAgglomActor,
        profiler: StageProfiler,
        slice_defect_flags: NDArray[np.bool_] | None,
    ) -> None:
        gpu = GPUStageActor(*self._gpu_args())
        if self.config.io.use_gds and gpu.device_reads:
            source = KvikIOStore.open(
                source.path, io=self.config.io, cuda_device_index=gpu.cuda_device_index
            )
        futures: set[Future[tuple[dict[str, Any], int]]] = set()

        def persist(work: _GPUWork) -> tuple[dict[str, Any], int]:
            with profiler.stage("cpu_checkpoint"):
                return cpu.persist(work)

        with (
            self._prefetch(source, pending) as tiles,
            ThreadPoolExecutor(
                max_workers=self.config.hardware.num_cpu_workers,
                thread_name_prefix="em-cpu",
            ) as pool,
        ):

            def drain() -> None:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for task in done:
                    futures.remove(task)
                    self._record(profiler, task.result())
                    tiles.release()

            for tile in tiles:
                if not gpu.device_reads and hasattr(tile.data, "__cuda_array_interface__"):
                    raise ValueError("a device input store requires a CUDA predictor")
                with profiler.stage("inference_postproc", lane="gpu"):
                    work = gpu.process(tile, source.shape, slice_defect_flags)
                futures.add(pool.submit(persist, work))
                del work, tile
                if len(futures) == self.config.hardware.max_in_flight_chunks:
                    drain()
            while futures:
                drain()

    def _ray(
        self,
        ray: Any,
        source: VolumeStore,
        pending: Iterable[Chunk],
        checkpoint_dir: Path,
        profiler: StageProfiler,
        slice_defect_flags: NDArray[np.bool_] | None,
    ) -> None:
        cfg = self.config.hardware
        if cfg.device == "cpu" or cfg.num_gpu_workers < 1:
            raise ValueError(
                "Ray requires CUDA and at least one configured GPU worker; choose local for CPU"
            )
        resources = ray.cluster_resources()
        if resources.get("GPU", 0) < cfg.num_gpu_workers:
            raise RuntimeError(
                "Ray has fewer GPUs than requested; start CUDA workers or lower num_gpu_workers"
            )
        remote_gpu = ray.remote(num_gpus=1, num_cpus=0)(GPUStageActor)
        remote_cpu = ray.remote(num_cpus=1)(CPUAgglomActor)
        args = self._gpu_args()
        # Explicit CUDA prevents a misconfigured worker silently running on CPU.
        args = (args[0].model_copy(update={"device": "cuda"}), *args[1:])
        gpus = deque(remote_gpu.remote(*args) for _ in range(cfg.num_gpu_workers))
        cpus = deque(
            remote_cpu.remote(checkpoint_dir)
            for _ in range(min(cfg.num_cpu_workers, int(resources["CPU"])))
        )
        futures: list[Any] = []

        # Both I/O paths share the same bounded number of in-flight chunks.
        def drain(tiles: PinnedPrefetcher | None = None) -> None:
            done, remaining = ray.wait(futures, num_returns=1)
            futures[:] = remaining
            self._record(profiler, ray.get(done[0]), remote=True)
            if tiles is not None:
                tiles.release()

        def enqueue(prediction: Any, tiles: PinnedPrefetcher | None = None) -> None:
            futures.append(cpus[0].persist.remote(prediction))
            gpus.rotate(-1)
            cpus.rotate(-1)
            if len(futures) == cfg.max_in_flight_chunks:
                drain(tiles)

        try:
            defect_ref = ray.put(slice_defect_flags)
            if self.config.io.use_gds:
                # Device buffers are read on the owning actor, not serialized by Ray.
                for chunk in pending:
                    enqueue(
                        gpus[0].read_and_process.remote(
                            source.path, chunk, self.config.io, defect_ref
                        )
                    )
                while futures:
                    drain()
            else:
                with self._prefetch(source, pending) as tiles:
                    for tile in tiles:
                        enqueue(gpus[0].process.remote(tile, source.shape, defect_ref), tiles)
                    while futures:
                        drain(tiles)
        finally:
            for actor in (*gpus, *cpus):
                ray.kill(actor)

    def run(
        self,
        source: VolumeStore | str | Path,
        output: str | Path,
        checkpoints: ChunkCheckpointStore,
        release: PipelineRelease,
        *,
        shard_index: int | None = None,
        shard_count: int | None = None,
        finalize: bool = False,
        export_geometry: bool = True,
        chunks_only: bool = False,
        input_fingerprint: str | None = None,
    ) -> PipelineRunResult:
        cfg = self.config
        if chunks_only and finalize:
            raise ValueError("finalize and chunks_only are mutually exclusive")
        backend = cfg.hardware.orchestrator
        if not finalize and backend != "ray" and cfg.hardware.device == "cuda":
            _require_cuda()
        input_root = source.path if isinstance(source, VolumeStore) else Path(source)
        input_tree_blake3 = fingerprint_tree(input_root)
        if input_fingerprint is not None and input_fingerprint != input_tree_blake3:
            raise ValueError("--input-fingerprint does not match input_tree_blake3")
        staged_receipt = input_root / INPUT_RECEIPT
        if staged_receipt.is_file():
            staged = loads(staged_receipt.read_text())
            if (
                staged.get("algorithm") != TREE_ALGORITHM
                or staged.get("schema_version") != 1
                or staged.get("tree_blake3") != input_tree_blake3
                or staged.get("input_tree_blake3") != input_tree_blake3
                or loads((input_root / ".ready").read_text()) != {"tree_blake3": input_tree_blake3}
            ):
                raise ValueError("staged input receipt or readiness marker does not match the tree")
        if not isinstance(source, VolumeStore):
            source = VolumeStore.open(source)
        if (source.resolution_nm, source.voxel_offset) != (
            cfg.anisotropy.voxel_resolution_nm,
            cfg.anisotropy.voxel_offset,
        ):
            raise ValueError("input store and pipeline anisotropy frames differ")
        if self.model_revision is None:
            raise ValueError("provide a stable model_revision for checkpoint provenance")
        if backend == "k8s_indexed" and not finalize:
            index = environ.get("JOB_COMPLETION_INDEX")
            count = environ.get("JOB_COMPLETION_COUNT")
            if shard_index is None:
                if index is None:
                    raise ValueError("set JOB_COMPLETION_INDEX or pass --shard-index")
                shard_index = int(index)
            if shard_count is None:
                if count is None:
                    raise ValueError("set JOB_COMPLETION_COUNT or pass --shard-count")
                shard_count = int(count)
        elif shard_index is not None or shard_count is not None:
            raise ValueError("shard index and count are only for k8s_indexed inference")
        all_chunks = list(source.iter_chunk_grid(cfg.io.chunk_shape))
        selected = (
            all_chunks
            if shard_index is None
            else list(partition_chunks(all_chunks, shard_index, cast(int, shard_count)))
        )
        dest = Path(output).resolve()
        if shard_index is not None:
            dest /= f"shard-{shard_index:06d}-of-{shard_count:06d}"
        checkpoints.bind(
            {
                "checkpoint_schema": 5,
                "source": str(source.path),
                "input_tree_blake3": input_tree_blake3,
                "shape": source.array_shape,
                "dtype": source.dtype.name,
                "config": cfg.model_dump(mode="json", exclude={"hardware"}),
                "architecture": asdict(self.architecture),
                "model_revision": self.model_revision,
                "release": asdict(release),
            },
            shard_count=(shard_count or 0) if not finalize else None,
        )
        cpu = CPUAgglomActor(checkpoints.path)
        ray = None
        owns_ray = False
        manifest: ReleaseManifest | None = None
        continuous = self.architecture.mode == "organelle_continuous"
        lock = "finalize" if finalize else f"shard-{shard_index}"
        with checkpoints.lock(lock), StageProfiler() as profiler:
            pending = [chunk for chunk in selected if checkpoints.status(chunk[0]) is None]
            if finalize and pending:
                raise ValueError(f"cannot finalize: {len(pending)} chunk receipts are missing")
            if backend == "ray" and not finalize:
                try:
                    ray = import_module("ray")
                except (ImportError, OSError) as exc:
                    if not self.ray_local_fallback:
                        raise RuntimeError(
                            "Ray is unavailable; install em-recon[ray] or run --orchestrator local"
                        ) from exc
                    _LOG.warning(dumps({"stage": "setup", "fallback": "local", "reason": str(exc)}))
                if ray is not None and not ray.is_initialized():
                    ray.init(address=environ.get("RAY_ADDRESS"))
                    owns_ray = True
                if ray is not None and ray.cluster_resources().get("CPU", 0) < 1:
                    if owns_ray:
                        ray.shutdown()
                    raise RuntimeError(
                        "Ray requires at least one worker CPU for checkpointing and agglomeration"
                    )
            try:
                if pending:
                    slice_defect_flags = None
                    if not continuous and (
                        len(source.array_shape) == 3 or source.array_shape[0] == 1
                    ):
                        with profiler.stage("slice_defects"):
                            slice_defect_flags = self._load_or_compute_slice_defects(
                                source, checkpoints.path
                            )
                    if ray is None:
                        self._local(source, pending, cpu, profiler, slice_defect_flags)
                    else:
                        self._ray(
                            ray, source, pending, checkpoints.path, profiler, slice_defect_flags
                        )
                if not chunks_only:
                    output_kind: OutputKind = "global" if shard_index is None else "shard"
                    manifest = self._publish(
                        ray,
                        cpu,
                        selected,
                        source.shape,
                        dest,
                        release,
                        export_geometry and shard_index is None and not continuous,
                        profiler,
                        output_kind=output_kind,
                        input_tree_blake3=input_tree_blake3,
                        shard_index=shard_index,
                        shard_count=checkpoints.shard_count(),
                        continuous=continuous,
                    )
            finally:
                if owns_ray and ray is not None:
                    ray.shutdown()
        metrics = profiler.to_json_dict()
        metrics.update(
            {
                "chunks_selected": len(selected),
                "chunks_processed": len(pending),
                "chunks_resumed": len(selected) - len(pending),
                "shard_index": shard_index,
            }
        )
        _LOG.info(dumps({"stage": "pipeline", **metrics}, sort_keys=True))
        return PipelineRunResult(dest, manifest, metrics)

    def _load_or_compute_slice_defects(
        self, source: VolumeStore, checkpoint_dir: Path
    ) -> NDArray[np.bool_]:
        identity = blake3((checkpoint_dir / "pipeline.json").read_bytes()).hexdigest()
        cache_path = checkpoint_dir / "slice-defects.json"
        lock_path = checkpoint_dir / "slice-defects.lock"
        # Serialize across concurrent indexed shards so the full scalar volume is
        # scanned at most once per bound pipeline identity and reused on resumes.
        with lock_path.open("a+") as lock_file:
            flock(lock_file.fileno(), LOCK_EX)
            if cache_path.exists():
                cached = loads(cache_path.read_text())
                if cached.get("pipeline_identity") == identity and cached.get("shape") == list(
                    source.shape
                ):
                    return np.asarray(cached["flags"], dtype=np.bool_)
            host_source = (
                VolumeStore.open(source.path) if isinstance(source, KvikIOStore) else source
            )
            scale = _intensity_scale(source.dtype)
            flags = compute_slice_defect_flags(
                host_source,
                self.config.io.chunk_shape,
                96 * scale,
                250 * scale,
                scale,
            )
            payload = dumps(
                {
                    "pipeline_identity": identity,
                    "shape": list(source.shape),
                    "flags": flags.tolist(),
                },
                sort_keys=True,
            ).encode()
            with NamedTemporaryFile(
                dir=checkpoint_dir, prefix=".slice-defects.", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
                fsync(handle.fileno())
            replace(tmp_path, cache_path)
            return flags

    def _publish(
        self,
        ray: Any,
        cpu: CPUAgglomActor,
        chunks: list[Chunk],
        shape: Index3,
        output: Path,
        release: PipelineRelease,
        geometry: bool,
        profiler: StageProfiler,
        *,
        input_tree_blake3: str,
        output_kind: OutputKind,
        shard_index: int | None,
        shard_count: int | None,
        continuous: bool,
    ) -> ReleaseManifest:
        identity = blake3((cpu.checkpoint.path / "pipeline.json").read_bytes()).hexdigest()
        expected = {
            "checkpoint": str(cpu.checkpoint.path),
            "pipeline_identity": identity,
            "input_tree_blake3": input_tree_blake3,
            "release": asdict(release),
            "geometry": geometry,
            "output_kind": output_kind,
            "shard_index": shard_index,
            "shard_count": shard_count,
        }
        product = "continuous" if continuous else "segmentation"
        if output.exists():
            receipt = loads((output / "run.json").read_text())
            if output_kind == "global" and receipt.get("output_kind") == "shard":
                raise ValueError(f"cannot publish a global release into shard output {output}")
            if receipt != expected:
                raise ValueError(f"refusing to overwrite an unrelated output at {output}")
            manifest = ReleaseManifest.model_validate_json(
                (output / "release-manifest.json").read_text()
            )
            volume = output / product
            if not volume.is_dir() or volume.is_symlink():
                raise ValueError(f"published product directory is missing or invalid: {volume}")
            digest, size = _directory_fingerprint(volume)
            if (size, digest) != (manifest.total_bytes, manifest.blake3_hex):
                raise ValueError(f"published product does not match release manifest: {volume}")
            return manifest
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as temporary:
            working = Path(temporary) / "result"
            volume = working / product
            working.mkdir()
            with profiler.stage("cpu_agglomeration"):
                if continuous:
                    internal = cpu.assemble_continuous(
                        chunks,
                        shape,
                        self.config,
                        volume,
                        release,
                        self.architecture.organelle_channels,
                        is_complete_global=output_kind == "global",
                    )
                elif ray is None:
                    internal = cpu.agglomerate(chunks, shape, self.config, volume, release)
                else:
                    actor = ray.remote(num_cpus=1)(CPUAgglomActor).remote(cpu.checkpoint.path)
                    try:
                        internal = ray.get(
                            actor.agglomerate.remote(chunks, shape, self.config, volume, release)
                        )
                    finally:
                        ray.kill(actor)
            if geometry:
                with profiler.stage("cpu_mesh_skeleton"):
                    if ray is None:
                        CPUMeshActor().export(volume, working, self.config)
                    else:
                        actor = ray.remote(num_cpus=1)(CPUMeshActor).remote()
                        try:
                            ray.get(actor.export.remote(volume, working, self.config))
                        finally:
                            ray.kill(actor)
            uri = release.layer_uri if output_kind == "global" else None
            manifest = internal.model_copy(update={"layer_uri": uri or (output / product).as_uri()})
            write_json(working / "release-manifest.json", manifest.model_dump(mode="json"))
            skipped = sum(cpu.checkpoint.status(origin) == "skipped" for origin, _ in chunks)
            qc: dict[str, Any] = {
                "chunks_expected": len(chunks),
                "chunks_completed": len(chunks) - skipped,
                "chunks_skipped": skipped,
            }
            defects = cpu.checkpoint.path / "slice-defects.json"
            if defects.is_file():
                flags = loads(defects.read_text())["flags"]
                fraction = sum(flags) / len(flags)
                qc.update(
                    input_defect_slice_fraction=fraction,
                    input_defect_slice_fraction_limit=self.config.qc.max_defect_fraction,
                    input_defect_slice_fraction_within_limit=(
                        fraction <= self.config.qc.max_defect_fraction
                    ),
                )
            write_json(working / "qc.json", qc)
            write_json(working / "run.json", expected)
            replace(working, output)
            return manifest


def load_torch_predictor(path: Path, architecture: ResidualUNet3D) -> Any:
    try:
        torch = import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "trained model inference requires PyTorch; install a compatible CPU or CUDA wheel"
        ) from exc
    model = build_torch_residual_unet3d(architecture)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def benchmark_pipeline(
    config: PipelineConfig,
    source: VolumeStore | str | Path | None = None,
    *,
    directory: str | Path | None = None,
    predictor_factory: PredictorFactory | None = None,
) -> dict[str, Any]:
    """Benchmark inference, compact export, checkpoint I/O and stitching."""
    with TemporaryDirectory(dir=directory, prefix="em-benchmark-") as temporary:
        root = Path(temporary)
        device = config.hardware.device if predictor_factory is not None else "cpu"
        hardware = config.hardware.model_copy(update={"orchestrator": "local", "device": device})
        config = config.model_copy(update={"hardware": hardware})
        if source is None:
            shape = (24, 64, 64)
            source = VolumeStore.create(
                root / "input",
                shape,
                np.uint8,
                resolution_nm=config.anisotropy.voxel_resolution_nm,
                voxel_offset=config.anisotropy.voxel_offset,
                io=config.io,
            )
            z, y, x = np.indices(shape, sparse=True)
            raw = (96 + 64 * (((y - 32) ** 2 + (3 * (z - 12)) ** 2) < 225) + x % 4).astype(np.uint8)
            source.write_region((0, 0, 0), raw)
        architecture = ResidualUNet3D(
            mode=config.segmentation.mode, organelle_channels=config.segmentation.organelle_channels
        )
        factory = predictor_factory or (lambda: AnalyticalEMPredictor(architecture))
        runner = HybridPipelineRunner(
            config, predictor_factory=factory, architecture=architecture, model_revision="benchmark"
        )
        result = runner.run(
            source,
            root / "output",
            ChunkCheckpointStore(root / "checkpoints"),
            PipelineRelease("benchmark", "reference-v1", "CC0-1.0"),
            export_geometry=False,
        )
        if result.telemetry["dense_affinity_bytes_crossed_pcie"] != 0:
            raise AssertionError("dense affinities crossed PCIe")
        return result.telemetry
