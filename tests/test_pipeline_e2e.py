"""CPU qualification of the Phase 4 seams, geometry, receipts and CLI."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from json import loads
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from synthetic_em import SyntheticEMPhantom, generate_synthetic_em_phantom
from typer.testing import CliRunner

from em_recon.config import (
    AgglomerationConfig,
    AnisotropyConfig,
    HardwareConfig,
    IOConfig,
    Length3,
    PipelineConfig,
    SegmentationConfig,
)
from em_recon.io.manifest import ReleaseManifest, compute_directory_blake3
from em_recon.io.store import VolumeStore
from em_recon.meshing import gpu_sparse_roi
from em_recon.meshing.cpu_surfacenets import SurfaceNetsOptions, mesh_labels, mesh_volume_store
from em_recon.meshing.mesh_types import TriangleMesh, clip_mesh_to_core_box
from em_recon.orchestration import hybrid_runner
from em_recon.orchestration.cli import app
from em_recon.orchestration.hybrid_runner import (
    ChunkCheckpointStore,
    GPUStageActor,
    HybridPipelineRunner,
    PipelineRelease,
    partition_chunks,
)
from em_recon.qc.metrics import (
    assert_spine_neck_preserved,
    check_mesh_geometry,
    check_seam_continuity,
    expected_run_length,
    variation_of_information,
)
from em_recon.segmentation.models import (
    SHORT_RANGE_OFFSETS,
    FloatArray,
    ResidualUNet3D,
    edge_slices,
)
from em_recon.skeleton.kimimaro_skel import skeletonize_labels

RESOLUTION: Length3 = (40.0, 4.0, 4.0)


@pytest.fixture(scope="module")
def phantom() -> SyntheticEMPhantom:
    return generate_synthetic_em_phantom((24, 64, 64), RESOLUTION, include_defect=False)


@pytest.fixture
def config() -> PipelineConfig:
    return PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(chunk_shape=(24, 64, 32), sharded=False, pin_memory=False),
        hardware=HardwareConfig(device="cpu", max_in_flight_chunks=2, num_cpu_workers=2),
    )


def _store(path: Path, data: NDArray[np.generic], config: PipelineConfig) -> VolumeStore:
    store = VolumeStore.create(path, data.shape, data.dtype, resolution_nm=RESOLUTION, io=config.io)
    store.write_region((0, 0, 0), data)
    return store


def _known_affinities(batch: FloatArray) -> FloatArray:
    """Use deterministic fixture affinities to test stitching independently of model error."""
    result = np.zeros((batch.shape[0], 13, *batch.shape[-3:]), dtype=np.float32)
    result[:, :3] = batch
    return result


def _runner(
    config: PipelineConfig, factory: Callable[[], Callable[[FloatArray], FloatArray]] | None = None
) -> HybridPipelineRunner:
    return HybridPipelineRunner(
        config,
        architecture=ResidualUNet3D(in_channels=3),
        predictor_factory=factory or (lambda: _known_affinities),
        model_revision="fixture",
    )


def test_full_reconstruction(
    tmp_path: Path, phantom: SyntheticEMPhantom, config: PipelineConfig
) -> None:
    source = _store(tmp_path / "affinities", phantom.affinities, config)
    checkpoints = ChunkCheckpointStore(tmp_path / "checkpoints")
    release = PipelineRelease("phantom", "rev1", "CC0-1.0")
    runner = _runner(config)
    result = runner.run(source, tmp_path / "products", checkpoints, release)
    assert result.telemetry["dense_affinity_bytes_crossed_pcie"] == 0
    assert result.telemetry["chunks_processed"] == 2
    labels = VolumeStore.open(result.output_dir / "segmentation")
    pred = labels.read_region((0, 0, 0), source.shape).astype(np.uint64, copy=False)
    scores = variation_of_information(phantom.neurite_labels, pred)
    assert scores.voi_split < 0.02 and scores.voi_merge < 0.02
    gt_skeletons = skeletonize_labels(phantom.neurite_labels, RESOLUTION, backend="scipy")
    erl = expected_run_length(gt_skeletons, pred, RESOLUTION)
    perfect = expected_run_length(gt_skeletons, phantom.neurite_labels, RESOLUTION)
    assert erl.erl_nm > 500 and erl.erl_nm == pytest.approx(perfect.erl_nm, rel=0.01)
    assert len(list((result.output_dir / "skeletons").glob("*.swc"))) == 4
    assert len(loads((result.output_dir / "lod" / "lods.json").read_text())["triangle_counts"]) == 4

    spatial = SurfaceNetsOptions(extract_contacts=False, backend="numpy")
    meshes = mesh_volume_store(labels, config.io.chunk_shape, options=spatial).meshes
    spine = phantom.spine_info
    assert spine.neck_width_voxels == 2
    z, y, x = spine.head_voxel
    head = (float((x + 0.5) * 4), float((y + 0.5) * 4), float((z + 0.5) * 40))
    z, y, x = spine.shaft_voxel
    shaft = (float((x + 0.5) * 4), float((y + 0.5) * 4), float((z + 0.5) * 40))
    spine_mesh = meshes[int(pred[spine.shaft_voxel])]
    assert assert_spine_neck_preserved(spine_mesh, head, shaft).passed
    reference = mesh_labels(pred, RESOLUTION, options=spatial).meshes
    for label, mesh in meshes.items():
        geometry = check_mesh_geometry(mesh)
        assert geometry.watertight
        # Phase 3 Surface Nets can have non-manifold voxel junctions in a
        # single tile. Chunking must not introduce any additional defects.
        assert (
            geometry.non_manifold_edges == check_mesh_geometry(reference[label]).non_manifold_edges
        )
        assert check_seam_continuity([mesh], [(0, 128)], 1e-5).passed
    left = clip_mesh_to_core_box(spine_mesh, (0, 0, 0), (128, 256, 960))
    right = clip_mesh_to_core_box(spine_mesh, (128, 0, 0), (256, 256, 960))
    seam = check_seam_continuity([left, right], [(0, 128)], 1e-5)
    assert seam.passed and seam.max_seam_gap_nm == pytest.approx(0, abs=1e-9)
    vertices = right.vertices_nm.copy()
    vertices[:, 1] += 0.1
    assert not check_seam_continuity(
        [left, replace(right, vertices_nm=vertices)], [(0, 128)], 1e-5
    ).passed
    left = replace(left, vertices_nm=left.vertices_nm - [0.1, 0, 0])
    right = replace(right, vertices_nm=right.vertices_nm + [0.1, 0, 0])
    slit = check_seam_continuity([left, right], [(0, 128)], 1e-5)
    assert not slit.passed and slit.max_seam_gap_nm == pytest.approx(0.2)

    manifest = ReleaseManifest.model_validate_json(
        (result.output_dir / "release-manifest.json").read_text()
    )
    assert manifest.blake3_hex == compute_directory_blake3(labels.path)
    assert manifest.layer_uri == labels.path.as_uri()
    assert manifest.voxel_resolution_nm == RESOLUTION
    assert manifest.upstream_platform == "boss_db"


def test_indexed_resume_and_cross_shard_finalize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phantom: SyntheticEMPhantom,
    config: PipelineConfig,
) -> None:
    source = _store(tmp_path / "affinities", phantom.affinities, config)
    cfg = config.model_copy(
        update={
            "hardware": HardwareConfig(
                orchestrator="k8s_indexed", device="cpu", max_in_flight_chunks=1
            )
        }
    )
    chunks = list(source.iter_chunk_grid(cfg.io.chunk_shape))
    shards = [set(partition_chunks(chunks, index, 2)) for index in range(2)]
    assert set.union(*shards) == set(chunks) and not set.intersection(*shards)
    checkpoints = ChunkCheckpointStore(tmp_path / "checkpoints")
    release = PipelineRelease("phantom", "rev1", "CC0-1.0")
    runner = _runner(cfg)
    with pytest.raises(ValueError, match="receipts are missing"):
        runner.run(source, tmp_path / "global", checkpoints, release, finalize=True)
    monkeypatch.setenv("JOB_COMPLETION_COUNT", "2")
    for index in range(2):
        monkeypatch.setenv("JOB_COMPLETION_INDEX", str(index))
        one = runner.run(source, tmp_path / "sharded", checkpoints, release)
        assert one.output_dir.name == f"shard-{index:06d}-of-000002"
        assert one.manifest is not None and one.telemetry["chunks_processed"] == 1
    for geometry in (False, True):
        with pytest.raises(ValueError, match="global release into shard"):
            runner.run(
                source,
                one.output_dir,
                checkpoints,
                release,
                finalize=True,
                export_geometry=geometry,
            )
    assert loads((one.output_dir / "run.json").read_text())["output_kind"] == "shard"
    receipt = checkpoints.path / "chunks" / "0_0_32.json"
    recorded = receipt.stat().st_mtime_ns

    def no_predictor() -> Callable[[FloatArray], FloatArray]:
        raise AssertionError("resume must not initialize a predictor")

    resumed = _runner(cfg, no_predictor).run(source, tmp_path / "sharded", checkpoints, release)
    assert resumed.telemetry["chunks_resumed"] == 1 and receipt.stat().st_mtime_ns == recorded
    merged = _runner(cfg, no_predictor).run(
        source, tmp_path / "global", checkpoints, release, finalize=True, export_geometry=False
    )
    labels = VolumeStore.open(merged.output_dir / "segmentation")
    assert (
        variation_of_information(
            phantom.neurite_labels, labels.read_region((0, 0, 0), source.shape)
        ).voi_total
        < 0.02
    )


def test_missing_ray_or_local_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: PipelineConfig
) -> None:
    cfg = config.model_copy(
        update={
            "hardware": HardwareConfig(orchestrator="ray", device="cpu", max_in_flight_chunks=1)
        }
    )
    source = _store(tmp_path / "empty", np.zeros((3, 4, 5, 6), dtype=np.float32), cfg)
    checkpoint = ChunkCheckpointStore(tmp_path / "ckpt")
    release = PipelineRelease("empty", "rev1", "CC0-1.0")
    real_import = hybrid_runner.import_module

    def missing_ray(name: str) -> object:
        if name == "ray":
            raise ImportError("ray not installed")
        return real_import(name)

    monkeypatch.setattr(hybrid_runner, "import_module", missing_ray)
    with pytest.raises(RuntimeError, match=r"install em-recon\[ray\]"):
        _runner(cfg).run(source, tmp_path / "result", checkpoint, release)
    runner = HybridPipelineRunner(
        cfg,
        architecture=ResidualUNet3D(in_channels=3),
        predictor_factory=lambda: _known_affinities,
        model_revision="fixture",
        ray_local_fallback=True,
    )
    runner.run(source, tmp_path / "result", checkpoint, release, export_geometry=False)
    assert checkpoint.status((0, 0, 0)) == "skipped"
    assert (
        runner.run(
            source, tmp_path / "result", checkpoint, release, export_geometry=False
        ).telemetry["chunks_resumed"]
        == 1
    )


def test_label_roi_and_gpu_setup_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    z, y, x = np.indices((12, 24, 24), sparse=True)
    mask = (8 * (z - 5)) ** 2 + (4 * (y - 11)) ** 2 + (4 * (x - 11)) ** 2 < 17**2
    mesh, _ = gpu_sparse_roi.mesh_sparse_roi([1], (0, 0, 0), (12, 24, 24), (8, 4, 4), labels=mask)[
        1
    ]
    assert mesh.validate_manifold() and mesh.signed_volume_nm3() > 0

    def missing_wheel(name: str) -> object:
        raise ImportError(f"no module named {name}")

    monkeypatch.setattr(gpu_sparse_roi, "import_module", missing_wheel)
    availability = gpu_sparse_roi.check_sparse_roi_gpu_availability()
    assert not availability.available and availability.diagnostics.keys() == {
        "torch+cuda",
        "fvdb",
        "kaolin",
    }
    with pytest.raises(RuntimeError, match=r"torch\+cuda:.*fvdb:.*kaolin:"):
        gpu_sparse_roi.mesh_sparse_roi(
            [1], (0, 0, 0), (12, 24, 24), (8, 4, 4), labels=mask, backend="gpu_sparse_roi"
        )


def test_continuous_mitochondria_and_tetrahedra_fallback(
    phantom: SyntheticEMPhantom, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = gpu_sparse_roi.import_module

    def without_skimage(name: str) -> object:
        if name == "skimage.measure":
            raise ImportError("exercise dependency-free extractor")
        return real_import(name)

    monkeypatch.setattr(gpu_sparse_roi, "import_module", without_skimage)
    mesh, stats = gpu_sparse_roi.mesh_sparse_roi(
        [1], (0, 0, 0), (24, 64, 64), RESOLUTION, continuous=phantom.organelle_sdf
    )[1]
    assert len(mesh.faces) > 10
    assert mesh.validate_manifold() and mesh.signed_volume_nm3() > 0
    centers = mesh.vertices_nm / RESOLUTION[::-1] - 0.5
    assert np.any(np.abs(centers - np.rint(centers)) > 0.1)
    assert 0 < stats.active_surface_voxel_ratio < 0.1
    assert 0.5 < stats.narrow_band_sparsity_ratio < 1 and np.isfinite(stats.eikonal_residual)
    shifted = gpu_sparse_roi.mesh_sparse_roi(
        [1], (2, 3, 5), (24, 64, 64), RESOLUTION, continuous=phantom.organelle_sdf
    )[1][0]
    np.testing.assert_allclose(
        shifted.vertices_nm - mesh.vertices_nm,
        np.broadcast_to([20, 12, 80], mesh.vertices_nm.shape),
    )


def test_information_and_cable_units() -> None:
    gt = np.array([[[1, 1, 1, 1, 1]]], dtype=np.uint64)
    pred = np.array([[[2, 2, 3, 3, 3]]], dtype=np.uint64)
    info = variation_of_information(gt, pred)
    assert info.voi_split == pytest.approx(0.9709505944546686) and info.voi_merge == 0
    info = variation_of_information(pred, gt)
    assert info.voi_merge == pytest.approx(0.9709505944546686) and info.voi_split == 0
    skeleton = skeletonize_labels(gt, RESOLUTION, backend="scipy")[1]
    cable = replace(
        skeleton,
        vertices_nm=np.array(
            [
                [2.0, 2.0, 20.0],
                [6.0, 2.0, 20.0],
                [10.0, 2.0, 20.0],
                [14.0, 2.0, 20.0],
                [18.0, 2.0, 20.0],
            ]
        ),
        edges=np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.uint32),
    )
    erl = expected_run_length([cable], pred, RESOLUTION)
    assert (erl.erl_nm, erl.num_splits, erl.num_merges) == (5, 1, 0)  # (4² + 8²) / 16
    empty = TriangleMesh(1, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint32))
    assert not assert_spine_neck_preserved(empty, (0, 0, 0), (1, 1, 1)).passed


def test_cli(tmp_path: Path, config: PipelineConfig, phantom: SyntheticEMPhantom) -> None:
    cfg = tmp_path / "config.yaml"
    config.to_yaml(cfg)
    raw = _store(tmp_path / "raw", phantom.raw_em, config)
    sdf = _store(tmp_path / "sdf", phantom.organelle_sdf, config)
    gt = _store(tmp_path / "gt", phantom.neurite_labels, config)
    runner = CliRunner()

    def invoke(*args: str) -> str:
        result = runner.invoke(app, list(args), catch_exceptions=False)
        assert result.exit_code == 0, result.output
        return result.stdout

    output, manifest = tmp_path / "output", tmp_path / "manifest.json"
    invoke(
        "run",
        "--config",
        str(cfg),
        "--input-store",
        str(raw.path),
        "--output-store",
        str(output),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
        "--dataset-id",
        "phantom",
        "--revision",
        "r1",
        "--license",
        "CC0-1.0",
        "--reference-predictor",
        "--no-geometry",
        "--emit-syndb-manifest",
        str(manifest),
    )
    assert ReleaseManifest.model_validate_json(manifest.read_text()).dataset_id == "phantom"
    mesh = tmp_path / "mito.ply"
    invoke(
        "mesh-roi",
        "--input-store",
        str(sdf.path),
        "--object-ids",
        "1",
        "--bbox",
        "0,0,0,24,64,64",
        "--field-kind",
        "sdf",
        "--output",
        str(mesh),
    )
    assert mesh.is_file() and mesh.with_suffix(".telemetry.json").is_file()
    bench = loads(invoke("benchmark", "--config", str(cfg), "--input-store", str(raw.path)))
    assert bench["mvox_per_second"] > 0 and bench["dense_affinity_bytes_crossed_pcie"] == 0
    qc, hitl = tmp_path / "qc.json", tmp_path / "hitl.json"
    invoke(
        "qc",
        "--output",
        str(qc),
        "--gt",
        str(gt.path),
        "--prediction",
        str(output / "segmentation"),
        "--mesh",
        str(mesh),
        "--seam-plane",
        "x:128",
        "--syndb-hitl-qc-out",
        str(hitl),
    )
    report = loads(qc.read_text())
    assert {"geometry", "erl", "voi", "seams"} == report.keys()
    assert report["geometry"][0]["watertight"]
    payload = loads(hitl.read_text())
    assert payload["authorizes_release"] is False and payload["qc_report"] == report


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("mask", [[1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]])
def test_stitch_keeps_core_voxels_connected_only_by_a_seam(
    tmp_path: Path, axis: int, mask: list[int]
) -> None:
    foreground = np.asarray(mask, dtype=bool).reshape(1, 1, 6).swapaxes(2, axis)
    affinities = np.zeros((3, *foreground.shape), dtype=np.float32)
    for channel, offset in enumerate(SHORT_RANGE_OFFSETS):
        source, target = edge_slices(foreground.shape, offset)
        affinities[channel][source] = foreground[source] & foreground[target]
    widths = [(2, 1, 1), (1, 2, 1), (1, 1, 2)]
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=widths[axis]),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(halo_zyx=(1, 1, 1)),
    )
    raw = _store(tmp_path / "input", affinities, cfg)
    result = _runner(cfg).run(
        raw,
        tmp_path / "output",
        ChunkCheckpointStore(tmp_path / "ckpt"),
        PipelineRelease("seam", "1", "CC0-1.0"),
        export_geometry=False,
    )
    labels = VolumeStore.open(result.output_dir / "segmentation")
    assert labels.read_region((0, 0, 0), labels.shape).ravel().tolist() == mask


@pytest.mark.parametrize("bad_intensity", [0, 170, 255])
def test_raw_defects_remove_both_seam_endpoints(tmp_path: Path, bad_intensity: int) -> None:
    raw = np.full((3, 3, 4), 170, dtype=np.uint8)
    raw[..., ::2] = 150
    raw[1] = bad_intensity
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(1, 3, 4)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(halo_zyx=(1, 1, 1)),
    )
    source = _store(tmp_path / "raw", raw, cfg)

    def predictor(batch: FloatArray) -> FloatArray:
        return np.ones((1, 13, *batch.shape[-3:]), dtype=np.float32)

    checkpoints = ChunkCheckpointStore(tmp_path / "ckpt")
    runner = HybridPipelineRunner(cfg, predictor_factory=lambda: predictor, model_revision="ones")
    result = runner.run(
        source,
        tmp_path / "output",
        checkpoints,
        PipelineRelease("defect", "1", "CC0-1.0"),
        export_geometry=False,
    )
    labels = VolumeStore.open(result.output_dir / "segmentation")
    pred = labels.read_region((0, 0, 0), labels.shape)
    assert not pred[1].any() and pred[0].all() and pred[2].all()
    before = checkpoints.load((0, 0, 0))
    assert before is not None
    np.testing.assert_array_equal(before.seam_packet.faces["z_max"].outgoing_samples, np.zeros(12))


def test_overlapping_model_windows_blend_and_compile_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sys import modules

    class Model:
        def to(self, device: str) -> "Model":
            return self

        def eval(self) -> "Model":
            return self

        def __call__(self, batch: FloatArray) -> SimpleNamespace:
            length = batch.shape[-1]
            values = np.broadcast_to(np.arange(length, dtype=np.float32), batch.shape)
            return SimpleNamespace(float=lambda: SimpleNamespace(numpy=lambda: values))

    compilations = []

    def compile_model(model: Model) -> Model:
        compilations.append(model)
        return model

    monkeypatch.setitem(
        modules,
        "torch",
        SimpleNamespace(
            compile=compile_model,
            nn=SimpleNamespace(Module=Model),
            inference_mode=nullcontext,
            from_numpy=lambda x: x,
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(1, 1, 4)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(
            mode="organelle_continuous",
            halo_zyx=(1, 1, 1),
            model_window_shape=(3, 3, 4),
            use_torch_compile=True,
        ),
    )
    source = _store(tmp_path / "input", np.zeros((1, 1, 8), dtype=np.uint8), cfg)
    runner = HybridPipelineRunner(cfg, predictor_factory=Model, model_revision="window-index")
    result = runner.run(
        source,
        tmp_path / "output",
        ChunkCheckpointStore(tmp_path / "ckpt"),
        PipelineRelease("blend", "1", "CC0-1.0"),
    )
    volume = VolumeStore.open(result.output_dir / "continuous")
    np.testing.assert_allclose(
        volume.read_region((0, 0, 0), volume.shape).astype(np.float32).ravel(),
        [0, 1, 4 / 3, 5 / 3, 4 / 3, 5 / 3, 2, 3],
    )
    assert len(compilations) == 1


@pytest.mark.parametrize("field_kind", ["sdf", "logits"])
def test_cli_continuous_run_feeds_mesh_roi(
    tmp_path: Path, field_kind: Literal["sdf", "logits"]
) -> None:
    offset = (10, -5, 23)
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION, voxel_offset=offset),
        io=IOConfig(sharded=False, chunk_shape=(3, 5, 5)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(
            mode="organelle_continuous",
            halo_zyx=(1, 1, 1),
            model_window_shape=(4, 6, 6),
            organelle_kind=field_kind,
        ),
    )
    cfg.to_yaml(tmp_path / "config.yaml")
    raw = np.full((6, 10, 10), 230 if field_kind == "sdf" else 25, dtype=np.uint8)
    raw[2:4, 3:7, 3:7] = 25 if field_kind == "sdf" else 230
    source = VolumeStore.create(
        tmp_path / "input",
        raw.shape,
        raw.dtype,
        resolution_nm=RESOLUTION,
        voxel_offset=offset,
        io=cfg.io,
    )
    source.write_region((0, 0, 0), raw)
    cli = CliRunner()
    output = tmp_path / "output"
    result = cli.invoke(
        app,
        [
            "run",
            "--config",
            str(tmp_path / "config.yaml"),
            "--input-store",
            str(source.path),
            "--output-store",
            str(output),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--dataset-id",
            "organelle",
            "--revision",
            "1",
            "--license",
            "CC0-1.0",
            "--reference-predictor",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    store = VolumeStore.open(output / "continuous")
    assert (store.resolution_nm, store.voxel_offset, store.dtype) == (
        RESOLUTION,
        offset,
        np.dtype("float32"),
    )
    np.testing.assert_allclose(
        store.read_region((0, 0, 0), store.shape)[0], raw / 255 - 0.5, atol=1e-6
    )
    assert not (output / "segmentation").exists()
    mesh = tmp_path / "organelle.ply"
    result = cli.invoke(
        app,
        [
            "mesh-roi",
            "--input-store",
            str(store.path),
            "--object-ids",
            "1",
            "--bbox",
            "0,0,0,6,10,10",
            "--output",
            str(mesh),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0 and mesh.is_file(), result.output


def test_runner_and_benchmark_use_requested_gds_backend_on_cuda_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(1, 1, 2), use_gds=True),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(halo_zyx=(1, 1, 1)),
    )
    raw = np.array([[[150, 200, 150, 200]]], dtype=np.uint8)
    source = _store(tmp_path / "input", raw, cfg)
    reads = 0

    def select(index: tuple[slice, ...], *, prototype: object) -> object:
        nonlocal reads
        reads += 1
        raise OSError("read unsupported")

    def configure(self: hybrid_runner.KvikIOStore, io: IOConfig) -> None:
        assert io.use_gds
        monkeypatch.setattr(self, "_gds_array", SimpleNamespace(get_basic_selection=select))

    initialize = GPUStageActor.__init__

    def initialize_with_gds(
        self: GPUStageActor,
        hardware: HardwareConfig,
        architecture: ResidualUNet3D,
        predictor: Callable[[], object],
        config: PipelineConfig,
    ) -> None:
        initialize(self, hardware, architecture, predictor, config)
        self.device_reads = True

    monkeypatch.setattr(GPUStageActor, "__init__", initialize_with_gds)
    monkeypatch.setattr(hybrid_runner.KvikIOStore, "_configure", configure)

    def predictor(batch: FloatArray) -> FloatArray:
        return np.ones((1, 13, *batch.shape[-3:]), dtype=np.float32)

    runner = HybridPipelineRunner(cfg, predictor_factory=lambda: predictor, model_revision="ones")
    result = runner.run(
        source.path,
        tmp_path / "output",
        ChunkCheckpointStore(tmp_path / "ckpt"),
        PipelineRelease("gds", "1", "CC0-1.0"),
        export_geometry=False,
    )
    store = VolumeStore.open(result.output_dir / "segmentation")
    assert store.read_region((0, 0, 0), store.shape).ravel().tolist() == [1, 1, 1, 1]
    assert reads >= 1
    reads = 0
    stats = hybrid_runner.benchmark_pipeline(cfg, source.path, predictor_factory=lambda: predictor)
    assert reads >= 1 and stats["voxels"] == 4


def test_window_index_affinity_preserves_crossing_edge(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(1, 1, 2)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(halo_zyx=(1, 1, 1), model_window_shape=(1, 1, 3)),
        agglomeration=AgglomerationConfig(affinity_threshold=0.2),
    )
    raw = _store(tmp_path / "raw", np.array([[[160, 200] * 4]], dtype=np.uint8), cfg)

    def predictor(batch: FloatArray) -> FloatArray:
        output = np.zeros((1, 13, *batch.shape[-3:]), dtype=np.float32)
        output[:, 2, ..., 2] = 1
        return output

    checkpoints = ChunkCheckpointStore(tmp_path / "ckpt")
    result = HybridPipelineRunner(
        cfg, predictor_factory=lambda: predictor, model_revision="window-index"
    ).run(
        raw,
        tmp_path / "output",
        checkpoints,
        PipelineRelease("seam", "1", "CC0-1.0"),
        export_geometry=False,
    )
    lower = checkpoints.load((0, 0, 0))
    assert lower is not None
    np.testing.assert_array_equal(lower.seam_packet.faces["x_max"].outgoing_samples, [0.25])
    labels = (
        VolumeStore.open(result.output_dir / "segmentation")
        .read_region((0, 0, 0), raw.shape)
        .ravel()
    )
    assert labels[1] == labels[2] != 0


def test_slice_defects_do_not_depend_on_flat_chunk(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(1, 1, 2)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(halo_zyx=(1, 1, 1), model_window_shape=(1, 1, 2)),
    )
    raw = _store(
        tmp_path / "raw",
        np.array([[[160, 160, 160, 160, 160, 200, 160, 200]]], dtype=np.uint8),
        cfg,
    )

    def predictor(batch: FloatArray) -> FloatArray:
        return np.ones((1, 13, *batch.shape[-3:]), dtype=np.float32)

    result = HybridPipelineRunner(
        cfg, predictor_factory=lambda: predictor, model_revision="ones"
    ).run(
        raw,
        tmp_path / "output",
        ChunkCheckpointStore(tmp_path / "ckpt"),
        PipelineRelease("slice", "1", "CC0-1.0"),
        export_geometry=False,
    )
    labels = VolumeStore.open(result.output_dir / "segmentation").read_region((0, 0, 0), raw.shape)
    np.testing.assert_array_equal(labels, np.ones_like(labels))


def test_seam_qc_detects_displaced_small_square_rims() -> None:
    face = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    vertices = np.array([[-0.1, 0, 0], [-0.1, 0.05, 0], [-0.1, 0.05, 0.05], [-0.1, 0, 0.05]])
    lower = TriangleMesh(1, vertices, face)
    upper = TriangleMesh(1, vertices + [0.2, 0, 0], face)
    result = check_seam_continuity([lower, upper], [(0, 0)], 0.01)
    assert not result.passed and not result.inconclusive
    assert result.max_seam_gap_nm == pytest.approx(0.2)
    assert result.unmatched_boundary_vertices == 8


def test_seam_qc_is_inconclusive_without_opposing_boundary_vertices() -> None:
    face = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.uint32)
    vertices = np.array([[-1.0, 0, 0], [-1, 1, 0], [-1, 0, 1], [-2, 0, 0]])
    result = check_seam_continuity(
        [TriangleMesh(1, vertices, face), TriangleMesh(1, -vertices, face)],
        [(0, 0)],
        0.01,
    )
    assert not result.passed and result.inconclusive
    assert result.max_seam_gap_nm is None


def test_reinitialized_checkpoint_cannot_reuse_old_publication(
    tmp_path: Path, config: PipelineConfig
) -> None:
    raw = _store(tmp_path / "raw", np.ones((3, 1, 1, 2), dtype=np.float32), config)
    checkpoints = ChunkCheckpointStore(tmp_path / "ckpt")
    release = PipelineRelease("identity", "1", "CC0-1.0")
    output = tmp_path / "output"
    original = _runner(config)
    original.run(raw, output, checkpoints, release, export_geometry=False)
    assert (
        original.run(raw, output, checkpoints, release, export_geometry=False).manifest is not None
    )
    receipt = (output / "run.json").read_bytes()
    checkpoints.path.rename(tmp_path / "previous-ckpt")
    changed = config.model_copy(
        update={"segmentation": SegmentationConfig(model_window_shape=(2, 3, 4))}
    )
    with pytest.raises(ValueError, match="refusing to overwrite an unrelated output"):
        _runner(changed).run(raw, output, checkpoints, release, export_geometry=False)
    assert (output / "run.json").read_bytes() == receipt


def test_cli_rejects_syndb_manifest_for_continuous_output(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        segmentation=SegmentationConfig(mode="organelle_continuous"),
    )
    cfg.to_yaml(tmp_path / "config.yaml")
    manifest = tmp_path / "manifest.json"
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--config",
            str(tmp_path / "config.yaml"),
            "--input-store",
            str(tmp_path / "input"),
            "--output-store",
            str(tmp_path / "output"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--dataset-id",
            "organelle",
            "--revision",
            "1",
            "--license",
            "CC0-1.0",
            "--reference-predictor",
            "--emit-syndb-manifest",
            str(manifest),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code != 0 and not manifest.exists()
    assert "single-channel unsigned instance labels" in " ".join(
        result.output.replace("│", "").split()
    )


def test_mesh_roi_rejects_unwritten_continuous_shard_chunks(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(2, 2, 2)),
        hardware=HardwareConfig(orchestrator="k8s_indexed", device="cpu"),
        segmentation=SegmentationConfig(mode="organelle_continuous", model_window_shape=(2, 2, 2)),
    )
    source = _store(tmp_path / "raw", np.full((2, 2, 4), -1, dtype=np.float32), cfg)
    runner = HybridPipelineRunner(
        cfg, predictor_factory=lambda: lambda batch: batch, model_revision="identity"
    )
    checkpoints = ChunkCheckpointStore(tmp_path / "ckpt")
    release = PipelineRelease("sdf", "1", "CC0-1.0")
    root = tmp_path / "output"
    shard = runner.run(source, root, checkpoints, release, shard_index=0, shard_count=2)
    field = shard.output_dir / "continuous"
    assert loads((field / "coverage.json").read_text())["is_complete_global"] is False
    gpu_sparse_roi.require_roi_coverage(field, (0, 0, 0), (2, 2, 2))
    result = CliRunner().invoke(
        app,
        [
            "mesh-roi",
            "--input-store",
            str(field),
            "--object-ids",
            "1",
            "--bbox",
            "0,0,0,2,2,4",
            "--output",
            str(tmp_path / "false-surface.ply"),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code != 0 and "ROI intersects unwritten continuous chunk" in " ".join(
        result.output.split()
    )
    assert not (tmp_path / "false-surface.ply").exists()
    runner.run(source, root, checkpoints, release, shard_index=1, shard_count=2, chunks_only=True)
    final = (
        runner.run(source, tmp_path / "final", checkpoints, release, finalize=True).output_dir
        / "continuous"
    )
    assert loads((final / "coverage.json").read_text())["is_complete_global"] is True
    gpu_sparse_roi.require_roi_coverage(final, (0, 0, 0), (2, 2, 4))


def test_seam_qc_ignores_remote_open_tube_segments() -> None:
    def tube(x0: float, x1: float, label: int = 1) -> TriangleMesh:
        verts = np.array(
            [
                [x0, 0.0, 0.0],
                [x0, 1.0, 0.0],
                [x0, 1.0, 1.0],
                [x0, 0.0, 1.0],
                [x1, 0.0, 0.0],
                [x1, 1.0, 0.0],
                [x1, 1.0, 1.0],
                [x1, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.uint32,
        )
        return TriangleMesh(label, verts, faces)

    for remote_label in (1, 2):
        segments = [tube(0.0, 1.0, 1), tube(1.0, 2.0, 1), tube(2.0, 3.0, remote_label)]
        result = check_seam_continuity(segments, [(0, 1.0)], 1e-5)
        assert result.passed and not result.inconclusive
        assert result.max_seam_gap_nm == pytest.approx(0.0)
        assert result.unmatched_boundary_vertices == 0


def test_indexed_shards_and_resume_compute_slice_defects_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import em_recon.orchestration.hybrid_runner as hr

    calls = 0
    original = hr.compute_slice_defect_flags

    def counting(
        store: VolumeStore,
        chunk_shape: tuple[int, int, int],
        low: float,
        high: float,
        min_std: float,
    ) -> NDArray[np.bool_]:
        nonlocal calls
        calls += 1
        return original(store, chunk_shape, low, high, min_std)

    monkeypatch.setattr(hr, "compute_slice_defect_flags", counting)
    cfg = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=RESOLUTION),
        io=IOConfig(sharded=False, chunk_shape=(2, 2, 2)),
        hardware=HardwareConfig(orchestrator="k8s_indexed", device="cpu"),
        segmentation=SegmentationConfig(model_window_shape=(2, 2, 2)),
    )
    source = _store(tmp_path / "raw", np.full((2, 2, 6), 160, dtype=np.uint8), cfg)
    runner = HybridPipelineRunner(
        cfg,
        predictor_factory=lambda: (
            lambda batch: np.ones((1, 13, *batch.shape[-3:]), dtype=np.float32)
        ),
        model_revision="shared-defects-v1",
    )
    checkpoints = ChunkCheckpointStore(tmp_path / "ckpt")
    release = PipelineRelease("shared-defects", "1", "CC0-1.0")
    out = tmp_path / "output"
    runner.run(source, out, checkpoints, release, shard_index=0, shard_count=3, chunks_only=True)
    runner.run(source, out, checkpoints, release, shard_index=1, shard_count=3, chunks_only=True)
    runner.run(source, out, checkpoints, release, shard_index=2, shard_count=3, chunks_only=True)
    assert calls == 1
    assert (checkpoints.path / "slice-defects.json").exists()


@pytest.mark.parametrize("solver", ["mutex_watershed", "rag_hierarchical"])
def test_float32_threshold_tie_07_matches_single_and_two_chunks(
    solver: Literal["mutex_watershed", "rag_hierarchical"],
) -> None:
    from em_recon.postproc.cpu_agglom import (
        AgglomerationSolver,
        ChunkLocalOutput,
        stitch_and_relabel_chunks,
    )
    from em_recon.postproc.gpu_local import LocalPostProcessor

    aff = np.zeros((3, 1, 1, 4), dtype=np.float32)
    aff[2, 0, 0, 1:] = np.float32(0.7)
    proc = LocalPostProcessor(RESOLUTION, affinity_threshold=0.7)
    agglom = AgglomerationSolver(name=solver, merge_threshold=0.7, mutex_threshold=0.7)

    single = proc.process(aff, chunk_origin_zyx=(0, 0, 0))
    single_res = stitch_and_relabel_chunks(
        [ChunkLocalOutput((0, 0, 0), single.local_labels, single.seam_packet)],
        volume_shape=(1, 1, 4),
        resolution_nm=RESOLUTION,
        solver=agglom,
    )
    left = proc.process(
        aff[:, :, :, :3],
        core_slices=(slice(0, 1), slice(0, 1), slice(0, 2)),
        chunk_origin_zyx=(0, 0, 0),
    )
    right = proc.process(
        aff[:, :, :, 1:],
        core_slices=(slice(0, 1), slice(0, 1), slice(1, 3)),
        chunk_origin_zyx=(0, 0, 2),
    )
    split_res = stitch_and_relabel_chunks(
        [
            ChunkLocalOutput((0, 0, 0), left.local_labels, left.seam_packet),
            ChunkLocalOutput((0, 0, 2), right.local_labels, right.seam_packet),
        ],
        volume_shape=(1, 1, 4),
        resolution_nm=RESOLUTION,
        solver=agglom,
    )
    assert isinstance(single_res.global_labels, np.ndarray)
    assert isinstance(split_res.global_labels, np.ndarray)
    np.testing.assert_array_equal(
        single_res.global_labels.ravel(), np.array([1, 1, 1, 1], dtype=np.uint64)
    )
    np.testing.assert_array_equal(split_res.global_labels.ravel(), single_res.global_labels.ravel())


def test_seam_qc_detects_nested_cracked_branch_inside_intact_tube() -> None:
    def tube(x0: float, x1: float, lo_yz: float, hi_yz: float) -> TriangleMesh:
        verts = np.array(
            [
                [x0, lo_yz, lo_yz],
                [x0, hi_yz, lo_yz],
                [x0, hi_yz, hi_yz],
                [x0, lo_yz, hi_yz],
                [x1, lo_yz, lo_yz],
                [x1, hi_yz, lo_yz],
                [x1, hi_yz, hi_yz],
                [x1, lo_yz, hi_yz],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.uint32,
        )
        return TriangleMesh(1, verts, faces)

    meshes = [
        tube(0.0, 1.0, 0.0, 4.0),
        tube(1.0, 2.0, 0.0, 4.0),  # intact outer tube
        tube(0.0, 0.9, 1.0, 3.0),
        tube(1.1, 2.0, 1.0, 3.0),  # cracked nested inner tube (0.2 nm slit)
    ]
    result = check_seam_continuity(meshes, [(0, 1.0)], 1e-5)
    assert not result.passed and not result.inconclusive
    assert result.max_seam_gap_nm == pytest.approx(0.2)
    assert result.unmatched_boundary_vertices == 8


def test_seam_qc_filters_coplanar_front_rims_individually_per_component() -> None:
    def tube_parts(
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
        verts = np.array(
            [
                [x0, y0, z0],
                [x0, y1, z0],
                [x0, y1, z1],
                [x0, y0, z1],
                [x1, y0, z0],
                [x1, y1, z0],
                [x1, y1, z1],
                [x1, y0, z1],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.uint32,
        )
        return verts, faces

    def joined_two_front_component(x_front: float, x_far: float) -> TriangleMesh:
        # Two tubes joined at their far ends by a shared strut -> one connected component
        # with two coplanar front rims A (y in [0,1]) and B (y in [3,4]).
        va, fa = tube_parts(x_front, x_far, 0.0, 1.0, 0.0, 1.0)
        vb, fb = tube_parts(x_front, x_far, 3.0, 4.0, 0.0, 1.0)
        verts = np.vstack((va, vb))
        # Connect far end of A (vertex 5: [x_far,1,0], 6: [x_far,1,1]) to far end of B (12: [x_far,3,0], 15: [x_far,3,1])
        bridge = np.array([[5, 12, 15], [5, 15, 6]], dtype=np.uint32)
        faces = np.vstack((fa, fb + len(va), bridge))
        return TriangleMesh(1, verts, faces)

    # Intact tube A spans [0,1] and [1,2], with continuation joined to an unwelded cracked branch B at x=0.9 / x=1.1.
    va_l, fa_l = tube_parts(0.9, 1.0, 0.0, 1.0, 0.0, 1.0)
    va_u, fa_u = tube_parts(1.0, 1.1, 0.0, 1.0, 0.0, 1.0)
    meshes = [
        TriangleMesh(1, va_l, fa_l),
        TriangleMesh(1, va_u, fa_u),
        joined_two_front_component(0.9, 0.0),
        joined_two_front_component(1.1, 2.0),
    ]
    result = check_seam_continuity(meshes, [(0, 1.0)], 1e-5)
    assert not result.passed
    assert result.max_seam_gap_nm is not None and result.max_seam_gap_nm >= 0.2 - 1e-8
