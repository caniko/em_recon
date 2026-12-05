"""Chunk-local agglomeration and compact CPU handoff; dense affinities stay resident."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from math import prod
from sys import modules
from threading import Lock
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from em_recon.config import HardwareConfig, Index3, Length3
from em_recon.io.store import Slices3
from em_recon.segmentation.defect_mask import apply_defect_mask_to_affinities
from em_recon.segmentation.inference import InferenceResult
from em_recon.segmentation.models import (
    SHORT_RANGE_OFFSETS,
    FloatArray,
    OutputMode,
    edge_slices,
)

LabelArray: TypeAlias = NDArray[np.uint32]
FaceName: TypeAlias = Literal["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]
_FACE_NAMES: tuple[FaceName, ...] = ("z_min", "z_max", "y_min", "y_max", "x_min", "x_max")
Label: TypeAlias = Callable[[Any], tuple[Any, int]]


@dataclass(frozen=True, slots=True)
class AllocatorStatus:
    backend: Literal["rmm", "cpu_fallback"]
    reason: str | None = None


_RMM_INIT_LOCK = Lock()
_RMM_INIT_STATE: tuple[int, bool, int | None, AllocatorStatus] | None = None


def init_unified_gpu_allocator(config: HardwareConfig) -> AllocatorStatus:
    """Install the shared allocator once, before any device allocation."""
    global _RMM_INIT_STATE
    if config.device == "cpu":
        return AllocatorStatus("cpu_fallback", "CPU selected")
    with _RMM_INIT_LOCK:
        pool = config.rmm_pool_enabled
        mb = config.rmm_initial_pool_size_mb
        size = mb * 1024**2 if pool and mb is not None else None
        try:
            torch = import_module("torch")
            if not torch.cuda.is_available():
                return AllocatorStatus("cpu_fallback", "CUDA unavailable")
            cp = import_module("cupy")
            # Query the active CUDA device via CuPy (cudaGetDevice) rather than
            # torch.cuda.current_device(), which triggers PyTorch lazy CUDA init
            # and locks in PyTorch's default allocator before the swap can run.
            device = int(cp.cuda.runtime.getDevice())
            if not 0 <= device < torch.cuda.device_count():
                raise ValueError(f"invalid CUDA device {device}")
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            return AllocatorStatus("cpu_fallback", f"{type(exc).__name__}: {exc}")

        if _RMM_INIT_STATE is not None:
            active_device, active_pool, active_size, status = _RMM_INIT_STATE
            if (device, pool, size) != (active_device, active_pool, active_size):
                raise RuntimeError("RMM already configured for a different CUDA device or pool")
            if status.reason is not None:
                raise RuntimeError(status.reason)
            return status

        if hasattr(torch.cuda, "is_initialized") and torch.cuda.is_initialized():
            return AllocatorStatus(
                "cpu_fallback", "PyTorch CUDA already initialized before RMM swap"
            )

        try:
            rmm = import_module("rmm")
            torch_allocator = import_module("rmm.allocators.torch").rmm_torch_allocator
            cupy_allocator = import_module("rmm.allocators.cupy").rmm_cupy_allocator
            if torch_allocator is None:
                return AllocatorStatus("cpu_fallback", "RMM PyTorch allocator unavailable")
            previous = cp.cuda.get_allocator()
            cp.cuda.set_allocator(cupy_allocator)
            try:
                # The actual switch is PyTorch's capability check. Neither
                # binding allocates device memory.
                torch.cuda.memory.change_current_allocator(torch_allocator)
            except (RuntimeError, ValueError, OSError, TypeError, AttributeError):
                cp.cuda.set_allocator(previous)
                raise
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            return AllocatorStatus("cpu_fallback", f"{type(exc).__name__}: {exc}")

        # PyTorch's binding cannot be rolled back safely. A failed initialization
        # must stop this process from using or trying to reinitialize RMM.
        failed = AllocatorStatus("rmm", "RMM initialization failed after PyTorch allocator switch")
        _RMM_INIT_STATE = (device, pool, size, failed)
        try:
            rmm.reinitialize(pool_allocator=pool, initial_pool_size=size, devices=[device])
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            raise RuntimeError(failed.reason) from exc
        status = AllocatorStatus("rmm")
        _RMM_INIT_STATE = (device, pool, size, status)
        return status


def torch_to_cupy_zero_copy(tensor: Any) -> Any:
    """Borrow contiguous CUDA storage, with DLPack managing lifetime and stream ordering."""
    if not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError("zero-copy handoff requires a contiguous CUDA tensor")
    cp = import_module("cupy")
    with cp.cuda.Device(tensor.device.index):
        return cp.from_dlpack(tensor.detach())


@dataclass(frozen=True, slots=True)
class SeamNeighbor:
    """Aligned neighbor labels and optional explicit crossing affinities."""

    labels: Any
    outgoing_affinities: Any = None


@dataclass(frozen=True, slots=True)
class SeamFace:
    """Outgoing samples follow the nonzero entries of labels in row-major order."""

    labels: LabelArray
    label_pairs: LabelArray
    mean_affinity: FloatArray
    quantile_affinity: FloatArray
    cross_boundary: bool
    outgoing_samples: FloatArray | None = None

    @property
    def nbytes(self) -> int:
        return self.labels.nbytes + self.label_pairs.nbytes + self.affinity_nbytes

    @property
    def affinity_nbytes(self) -> int:
        samples = 0 if self.outgoing_samples is None else self.outgoing_samples.nbytes
        return self.mean_affinity.nbytes + self.quantile_affinity.nbytes + samples


@dataclass(frozen=True, slots=True)
class SeamPacket:
    chunk_origin_zyx: Index3
    chunk_shape_zyx: Index3
    faces: dict[FaceName, SeamFace]
    quantile: float

    @property
    def nbytes(self) -> int:
        # Six int64 coordinates/lengths, face flags, and one float64 quantile.
        return 8 * 8 + sum(face.nbytes for face in self.faces.values())


@dataclass(frozen=True, slots=True)
class TransferTelemetry:
    """Bulk export accounting; excludes scalar syncs inside library kernels."""

    affinity_bytes_in_vram: int
    local_label_bytes: int
    seam_packet_bytes: int
    pcie_bytes_transferred: int
    dense_affinity_bytes_crossed_pcie: Literal[0]
    seam_affinity_payload_bytes: int
    seam_affinity_pcie_bytes: int
    continuous_bytes_crossed_pcie: int
    pcie_reduction_ratio: float


@dataclass(frozen=True, slots=True)
class LocalPostProcResult:
    local_labels: LabelArray
    seam_packet: SeamPacket
    organelle_continuous: FloatArray | None
    num_supervoxels: int
    dust_removed: int
    cavities_filled: int
    telemetry: TransferTelemetry


def _scipy_label(image: Any) -> tuple[LabelArray, int]:
    from scipy import ndimage  # type: ignore[import-untyped]

    labels, count = ndimage.label(image, output=np.uint32)
    return labels, count


def _face_section(axis: int, index: int, region: Slices3) -> tuple[slice | int, ...]:
    return tuple(index if i == axis else span for i, span in enumerate(region))


def _crossings(affinities: Any, core: Slices3, valid: Slices3) -> list[tuple[Any, Any]]:
    # Affinities use negative offsets. The positive seam lives at the first
    # halo voxel above the core; reflected padding is never a real endpoint.
    return [
        (
            affinities[axis][_face_section(axis, span.start, core)]
            if span.start > limit.start
            else None,
            affinities[axis][_face_section(axis, span.stop, core)]
            if span.stop < limit.stop
            else None,
        )
        for axis, (span, limit) in enumerate(zip(core, valid, strict=True))
    ]


def _affinity_components(
    xp: Any,
    label: Label,
    affinities: Any,
    shape: Index3,
    threshold: float,
    crossings: list[tuple[Any, Any]],
) -> tuple[Any, int]:
    # Use a staggered lattice: even coordinates are voxels and odd coordinates
    # on exactly one axis are edges. This prevents merging touching components
    # when the actual affinity edge between them is below threshold.
    lattice = xp.zeros(tuple(2 * n - 1 for n in shape), dtype=xp.bool_)
    nodes = lattice[::2, ::2, ::2]
    threshold_f32 = xp.float32(threshold)
    zero_f32 = xp.float32(0.0)
    for axis, offset in enumerate(SHORT_RANGE_OFFSETS):
        source, endpoint = edge_slices(shape, offset)
        connector = tuple(slice(1 if i == axis else 0, None, 2) for i in range(3))
        edge = lattice[connector]
        source_affinity = affinities[axis][source]
        if threshold_f32 > zero_f32:
            xp.greater_equal(source_affinity, threshold_f32, out=edge)
        else:
            xp.greater(source_affinity, zero_f32, out=edge)
        nodes[source] |= edge
        nodes[endpoint] |= edge
        for index, samples in zip((0, -1), crossings[axis], strict=True):
            if samples is not None:
                # Retain this endpoint without adding any halo node or connector.
                nodes[_face_section(axis, index, (slice(None),) * 3)] |= (
                    samples >= threshold_f32 if threshold_f32 > zero_f32 else samples > zero_f32
                )
    connected, count = label(lattice)
    return xp.ascontiguousarray(connected[::2, ::2, ::2], dtype=xp.uint32), count


def _fill_cavities(
    xp: Any,
    label: Label,
    labels: Any,
    limit: float,
    voxel_volume: float,
    defect: Any,
) -> Any:
    """Fill bounded internal components only if their entire shell has one owner.

    An enclosed hole confined to a section is a 2D fill; the 3D exterior check
    prevents slice-wise filling from sealing a cavity open through another slice.
    A one-section input uses XY as its full domain.
    """
    if limit < voxel_volume:
        return 0
    domain = labels[0] if labels.shape[0] == 1 else labels
    holes, count = label(domain == 0)
    if not count:
        return 0
    sizes = xp.bincount(holes.ravel(), minlength=count + 1)
    eligible = sizes * voxel_volume <= limit
    if defect is not None:
        eligible[holes[defect.reshape(domain.shape)]] = False
    eligible[0] = False
    min_owner = xp.full(count + 1, np.iinfo(np.uint32).max, dtype=xp.uint32)
    max_owner = xp.zeros(count + 1, dtype=xp.uint32)
    for axis in range(domain.ndim):
        sections = [slice(None)] * domain.ndim
        for side in (0, -1):
            face = tuple(side if i == axis else slice(None) for i in range(domain.ndim))
            eligible[holes[face].ravel()] = False
        sections[axis] = slice(1, None)
        high = tuple(sections)
        sections[axis] = slice(None, -1)
        low = tuple(sections)
        for a, b in ((high, low), (low, high)):
            boundary = (holes[a] != 0) & (domain[b] != 0)
            ids, owners = holes[a][boundary], domain[b][boundary]
            xp.minimum.at(min_owner, ids, owners)
            xp.maximum.at(max_owner, ids, owners)
    eligible &= (min_owner == max_owner) & (max_owner != 0)
    max_owner[~eligible] = 0
    fill = eligible[holes]
    domain[fill] = max_owner[holes[fill]]
    return xp.count_nonzero(eligible)


def _summarize_face(
    xp: Any,
    face: Any,
    neighbor: Any,
    affinity: Any,
    q: float,
) -> tuple[Any, Any, Any]:
    foreground = face != 0
    local = face[foreground]
    other = neighbor[foreground]
    values = affinity[foreground]
    if local.size == 0:
        return xp.empty((0, 2), dtype=xp.uint32), values, values
    keys = (local.astype(xp.uint64) << 32) | other
    order = xp.lexsort((values, keys))
    keys, values = keys[order], values[order]
    unique, starts, counts = xp.unique(keys, return_index=True, return_counts=True)
    pairs = xp.stack((unique >> 32, unique & 0xFFFFFFFF), axis=1).astype(xp.uint32)
    means = (xp.add.reduceat(values, starts, dtype=xp.float64) / counts).astype(xp.float32)
    pos = (counts - 1) * q
    low, high = xp.floor(pos).astype(xp.intp), xp.ceil(pos).astype(xp.intp)
    left, right = values[starts + low], values[starts + high]
    quantiles = (left + (right - left) * (pos - low)).astype(xp.float32)
    return pairs, means, quantiles


def _faces(
    xp: Any,
    labels: Any,
    affinities: Any,
    q: float,
    neighbors: Mapping[FaceName, SeamNeighbor],
    crossings: list[tuple[Any, Any]],
) -> tuple[list[tuple[Any, Any, Any, Any, Any]], int]:
    faces = []
    crossing = 0
    empty = xp.empty(0, dtype=xp.float32)
    no_pairs = xp.empty((0, 2), dtype=xp.uint32)
    for i, name in enumerate(_FACE_NAMES):
        axis, positive = divmod(i, 2)
        section = _face_section(axis, -1 if positive else 0, (slice(None),) * 3)
        face = labels[section]
        context = neighbors.get(name)
        pairs, mean, quantile, payload = no_pairs, empty, empty, empty
        samples = crossings[axis][positive]
        if affinities is not None and context is not None:
            neighbor = xp.asarray(context.labels, dtype=xp.uint32)
            if context.outgoing_affinities is not None:
                samples = xp.asarray(context.outgoing_affinities, dtype=xp.float32)
            if samples is None and not positive:
                samples = affinities[axis][section]
            if samples is None or neighbor.shape != face.shape or samples.shape != face.shape:
                raise ValueError(f"{name} requires crossing affinities and aligned neighbor labels")
            pairs, mean, quantile = _summarize_face(xp, face, neighbor, samples, q)
            crossing |= 1 << i
        elif positive and samples is not None:
            payload = samples[face != 0].astype(xp.float32, copy=False)
            crossing |= 1 << i
        faces.append((xp.ascontiguousarray(face), pairs, mean, quantile, payload))
    return faces, crossing


def _export(xp: Any, arrays: list[Any]) -> list[np.ndarray]:
    if xp is np:
        return arrays
    # One bulk D2H copy; unpack typed views without copying on the host.
    packed = xp.concatenate([xp.ascontiguousarray(a).ravel().view(xp.uint8) for a in arrays]).get()
    result = []
    start = 0
    for a in arrays:
        end = start + a.nbytes
        result.append(packed[start:end].view(a.dtype).reshape(a.shape))
        start = end
    return result


@dataclass(frozen=True, slots=True)
class LocalPostProcessor:
    voxel_resolution_nm: Length3
    affinity_threshold: float = 0.5
    min_physical_volume_nm3: float = 0.0
    max_cavity_volume_nm3: float = 0.0
    seam_quantile: float = 0.25
    organelle_kind: Literal["sdf", "logits"] = "sdf"
    organelle_threshold: float = 0.0
    extract_organelle_instances: bool = True

    def __post_init__(self) -> None:
        if (
            min(self.voxel_resolution_nm) <= 0
            or min(self.min_physical_volume_nm3, self.max_cavity_volume_nm3) < 0
        ):
            raise ValueError("resolution must be positive and volume limits nonnegative")
        if not 0 <= self.seam_quantile <= 1:
            raise ValueError("seam quantile must be in [0, 1]")

    def __call__(
        self,
        inference: InferenceResult,
        *,
        chunk_origin_zyx: Index3 = (0, 0, 0),
        defect_mask: Any = None,
        seam_neighbors: Mapping[FaceName, SeamNeighbor] | None = None,
    ) -> LocalPostProcResult:
        return self.process(
            inference.prediction,
            mode=inference.mode,
            affinity_offsets=inference.affinity_offsets,
            chunk_origin_zyx=chunk_origin_zyx,
            defect_mask=defect_mask,
            seam_neighbors=seam_neighbors,
        )

    def process(
        self,
        prediction: Any,
        *,
        mode: OutputMode = "neurite_aff_lsd",
        affinity_offsets: tuple[Index3, ...] = SHORT_RANGE_OFFSETS,
        chunk_origin_zyx: Index3 = (0, 0, 0),
        defect_mask: Any = None,
        seam_neighbors: Mapping[FaceName, SeamNeighbor] | None = None,
        core_slices: Slices3 | None = None,
        valid_slices: Slices3 | None = None,
    ) -> LocalPostProcResult:
        """Consume a CZYX prediction; defect masking can mutate its affinity channels."""
        torch = modules.get("torch")
        if torch is not None and isinstance(prediction, torch.Tensor):
            prediction = (
                torch_to_cupy_zero_copy(prediction)
                if prediction.is_cuda
                else prediction.detach().numpy()
            )
        xp = np if isinstance(prediction, np.ndarray) else import_module("cupy")
        if prediction.ndim != 4 or any(n == 0 for n in prediction.shape):
            raise ValueError("expected a nonempty CZYX prediction")
        context = nullcontext() if xp is np else prediction.device
        with context:
            if xp is np:
                label = _scipy_label
            else:
                cucim = import_module("cucim.skimage.measure")

                def label(image: Any) -> tuple[Any, int]:
                    return cucim.label(image, background=0, return_num=True, connectivity=1)

            return self._process(
                xp,
                label,
                prediction,
                mode,
                affinity_offsets,
                chunk_origin_zyx,
                defect_mask,
                {} if seam_neighbors is None else seam_neighbors,
                core_slices,
                valid_slices,
            )

    def _process(
        self,
        xp: Any,
        label: Label,
        prediction: Any,
        mode: OutputMode,
        offsets: tuple[Index3, ...],
        origin: Index3,
        defect: Any,
        neighbors: Mapping[FaceName, SeamNeighbor],
        core: Slices3 | None,
        valid: Slices3 | None,
    ) -> LocalPostProcResult:
        full = tuple(slice(0, n) for n in prediction.shape[1:])
        if core is None:
            core = (full[0], full[1], full[2])
        if valid is None:
            valid = (full[0], full[1], full[2])
        z, y, x = (span.stop - span.start for span in core)
        shape = (z, y, x)
        if defect is not None:
            defect = xp.asarray(defect, dtype=xp.bool_)
            if defect.shape != prediction.shape[1:]:
                raise ValueError("defect mask must match the spatial affinity shape")
        voxel_volume = prod(self.voxel_resolution_nm)
        affinities = continuous = None
        crossings: list[tuple[Any, Any]] = [(None, None)] * 3
        dust = cavities = count = 0
        if mode == "neurite_aff_lsd":
            if offsets[:3] != SHORT_RANGE_OFFSETS or prediction.shape[0] < len(offsets):
                raise ValueError(
                    "expected the three ZYX short-range channels before other affinities"
                )
            affinities = prediction[: len(offsets)]
            if defect is not None:
                apply_defect_mask_to_affinities(affinities, defect, offsets)
            crossings = _crossings(affinities, core, valid)
            affinities = affinities[(slice(None), *core)]
            labels, count = _affinity_components(
                xp, label, affinities, shape, self.affinity_threshold, crossings
            )
            if self.min_physical_volume_nm3 > 0 and count:
                sizes = xp.bincount(labels.ravel(), minlength=count + 1)
                remove = sizes * voxel_volume < self.min_physical_volume_nm3
                remove[0] = False
                dust = xp.count_nonzero(remove)
                labels[remove[labels]] = 0
            cavities = _fill_cavities(
                xp,
                label,
                labels,
                self.max_cavity_volume_nm3,
                voxel_volume,
                None if defect is None else defect[core],
            )
        else:
            continuous = prediction[(slice(None), *core)].astype(xp.float32, copy=False)
            labels = xp.zeros(shape, dtype=xp.uint32)
            if self.extract_organelle_instances:
                for channel in continuous:
                    foreground = (
                        channel < 0
                        if self.organelle_kind == "sdf"
                        else channel > self.organelle_threshold
                    )
                    if defect is not None:
                        foreground &= ~defect[core]
                    foreground &= labels == 0
                    instances, n = label(foreground)
                    labels[foreground] = instances[foreground].astype(xp.uint32, copy=False) + count
                    count += n

        device_faces, crossing = _faces(
            xp, labels, affinities, self.seam_quantile, neighbors, crossings
        )
        coordinates = xp.asarray((*origin, *shape, crossing), dtype=xp.int64)
        quantile = xp.full(1, self.seam_quantile, dtype=xp.float64)
        payload = [labels, coordinates, quantile, *(a for f in device_faces for a in f)]
        if continuous is not None:
            payload.append(continuous)
        host = _export(xp, payload)
        coords = host[1].tolist()
        faces = {}
        for i, name in enumerate(_FACE_NAMES):
            face_labels, pairs, means, quantiles, samples = host[3 + i * 5 : 8 + i * 5]
            faces[name] = SeamFace(
                face_labels,
                pairs,
                means,
                quantiles,
                bool(coords[6] & (1 << i)),
                samples if samples.size else None,
            )
        packet = SeamPacket(
            (coords[0], coords[1], coords[2]),
            (coords[3], coords[4], coords[5]),
            faces,
            float(host[2][0]),
        )
        dense_bytes = len(offsets) * prod(prediction.shape[1:]) * prediction.dtype.itemsize
        payload_bytes = labels.nbytes + packet.nbytes
        continuous_bytes = 0 if continuous is None else continuous.nbytes
        seam_affinity_bytes = sum(face.affinity_nbytes for face in faces.values())
        dust_count, cavity_count = int(dust), int(cavities)
        return LocalPostProcResult(
            host[0],
            packet,
            host[-1] if continuous is not None else None,
            count - dust_count,
            dust_count,
            cavity_count,
            TransferTelemetry(
                dense_bytes if xp is not np else 0,
                labels.nbytes,
                packet.nbytes,
                payload_bytes if xp is not np else 0,
                0,
                seam_affinity_bytes,
                seam_affinity_bytes if xp is not np else 0,
                continuous_bytes if xp is not np else 0,
                (labels.nbytes + dense_bytes + continuous_bytes)
                / (payload_bytes + continuous_bytes),
            ),
        )
