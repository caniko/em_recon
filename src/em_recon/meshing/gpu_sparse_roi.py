"""Sub-voxel zero-isosurface extraction in a volume-relative ROI."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from itertools import permutations, product
from json import loads
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from em_recon.config import Index3, Length3
from em_recon.meshing.mesh_types import TriangleMesh
from em_recon.segmentation.models import FloatArray

ROIBackend = Literal["cpu_narrowband_sdf", "gpu_sparse_roi"]
_CORNERS = np.array([(i & 1, (i >> 1) & 1, i >> 2) for i in range(8)], dtype=np.intp)
_TETS = tuple((0, 1 << a, (1 << a) | (1 << b), 7) for a, b, _ in permutations(range(3)))


def require_roi_coverage(path: Path, origin: Index3, shape: Index3) -> None:
    """Reject reads of unwritten chunks before Zarr can supply fill values."""
    try:
        coverage = loads((path / "coverage.json").read_text())
    except FileNotFoundError as exc:
        raise ValueError("continuous store is missing chunk coverage metadata") from exc
    if coverage["is_complete_global"]:
        return
    written = {tuple(chunk) for chunk in coverage["written_chunks"]}
    axes = (
        range(o // width * width, o + n, width)
        for o, n, width in zip(origin, shape, coverage["chunk_shape_zyx"], strict=True)
    )
    for chunk in product(*axes):
        if chunk not in written:
            raise ValueError(
                f"ROI intersects unwritten continuous chunk at {chunk}; finalize the volume or use a covered ROI"
            )


@dataclass(frozen=True, slots=True)
class SparseROIAvailability:
    available: bool
    diagnostics: dict[str, str]


def check_sparse_roi_gpu_availability() -> SparseROIAvailability:
    diagnostics: dict[str, str] = {}
    for key, module, guidance in (
        (
            "torch+cuda",
            "torch",
            "Install CUDA PyTorch from https://pytorch.org/get-started/locally/ and expose an NVIDIA GPU.",
        ),
        (
            "fvdb",
            "fvdb",
            "Install an fvdb-core wheel matching your CUDA and PyTorch versions: https://fvdb-core.readthedocs.io/",
        ),
        (
            "kaolin",
            "kaolin.non_commercial",
            "Install the matching Kaolin wheel with FlexiCubes: https://kaolin.readthedocs.io/en/latest/notes/installation.html",
        ),
    ):
        try:
            package = import_module(module)
            if key == "torch+cuda" and not (package.version.cuda and package.cuda.is_available()):
                raise RuntimeError("no usable CUDA device in PyTorch")
            if key == "fvdb":
                getattr(package.GridBatch, "from_ijk")
            if key == "kaolin":
                getattr(package, "FlexiCubes")
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            diagnostics[key] = f"{exc}. {guidance}"
    return SparseROIAvailability(not diagnostics, diagnostics)


@dataclass(frozen=True, slots=True)
class ROIMeshTelemetry:
    active_surface_voxel_ratio: float
    narrow_band_sparsity_ratio: float  # Fraction of ROI samples not stored in the active band.
    eikonal_residual: float
    backend: ROIBackend


def _surface_cells(field: FloatArray) -> NDArray[np.intp]:
    signs = field < 0
    sizes = np.asarray(field.shape) - 1
    both = np.zeros(tuple(sizes), dtype=np.bool_)
    first = signs[:-1, :-1, :-1]
    for offset in _CORNERS[1:]:
        section = tuple(slice(o, o + n) for o, n in zip(offset, sizes, strict=True))
        both |= first != signs[section]
    return np.argwhere(both)


def _lift(mask: NDArray[np.bool_], resolution: Length3, band: float) -> FloatArray:
    if not mask.any() or mask.all():
        return np.full(mask.shape, -band if mask.all() else band, dtype=np.float32)
    outside = ndimage.distance_transform_edt(~mask, sampling=resolution)
    outside -= ndimage.distance_transform_edt(mask, sampling=resolution)
    return np.clip(outside, -band, band).astype(np.float32)


def _cpu_refine(
    field: FloatArray, active: NDArray[np.bool_], resolution: Length3, iterations: int
) -> float:
    # Explicit curvature flow and signed Eikonal reinitialization. Clamp the
    # update at each original sample sign so thin features cannot disappear.
    initial = field[active]
    h = min(resolution)
    for iteration in range(iterations + 1):
        grad = np.gradient(field, *resolution)
        norm = np.sqrt(sum(g * g for g in grad))
        residual = norm[active] - 1
        if iteration == iterations:
            return float(np.mean(residual**2))
        denom = np.maximum(norm, 1e-6)
        curvature = sum(
            np.gradient(g / denom, step, axis=i)
            for i, (g, step) in enumerate(zip(grad, resolution, strict=True))
        )
        proposal = field[active] + 0.08 * h * (
            h * curvature[active] * norm[active] - np.sign(initial) * residual
        )
        low, high = (
            np.minimum(initial * 1.5, initial * 0.5),
            np.maximum(initial * 1.5, initial * 0.5),
        )
        field[active] = np.clip(proposal, low, high)
    raise AssertionError("unreachable")


def _tetrahedra(
    field: FloatArray, cells: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    """Consistent Freudenthal subdivision; adjacent cells share indexed edge vertices."""
    edge_vertices: dict[tuple[int, int], int] = {}
    vertices: list[NDArray[np.float64]] = []
    faces: list[tuple[int, int, int]] = []
    for cell in cells:
        coords = cell + _CORNERS
        ids = np.ravel_multi_index(tuple(coords.T), field.shape)
        values = field[tuple(coords.T)].astype(np.float64)

        def crossing(a: int, b: int) -> int:
            ia, ib = int(ids[a]), int(ids[b])
            key = (min(ia, ib), max(ia, ib))
            if key not in edge_vertices:
                edge_vertices[key] = len(vertices)
                fraction = values[a] / (values[a] - values[b])
                vertices.append(coords[a] + fraction * (coords[b] - coords[a]))
            return edge_vertices[key]

        for tet in _TETS:
            inside = [i for i in tet if values[i] < 0]
            outside = [i for i in tet if values[i] > 0]
            if not inside or not outside:
                continue
            triangles: tuple[tuple[int, int, int], ...]
            if len(inside) == 2:
                a, b, d, c = (crossing(i, j) for i in inside for j in outside)
                triangles = ((a, b, c), (a, c, d))
            else:
                a, b, c = (crossing(i, j) for i in inside for j in outside)
                triangles = ((a, b, c),)
            direction = coords[outside[0]] - coords[inside[0]]
            for a, b, c in triangles:
                normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
                faces.append((a, b, c) if normal @ direction > 0 else (a, c, b))
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3), np.asarray(
        faces, dtype=np.uint32
    ).reshape(-1, 3)


def _gpu_extract(
    field: FloatArray,
    active: NDArray[np.bool_],
    cells: NDArray[np.intp],
    resolution: Length3,
    iterations: int,
) -> tuple[Any, Any, float]:
    torch = import_module("torch")
    fvdb = import_module("fvdb")
    flexicubes: Any = import_module("kaolin.non_commercial").FlexiCubes
    xyz = np.argwhere(active)[:, ::-1].copy()
    coords = torch.as_tensor(xyz, dtype=torch.int32, device="cuda")
    grid = fvdb.GridBatch.from_ijk(fvdb.JaggedTensor([coords]), voxel_sizes=resolution[::-1])
    ijk = grid.ijk.jdata

    def lookup(query: Any) -> Any:
        return (
            grid.ijk_to_index(fvdb.JaggedTensor([query.reshape(-1, 3).contiguous()]))
            .jdata.reshape(query.shape[:-1])
            .long()
        )

    step = torch.tensor(resolution[::-1], device="cuda")
    original = torch.empty(len(xyz), device="cuda")
    original[lookup(coords)] = torch.as_tensor(field[active], device="cuda")
    basis = torch.eye(3, dtype=torch.int32, device="cuda")
    neighbors = lookup(ijk[:, None, :] + torch.cat((-basis, basis))[None, :, :])
    has_stencil = (neighbors >= 0).all(dim=1)
    stencil = neighbors[has_stencil]
    cell_xyz = torch.as_tensor(cells[:, ::-1].copy(), dtype=torch.int32, device="cuda")
    shape_xyz = torch.tensor(field.shape[::-1], dtype=torch.long, device="cuda")
    strides = torch.stack((shape_xyz[1] * shape_xyz[2], shape_xyz[2], shape_xyz.new_tensor(1)))
    keys, order = (cell_xyz.long() * strides).sum(dim=-1).sort()
    sorted_cells = cell_xyz[order]

    class SparseFlexiCubes(flexicubes):  # type: ignore[valid-type,misc]
        # Upstream ambiguity resolution allocates a dense cuboid and assumes
        # implicit cube coordinates. Use the same table with sparse neighbors.
        def _get_case_id(self, occupancy: Any, surf: Any, res: Any) -> Any:
            cases = (occupancy[surf] * self.cube_corners_idx.to("cuda")).sum(-1)
            problems = self.check_table[cases]
            locations = sorted_cells[surf]
            adjacent = locations + problems[:, 1:4]
            problem_keys = keys[surf]
            adjacent_keys = (adjacent * strides).sum(dim=-1)
            index = torch.searchsorted(problem_keys, adjacent_keys).clamp(max=len(problem_keys) - 1)
            match = ((adjacent >= 0) & (adjacent < shape_xyz)).all(1)
            match &= (problem_keys[index] == adjacent_keys) & (problems[index, 0] == 1)
            return torch.where(match & (problems[:, 0] == 1), problems[:, -1], cases)

    extractor = SparseFlexiCubes(device="cuda")
    cubes = lookup(sorted_cells[:, None, :] + extractor.cube_corners.to(torch.int32)[None, :, :])
    values = original.clone().requires_grad_()
    vertices = ijk.float() * step
    low, high = (
        torch.minimum(original * 0.5, original * 1.5),
        torch.maximum(original * 0.5, original * 1.5),
    )
    optimizer = torch.optim.Adam([values], lr=0.025 * min(resolution))

    def regularization() -> tuple[Any, Any]:
        if not len(stencil):
            zero = values.sum() * 0
            return zero, zero
        minus, plus = values[stencil[:, :3]], values[stencil[:, 3:]]
        grad = (plus - minus) / (2 * step)
        norm = torch.linalg.vector_norm(grad, dim=1)
        # Divergence of the unit gradient, using centered diagonal and mixed Hessian terms.
        diagonal = (plus + minus - 2 * values[has_stencil, None]) / step.square()
        parallel = (diagonal * grad.square()).sum(dim=1)
        for a, b, corners in mixed:
            derivative = (
                values[corners[:, 0]]
                - values[corners[:, 1]]
                - values[corners[:, 2]]
                + values[corners[:, 3]]
            ) / (4 * step[a] * step[b])
            parallel = parallel + 2 * grad[:, a] * grad[:, b] * derivative
        safe = norm.clamp_min(1e-3)
        curvature = (diagonal.sum(dim=1) - parallel / safe.square()) / safe
        return (norm - 1).square().mean(), curvature.square().mean()

    mixed = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        offsets = torch.stack(
            (basis[a] + basis[b], basis[a] - basis[b], -basis[a] + basis[b], -basis[a] - basis[b])
        )
        indices = lookup(ijk[has_stencil, None, :] + offsets[None, :, :])
        # Missing diagonal support gives a zero mixed derivative at the band edge.
        indices = torch.where(
            (indices >= 0).all(dim=1, keepdim=True), indices, torch.where(has_stencil)[0][:, None]
        )
        mixed.append((a, b, indices))
    for _ in range(iterations):
        optimizer.zero_grad()
        eikonal, curvature = regularization()
        _, _, deviation = extractor(vertices, values, cubes, field.shape[::-1], training=True)
        h = min(resolution)
        loss = ((values - original) / h).square().mean() + 0.1 * eikonal + 0.01 * h**2 * curvature
        loss = loss + 0.01 * deviation.mean() / h
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            values.clamp_(low, high)
    with torch.no_grad():
        verts, faces, _ = extractor(vertices, values, cubes, field.shape[::-1])
        residual, _ = regularization()
        return verts.cpu().numpy(), faces.cpu().numpy(), float(residual)


def mesh_sparse_roi(
    object_ids: Sequence[int],
    origin_zyx: Index3,
    shape_zyx: Index3,
    resolution_nm: Length3,
    *,
    labels: NDArray[np.generic] | None = None,
    continuous: FloatArray | Mapping[int, FloatArray] | None = None,
    field_kind: Literal["sdf", "logits"] = "sdf",
    band_nm: float | None = None,
    backend: ROIBackend = "cpu_narrowband_sdf",
    iterations: int = 3,
    voxel_offset: Index3 = (0, 0, 0),
) -> dict[int, tuple[TriangleMesh, ROIMeshTelemetry]]:
    """Mesh already cropped ZYX arrays. Output vertices are XYZ in nanometers.

    A single float field is allowed for one object. Use a mapping for multiple
    continuous objects. Positive logits are inside; negative SDF is inside.
    Surfaces cut by the ROI are not capped. Logit units are scaled locally to
    approximate distance, without moving the original edge zero crossings.
    """
    if (
        not object_ids
        or min(object_ids) <= 0
        or len(set(object_ids)) != len(object_ids)
        or (labels is None) == (continuous is None)
        or min(shape_zyx) < 2
        or min(resolution_nm) <= 0
        or not np.isfinite(resolution_nm).all()
        or iterations < 0
    ):
        raise ValueError(
            "expected unique positive objects, one ROI input, finite spacing and a nonnegative iteration count"
        )
    if labels is not None and (labels.shape != shape_zyx or labels.dtype.kind not in "biu"):
        raise ValueError("label ROI must be an integer or boolean array matching shape_zyx")
    if isinstance(continuous, np.ndarray) and len(object_ids) != 1:
        raise ValueError("provide one continuous field per object")
    if backend == "gpu_sparse_roi":
        status = check_sparse_roi_gpu_availability()
        if not status.available:
            raise RuntimeError(
                "; ".join(f"{key}: {value}" for key, value in status.diagnostics.items())
            )
    band = 2 * max(resolution_nm) if band_nm is None else band_nm
    if not np.isfinite(band) or band <= 0:
        raise ValueError("band_nm must be positive and finite")
    output = {}
    spacing = np.asarray(resolution_nm[::-1])
    shift = (np.asarray(origin_zyx[::-1]) + np.asarray(voxel_offset[::-1]) + 0.5) * spacing
    for label in object_ids:
        if labels is not None:
            field = _lift(labels == label, resolution_nm, band)
        else:
            source = continuous[label] if isinstance(continuous, Mapping) else continuous
            if (
                source is None
                or source.dtype != np.float32
                or source.shape != shape_zyx
                or not np.isfinite(source).all()
            ):
                raise ValueError(
                    "continuous ROI fields must be finite float32 arrays matching shape_zyx"
                )
            field = source.copy() if field_kind == "sdf" else -source
        field[field == 0] = np.finfo(np.float32).eps * min(resolution_nm)
        cells = _surface_cells(field)
        surface = np.zeros(shape_zyx, dtype=np.bool_)
        for offset in _CORNERS:
            surface[tuple((cells + offset).T)] = True
        if field_kind == "logits" and labels is None and len(cells):
            slope = np.sqrt(sum(g**2 for g in np.gradient(field, *resolution_nm)))
            scale = np.median(slope[surface])
            if scale > 0:
                field /= scale
        # A truncated field can be flat outside the band at a value below band_nm.
        active = (
            ndimage.distance_transform_edt(~surface, sampling=resolution_nm) < band
            if len(cells)
            else surface
        )
        active |= ndimage.binary_dilation(surface, iterations=2)
        np.clip(field, -band, band, out=field, where=~surface)
        count = np.count_nonzero(active)
        residual = 0.0
        if not len(cells):
            verts, faces = np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32)
        elif backend == "gpu_sparse_roi":
            verts, faces, residual = _gpu_extract(field, active, cells, resolution_nm, iterations)
            verts = verts.astype(np.float64) + shift
        else:
            residual = _cpu_refine(field, active, resolution_nm, iterations)
            try:
                marching_cubes = import_module("skimage.measure").marching_cubes
            except ImportError:
                verts, faces = _tetrahedra(field, cells)
                faces = faces[:, ::-1]  # Coordinate permutation reverses orientation.
            else:
                verts, faces, _, _ = marching_cubes(
                    field, level=0, allow_degenerate=False, gradient_direction="ascent"
                )
            verts = verts[:, ::-1] * spacing + shift
        mesh = TriangleMesh(label, verts, faces.astype(np.uint32, copy=False))
        output[label] = (
            mesh,
            ROIMeshTelemetry(float(surface.mean()), 1 - count / field.size, residual, backend),
        )
    return output
