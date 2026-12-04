"""Multi-material dual Surface Nets with bounded, local smoothing in XYZ nm."""

from dataclasses import dataclass, replace
from importlib import import_module
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from em_recon.config import Index3, Length3
from em_recon.io.store import VolumeStore
from em_recon.meshing.mesh_types import (
    ContactInterfaceMesh,
    TriangleMesh,
    Vertices,
    _compact,
    clip_mesh_to_core_box,
    weld_chunk_meshes,
)


@dataclass(frozen=True, slots=True)
class SurfaceNetsOptions:
    smoothing_iterations: int = 4
    relaxation: float = 0.5
    constraint_fraction: float = 0.35
    apron: int = 2
    backend: Literal["auto", "vtk", "numpy"] = "auto"
    extract_contacts: bool = True

    def __post_init__(self) -> None:
        if (
            self.smoothing_iterations < 0
            or self.apron < 0
            or not 0 <= self.relaxation <= 1
            or not 0 <= self.constraint_fraction < 0.5
        ):
            raise ValueError("invalid Surface Nets smoothing parameters")


@dataclass(frozen=True, slots=True)
class SurfaceNetsResult:
    meshes: dict[int, TriangleMesh]
    contacts: dict[tuple[int, int], ContactInterfaceMesh]
    backend: str


def _smooth(
    centers: Vertices, quads: NDArray[np.uint32], spacing: Vertices, options: SurfaceNetsOptions
) -> Vertices:
    if not options.smoothing_iterations:
        return centers
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    rows, cols = np.concatenate((a, b)), np.concatenate((b, a))
    weights = 1.0 / np.bincount(rows, minlength=len(centers))[rows]
    graph = coo_matrix((weights, (rows, cols)), shape=(len(centers),) * 2).tocsr()
    limit = np.nextafter(spacing * options.constraint_fraction, 0)
    lo, hi = centers - limit, centers + limit
    points = centers
    for _ in range(options.smoothing_iterations):
        points = np.clip(points + options.relaxation * (graph @ points - points), lo, hi)
    return points


def _numpy_net(
    labels: NDArray[np.uint64],
    spacing: Vertices,
    center_origin: Vertices,
    options: SurfaceNetsOptions,
    core: tuple[Index3, Index3] | None,
) -> TriangleMesh:
    # Each changed primal edge emits one quad joining the centers of its four
    # incident dual cells. Its material pair (not a binary sign) owns the winding.
    xyz = labels.transpose(2, 1, 0)
    cell_shape = tuple(n - 1 for n in xyz.shape)
    quad_cells, pairs = [], []
    ownership = []
    for axis in range(3):
        before = tuple(slice(None, -1) if i == axis else slice(1, -1) for i in range(3))
        after = tuple(slice(1, None) if i == axis else slice(1, -1) for i in range(3))
        a, b = xyz[before], xyz[after]
        edges = np.nonzero(a != b)
        near, far = a[edges], b[edges]
        base = np.stack(edges, axis=1)
        b_axis, c_axis = (axis + 1) % 3, (axis + 2) % 3
        delta = np.zeros((4, 3), dtype=np.intp)
        delta[[1, 2], b_axis] = 1
        delta[[2, 3], c_axis] = 1
        corners = base[:, None, :] + delta
        ids = np.ravel_multi_index(tuple(corners.transpose(2, 0, 1)), cell_shape)
        flip = (near == 0) | ((far != 0) & (near > far))
        ids[flip] = ids[flip, ::-1]
        quad_cells.append(ids)
        pairs.append(np.column_stack((np.where(flip, far, near), np.where(flip, near, far))))
        if core is not None:
            low, high = map(np.asarray, core)
            # Assign the quad to the half-open core containing its primal edge midpoint.
            edge_position = base + 1
            ownership.append(np.all((edge_position >= low) & (edge_position < high), axis=1))
    unique, inverse = np.unique(np.concatenate(quad_cells).ravel(), return_inverse=True)
    quads = inverse.reshape(-1, 4).astype(np.uint32)
    centers = (
        np.column_stack(np.unravel_index(unique, cell_shape)) + 0.5
    ) * spacing + center_origin
    points = _smooth(centers, quads, spacing, options) if len(centers) else centers
    boundary = np.concatenate(pairs)
    if ownership:
        selected = np.concatenate(ownership)
        faces = quads[selected][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        return _compact(0, points, faces, np.repeat(boundary[selected], 2, axis=0))
    triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return TriangleMesh(0, points, triangles, np.repeat(boundary, 2, axis=0))


def _extract(
    labels: NDArray[np.uint64],
    resolution: Length3,
    origin: Index3,
    options: SurfaceNetsOptions,
    core: tuple[Index3, Index3] | None = None,
) -> tuple[TriangleMesh, str]:
    spacing = np.asarray(resolution[::-1], dtype=np.float64)
    center_origin = (np.asarray(origin[::-1]) + 0.5) * spacing
    vtk = None
    if options.backend != "numpy":
        try:
            vtk = import_module("vtk")
        except ImportError:
            if options.backend == "vtk":
                raise
    if vtk is None:
        return _numpy_net(labels, spacing, center_origin, options, core), "numpy_surfacenets"
    support = import_module("vtk.util.numpy_support")
    # Pad callers with zero; nevertheless keep zero reserved if a full-foreground
    # region happens to contain no background in its apron.
    unique, inverse = np.unique(labels, return_inverse=True)
    if unique[0] != 0:
        unique = np.insert(unique, 0, 0)
        inverse += 1
    if len(unique) == 1:
        return TriangleMesh(
            0, np.empty((0, 3)), np.empty((0, 3), np.uint32), np.empty((0, 2), np.uint64)
        ), "vtk_surfacenets"
    image = vtk.vtkImageData()
    image.SetDimensions(*labels.shape[::-1])
    image.SetSpacing(*spacing)
    image.SetOrigin(*center_origin)
    image.GetPointData().SetScalars(
        support.numpy_to_vtk(inverse.ravel().astype(np.uint32), deep=True)
    )
    nets = vtk.vtkSurfaceNets3D()
    nets.SetInputData(image)
    nets.SetNumberOfLabels(len(unique) - 1)
    for index in range(len(unique) - 1):
        nets.SetLabel(index, index + 1)
    nets.SetOutputMeshTypeToTriangles()
    nets.SetSmoothing(bool(options.smoothing_iterations))
    nets.SetAutomaticSmoothingConstraints(False)
    smoothing = nets.GetSmoother()
    smoothing.SetNumberOfIterations(options.smoothing_iterations)
    smoothing.SetRelaxationFactor(options.relaxation)
    smoothing.SetConstraintStrategyToConstraintBox()
    smoothing.SetConstraintBox(*(spacing * options.constraint_fraction))
    # vtkSurfaceNets3D's triangulator reads vtkFloatArray points directly.
    smoothing.SetOutputPointsPrecision(vtk.vtkAlgorithm.SINGLE_PRECISION)
    nets.Update()
    poly = nets.GetOutput()
    vertices = support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64, copy=True)
    faces = (
        support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray())
        .astype(np.uint32)
        .reshape(-1, 3)
    )
    boundary = unique[
        support.vtk_to_numpy(poly.GetCellData().GetArray("BoundaryLabels")).astype(np.intp)
    ]
    return TriangleMesh(0, vertices, faces, boundary), "vtk_surfacenets"


def _split(mesh: TriangleMesh, backend: str, extract_contacts: bool) -> SurfaceNetsResult:
    boundary = mesh.boundary_labels
    assert boundary is not None
    meshes: dict[int, TriangleMesh] = {}
    contacts: dict[tuple[int, int], ContactInterfaceMesh] = {}
    incident: dict[int, list[tuple[NDArray[np.intp], bool]]] = {}
    pairs, inverse = np.unique(boundary, axis=0, return_inverse=True)
    if not len(pairs):
        return SurfaceNetsResult(meshes, contacts, backend)
    order = np.argsort(inverse.ravel(), kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse.ravel()[order])) + 1)
    for (a, b), selected in zip(pairs.tolist(), groups, strict=True):
        incident.setdefault(a, []).append((selected, False))
        if b:
            incident.setdefault(b, []).append((selected, True))
            if extract_contacts:
                shared = _compact(a, mesh.vertices_nm, mesh.faces[selected])
                contacts[a, b] = ContactInterfaceMesh(
                    a, b, shared.vertices_nm, shared.faces, shared.surface_area_nm2()
                )
    for label, blocks in sorted(incident.items()):
        faces = np.concatenate(
            [mesh.faces[idx, ::-1] if flip else mesh.faces[idx] for idx, flip in blocks]
        )
        labels = np.concatenate(
            [boundary[idx, ::-1] if flip else boundary[idx] for idx, flip in blocks]
        )
        meshes[label] = _compact(label, mesh.vertices_nm, faces, labels)
    return SurfaceNetsResult(meshes, contacts, backend)


def mesh_labels(
    labels: NDArray[np.uint64],
    resolution_nm: Length3,
    *,
    voxel_offset: Index3 = (0, 0, 0),
    options: SurfaceNetsOptions | None = None,
) -> SurfaceNetsResult:
    options = options or SurfaceNetsOptions()
    net, backend = _extract(np.pad(labels, 1), (1, 1, 1), (-1, -1, -1), options)
    return _split(
        _physical_mesh(net, resolution_nm, voxel_offset), backend, options.extract_contacts
    )


def _physical_mesh(mesh: TriangleMesh, resolution: Length3, offset: Index3) -> TriangleMesh:
    return replace(mesh, vertices_nm=(mesh.vertices_nm + offset[::-1]) * resolution[::-1])


def mesh_volume_store(
    store: VolumeStore,
    chunk_shape: Index3,
    *,
    options: SurfaceNetsOptions | None = None,
    weld_tolerance_nm: float = 1e-5,
) -> SurfaceNetsResult:
    """Extract halo tiles in voxel coordinates, weld, then apply the physical frame."""
    if store.dtype != np.uint64 or len(store.array_shape) != 3:
        raise ValueError("Surface Nets needs a uint64 ZYX segmentation")
    options = options or SurfaceNetsOptions()
    # The Jacobi stencil travels one dual cell per iteration. Two additional
    # samples cover the incident cells of triangles intersecting the core box.
    halo = max(options.apron, options.smoothing_iterations + 2)
    parts: list[TriangleMesh] = []
    backend = ""
    for origin, shape in store.iter_chunk_grid(chunk_shape):
        tile = store.read_halo_tile(origin, shape, (halo, halo, halo), pad_mode="constant")
        z, y, x = origin
        sz, sy, sx = shape
        nz, ny, nx = store.shape
        # Exterior high planes belong to the final tile. Interior planes
        # belong to the upper tile, regardless of spacing or physical origin.
        upper = (x + sx < nx, y + sy < ny, z + sz < nz)
        core = (
            (halo, halo, halo),
            (halo + sx + (not upper[0]), halo + sy + (not upper[1]), halo + sz + (not upper[2])),
        )
        mesh, backend = _extract(
            tile.data.astype(np.uint64, copy=False),
            (1, 1, 1),
            (z - halo, y - halo, x - halo),
            options,
            core,
        )
        if backend == "vtk_surfacenets":
            mesh = clip_mesh_to_core_box(
                mesh, (x, y, z), (x + sx, y + sy, z + sz), exclude_upper=upper
            )
        if len(mesh.faces):
            parts.append(mesh)
    if not parts:
        return SurfaceNetsResult({}, {}, backend)
    welded = weld_chunk_meshes(parts, weld_tolerance_nm / max(store.resolution_nm))
    return _split(
        _physical_mesh(welded, store.resolution_nm, store.voxel_offset),
        backend,
        options.extract_contacts,
    )
