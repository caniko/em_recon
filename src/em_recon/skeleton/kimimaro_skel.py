"""Standalone EM skeletonization and parity checks using physical XYZ nanometers.

SynDB's native Rust TEASAR (``crates/tools/etl/src/neuroglancer/skeleton.rs``)
remains the primary in-ETL skeletonizer. This module is for standalone em_recon.
"""

import struct
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from em_recon.config import Index3, Length3

Vertices = NDArray[np.float64]
Edges = NDArray[np.uint32]


@dataclass(frozen=True, slots=True)
class TeasarParams:
    scale: float = 1.15
    const: float = 2.0
    pdrf_exponent: int = 4
    pdrf_scale: float = 20.0
    soma_detection_threshold: float = 750.0
    soma_acceptance_threshold: float = 3500.0
    soma_invalidation_scale: float = 1.0
    soma_invalidation_const: float = 40.0
    max_paths: int | None = 300

    def __post_init__(self) -> None:
        if (
            min(
                self.scale,
                self.const,
                self.pdrf_scale,
                self.soma_detection_threshold,
                self.soma_invalidation_scale,
                self.soma_invalidation_const,
            )
            < 0
            or self.soma_acceptance_threshold < self.soma_detection_threshold
            or self.pdrf_exponent <= 0
            or (self.max_paths is not None and self.max_paths <= 0)
        ):
            raise ValueError("invalid TEASAR parameters")


@dataclass(frozen=True, slots=True)
class SkeletonMorphometrics:
    label_id: int
    cable_length_nm: float
    num_vertices: int
    num_edges: int
    branch_points: int
    end_points: int
    tortuosity: float
    mean_radius_nm: float
    num_components: int


@dataclass(frozen=True, slots=True)
class SkeletonResult:
    label_id: int
    vertices_nm: Vertices
    edges: Edges
    radii_nm: NDArray[np.float64]
    morphometrics: SkeletonMorphometrics
    backend: str


def _adjacency(size: int, edges: Edges) -> list[list[tuple[int, int]]]:
    neighbors: list[list[tuple[int, int]]] = [[] for _ in range(size)]
    for i, (a, b) in enumerate(edges.tolist()):
        neighbors[a].append((b, i))
        neighbors[b].append((a, i))
    return neighbors


def _forest(neighbors: list[list[tuple[int, int]]]) -> tuple[list[tuple[int, int]], int]:
    visited = set()
    traversal = []
    components = 0
    for root in range(len(neighbors)):
        if root in visited:
            continue
        components += 1
        visited.add(root)
        queue = [(root, -1)]
        for node, parent in queue:
            for child, _ in neighbors[node]:
                if child not in visited:
                    visited.add(child)
                    queue.append((child, node))
        traversal.extend(queue)
    return traversal, components


def _result(
    label: int, vertices: Vertices, edges: Edges, radii: Vertices, backend: str
) -> SkeletonResult:
    neighbors = _adjacency(len(vertices), edges)
    _, components = _forest(neighbors)
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    visited = np.zeros(len(edges), dtype=bool)
    cable, chords = 0.0, 0.0
    for a, near in enumerate(neighbors):
        if len(near) == 2:
            continue
        for b, edge in near:
            if visited[edge]:
                continue
            step = 0.0
            while not visited[edge]:
                visited[edge] = True
                step += float(lengths[edge])
                if len(neighbors[b]) != 2:
                    break
                first, second = neighbors[b]
                b, edge = second if first[1] == edge else first
            chord = float(np.linalg.norm(vertices[b] - vertices[a]))
            if chord > 0:
                cable += step
                chords += chord
    metrics = SkeletonMorphometrics(
        label,
        float(lengths.sum()),
        len(vertices),
        len(edges),
        sum(len(n) > 2 for n in neighbors),
        sum(len(n) == 1 for n in neighbors),
        max(1.0, cable / chords) if chords else 1.0,
        float(radii.mean()) if len(radii) else 0.0,
        components,
    )
    return SkeletonResult(label, vertices, edges, radii, metrics, backend)


def _edt(mask: NDArray[np.bool_], resolution: Length3) -> Vertices:
    field: Vertices = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=resolution)[
        1:-1, 1:-1, 1:-1
    ]
    return field


def _teasar(
    mask: NDArray[np.bool_],
    resolution: Length3,
    params: TeasarParams,
) -> tuple[Vertices, Edges, Vertices]:
    distance = _edt(mask, resolution)
    if distance.max() > params.soma_detection_threshold:
        filled: NDArray[np.bool_] = ndimage.binary_fill_holes(mask)
        field = _edt(filled, resolution)
        if field.max() > params.soma_acceptance_threshold:
            mask, distance = filled, field
    voxels = np.nonzero(mask)
    points = np.column_stack(voxels).astype(np.float64)
    points *= resolution
    radius = distance[voxels]
    n = len(points)
    index = np.full(mask.shape, -1, dtype=np.intp)
    index[voxels] = np.arange(n)
    rows, cols, costs = [], [], []
    for axis, step in enumerate(resolution):
        a = index[tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))]
        b = index[tuple(slice(1, None) if i == axis else slice(None) for i in range(3))]
        paired = (a >= 0) & (b >= 0)
        rows.append(a[paired])
        cols.append(b[paired])
        costs.append(np.full(np.count_nonzero(paired), step))
    row, col, cost = np.concatenate(rows), np.concatenate(cols), np.concatenate(costs)
    geo = coo_matrix((cost, (row, col)), shape=(n, n)).tocsr()
    peak = int(radius.argmax())
    soma = radius[peak] > params.soma_acceptance_threshold
    root = peak if soma else int(np.argmax(dijkstra(geo, directed=False, indices=peak)))
    distance_from_root = dijkstra(geo, directed=False, indices=root)
    penalty = params.pdrf_scale * (1 - radius / radius[peak]) ** params.pdrf_exponent
    weighted = coo_matrix(
        (cost * (1 + (penalty[row] + penalty[col]) / 2), (row, col)), shape=(n, n)
    ).tocsr()
    _, parent = dijkstra(weighted, directed=False, indices=root, return_predecessors=True)
    # Descending physical geodesic distance; a stable sort preserves voxel tie order.
    candidates = np.argsort(-distance_from_root, kind="stable")
    tree = cKDTree(points)
    active = np.ones(n, dtype=bool)
    active[root] = False
    if soma:
        invalidation = (
            radius[root] * params.soma_invalidation_scale + params.soma_invalidation_const
        )
        active[tree.query_ball_point(points[root], invalidation)] = False
    chosen = [root]
    mapped = np.full(n, -1, dtype=np.intp)
    mapped[root] = 0
    edges = []
    paths = 0
    for candidate in candidates:
        if not active[candidate]:
            continue
        if params.max_paths is not None and paths >= params.max_paths:
            break
        paths += 1
        branch = []
        at = int(candidate)
        while mapped[at] < 0:
            branch.append(at)
            at = int(parent[at])
        for vertex in reversed(branch):
            mapped[vertex] = len(chosen)
            chosen.append(vertex)
            edges.append((int(mapped[at]), int(mapped[vertex])))
            at = vertex
        invalidation = radius[branch] * params.scale + params.const
        for nearby in tree.query_ball_point(points[branch], invalidation):
            active[nearby] = False
    return points[chosen], np.asarray(edges, dtype=np.uint32).reshape(-1, 2), radius[chosen]


def _origins(section: tuple[slice, ...], resolution: Length3) -> Vertices:
    return np.array([s.start for s in section]) * resolution


def _scipy_skeletonize(
    labels: NDArray[np.uint64],
    resolution: Length3,
    offset: Index3,
    params: TeasarParams,
    dust_threshold: int,
) -> dict[int, SkeletonResult]:
    unique, ids = np.unique(labels, return_inverse=True)
    if unique[0] != 0:
        unique = np.insert(unique, 0, 0)
        ids += 1
    ids = ids.reshape(labels.shape)
    output = {}
    world_shift = (np.asarray(offset) + 0.5) * resolution
    for label, section in enumerate(ndimage.find_objects(ids), 1):
        cc, _ = ndimage.label(ids[section] == label)
        sizes = np.bincount(cc.ravel())
        positions, edges, radii = [], [], []
        cursor = 0
        for component, box in enumerate(ndimage.find_objects(cc), 1):
            if sizes[component] <= dust_threshold:
                continue
            points, links, thickness = _teasar(cc[box] == component, resolution, params)
            points += world_shift + _origins(section, resolution) + _origins(box, resolution)
            positions.append(points[:, ::-1])
            edges.append(links + cursor)
            radii.append(thickness)
            cursor += len(points)
        if positions:
            original = int(unique[label])
            output[original] = _result(
                original,
                np.concatenate(positions),
                np.concatenate(edges),
                np.concatenate(radii),
                "scipy_teasar",
            )
    return output


def skeletonize_labels(
    labels: NDArray[np.uint64],
    resolution_nm: Length3,
    *,
    voxel_offset: Index3 = (0, 0, 0),
    dust_threshold: int = 0,
    teasar_params: TeasarParams | None = None,
    backend: Literal["auto", "kimimaro", "scipy"] = "auto",
) -> dict[int, SkeletonResult]:
    if dust_threshold < 0 or min(resolution_nm) <= 0 or labels.ndim != 3:
        raise ValueError("expected 3D labels, positive resolution and nonnegative dust threshold")
    if not labels.size:
        return {}
    params = teasar_params or TeasarParams()
    kimimaro = None
    if backend != "scipy":
        try:
            kimimaro = import_module("kimimaro")
        except ImportError:
            if backend == "kimimaro":
                raise
    if kimimaro is None:
        return _scipy_skeletonize(labels, resolution_nm, voxel_offset, params, dust_threshold)
    native = kimimaro.skeletonize(
        labels,
        anisotropy=resolution_nm,
        dust_threshold=dust_threshold,
        teasar_params=asdict(params),
        progress=False,
        fix_borders=False,
        parallel=1,
    )
    shift = (np.asarray(voxel_offset) + 0.5) * resolution_nm
    return {
        int(label): _result(
            int(label),
            (np.asarray(skel.vertices, dtype=np.float64) + shift)[:, ::-1],
            np.asarray(skel.edges, dtype=np.uint32).reshape(-1, 2),
            np.asarray(skel.radii, dtype=np.float64),
            "kimimaro",
        )
        for label, skel in sorted(native.items())
    }


def export_swc(
    skel: SkeletonResult, path: str | Path, *, units: Literal["um", "nm"] = "um"
) -> None:
    traversal, count = _forest(_adjacency(len(skel.vertices_nm), skel.edges))
    if len(skel.edges) != len(traversal) - count:
        raise ValueError("SWC cannot represent cycles")
    ids = {node: i for i, (node, _) in enumerate(traversal, 1)}
    divisor = 1000 if units == "um" else 1
    with Path(path).open("w", encoding="ascii") as target:
        target.write(f"# coordinates and radii: {units}\n")
        for node, parent in traversal:
            x, y, z = skel.vertices_nm[node] / divisor
            radius = skel.radii_nm[node] / divisor
            target.write(
                f"{ids[node]} 0 {x:.17g} {y:.17g} {z:.17g} {radius:.17g} {ids.get(parent, -1)}\n"
            )


def export_precomputed_skeleton_bytes(skel: SkeletonResult) -> bytes:
    return (
        struct.pack("<II", len(skel.vertices_nm), len(skel.edges))
        + skel.vertices_nm.astype("<f4").tobytes()
        + skel.edges.astype("<u4", copy=False).tobytes()
    )
