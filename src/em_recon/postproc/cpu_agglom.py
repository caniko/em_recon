"""Sparse cross-chunk agglomeration of already segmented chunk cores."""

from collections.abc import Iterable
from dataclasses import dataclass
from heapq import heappop, heappush
from importlib import import_module
from math import prod
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from em_recon.config import Index3, IOConfig, Length3
from em_recon.io.manifest import ReleaseManifest, Visibility
from em_recon.io.store import VolumeStore
from em_recon.postproc.gpu_local import FaceName, LabelArray, SeamFace, SeamPacket

SolverName = Literal["mutex_watershed", "rag_hierarchical"]
Edge = tuple[int, int, float, float]  # endpoints, affinity, contact area (nm²)
LabelMap = dict[Index3, dict[int, int]]
_FACE_PAIRS: tuple[tuple[FaceName, FaceName], ...] = (
    ("z_max", "z_min"),
    ("y_max", "y_min"),
    ("x_max", "x_min"),
)


@dataclass(frozen=True, slots=True)
class ChunkLocalOutput:
    chunk_origin_zyx: Index3
    local_labels: LabelArray
    seam_packet: SeamPacket


@dataclass(frozen=True, slots=True)
class ChunkLocalFile:
    chunk_origin_zyx: Index3
    label_path: Path
    seam_packet: SeamPacket


LocalChunk = ChunkLocalOutput | ChunkLocalFile


def _read_labels(chunk: LocalChunk) -> LabelArray:
    if isinstance(chunk, ChunkLocalFile):
        labels: LabelArray = np.load(chunk.label_path, allow_pickle=False)
        return labels
    return chunk.local_labels


def _unique_labels(chunk: LocalChunk) -> NDArray[np.uint32]:
    labels = _read_labels(chunk)
    if _shape(labels) != chunk.seam_packet.chunk_shape_zyx or labels.dtype != np.uint32:
        raise ValueError(f"invalid label array for chunk at {chunk.chunk_origin_zyx}")
    return np.unique(labels)


@dataclass(frozen=True, slots=True)
class AgglomerationResult:
    global_labels: NDArray[np.uint64] | VolumeStore
    local_to_global: LabelMap
    num_global_objects: int
    num_seam_merges: int
    solver_used: str
    manifest: ReleaseManifest | None = None


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parents = list(range(size))
        self.sizes = [1] * size

    def root(self, a: int) -> int:
        while a != self.parents[a]:
            self.parents[a] = self.parents[self.parents[a]]
            a = self.parents[a]
        return a

    def join(self, a: int, b: int) -> tuple[int, int]:
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parents[b] = a
        self.sizes[a] += self.sizes[b]
        return a, b


@dataclass(frozen=True, slots=True)
class AgglomerationSolver:
    name: SolverName = "mutex_watershed"
    merge_threshold: float = 0.5
    mutex_threshold: float = 0.5
    edge_score: Literal["mean", "quantile"] = "quantile"
    min_contact_area_nm2: float = 0.0
    linkage_quantile: float = 0.25

    def __post_init__(self) -> None:
        if not (0 <= self.mutex_threshold <= self.merge_threshold <= 1):
            raise ValueError("expected 0 <= mutex_threshold <= merge_threshold <= 1")
        if not (0 <= self.linkage_quantile <= 1 and self.min_contact_area_nm2 >= 0):
            raise ValueError("invalid linkage quantile or contact area")

    def solve(self, size: int, edges: Iterable[Edge]) -> list[int]:
        eligible = [
            (a, b, float(np.float32(w)), area)
            for a, b, w, area in edges
            if np.float32(w) > np.float32(0.0) and area >= self.min_contact_area_nm2
        ]
        if self.name == "mutex_watershed":
            return self._mutex(size, eligible)
        return self._hierarchical(size, eligible)

    def _mutex(self, size: int, edges: list[Edge]) -> list[int]:
        # Match gpu_local's float32 threshold comparison so exact threshold ties
        # (such as 0.7) agree across single-chunk and multi-chunk runs.
        merge_t = float(np.float32(self.merge_threshold))
        mutex_t = float(np.float32(self.mutex_threshold))
        events = sorted(
            (-(1 - w if w < mutex_t else w), w >= mutex_t, -area, a, b)
            for a, b, w, area in edges
            if w < mutex_t or w >= merge_t
        )
        try:
            native = import_module("affogato.segmentation")
        except ImportError:
            native = None
        if native is not None and events and len(events) < 2**24:
            # Affogato's offset-grid segmentation API cannot express a sparse RAG.
            # Its clustering entry point runs the same Kruskal solver on edge lists.
            groups: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
            ranks: dict[bool, list[int]] = {True: [], False: []}
            for index, (_, attractive, _, a, b) in enumerate(events):
                groups[attractive].append((a, b))
                ranks[attractive].append(len(events) - index)
            result: list[int] = native.compute_mws_clustering(
                size,
                *(np.array(groups[k], dtype=np.uint64).reshape(-1, 2) for k in (True, False)),
                *(np.array(ranks[k], dtype=np.float32) for k in (True, False)),
            ).tolist()
            return result
        forest = _UnionFind(size)
        mutex: list[set[int]] = [set() for _ in range(size)]
        for _, attractive, _, a, b in events:
            a, b = forest.root(a), forest.root(b)
            if a == b:
                continue
            if not attractive:
                mutex[a].add(b)
                mutex[b].add(a)
            elif b not in mutex[a]:
                a, b = forest.join(a, b)
                for neighbor in mutex[b]:
                    mutex[neighbor].remove(b)
                    mutex[neighbor].add(a)
                mutex[a].update(mutex[b])
                mutex[b].clear()
        return [forest.root(i) for i in range(size)]

    def _hierarchical(self, size: int, edges: list[Edge]) -> list[int]:
        forest = _UnionFind(size)
        neighbors: list[dict[int, list[tuple[float, float]]]] = [{} for _ in range(size)]
        for a, b, weight, area in edges:
            evidence = neighbors[a].setdefault(b, [])
            neighbors[b][a] = evidence
            evidence.append((weight, area))
        heap: list[tuple[float, float, int, int, int]] = []
        versions: dict[tuple[int, int], int] = {}

        def enqueue(a: int, b: int, evidence: list[tuple[float, float]]) -> None:
            a, b = min(a, b), max(a, b)
            area = sum(s for _, s in evidence)
            if self.edge_score == "mean":
                score = sum(w * s for w, s in evidence) / area
            else:
                target = self.linkage_quantile * area
                score = 0.0
                for score, weight in sorted(evidence):
                    target -= weight
                    if target <= 0:
                        break
            version = versions.get((a, b), 0) + 1
            versions[a, b] = version
            heappush(heap, (-score, -area, a, b, version))

        for a, adjacent in enumerate(neighbors):
            for b, evidence in adjacent.items():
                if a < b:
                    enqueue(a, b, evidence)
        merge_t = float(np.float32(self.merge_threshold))
        while heap:
            neg_score, _, a, b, version = heappop(heap)
            if float(np.float32(-neg_score)) < merge_t:
                break
            if b not in neighbors[a] or versions[a, b] != version:
                continue
            a, b = forest.join(a, b)
            del neighbors[a][b], neighbors[b][a]
            for c, evidence in neighbors[b].items():
                del neighbors[c][b]
                if c in neighbors[a]:
                    neighbors[a][c].extend(evidence)
                else:
                    neighbors[a][c] = neighbors[c][a] = evidence
                enqueue(a, c, neighbors[a][c])
            neighbors[b].clear()
        return [forest.root(i) for i in range(size)]


def _shape(labels: LabelArray) -> Index3:
    z, y, x = labels.shape
    return z, y, x


def _slices(origin: Index3, shape: Index3) -> tuple[slice, slice, slice]:
    z, y, x = (slice(o, o + n) for o, n in zip(origin, shape, strict=True))
    return z, y, x


def _stats(face: SeamFace, score: str, reverse: bool) -> dict[tuple[int, int], float]:
    if not face.cross_boundary:
        return {}
    values = face.mean_affinity if score == "mean" else face.quantile_affinity
    return {
        (int(b), int(a)) if reverse else (int(a), int(b)): float(value)
        for (a, b), value in zip(face.label_pairs, values, strict=True)
        if a and b
    }


def _seam_edges(
    low: SeamFace,
    high: SeamFace,
    left: dict[int, int],
    right: dict[int, int],
    solver: AgglomerationSolver,
    quantile: float,
    voxel_area: float,
) -> Iterable[Edge]:
    if low.labels.shape != high.labels.shape:
        raise ValueError("opposite seam faces must have the same shape")
    mask = (low.labels != 0) & (high.labels != 0)
    keys = (low.labels[mask].astype(np.uint64) << 32) | high.labels[mask]
    order = np.argsort(keys, kind="stable")
    unique, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    # Compact payload is in the order of the lower chunk's foreground face.
    samples = (
        None if low.outgoing_samples is None else low.outgoing_samples[mask[low.labels != 0]][order]
    )
    exact = {} if samples is not None else _stats(high, solver.edge_score, True)
    if samples is None:
        exact = _stats(low, solver.edge_score, False) | exact
    for key, start, count in zip(unique.tolist(), starts.tolist(), counts.tolist(), strict=True):
        a, b = key >> 32, key & 0xFFFFFFFF
        if samples is not None:
            values = samples[start : start + count]
            score = float(
                values.mean(dtype=np.float64)
                if solver.edge_score == "mean"
                else np.quantile(values, quantile)
            )
        elif (a, b) in exact:
            score = exact[a, b]
        else:
            continue  # No crossing evidence; interior edge statistics are not a substitute.
        yield left[a], right[b], score, voxel_area * count


def _plan(
    chunks: Iterable[LocalChunk],
    solver: AgglomerationSolver,
    resolution_nm: Length3,
    volume_shape: Index3 | None,
) -> tuple[list[LocalChunk], LabelMap, Index3, int, int]:
    ordered = sorted(chunks, key=lambda c: c.chunk_origin_zyx)
    by_origin: dict[Index3, LocalChunk] = {}
    nodes: LabelMap = {}
    count = 0
    for chunk in ordered:
        origin, packet = chunk.chunk_origin_zyx, chunk.seam_packet
        shape = packet.chunk_shape_zyx
        if (
            origin != packet.chunk_origin_zyx
            or min(origin) < 0
            or min(shape) <= 0
            or origin in by_origin
        ):
            raise ValueError(f"invalid or duplicate chunk at {origin}")
        by_origin[origin] = chunk
        ids = _unique_labels(chunk)
        foreground = ids[ids != 0].tolist()
        nodes[origin] = dict(zip(foreground, range(count, count + len(foreground)), strict=True))
        count += len(foreground)
    z, y, x = (
        max((o[i] + c.seam_packet.chunk_shape_zyx[i] for o, c in by_origin.items()), default=0)
        for i in range(3)
    )
    shape = volume_shape if volume_shape is not None else (z, y, x)
    if any(n > limit for n, limit in zip((z, y, x), shape, strict=True)):
        raise ValueError("chunks exceed the output volume")
    edges: list[Edge] = []
    for origin, chunk in by_origin.items():
        packet = chunk.seam_packet
        for axis, (pos, neg) in enumerate(_FACE_PAIRS):
            i, j, k = (
                o + (packet.chunk_shape_zyx[d] if d == axis else 0) for d, o in enumerate(origin)
            )
            neighbor = by_origin.get((i, j, k))
            if neighbor is not None:
                remote = neighbor.seam_packet
                area = prod(s for d, s in enumerate(resolution_nm) if d != axis)
                edges.extend(
                    _seam_edges(
                        packet.faces[pos],
                        remote.faces[neg],
                        nodes[origin],
                        nodes[i, j, k],
                        solver,
                        remote.quantile,
                        area,
                    )
                )
    roots = solver.solve(count, edges)
    ids_by_root: dict[int, int] = {}
    for mapping in nodes.values():
        for local, node in mapping.items():
            mapping[local] = ids_by_root.setdefault(roots[node], len(ids_by_root) + 1)
    return ordered, nodes, shape, len(ids_by_root), count - len(ids_by_root)


def _relabel(labels: LabelArray, mapping: dict[int, int]) -> NDArray[np.uint64]:
    keys = np.fromiter((0, *mapping), dtype=np.uint32)
    values = np.fromiter((0, *mapping.values()), dtype=np.uint64)
    return values[np.searchsorted(keys, labels)]


def stitch_and_relabel_chunks(
    chunks: Iterable[ChunkLocalOutput],
    *,
    solver: AgglomerationSolver | None = None,
    volume_shape: Index3 | None = None,
    resolution_nm: Length3 = (1, 1, 1),
) -> AgglomerationResult:
    solver = solver or AgglomerationSolver()
    ordered, mapping, shape, objects, merges = _plan(chunks, solver, resolution_nm, volume_shape)
    output = np.zeros(shape, dtype=np.uint64)
    for chunk in ordered:
        origin = chunk.chunk_origin_zyx
        output[_slices(origin, chunk.seam_packet.chunk_shape_zyx)] = _relabel(
            _read_labels(chunk),
            mapping[origin],
        )
    return AgglomerationResult(output, mapping, objects, merges, solver.name)


def agglomerate_to_store(
    chunks: Iterable[LocalChunk],
    path: str | Path,
    *,
    resolution_nm: Length3,
    dataset_id: str,
    layer_name: str,
    revision: str,
    license: str,
    visibility: Visibility,
    solver: AgglomerationSolver | None = None,
    io: IOConfig | None = None,
    volume_shape: Index3 | None = None,
    voxel_offset: Index3 = (0, 0, 0),
) -> AgglomerationResult:
    solver = solver or AgglomerationSolver()
    ordered, mapping, shape, objects, merges = _plan(chunks, solver, resolution_nm, volume_shape)
    store = VolumeStore.create(
        path,
        shape,
        np.uint64,
        resolution_nm=resolution_nm,
        voxel_offset=voxel_offset,
        io=io,
        layer_type="segmentation",
    )
    for chunk in ordered:
        origin = chunk.chunk_origin_zyx
        store.write_region(origin, _relabel(_read_labels(chunk), mapping[origin]))
    manifest = store.build_release_manifest(
        dataset_id=dataset_id,
        layer_name=layer_name,
        revision=revision,
        license=license,
        visibility=visibility,
        io=io,
    )
    return AgglomerationResult(store, mapping, objects, merges, solver.name, manifest)
