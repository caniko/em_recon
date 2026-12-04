"""Triangle meshes and interchange formats; vertex coordinates are XYZ nanometers."""

import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

from em_recon.config import Length3

Vertices = NDArray[np.float64]
Faces = NDArray[np.uint32]
BoundaryLabels = NDArray[np.uint64]


@dataclass(frozen=True, slots=True)
class TriangleMesh:
    label_id: int
    vertices_nm: Vertices
    faces: Faces
    boundary_labels: BoundaryLabels | None = None

    def edge_face_counts(self) -> tuple[Faces, NDArray[np.intp]]:
        """Return undirected edges and the number of incident faces."""
        edges = self.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)

    def surface_area_nm2(self) -> float:
        a, b, c = self.vertices_nm[self.faces].transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)

    def signed_volume_nm3(self) -> float:
        """Oriented volume of a closed mesh."""
        if not len(self.faces):
            return 0.0
        a, b, c = (self.vertices_nm[self.faces] - self.vertices_nm[self.faces[0, 0]]).transpose(
            1, 0, 2
        )
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)

    def num_connected_components(self) -> int:
        if not len(self.vertices_nm):
            return 0
        edges = self.faces[:, [0, 1, 2, 0]].reshape(-1, 4)
        a, b = edges[:, :-1].ravel(), edges[:, 1:].ravel()
        graph = coo_matrix(
            (np.ones(len(a), dtype=bool), (a, b)), shape=(len(self.vertices_nm),) * 2
        ).tocsr()
        return int(connected_components(graph, directed=False, return_labels=False))

    def validate_manifold(self) -> bool:
        """Check a closed oriented 2-manifold (not geometric self-intersection)."""
        if not len(self.faces) or self.faces.max() >= len(self.vertices_nm):
            return False
        a, b, c = self.vertices_nm[self.faces].transpose(1, 0, 2)
        if np.any(~np.isfinite(self.vertices_nm)) or np.any(
            ~np.any(np.cross(b - a, c - a), axis=1)
        ):
            return False
        successor: list[dict[int, int]] = [{} for _ in self.vertices_nm]
        for i, j, k in self.faces.tolist():
            for v, source, target in ((i, j, k), (j, k, i), (k, i, j)):
                if source in successor[v]:
                    return False
                successor[v][source] = target
        for link in successor:
            if not link:
                return False
            first = next(iter(link))
            at = first
            for i in range(len(link)):
                if at not in link:
                    return False
                at = link[at]
                if at == first:
                    if i != len(link) - 1:
                        return False
                    break
            else:
                return False
        return True


@dataclass(frozen=True, slots=True)
class ContactInterfaceMesh:
    label_a: int
    label_b: int
    vertices_nm: Vertices
    faces: Faces
    area_nm2: float


def _compact(
    label: int,
    vertices: Vertices,
    faces: Faces,
    boundary: BoundaryLabels | None = None,
) -> TriangleMesh:
    keep, inverse = np.unique(faces.ravel(), return_inverse=True)
    return TriangleMesh(label, vertices[keep], inverse.reshape(-1, 3).astype(np.uint32), boundary)


def export_ply(mesh: TriangleMesh | ContactInterfaceMesh, path: str | Path) -> None:
    with Path(path).open("wb") as target:
        target.write(
            (
                f"ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(mesh.vertices_nm)}\n"
                "property double x\nproperty double y\nproperty double z\n"
                f"element face {len(mesh.faces)}\nproperty list uchar uint vertex_indices\n"
                "end_header\n"
            ).encode("ascii")
        )
        target.write(mesh.vertices_nm.astype("<f8", copy=False).tobytes())
        records = np.empty(len(mesh.faces), dtype=[("count", "u1"), ("indices", "<u4", (3,))])
        records["count"] = 3
        records["indices"] = mesh.faces
        target.write(records.tobytes())


def export_glb(mesh: TriangleMesh | ContactInterfaceMesh, path: str | Path) -> None:
    if not len(mesh.faces):
        raise ValueError("a glTF mesh primitive must not be empty")
    # glTF coordinates are meters, while mesh operations and PLY use nm.
    positions = (mesh.vertices_nm * 1e-9).astype("<f4")
    indices = mesh.faces.astype("<u4", copy=False)
    binary_size = positions.nbytes + indices.nbytes
    metadata = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": binary_size}],
        "bufferViews": [
            {"buffer": 0, "byteLength": positions.nbytes, "target": 34962},
            {
                "buffer": 0,
                "byteOffset": positions.nbytes,
                "byteLength": indices.nbytes,
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5125, "count": indices.size, "type": "SCALAR"},
        ],
    }
    doc = json.dumps(metadata, separators=(",", ":")).encode()
    doc += b" " * (-len(doc) % 4)
    with Path(path).open("wb") as target:
        target.write(
            struct.pack("<4sIII4s", b"glTF", 2, 28 + len(doc) + binary_size, len(doc), b"JSON")
        )
        target.write(doc)
        target.write(struct.pack("<I4s", binary_size, b"BIN\0"))
        target.write(positions.tobytes())
        target.write(indices.tobytes())


def _clip_polygon(polygon: list[Vertices], axis: int, bound: float, lower: bool) -> list[Vertices]:
    if not polygon:
        return polygon
    result = []
    previous = polygon[-1]
    for current in polygon:
        a, b = float(previous[axis]), float(current[axis])
        keep_a = a >= bound if lower else a <= bound
        keep_b = b >= bound if lower else b <= bound
        if keep_a != keep_b and a != bound and b != bound:
            # Canonical interpolation direction on either incident triangle.
            lo, hi = (previous, current) if a < b else (current, previous)
            point = lo + (hi - lo) * ((bound - lo[axis]) / (hi[axis] - lo[axis]))
            point[axis] = bound
            result.append(point)
        if keep_b:
            result.append(current)
        previous = current
    return result


def clip_mesh_to_core_box(
    mesh: TriangleMesh,
    core_min_nm: Length3,
    core_max_nm: Length3,
    *,
    exclude_upper: tuple[bool, bool, bool] = (False, False, False),
) -> TriangleMesh:
    """Cut triangles to a closed XYZ box, without capping the cut."""
    points = mesh.vertices_nm[mesh.faces]
    lo, hi = np.asarray(core_min_nm), np.asarray(core_max_nm)
    if np.any(lo >= hi):
        raise ValueError("invalid core box")
    minima, maxima = points.min(axis=1), points.max(axis=1)
    keep = ~np.any((maxima < lo) | (minima > hi) | ((minima == hi) & exclude_upper), axis=1)
    inside = keep & np.all((minima >= lo) & (maxima <= hi), axis=1)
    if np.all(inside):
        return mesh
    vertices = mesh.vertices_nm.tolist()
    faces = mesh.faces[inside].tolist()
    tagged = mesh.boundary_labels
    pairs: list[list[int]] = [] if tagged is None else tagged[inside].tolist()
    original: dict[tuple[float, ...], int] = {tuple(p): i for i, p in enumerate(vertices)}
    for idx in np.flatnonzero(keep & ~inside):
        polygon = list(points[idx])
        for axis in range(3):
            polygon = _clip_polygon(polygon, axis, core_min_nm[axis], True)
            polygon = _clip_polygon(polygon, axis, core_max_nm[axis], False)
        if len(polygon) < 3:
            continue
        ids = []
        for point in polygon:
            key = tuple(point.tolist())
            v = original.get(key)
            if v is None:
                v = original[key] = len(vertices)
                vertices.append(point.tolist())
            ids.append(v)
        for j in range(1, len(ids) - 1):
            a, b, c = polygon[0], polygon[j], polygon[j + 1]
            if not np.any(np.cross(b - a, c - a)):
                continue
            faces.append([ids[0], ids[j], ids[j + 1]])
            if tagged is not None:
                pairs.append(tagged[idx].tolist())
    boundary = None if tagged is None else np.asarray(pairs, dtype=np.uint64).reshape(-1, 2)
    return _compact(
        mesh.label_id,
        np.asarray(vertices, dtype=np.float64).reshape(-1, 3),
        np.asarray(faces, dtype=np.uint32).reshape(-1, 3),
        boundary,
    )


def weld_chunk_meshes(
    meshes: Iterable[TriangleMesh], weld_tolerance_nm: float = 1e-5
) -> TriangleMesh:
    """Identify vertices by a fixed XYZ lattice, retaining a canonical original position."""
    parts = list(meshes)
    if not parts or not np.isfinite(weld_tolerance_nm) or weld_tolerance_nm <= 0:
        raise ValueError("meshes and a positive finite weld tolerance are required")
    label = parts[0].label_id
    tagged = parts[0].boundary_labels is not None
    if any(p.label_id != label or (p.boundary_labels is not None) != tagged for p in parts):
        raise ValueError("all mesh parts must agree on label and boundary metadata")
    vertices = np.concatenate([p.vertices_nm for p in parts])
    order = np.lexsort(vertices.T[::-1])
    _, first, inverse = np.unique(
        np.rint(vertices[order] / weld_tolerance_nm), axis=0, return_inverse=True, return_index=True
    )
    remap = np.empty(len(order), dtype=np.uint32)
    remap[order] = inverse.reshape(-1)
    offsets = np.cumsum([0, *(len(p.vertices_nm) for p in parts)])
    faces = np.concatenate(
        [remap[p.faces + start] for p, start in zip(parts, offsets[:-1], strict=True)]
    )
    keys = np.sort(faces, axis=1)
    _, unique = np.unique(keys, axis=0, return_index=True)
    keep = unique[np.all(np.diff(keys[unique], axis=1) != 0, axis=1)]
    boundary = (
        np.concatenate([p.boundary_labels for p in parts if p.boundary_labels is not None])[keep]
        if tagged
        else None
    )
    return _compact(label, vertices[order[first]], faces[keep], boundary)
