"""CPU mesh LODs and Neuroglancer exports.

Native multiresolution Precomputed requires integer-position Draco. Without
Draco, each level is a valid standalone legacy Precomputed mesh source;
``lods.json`` catalogs the pyramid for clients that can switch sources.
"""

import json
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib import import_module
from itertools import chain, groupby
from pathlib import Path
from types import ModuleType
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from em_recon.config import Index3, Length3
from em_recon.meshing.cpu_surfacenets import SurfaceNetsOptions, mesh_labels
from em_recon.meshing.mesh_types import TriangleMesh, _compact


@dataclass(frozen=True, slots=True)
class MeshLODResult:
    path: Path
    backend: str
    triangle_counts: dict[int, tuple[int, ...]]
    info_path: Path
    manifest_path: Path


def _optional(name: str) -> ModuleType | None:
    try:
        return import_module(name)
    except ImportError:
        return None


def _base_meshes(
    labels: NDArray[np.uint64],
    spacing: Length3,
    offset: Index3,
    zmesh: ModuleType | None,
    shard_mask: int,
) -> Iterator[TriangleMesh]:
    if zmesh is None:
        base = mesh_labels(
            labels,
            spacing,
            voxel_offset=offset,
            options=SurfaceNetsOptions(backend="numpy", extract_contacts=False),
        ).meshes
        for label in sorted(base, key=lambda value: (value & shard_mask, value)):
            yield base.pop(label)
        return
    mesher = zmesh.Mesher(spacing[::-1])
    mesher.mesh(labels.transpose(2, 1, 0), close=True)
    # close=True adds one low-side voxel in native zmesh coordinates.
    shift = (np.asarray(offset[::-1]) - 1) * spacing[::-1]
    for label in sorted(mesher.ids(), key=lambda value: (value & shard_mask, value)):
        mesh = mesher.get(label, normals=False, reduction_factor=0, voxel_centered=True)
        mesher.erase(label)
        yield TriangleMesh(
            int(label),
            np.asarray(mesh.vertices, dtype=np.float64) + shift,
            np.asarray(mesh.faces, dtype=np.uint32),
        )


def _cluster(mesh: TriangleMesh, target: int) -> TriangleMesh | None:
    # Cluster in normalized bounding-box space so a thick section cannot
    # suppress simplification in the thin axes. Evaluate a bounded grid sweep.
    v = mesh.vertices_nm - mesh.vertices_nm.min(axis=0)
    extent = v.max(axis=0)
    v /= np.where(extent > 0, extent, 1)
    best = None
    limit = len(mesh.faces)
    for bins in np.geomspace(2, max(2, np.sqrt(limit)), num=16).astype(int).tolist()[::-1]:
        _, inverse, counts = np.unique(
            np.floor(v * bins + 0.5), axis=0, return_inverse=True, return_counts=True
        )
        inverse = inverse.ravel()
        faces = inverse[mesh.faces]
        keys = np.sort(faces, axis=1)
        good = np.flatnonzero(np.all(np.diff(keys, axis=1) != 0, axis=1))
        _, idx = np.unique(keys[good], axis=0, return_index=True)
        if not 0 < len(idx) < limit:
            continue
        points = np.column_stack(
            [np.bincount(inverse, weights=mesh.vertices_nm[:, axis]) / counts for axis in range(3)]
        )
        kept = faces[good[idx]].astype(np.uint32)
        a, b, c = points[kept].transpose(1, 0, 2)
        kept = kept[np.any(np.cross(b - a, c - a), axis=1)]
        if not len(kept):
            continue
        candidate = _compact(mesh.label_id, points, kept)
        if best is None or abs(len(kept) - target) < abs(len(best.faces) - target):
            best = candidate
        if len(kept) <= target:
            break
    return best


def _euler(mesh: TriangleMesh) -> int:
    keys = np.sort(mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return len(mesh.vertices_nm) - len(np.unique(keys, axis=0)) + len(mesh.faces)


def _levels(
    base: TriangleMesh, count: int, fraction: float, fqmr: ModuleType | None
) -> Iterator[TriangleMesh]:
    yield base
    mesh = base
    for _ in range(1, count):
        limit = len(mesh.faces)
        if limit <= 4:
            break
        target = max(4, int(limit * fraction))
        if fqmr is not None:
            simplify = fqmr.Simplify()
            simplify.setMesh(mesh.vertices_nm, mesh.faces)
            simplify.simplify_mesh(target_count=target, preserve_border=True, verbose=False)
            vertices, faces, _ = simplify.getMesh()
            next_mesh = _compact(
                mesh.label_id,
                np.asarray(vertices, dtype=np.float64),
                np.asarray(faces, dtype=np.uint32),
            )
        else:
            clustered = _cluster(mesh, target)
            if clustered is None:
                break
            next_mesh = clustered
        if (
            not 0 < len(next_mesh.faces) < limit
            or next_mesh.num_connected_components() != mesh.num_connected_components()
            or _euler(next_mesh) != _euler(mesh)
            or (mesh.validate_manifold() and not next_mesh.validate_manifold())
        ):
            break  # Neither backend may collapse or disconnect the surface.
        mesh = next_mesh
        yield mesh


def _json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")


def _legacy(mesh: TriangleMesh, directory: Path) -> None:
    name = f"{mesh.label_id}:0:0"
    with (directory / name).open("wb") as target:
        target.write(struct.pack("<I", len(mesh.vertices_nm)))
        target.write(mesh.vertices_nm.astype("<f4").tobytes())
        target.write(mesh.faces.astype("<u4", copy=False).tobytes())
    _json(directory / f"{mesh.label_id}:0", {"fragments": [name]})


def _draco_object(
    target: BinaryIO, levels: Iterable[TriangleMesh], draco: ModuleType
) -> tuple[int, int, tuple[int, ...]]:
    # Use one node per object at each LOD. All geometry lies in the same
    # octant of every coarser node, satisfying the no-cross-octant constraint.
    remaining = iter(levels)
    base = next(remaining)
    v = base.vertices_nm
    origin = np.floor(v.min(axis=0)).astype("<f4")
    shape = np.maximum(1, np.ceil(v.max(axis=0) - origin) + 1).astype("<f4")
    lengths: list[int] = []
    counts: list[int] = []
    for lod, mesh in enumerate(chain((base,), remaining)):
        integer_positions = np.rint((mesh.vertices_nm - origin) * (65535 / (shape * 2**lod)))
        # Neuroglancer's decoder requires signed integer POSITION, without a
        # Draco floating-point attribute transform.
        positions = np.clip(integer_positions, 0, 65535).astype(np.int32)
        # Integer POSITION preserves this grid in Draco. If distinct vertices
        # weld on it, or a face becomes collinear, the fragment lost topology.
        unique = np.unique(positions, axis=0)
        a, b, c = positions[mesh.faces].astype(np.int64).transpose(1, 0, 2)
        if len(unique) != len(positions) or not np.all(np.any(np.cross(b - a, c - a), axis=1)):
            if lod == 0:
                raise ValueError(
                    f"Draco quantization collapses base mesh for label {mesh.label_id}"
                )
            break
        fragment = draco.encode(positions, mesh.faces, quantization_bits=16, compression_level=5)
        target.write(fragment)
        lengths.append(len(fragment))
        counts.append(len(mesh.faces))
    offset = target.tell() - 16
    n = len(lengths)
    target.write(shape.tobytes() + origin.tobytes() + struct.pack("<I", n))
    target.write(np.exp2(np.arange(n)).astype("<f4").tobytes())
    target.write(bytes(n * 12))  # vertex offsets
    target.write(np.ones(n, dtype="<u4").tobytes())
    for length in lengths:
        target.write(struct.pack("<IIII", 0, 0, 0, length))
    return offset, target.tell() - 16 - offset, tuple(counts)


def _shard(target: BinaryIO, entries: Iterator[tuple[int, int, int]]) -> None:
    ids, offsets, sizes = zip(*entries, strict=True)
    start = target.tell() - 16
    index = np.empty((3, len(ids)), dtype="<u8")
    index[0] = np.diff(np.asarray((0, *ids), dtype=np.uint64))
    index[1, 0] = offsets[0]
    index[1, 1:] = np.asarray(offsets[1:]) - np.asarray(offsets[:-1]) - np.asarray(sizes[:-1])
    index[2] = sizes
    target.write(index.tobytes())
    target.seek(0)
    target.write(struct.pack("<QQ", start, start + index.nbytes))


def mesh_lod_pyramid(
    labels: NDArray[np.uint64],
    output: str | Path,
    resolution_nm: Length3,
    *,
    voxel_offset: Index3 = (0, 0, 0),
    num_lods: int = 3,
    face_fraction: float = 0.5,
    shard_bits: int = 6,
    use_optional_backends: bool = True,
) -> MeshLODResult:
    """Export progressively smaller meshes, stopping at the first irreducible LOD."""
    if num_lods < 1 or not 0 < face_fraction < 1 or not 1 <= shard_bits <= 16:
        raise ValueError("invalid LOD or shard parameters")
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    zmesh, fqmr, draco = (
        _optional(name) if use_optional_backends else None
        for name in ("zmesh", "pyfqmr", "DracoPy")
    )
    backend = "+".join(
        (
            "zmesh" if zmesh else "numpy_surfacenets",
            "pyfqmr" if fqmr else "vertex_clustering",
            "dracopy_sharded" if draco else "legacy_precomputed",
        )
    )
    counts: dict[int, tuple[int, ...]] = {}
    mask = (1 << shard_bits) - 1 if draco else 0
    base = _base_meshes(labels, resolution_nm, voxel_offset, zmesh, mask)
    sources = ["."]
    info = path / "info"
    if draco is not None:
        _json(
            info,
            {
                "@type": "neuroglancer_multilod_draco",
                "vertex_quantization_bits": 16,
                "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
                "lod_scale_multiplier": 1,
                "sharding": {
                    "@type": "neuroglancer_uint64_sharded_v1",
                    "hash": "identity",
                    "preshift_bits": 0,
                    "minishard_bits": 0,
                    "shard_bits": shard_bits,
                    "minishard_index_encoding": "raw",
                    "data_encoding": "raw",
                },
            },
        )
        for shard, objects in groupby(base, key=lambda mesh: mesh.label_id & mask):
            with (path / f"{shard:0{(shard_bits + 3) // 4}x}.shard").open("wb") as target:
                target.write(bytes(16))
                entries = []
                for mesh in objects:
                    levels = _levels(mesh, num_lods, face_fraction, fqmr)
                    offset, size, counts[mesh.label_id] = _draco_object(target, levels, draco)
                    entries.append((mesh.label_id, offset, size))
                _shard(target, iter(entries))
    else:
        legacy = {"@type": "neuroglancer_legacy_mesh"}
        _json(info, legacy)
        for mesh in base:
            triangles = []
            for i, level in enumerate(_levels(mesh, num_lods, face_fraction, fqmr)):
                if i == len(sources):
                    sources.append(f"lod{i}")
                    (path / sources[i]).mkdir(exist_ok=True)
                    _json(path / sources[i] / "info", legacy)
                _legacy(level, path / sources[i])
                triangles.append(len(level.faces))
            counts[mesh.label_id] = tuple(triangles)
    manifest = path / "lods.json"
    _json(manifest, {"backend": backend, "sources": sources, "triangle_counts": counts})
    return MeshLODResult(path, backend, counts, info, manifest)
