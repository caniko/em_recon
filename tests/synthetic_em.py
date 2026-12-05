"""Deterministic EM-like volume, topology, and physical-distance fixtures."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray

from em_recon.config import AnisotropyConfig, Index3, Length3


@dataclass(frozen=True, slots=True)
class SpineInfo:
    label_id: int
    neck_coordinates: NDArray[np.intp]
    neck_bbox: tuple[Index3, Index3]  # Half-open (start, stop).
    neck_width_voxels: int
    head_voxel: Index3
    shaft_voxel: Index3


@dataclass(frozen=True, slots=True)
class SyntheticEMPhantom:
    raw_em: NDArray[np.uint8]
    neurite_labels: NDArray[np.uint64]
    affinities: NDArray[np.float32]
    spine_info: SpineInfo
    organelle_sdf: NDArray[np.float32]
    organelle_labels: NDArray[np.uint64]
    defect_mask: NDArray[np.bool_]
    chunk_grid_shape: Index3


def _spine(labels: NDArray[np.uint64]) -> SpineInfo:
    _, ny, nx = labels.shape
    y, x = int(ny * 0.39), int(nx * 0.44)
    width = 2
    column = labels[:, y : y + width, x : x + width]
    shaft = int(np.flatnonzero(np.all(column == 1, axis=(1, 2)))[0])
    start = shaft - 2
    stop = (shaft, y + width, x + width)
    column[start:shaft] = 1
    head_z = start - 1
    rz = min(3.0, max(1.0, start - 1.0))
    zz, yy, xx = np.ogrid[max(0, head_z - 3) : start, y - 4 : y + 6, x - 4 : x + 6]
    head = ((zz - head_z) / rz) ** 2 + ((yy - y - 0.5) / 4) ** 2 + ((xx - x - 0.5) / 4) ** 2
    labels[max(0, head_z - 3) : start, y - 4 : y + 6, x - 4 : x + 6][head <= 1] = 1
    indices = np.indices((2, width, width), dtype=np.intp).reshape(3, -1).T
    indices += (start, y, x)
    return SpineInfo(1, indices, ((start, y, x), stop), width, (head_z, y, x), (shaft, y, x))


def _mitochondria(
    shape: Index3,
    resolution: Length3,
    neurites: NDArray[np.uint64],
) -> tuple[NDArray[np.float32], NDArray[np.uint64]]:
    dz, dy, dx = resolution
    half_length = 0.075 * shape[2] * dx
    radius_limit = min(n * d for n, d in zip(shape, resolution)) * 0.042
    truncation_nm = 2.5 * radius_limit
    # Straddle the central chunk faces when the capsule is wide enough to
    # hit samples on both sides; otherwise put its axis on a sampled plane.
    centers = [
        tuple(
            n // 2 - (0.5 if step / 2 < radius_limit else 0) for n, step in zip(shape, resolution)
        ),
        (round(0.66 * shape[0]), 0.67 * shape[1], 0.28 * shape[2]),
    ]
    sdf = np.full(shape, truncation_nm, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.uint64)
    margin = radius_limit + truncation_nm
    extent = (margin, margin, margin + half_length)
    for label, (cz, cy, cx) in enumerate(centers, start=1):
        bounds = tuple(
            slice(max(0, floor(c - h / step)), min(n, ceil(c + h / step) + 1))
            for c, h, step, n in zip((cz, cy, cx), extent, resolution, shape)
        )
        z, y, x = np.ogrid[bounds]
        axial = np.maximum(np.abs((x - cx) * dx) - half_length, 0)
        distance = np.sqrt(((z - cz) * dz) ** 2 + ((y - cy) * dy) ** 2 + axial**2)
        parent = neurites[round(cz), round(cy), round(cx)]
        # Shrink the capsule to keep it inside one neurite without masking
        # its signed field at the membrane and introducing false zeroes.
        clearance = np.min(distance, where=neurites[bounds] != parent, initial=np.inf)
        radius = min(radius_limit, float(clearance) - 0.1 * min(resolution))
        distance -= radius
        labels[bounds][distance < 0] = label
        np.minimum(sdf[bounds], distance, out=sdf[bounds])
    return sdf, labels


def generate_synthetic_em_phantom(
    shape: Index3 = (64, 256, 256),
    resolution_nm: Length3 = (40.0, 4.0, 4.0),
    seed: int = 42,
    *,
    include_defect: bool = True,
) -> SyntheticEMPhantom:
    """Generate neurite junctions, a 2×2 spine neck, and capsule mitochondria."""
    if len(shape) != 3 or any(n < minimum for n, minimum in zip(shape, (24, 64, 64))):
        raise ValueError("phantom requires at least (24, 64, 64) voxels")
    spatial = AnisotropyConfig(voxel_resolution_nm=resolution_nm)
    nz, ny, nx = shape
    z, y, x = np.ogrid[:nz, :ny, :nx]
    zf, yf, xf = z / nz, y / ny, x / nx
    neurites = np.zeros(shape, dtype=np.uint64)
    nearest = np.ones(shape, dtype=np.float32)
    for label, (cz, cy) in enumerate(((0.4, 0.39), (0.4, 0.67), (0.67, 0.39), (0.67, 0.67)), 1):
        wave = np.sin(2 * np.pi * xf + label) * 0.013
        shaft = ((zf - cz - wave) / 0.19) ** 2 + ((yf - cy + wave) / 0.19) ** 2
        # A second tube merges at the center and diverges towards the X faces.
        reach = np.clip((np.abs(xf - 0.5) - 0.16) / 0.29, 0, 1)
        branch = ((zf - cz - wave - reach * (0.18 if cz > 0.5 else -0.18)) / 0.07) ** 2
        branch = branch + ((yf - cy + wave - reach * (0.21 if cy > 0.5 else -0.21)) / 0.07) ** 2
        distance = np.minimum(shaft, branch).astype(np.float32)
        closer = distance < nearest
        neurites[closer] = label
        nearest[closer] = distance[closer]
    spine = _spine(neurites)
    sdf, organelles = _mitochondria(shape, spatial.voxel_resolution_nm, neurites)

    affinities = np.zeros((3, *shape), dtype=np.float32)
    membrane = np.zeros(shape, dtype=np.float32)
    narrowest = min(spatial.voxel_resolution_nm)
    for axis, step in enumerate(spatial.voxel_resolution_nm):
        high = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
        low = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
        adjacent = neurites[high] == neurites[low]
        affinities[axis][high] = adjacent & (neurites[high] != 0)
        # Thick sections dilute the contribution of membranes normal to that axis.
        contrast = (40 * narrowest / step) * ~adjacent
        np.maximum(membrane[high], contrast, out=membrane[high])
        np.maximum(membrane[low], contrast, out=membrane[low])
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(shape, dtype=np.float32)
    raw *= 3.5
    raw += 160 + 9 * np.sin(yf * 69 + xf * 39 + zf * 17)
    raw[neurites == 0] += 18
    raw[organelles != 0] -= 18
    raw -= membrane
    defects = np.zeros(shape, dtype=np.bool_)
    if include_defect:
        defects[nz // 4 : nz // 4 + 1, 3 * ny // 4 : 3 * ny // 4 + 2, nx // 5 : 4 * nx // 5] = True
        raw[defects] *= 0.45
    return SyntheticEMPhantom(
        np.clip(raw, 0, 255).astype(np.uint8),
        neurites,
        affinities,
        spine,
        sdf,
        organelles,
        defects,
        (32, 128, 128),
    )
