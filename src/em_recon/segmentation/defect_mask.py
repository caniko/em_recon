"""Detect EM artifacts and suppress edges with defective endpoints."""

from __future__ import annotations

from importlib import import_module
from sys import modules
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from em_recon.config import Index3
from em_recon.io.store import VolumeStore, array_module
from em_recon.segmentation.models import SHORT_RANGE_OFFSETS, edge_slices


def detect_defects(
    raw_em: Any,
    low_thresh: float = 96,
    high_thresh: float = 250,
    min_slice_std: float = 1,
    *,
    slice_defect_flags: Any | None = None,
) -> Any:
    """Flag low-contrast or clipped slices and locally clipped pixels in input units."""
    if raw_em.ndim != 3 or low_thresh >= high_thresh or min_slice_std < 0:
        raise ValueError("expected a ZYX volume, ordered thresholds, and nonnegative slice std")
    xp = array_module(raw_em)
    if slice_defect_flags is None:
        mean = raw_em.mean(axis=(1, 2), dtype=xp.float64)
        bad_slice = (mean <= low_thresh) | (mean >= high_thresh)
        bad_slice |= raw_em.std(axis=(1, 2), dtype=xp.float64) <= min_slice_std
    else:
        bad_slice = xp.asarray(slice_defect_flags, dtype=xp.bool_)
    return (raw_em <= low_thresh) | (raw_em >= high_thresh) | bad_slice[:, None, None]


def compute_slice_defect_flags(
    store: VolumeStore,
    chunk_shape: Index3,
    low_thresh: float,
    high_thresh: float,
    min_slice_std: float,
) -> np.ndarray:
    """Combine per-chunk ZYX statistics with parallel Welford updates per Z slice."""
    count = np.zeros(store.shape[0], dtype=np.int64)
    mean = np.zeros(store.shape[0], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for origin, shape in store.iter_chunk_grid(chunk_shape):
        tile = store.read_region(origin, shape)
        if tile.ndim == 4:
            tile = tile[0]
        z = slice(origin[0], origin[0] + shape[0])
        n = shape[1] * shape[2]
        numeric = cast(NDArray[np.number[Any]], tile)
        local_mean = numeric.mean(axis=(1, 2), dtype=np.float64)
        local_variance = numeric.var(axis=(1, 2), dtype=np.float64)
        delta = local_mean - mean[z]
        total = count[z] + n
        m2[z] += local_variance * n + delta**2 * count[z] * n / total
        mean[z] += delta * n / total
        count[z] = total
    return (mean <= low_thresh) | (mean >= high_thresh) | (m2 <= min_slice_std**2 * count)


def apply_defect_mask_to_affinities(
    affinities: Any,
    defect_mask: Any,
    offsets: tuple[Index3, ...] = SHORT_RANGE_OFFSETS,
) -> Any:
    """Zero affected CZYX affinity channels in-place; leave unrelated channels untouched."""
    if affinities.ndim != 4 or affinities.shape[0] < len(offsets):
        raise ValueError("expected CZYX affinities covering every offset")
    if isinstance(affinities, np.ndarray):
        mask = np.asarray(defect_mask, dtype=np.bool_)
    else:
        torch = modules.get("torch")
        if torch is not None and isinstance(affinities, torch.Tensor):
            mask = (
                torch.from_dlpack(defect_mask).to(device=affinities.device, dtype=torch.bool)
                if hasattr(defect_mask, "__cuda_array_interface__")
                else torch.as_tensor(defect_mask, dtype=torch.bool, device=affinities.device)
            )
        else:
            cp = import_module("cupy")
            mask = cp.asarray(defect_mask, dtype=cp.bool_)
    z, y, x = affinities.shape[1:]
    shape = (z, y, x)
    if mask.shape != shape:
        raise ValueError("defect mask must match the spatial affinity shape")
    for i, offset in enumerate(offsets):
        channel = affinities[i]
        channel[mask] = 0
        source, endpoint = edge_slices(shape, offset)
        channel[source][mask[endpoint]] = 0
    return affinities


class DefectMasker:
    detect_defects = staticmethod(detect_defects)
    apply_defect_mask_to_affinities = staticmethod(apply_defect_mask_to_affinities)
