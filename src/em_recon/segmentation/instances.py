"""Derive a discrete instance release from one finalized organelle field."""

from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, flock
from json import dumps, loads
from math import isfinite, prod
from os import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
from scipy import ndimage
from tifffile import TiffFile

from em_recon.config import IOConfig
from em_recon.io.manifest import ReleaseManifest, file_fingerprint, tree_fingerprint
from em_recon.io.store import Array, VolumeStore

_CONNECTIVITY = {6: 1, 18: 2, 26: 3}
_MANIFEST = "release-manifest.json"
_FINGERPRINT = "release_fingerprint.json"


@dataclass(frozen=True, slots=True)
class ExtractionOptions:
    channel: int = 0
    threshold: float = 0.0
    connectivity: int = 6
    min_voxels: int = 64
    sdf_inside: Literal["negative", "positive"] = "negative"
    seed_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.channel < 0 or self.min_voxels < 1:
            raise ValueError("channel must be nonnegative and min_voxels must be positive")
        if self.connectivity not in _CONNECTIVITY:
            raise ValueError("connectivity must be 6, 18, or 26")
        if not isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if self.seed_threshold is not None and not isfinite(self.seed_threshold):
            raise ValueError("seed_threshold must be finite")


def _json(path: Path, value: Any) -> None:
    path.write_text(dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _truth(path: Path, source: VolumeStore) -> VolumeStore | Array:
    if path.is_dir():
        truth = VolumeStore.open(path)
        if (
            truth.array_shape not in (source.shape, (1, *source.shape))
            or truth.resolution_nm != source.resolution_nm
            or truth.voxel_offset != source.voxel_offset
        ):
            raise ValueError("GT must share the source's scalar ZYX grid and physical frame")
        data: VolumeStore | Array = truth
    else:
        # TIFF has no required physical frame: the caller supplies an already aligned stack.
        with TiffFile(path) as tif:
            (series,) = tif.series
            if series.axes not in {"ZYX", "QYX", "IYX"} or series.shape != source.shape:
                raise ValueError("GT TIFF must be a scalar stack matching the source ZYX shape")
            data = series.asarray(out="memmap")
    if data.dtype.kind not in "bui":
        raise ValueError("GT must contain integer labels or a boolean mask")
    return data


def _grow_seeds(
    seeds: np.typing.NDArray[np.bool_], foreground: np.typing.NDArray[np.bool_], structure: Array
) -> np.typing.NDArray[np.uint32]:
    """Flood the threshold mask in synchronous voxel steps, never crossing background."""
    labels = np.empty(seeds.shape, dtype=np.uint32)
    count = ndimage.label(seeds, structure=structure, output=labels)
    if not count:
        return labels
    # Reuse the two masks as the unassigned set and the current frontier.
    np.logical_not(seeds, out=seeds)
    foreground &= seeds
    if not foreground.any():
        return labels
    neighbors = np.empty_like(labels)
    while True:
        # Already assigned voxels never change. The larger ID wins equal-distance ties.
        ndimage.maximum_filter(labels, footprint=structure, output=neighbors, mode="constant")
        np.logical_and(foreground, neighbors, out=seeds)
        if not seeds.any():
            break
        np.copyto(labels, neighbors, where=seeds)
        foreground[seeds] = False
    return labels


def _component_counts(
    components: np.typing.NDArray[np.intp | np.uint32],
) -> np.typing.NDArray[np.intp]:
    if components.dtype == np.intp:
        return np.bincount(components.ravel())
    # bincount casts uint32 to intp. Bound that temporary independently of volume size.
    flat = components.ravel()
    counts = np.zeros(int(flat.max()) + 1, dtype=np.intp)
    block = 1 << 22
    for start in range(0, flat.size, block):
        partial = np.bincount(flat[start : start + block])
        counts[: partial.size] += partial
    return counts


def _write_instances(
    field: VolumeStore,
    output: Path,
    options: ExtractionOptions,
    negative_inside: bool,
    truth: VolumeStore | Array | None,
    io: IOConfig,
) -> tuple[VolumeStore, dict[str, Any]]:
    # Label globally so connectivity never stops at a storage boundary.
    cutoff = options.seed_threshold
    if cutoff is not None and (
        cutoff >= options.threshold if negative_inside else cutoff <= options.threshold
    ):
        raise ValueError("seed threshold must be strictly inside the foreground threshold")
    seeds = np.empty(field.shape, dtype=np.bool_) if cutoff is not None else None
    foreground = np.empty(field.shape, dtype=np.bool_)
    compare = np.less_equal if negative_inside else np.greater_equal
    for origin, shape in field.iter_chunk_grid(io.shard_shape):
        values = field.read_channel(options.channel, origin, shape)
        if not np.isfinite(values).all():
            raise ValueError("continuous channel contains nonfinite values")
        region = tuple(slice(o, o + n) for o, n in zip(origin, shape, strict=True))
        compare(values, options.threshold, out=foreground[region])
        if seeds is not None and cutoff is not None:
            compare(values, cutoff, out=seeds[region])
        del values
    structure = ndimage.generate_binary_structure(3, _CONNECTIVITY[options.connectivity])
    if seeds is None:
        components: np.typing.NDArray[np.intp | np.uint32] = np.empty(field.shape, dtype=np.intp)
        ndimage.label(foreground, structure=structure, output=components)
    else:
        components = _grow_seeds(seeds, foreground, structure)
    del foreground, seeds
    counts = _component_counts(components)
    counts[0] = 0
    keep = counts >= options.min_voxels
    num_kept = int(np.count_nonzero(keep))
    if num_kept > np.iinfo(np.uint32).max:
        raise OverflowError("instance count exceeds uint32 capacity")
    remap = np.zeros(counts.size, dtype=np.uint32)
    remap[keep] = np.arange(1, num_kept + 1, dtype=np.uint32)
    sizes = counts[keep]
    voxel_um3 = prod(field.resolution_nm) / 1e9
    total_voxels = int(sizes.sum())
    largest = int(sizes.max()) if num_kept else 0
    summary: dict[str, Any] = {
        **asdict(options),
        "instance_count": num_kept,
        "total_foreground_voxels": total_voxels,
        "foreground_fraction": total_voxels / components.size,
        "largest_instance_voxels": largest,
        "largest_instance_fraction": largest / total_voxels if total_voxels else None,
        "instance_volume_um3": {
            "min": float(sizes.min()) * voxel_um3 if num_kept else None,
            "median": float(np.median(sizes)) * voxel_um3 if num_kept else None,
            "max": largest * voxel_um3 if num_kept else None,
        },
    }
    del counts, keep, sizes
    labels = VolumeStore.create(
        output,
        field.shape,
        np.uint32,
        resolution_nm=field.resolution_nm,
        voxel_offset=field.voxel_offset,
        io=io,
        layer_type="segmentation",
    )
    intersection = truth_voxels = 0
    for origin, shape in labels.iter_chunk_grid(io.shard_shape):
        region = tuple(slice(o, o + n) for o, n in zip(origin, shape, strict=True))
        tile = remap[components[region]]
        if np.any(tile):
            labels.write_region(origin, tile)
        if truth is not None:
            gt = (
                truth.read_channel(0, origin, shape)
                if isinstance(truth, VolumeStore)
                else truth[region]
            )
            mask = np.greater(gt, 0)
            truth_voxels += int(np.count_nonzero(mask))
            intersection += int(np.count_nonzero(np.logical_and(tile, mask, out=mask)))
    if truth is not None:
        total = summary["total_foreground_voxels"] + truth_voxels
        summary["ground_truth_qc"] = {
            "dice": 2 * intersection / total if total else 1.0,
            "iou": intersection / (total - intersection) if total else 1.0,
            "intersection_voxels": intersection,
            "ground_truth_foreground_voxels": truth_voxels,
        }
    return labels, summary


def extract_instances(
    source: Path,
    output: Path,
    *,
    run_id: str,
    options: ExtractionOptions,
    source_uri: str | None = None,
    layer_uri: str | None = None,
    ground_truth: Path | None = None,
) -> ReleaseManifest:
    """Write a new release atomically, or verify and reuse an identical local release."""
    source, output = source.resolve(), output.resolve()
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("input and output releases must be separate trees")
    source_manifest = ReleaseManifest.model_validate_json((source / _MANIFEST).read_text())
    if loads((source / "run.json").read_text())["output_kind"] != "global":
        raise ValueError("instance extraction requires a finalized global release")
    continuous = source / "continuous"
    source_hash = tree_fingerprint(source).tree_blake3
    marker = source / ".ready"
    if marker.is_file():
        if loads(marker.read_text()) != {"tree_blake3": source_hash}:
            raise ValueError("continuous release does not match its readiness fingerprint")
    else:
        fingerprint = tree_fingerprint(continuous)
        if (fingerprint.tree_blake3, fingerprint.total_bytes) != (
            source_manifest.blake3_hex,
            source_manifest.total_bytes,
        ):
            raise ValueError("continuous store does not match its release manifest")
    field = VolumeStore.open(continuous)
    kind = loads((continuous / "field.json").read_text())["field_kind"]
    if kind not in {"logits", "sdf"} or field.dtype != np.float32:
        raise ValueError("continuous store must contain float32 logits or SDF")
    if not loads((continuous / "coverage.json").read_text())["is_complete_global"]:
        raise ValueError("continuous store does not have global coverage")
    if (
        source_manifest.storage_format != field.format
        or source_manifest.dtype != field.dtype.name
        or source_manifest.volume_shape != field.shape
        or source_manifest.voxel_resolution_nm != field.resolution_nm
        or source_manifest.voxel_offset != field.voxel_offset
    ):
        raise ValueError("continuous store metadata does not match its release manifest")
    destination = layer_uri or (output / "segmentation").as_uri()
    identity = {
        "output_kind": "global",
        "run_id": run_id,
        "layer_uri": destination,
        "source_release": {
            "uri": source_uri or source.as_uri(),
            "tree_blake3": source_hash,
            "manifest": source_manifest.model_dump(mode="json"),
        },
        "field_kind": kind,
        "extraction": {key: value for key, value in asdict(options).items() if value is not None},
        "ground_truth": None,
    }
    if ground_truth is not None:
        ground_truth = ground_truth.resolve()
        if ground_truth.is_relative_to(output):
            raise ValueError("ground truth must be outside the output release")
        digest = (
            tree_fingerprint(ground_truth).tree_blake3
            if ground_truth.is_dir()
            else file_fingerprint(ground_truth)[0]
        )
        identity["ground_truth"] = {"uri": ground_truth.as_uri(), "blake3": digest}

    def sidecar(root: Path) -> dict[str, int | str | None]:
        return tree_fingerprint(root).sidecar(
            dataset_id=source_manifest.dataset_id, run_id=run_id, revision=source_manifest.revision
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.extract.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if output.exists():
            if loads((output / "run.json").read_text()) != identity or loads(
                (output / _FINGERPRINT).read_text()
            ) != sidecar(output):
                raise ValueError(
                    f"refusing to overwrite an unrelated or modified release: {output}"
                )
            return ReleaseManifest.model_validate_json((output / _MANIFEST).read_text())

        truth = _truth(ground_truth, field) if ground_truth is not None else None
        with TemporaryDirectory(dir=output.parent, prefix=".tmp-instances-") as temporary:
            work = Path(temporary) / "release"
            work.mkdir()
            io = IOConfig(release_platform=source_manifest.upstream_platform)
            labels, summary = _write_instances(
                field,
                work / "segmentation",
                options,
                kind == "sdf" and options.sdf_inside == "negative",
                truth,
                io,
            )
            manifest = labels.build_release_manifest(
                dataset_id=source_manifest.dataset_id,
                layer_name="segmentation",
                revision=source_manifest.revision,
                license=source_manifest.license,
                visibility=source_manifest.visibility,
                layer_uri=destination,
                io=io,
            )
            _json(work / _MANIFEST, manifest.model_dump(mode="json"))
            _json(work / "instance-summary.json", {**summary, "field_kind": kind})
            _json(work / "run.json", identity)
            _json(work / _FINGERPRINT, sidecar(work))
            replace(work, output)
            return manifest
