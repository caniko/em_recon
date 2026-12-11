"""Supervised foreground training for the inference pipeline's organelle logit head."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from importlib import import_module
from itertools import product
from json import dumps
from logging import getLogger
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal, TypeAlias, cast

import numpy as np
from pydantic import Field, StringConstraints
from tensorstore import TensorStore
from tifffile import TiffFile

from em_recon import __version__
from em_recon.config import Index3, PositiveFloat, PositiveInt, Settings, Shape
from em_recon.io.manifest import file_fingerprint
from em_recon.io.staging import _tiff_files, open_ome_array
from em_recon.io.store import Array, Slices3
from em_recon.segmentation.models import ResidualUNet3D, build_torch_residual_unet3d

TrainingDevice: TypeAlias = Literal["cpu", "cuda"]
Nonempty: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_LOG = getLogger(__name__)


class TrainingDataset(Settings):
    dataset_id: Nonempty
    revision: Nonempty
    license: Nonempty
    raw_source: Nonempty
    labels_source: Nonempty


class TrainingOptions(Settings):
    patch_shape: Shape = (16, 64, 64)
    split_axis: Literal["z", "y", "x"] = "z"
    val_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.2
    epochs: PositiveInt = 30
    steps_per_epoch: PositiveInt = 128
    learning_rate: PositiveFloat = 1e-3
    seed: Annotated[int, Field(ge=0, le=2**63 - 1)] = 0
    device: TrainingDevice = "cpu"
    unknown_sentinel: int | None = None


@dataclass(frozen=True, slots=True)
class _Volume:
    shape: Index3
    dtype: np.dtype[np.generic]
    read: Callable[[Slices3], Array]


def _tiff_layout(tif: TiffFile, path: Path, axes: set[str]) -> tuple[Index3, np.dtype[np.generic]]:
    if len(tif.series) != 1 or tif.series[0].axes not in axes:
        raise ValueError(f"expected one scalar TIFF series ({'/'.join(sorted(axes))}): {path}")
    series = tif.series[0]
    y, x = series.shape[-2:]
    return (series.shape[0] if series.ndim == 3 else 1, y, x), series.dtype


def _open_volume(path: Path) -> _Volume:
    if path.is_file():
        with TiffFile(path) as tif:
            shape, dtype = _tiff_layout(tif, path, {"YX", "ZYX", "QYX", "IYX"})
            # Map contiguous TIFFs directly; decode compressed series to a temporary mmap.
            pixels = tif.series[0].asarray(out="memmap").reshape(shape)
        return _Volume(shape, dtype, pixels.__getitem__)
    if (path / "zarr.json").is_file() or (path / ".zattrs").is_file():
        store = open_ome_array(path)
        if store.ndim == 4 and store.shape[0] == 1:
            store = store[0]
        if store.ndim != 3:
            raise ValueError(f"expected a single scalar ZYX volume: {path}")
        return _Volume(cast(Index3, store.shape), store.dtype.numpy_dtype, _zarr_reader(store))

    files = _tiff_files(path)
    with TiffFile(files[0]) as tif:
        (_, y, x), dtype = _tiff_layout(tif, files[0], {"YX"})
    for file in files[1:]:
        with TiffFile(file) as tif:
            if _tiff_layout(tif, file, {"YX"}) != ((1, y, x), dtype):
                raise ValueError(f"TIFF plane shape or dtype differs within the stack: {file}")

    def read_stack(region: Slices3) -> Array:
        z, ys, xs = region
        planes = files[z]
        patch = np.empty((len(planes), ys.stop - ys.start, xs.stop - xs.start), dtype=dtype)
        for i, file in enumerate(planes):
            with TiffFile(file) as tif:
                patch[i] = tif.series[0].asarray()[ys, xs]
        return patch

    return _Volume((len(files), y, x), dtype, read_stack)


def _zarr_reader(store: TensorStore) -> Callable[[Slices3], Array]:
    def read(region: Slices3) -> Array:
        return cast(Array, store[region].read().result())

    return read


def _bounds(options: TrainingOptions, shape: Index3) -> tuple[Index3, Index3]:
    axis = "zyx".index(options.split_axis)
    cut = shape[axis] - ceil(shape[axis] * options.val_fraction)
    train, val = list(shape), [0, 0, 0]
    train[axis] = val[axis] = cut
    if any(n < p for n, p in zip(train, options.patch_shape, strict=True)):
        raise ValueError(
            "patch shape does not fit the training split; reduce patch or val fraction"
        )
    return (train[0], train[1], train[2]), (val[0], val[1], val[2])


def _regions(start: Index3, stop: Index3, patch: Index3) -> Iterator[Slices3]:
    axes = (range(lo, hi, step) for lo, hi, step in zip(start, stop, patch, strict=True))
    for z, y, x in product(*axes):
        yield (
            slice(z, min(z + patch[0], stop[0])),
            slice(y, min(y + patch[1], stop[1])),
            slice(x, min(x + patch[2], stop[2])),
        )


def _batch(
    torch: Any,
    raw: _Volume,
    labels: _Volume,
    region: Slices3,
    options: TrainingOptions,
) -> tuple[Any, Any, Any] | None:
    ids = labels.read(region)
    known = (
        np.ones(ids.shape, dtype=np.bool_)
        if options.unknown_sentinel is None
        else (ids != options.unknown_sentinel)
    )
    if not known.any():
        return None
    if ids.dtype.kind == "i" and np.any(np.less(ids, 0), where=known):
        raise ValueError("label IDs must be nonnegative outside the unknown mask")
    target = np.greater(ids, 0)
    target &= known
    image = raw.read(region)
    values = np.asarray(image, dtype=np.float32, order="C")
    if image.dtype.kind == "u":
        dtype = cast(np.dtype[np.unsignedinteger[Any]], raw.dtype)
        values /= np.float32(np.iinfo(dtype).max)
    elif not np.all((values >= 0) & (values <= 1)):
        raise ValueError("floating-point raw intensities must be finite and in [0, 1]")
    if not values.flags.writeable:
        values = values.copy()
    return (
        torch.from_numpy(values[None, None]).to(options.device),
        torch.from_numpy(target[None, None]).to(options.device, dtype=torch.float32),
        torch.from_numpy(known[None, None]).to(options.device),
    )


def _masked_loss(torch: Any, logits: Any, target: Any, known: Any) -> Any:
    # Mask after the forward pass: unlabeled input still provides image context.
    logits = logits.float().masked_fill(~known, 0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = bce.masked_fill(~known, 0).sum() / known.sum()
    probability = logits.sigmoid().masked_fill(~known, 0)
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + 1 - dice


def _validate(
    torch: Any,
    model: Any,
    raw: _Volume,
    labels: _Volume,
    start: Index3,
    options: TrainingOptions,
    amp_dtype: Any,
) -> dict[str, int | float]:
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64, device=options.device)
    with torch.inference_mode():
        for region in _regions(start, raw.shape, options.patch_shape):
            if (batch := _batch(torch, raw, labels, region, options)) is None:
                continue
            image, expected, known = batch
            with torch.amp.autocast(options.device, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(image)
            pred = (logits >= 0) & known
            truth = expected.bool()
            counts += torch.stack(((pred & truth).sum(), pred.sum(), truth.sum(), known.sum()))
    intersection, predicted, foreground, supervised = counts.tolist()
    if not foreground:
        raise ValueError("validation split has no labeled foreground; change the split or labels")
    return {
        "dice": 2 * intersection / (predicted + foreground),
        "iou": intersection / (predicted + foreground - intersection),
        "supervised_voxels": supervised,
        "foreground_voxels": foreground,
    }


def train_organelle(
    raw_path: Path,
    labels_path: Path,
    output: Path,
    dataset: TrainingDataset,
    options: TrainingOptions,
) -> dict[str, Any]:
    """Train on random patches; atomically export the epoch with best held-out Dice."""
    try:
        torch = import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "organelle training requires a compatible PyTorch CPU or CUDA wheel"
        ) from exc
    if options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requires a CUDA-enabled PyTorch wheel and GPU")
    if output.exists():
        raise FileExistsError(f"training output already exists: {output}")
    raw, labels = _open_volume(raw_path), _open_volume(labels_path)
    if raw.shape != labels.shape:
        raise ValueError(f"raw and label shapes must match in ZYX: {raw.shape} != {labels.shape}")
    if raw.dtype.kind not in "uf" or labels.dtype.kind not in "biu":
        raise ValueError(
            "expected unsigned or normalized float raw data and integer or bool labels"
        )
    train_stop, val_start = _bounds(options, raw.shape)
    starts = np.subtract(train_stop, options.patch_shape) + 1
    rng = np.random.default_rng(options.seed)
    torch.manual_seed(options.seed)
    architecture = ResidualUNet3D(mode="organelle_continuous")
    model = build_torch_residual_unet3d(architecture).to(options.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    amp_dtype = None
    if options.device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    best: dict[str, Any] | None = None
    output.parent.mkdir(parents=True, exist_ok=True)
    # Seed both samplers and disable cuDNN algorithm benchmarking; this does not
    # force bitwise determinism for CUDA trilinear interpolation backward.
    with (
        TemporaryDirectory(dir=output.parent, prefix=".tmp-train-") as temporary,
        torch.backends.cudnn.flags(benchmark=False, deterministic=True),
    ):
        work = Path(temporary)
        weights = work / "model.pt"
        for epoch in range(1, options.epochs + 1):
            model.train()
            total_loss = torch.zeros((), device=options.device)
            steps = 0
            for _ in range(8 * options.steps_per_epoch):
                z, y, x = rng.integers(starts).tolist()
                dz, dy, dx = options.patch_shape
                region = (slice(z, z + dz), slice(y, y + dy), slice(x, x + dx))
                if (batch := _batch(torch, raw, labels, region, options)) is None:
                    continue
                image, target, known = batch
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    options.device, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    logits = model(image)
                loss = _masked_loss(torch, logits, target, known)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach()
                steps += 1
                if steps == options.steps_per_epoch:
                    break
            if steps != options.steps_per_epoch:
                raise ValueError("training split yielded too few supervised patches")
            mean_loss = total_loss.item() / steps
            if not isfinite(mean_loss):
                raise RuntimeError(f"nonfinite training loss at epoch {epoch}")
            metrics = _validate(torch, model, raw, labels, val_start, options, amp_dtype)
            _LOG.info(
                "epoch %d: loss %.5f, val Dice %.5f, IoU %.5f",
                epoch,
                mean_loss,
                metrics["dice"],
                metrics["iou"],
            )
            if best is None or metrics["dice"] > best["dice"]:
                torch.save(model.state_dict(), weights)
                best = {"epoch": epoch, **metrics}
        receipt = {
            "schema_version": 1,
            "producer_version": __version__,
            "torch_version": str(torch.__version__),
            "dataset": {
                **dataset.model_dump(),
                "shape_zyx": raw.shape,
                "raw_dtype": raw.dtype.name,
                "labels_dtype": labels.dtype.name,
            },
            "hyperparameters": {
                **options.model_dump(),
                "optimizer": "AdamW",
                "loss": "BCE+Dice",
                "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
            },
            "model_config": {**asdict(architecture), "organelle_kind": "logits"},
            "validation": {"origin_zyx": val_start, "probability_threshold": 0.5, "best": best},
            "model_blake3": file_fingerprint(weights)[0],
        }
        (work / "train-receipt.json").write_text(dumps(receipt, indent=2, sort_keys=True) + "\n")
        work.rename(output)
    return receipt
