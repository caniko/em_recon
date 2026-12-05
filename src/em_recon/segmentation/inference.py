"""Sliding-window inference with resident float32 Hann accumulation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from sys import modules
from time import perf_counter
from typing import Any, Literal, cast

import numpy as np

from em_recon.config import Index3
from em_recon.io.store import Array, Slices3, VolumeStore
from em_recon.segmentation.models import FloatArray, OutputMode, PredictorProtocol, ResidualUNet3D


def hann_window_3d(tile_shape: Index3, halo_zyx: Index3) -> FloatArray:
    """Separable raised-cosine tapers across the halos, with a flat core."""
    axes = []
    for n, halo in zip(tile_shape, halo_zyx):
        if n < 1 or halo < 0:
            raise ValueError("positive tile lengths and nonnegative halos required")
        i = np.arange(n)
        distance = np.minimum(i, n - 1 - i)
        phase = np.minimum((distance + 1) / (min(halo, n // 2) + 1), 1)
        axes.append(np.square(np.sin(phase * (np.pi / 2))).astype(np.float32))
    z, y, x = axes
    weights = z[:, None, None] * y[None, :, None] * x[None, None, :]
    np.maximum(weights, np.finfo(np.float32).eps, out=weights)
    return weights


@dataclass(frozen=True, slots=True)
class InferenceTelemetry:
    tile_count: int
    voxels_processed: int
    amp_dtype: str | None
    device: str
    elapsed_s: float
    affinity_tensor_bytes: int
    upload_bytes: int


@dataclass(frozen=True, slots=True)
class InferenceResult:
    prediction: Any  # float32 CZYX NumPy array or PyTorch CUDA tensor
    mode: OutputMode
    affinity_offsets: tuple[Index3, ...]
    telemetry: InferenceTelemetry

    @property
    def affinities(self) -> Any | None:
        return self.prediction[: len(self.affinity_offsets)] if self.affinity_offsets else None

    @property
    def lsds(self) -> Any | None:
        return self.prediction[len(self.affinity_offsets) :] if self.affinity_offsets else None

    @property
    def organelle_continuous(self) -> Any | None:
        return self.prediction if self.mode == "organelle_continuous" else None


def _starts(n: int, tile: int, halo: int, origin: int, volume_length: int) -> list[int]:
    stride = max(1, tile - 2 * halo)
    last = volume_length - tile
    starts = list(range((-origin) % stride, min(n - tile, last - origin) + 1, stride))
    # Only the true volume boundary can introduce an off-grid window.
    if 0 <= last - origin <= n - tile and last % stride:
        starts.append(last - origin)
    return starts


@dataclass(frozen=True, slots=True)
class SlidingWindowInferer:
    config: ResidualUNet3D
    tile_shape: Index3
    halo_zyx: Index3
    device: Literal["auto", "cpu", "cuda"] = "auto"
    tile_origin_zyx: Index3 = (0, 0, 0)
    volume_shape_zyx: Index3 | None = None
    cuda_device_index: int | None = None

    def _volume_shape(self, shape: Index3) -> Index3:
        z, y, x = self.tile_origin_zyx
        return self.volume_shape_zyx or (z + shape[0], y + shape[1], x + shape[2])

    def __post_init__(self) -> None:
        if any(
            t < 1 or not 0 <= h < t for t, h in zip(self.tile_shape, self.halo_zyx, strict=True)
        ):
            raise ValueError("window widths must be positive and larger than their tapers")

    def _tiles(
        self,
        volume: Array | VolumeStore,
        shape: Index3,
        tile: Index3,
        *,
        resident: bool = False,
    ) -> Iterator[tuple[Slices3, Any]]:
        starts = [
            _starts(n, t, h, origin, limit)
            for n, t, h, origin, limit in zip(
                shape,
                tile,
                self.halo_zyx,
                self.tile_origin_zyx,
                self._volume_shape(shape),
                strict=True,
            )
        ]
        for z, y, x in product(*starts):
            dz, dy, dx = tile
            region = (slice(z, z + dz), slice(y, y + dy), slice(x, x + dx))
            if isinstance(volume, VolumeStore):
                values = volume.read_region((z, y, x), tile)
            else:
                values = volume[region] if volume.ndim == 3 else volume[(slice(None), *region)]
            if resident:
                yield region, (values[None, None] if values.ndim == 3 else values[None])
                continue
            # Float inputs are already normalized; unsigned storage uses its full scale.
            batch = np.asarray(values, dtype=np.float32, order="C")
            if values.dtype.kind == "u":
                unsigned_dtype = cast(np.dtype[np.unsignedinteger[Any]], values.dtype)
                batch /= np.float32(np.iinfo(unsigned_dtype).max)
            if batch.ndim == 3:
                batch = batch[None]
            yield region, batch[None]

    def __call__(self, volume: Array | VolumeStore, predictor: Any) -> InferenceResult:
        start = perf_counter()
        full_shape = volume.array_shape if isinstance(volume, VolumeStore) else volume.shape
        if len(full_shape) not in (3, 4) or any(n < 1 for n in full_shape):
            raise ValueError("volume must be nonempty ZYX or CZYX")
        channels = full_shape[0] if len(full_shape) == 4 else 1
        if channels != self.config.in_channels:
            raise ValueError(f"expected {self.config.in_channels} input channels, got {channels}")
        shape = (full_shape[-3], full_shape[-2], full_shape[-1])
        tile = tuple(
            min(n, t) for n, t in zip(self._volume_shape(shape), self.tile_shape, strict=True)
        )
        tile_zyx = (tile[0], tile[1], tile[2])
        weight = hann_window_3d(tile_zyx, self.halo_zyx)
        torch: Any = modules.get("torch")
        is_torch = torch is not None and isinstance(predictor, torch.nn.Module)
        cuda = is_torch and self.device != "cpu" and torch.cuda.is_available()
        if self.device == "cuda" and not cuda:
            raise RuntimeError("CUDA inference requires a PyTorch model and CUDA runtime")
        dtype = None
        upload_bytes = 0
        resident = hasattr(volume, "__cuda_array_interface__")
        if resident and not cuda:
            volume = cast(Any, volume).get()
            resident = False
        if cuda:
            index = self.cuda_device_index
            device = torch.device("cuda", torch.cuda.current_device() if index is None else index)
            if resident:
                # Import the whole tile once. Each window is a view of one
                # resident float32 tensor, with no intermediate host buffer.
                tensor = torch.from_dlpack(volume)
                if tensor.device != device:
                    raise ValueError(f"GDS tile is on {tensor.device}, but inference uses {device}")
                normalized = tensor.to(dtype=torch.float32)
                if cast(Any, volume).dtype.kind == "u":
                    normalized.div_(int(np.iinfo(cast(Any, volume).dtype).max))
                output, count, dtype = self._cuda(
                    torch,
                    predictor,
                    device,
                    shape,
                    weight,
                    self._tiles(normalized, shape, tile_zyx, resident=True),
                    resident=True,
                )
            else:
                output, count, dtype = self._cuda(
                    torch, predictor, device, shape, weight, self._tiles(volume, shape, tile_zyx)
                )
                upload_bytes = count * channels * weight.nbytes
            upload_bytes += weight.nbytes
        else:
            if is_torch:
                model = predictor.to("cpu").eval()

                def predict(batch: FloatArray) -> FloatArray:
                    with torch.inference_mode():
                        return model(torch.from_numpy(batch)).float().numpy()
            else:
                predict = predictor
            output, count = self._cpu(predict, shape, weight, self._tiles(volume, shape, tile_zyx))
        affinity_offsets = self.config.affinity_offsets
        voxels = shape[0] * shape[1] * shape[2]
        return InferenceResult(
            output,
            self.config.mode,
            affinity_offsets,
            InferenceTelemetry(
                count,
                count * weight.size,
                dtype,
                str(output.device) if cuda else "cpu",
                perf_counter() - start,
                len(affinity_offsets) * voxels * 4,
                upload_bytes,
            ),
        )

    def _cpu(
        self,
        predict: PredictorProtocol,
        shape: Index3,
        weight: FloatArray,
        tiles: Iterator[tuple[Slices3, FloatArray]],
    ) -> tuple[FloatArray, int]:
        numerator = np.zeros((self.config.out_channels, *shape), dtype=np.float32)
        denominator = np.zeros(shape, dtype=np.float32)
        count = 0
        for count, (region, batch) in enumerate(tiles, 1):
            predicted = predict(batch)[0]
            self._check_output(predicted, weight.shape)
            numerator[(slice(None), *region)] += predicted * weight
            denominator[region] += weight
        # A clipped halo can contain fringe voxels outside every complete window.
        # The runner includes enough halo that no core voxel or seam is in this fringe.
        np.maximum(denominator, np.finfo(np.float32).eps, out=denominator)
        np.divide(numerator, denominator, out=numerator)
        return numerator, count

    def _check_output(self, prediction: Any, tile_shape: tuple[int, ...]) -> None:
        expected = (self.config.out_channels, *tile_shape)
        if prediction.shape != expected:
            raise ValueError(f"predictor returned {prediction.shape}, expected {expected}")

    def _cuda(
        self,
        torch: Any,
        predictor: Any,
        device: Any,
        shape: Index3,
        host_weight: FloatArray,
        tiles: Iterator[tuple[Slices3, Any]],
        *,
        resident: bool = False,
    ) -> tuple[Any, int, str]:
        model = predictor.to(device).eval()
        bf16 = torch.cuda.get_device_capability(device)[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float16
        main_stream = torch.cuda.current_stream(device)
        h2d_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.Stream(device=device)
        weight = torch.from_numpy(host_weight).to(device)
        numerator = torch.zeros(
            (self.config.out_channels, *shape), device=device, dtype=torch.float32
        )
        denominator = torch.zeros(shape, device=device, dtype=torch.float32)
        batch_shape = (1, self.config.in_channels, *host_weight.shape)
        pinned = (
            []
            if resident
            else [torch.empty(batch_shape, dtype=torch.float32, pin_memory=True) for _ in range(2)]
        )
        buffers = (
            []
            if resident
            else [torch.empty(batch_shape, device=device, dtype=torch.float32) for _ in range(2)]
        )
        uploaded = [] if resident else [torch.cuda.Event() for _ in range(2)]
        computed = [] if resident else [torch.cuda.Event() for _ in range(2)]
        compute_stream.wait_stream(main_stream)
        h2d_stream.wait_stream(main_stream)
        for tensor in (weight, numerator, denominator):
            tensor.record_stream(compute_stream)
        for tensor in buffers:
            tensor.record_stream(h2d_stream)
            tensor.record_stream(compute_stream)
        count = 0
        with torch.inference_mode():
            for count, (region, batch) in enumerate(tiles, 1):
                if not resident:
                    slot = (count - 1) % 2
                    if count > 2:
                        uploaded[slot].synchronize()  # CPU can now reuse the pinned slot.
                        h2d_stream.wait_event(computed[slot])
                    pinned[slot].copy_(torch.from_numpy(batch))
                    with torch.cuda.stream(h2d_stream):
                        buffers[slot].copy_(pinned[slot], non_blocking=True)
                        uploaded[slot].record()
                    compute_stream.wait_event(uploaded[slot])
                    batch = buffers[slot]
                with torch.cuda.stream(compute_stream):
                    with torch.amp.autocast(device_type="cuda", dtype=dtype):
                        predicted = model(batch)[0]
                    self._check_output(predicted, host_weight.shape)
                    numerator[(slice(None), *region)].addcmul_(predicted.float(), weight)
                    denominator[region].add_(weight)
                    if not resident:
                        computed[slot].record()
        main_stream.wait_stream(compute_stream)
        numerator.div_(denominator.clamp_min_(np.finfo(np.float32).eps))
        main_stream.synchronize()
        return numerator, count, "bfloat16" if bf16 else "float16"
