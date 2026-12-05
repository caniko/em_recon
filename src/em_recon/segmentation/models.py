"""Anisotropic 3D U-Net and a deterministic NumPy reference predictor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

from em_recon.config import Index3
from em_recon.io.store import Slices3

OutputMode: TypeAlias = Literal["neurite_aff_lsd", "organelle_continuous"]
FloatArray: TypeAlias = NDArray[np.float32]
SHORT_RANGE_OFFSETS: tuple[Index3, ...] = ((-1, 0, 0), (0, -1, 0), (0, 0, -1))


def edge_slices(shape: Index3, offset: Index3) -> tuple[Slices3, Slices3]:
    """Matching source and endpoint spans for edges stored at their source voxel."""
    sources, targets = [], []
    for n, d in zip(shape, offset):
        sources.append(slice(min(n, max(-d, 0)), max(0, n - max(d, 0))))
        targets.append(slice(min(n, max(d, 0)), max(0, n - max(-d, 0))))
    return (sources[0], sources[1], sources[2]), (targets[0], targets[1], targets[2])


@dataclass(frozen=True, slots=True)
class ResidualUNet3D:
    mode: OutputMode = "neurite_aff_lsd"
    strides: tuple[Index3, ...] = ((1, 2, 2), (1, 2, 2), (2, 2, 2))
    features: tuple[int, ...] = (16, 32, 64, 128)
    in_channels: int = 1
    organelle_channels: int = 1
    long_range_offsets: tuple[Index3, ...] = ()

    def __post_init__(self) -> None:
        if len(self.features) != len(self.strides) + 1 or min(self.features) < 1:
            raise ValueError("features must supply a positive width for each encoder level")
        if any(len(s) != 3 or min(s) < 1 for s in self.strides):
            raise ValueError("strides must be positive ZYX triples")
        if min(self.in_channels, self.organelle_channels) < 1:
            raise ValueError("channel counts must be positive")
        if any(len(s) != 3 or not any(s) for s in self.long_range_offsets):
            raise ValueError("long-range offsets must be nonzero ZYX triples")

    @property
    def out_channels(self) -> int:
        if self.mode == "organelle_continuous":
            return self.organelle_channels
        return len(self.affinity_offsets) + 10

    @property
    def affinity_offsets(self) -> tuple[Index3, ...]:
        if self.mode == "neurite_aff_lsd":
            return SHORT_RANGE_OFFSETS + self.long_range_offsets
        return ()


class PredictorProtocol(Protocol):
    """Map float32 NCZYX input to NCZYX output of the same spatial shape."""

    def __call__(self, batch: FloatArray) -> FloatArray: ...


@dataclass(frozen=True, slots=True)
class AnalyticalEMPredictor:
    """CPU reference, not a trained model. Expects EM intensities scaled to [0, 1]."""

    config: ResidualUNet3D

    def __call__(self, batch: FloatArray) -> FloatArray:
        img = batch[:, 0]
        if self.config.mode == "organelle_continuous":
            centers = np.linspace(0.5, 0.75, self.config.out_channels, dtype=np.float32)
            return img[:, None] - centers[None, :, None, None, None]

        shape = (img.shape[1], img.shape[2], img.shape[3])
        out = np.zeros((img.shape[0], self.config.out_channels, *shape), dtype=np.float32)
        offsets = self.config.affinity_offsets
        for i, offset in enumerate(offsets):
            source, endpoint = edge_slices(shape, offset)
            delta = img[(slice(None), *source)] - img[(slice(None), *endpoint)]
            out[(slice(None), i, *source)] = np.exp(-8 * np.abs(delta))
        # Bounded deterministic channels for exercising LSD transport and blending.
        for i in range(10):
            np.power(img, i + 1, out=out[:, len(offsets) + i])
        return out


def build_torch_residual_unet3d(config: ResidualUNet3D) -> Any:
    """Return an nn.Module without making PyTorch a CPU-package dependency."""
    import torch
    from torch import nn

    class ResidualBlock(nn.Module):
        def __init__(self, inputs: int, width: int) -> None:
            super().__init__()
            self.convs = nn.Sequential(
                nn.Conv3d(inputs, width, 3, padding=1, bias=False),
                nn.GroupNorm(1, width),
                nn.SiLU(),
                nn.Conv3d(width, width, 3, padding=1, bias=False),
                nn.GroupNorm(1, width),
            )
            self.skip = nn.Identity() if inputs == width else nn.Conv3d(inputs, width, 1)

        def forward(self, x: Any) -> Any:
            return nn.functional.silu(self.convs(x) + self.skip(x))

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            widths = config.features
            self.encoder = nn.ModuleList(
                ResidualBlock(a, b) for a, b in zip((config.in_channels, *widths), widths)
            )
            self.pool = nn.ModuleList(nn.MaxPool3d(s, ceil_mode=True) for s in config.strides)
            self.decoder = nn.ModuleList(
                ResidualBlock(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1])
            )
            self.head = nn.Conv3d(widths[0], config.out_channels, 1)

        def forward(self, x: Any) -> Any:
            skips: list[Any] = []
            for level, pool in enumerate(self.pool):
                x = self.encoder[level](x)
                skips.append(x)
                x = pool(x)
            x = self.encoder[-1](x)
            for block, skip in zip(self.decoder, reversed(skips)):
                x = nn.functional.interpolate(
                    x, size=skip.shape[-3:], mode="trilinear", align_corners=False
                )
                x = block(torch.cat((x, skip), dim=1))
            x = self.head(x)
            return x.sigmoid() if config.mode == "neurite_aff_lsd" else x

    return Network()
