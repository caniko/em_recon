"""Local TensorStore volumes with zero-based, volume-relative ZYX indexing."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias, TypeVar

import numpy as np
import tensorstore as ts
from numpy.typing import DTypeLike, NDArray

from em_recon import __version__
from em_recon.config import AnisotropyConfig, Index3, IOConfig, Length3, StorageFormat
from em_recon.io.manifest import ReleaseManifest, Visibility, _directory_fingerprint

Array: TypeAlias = NDArray[np.generic]
Slices3: TypeAlias = tuple[slice, slice, slice]
PadMode: TypeAlias = Literal["reflect", "symmetric", "edge", "constant", "wrap"]
Chunk: TypeAlias = tuple[Index3, Index3]
T = TypeVar("T")


def array_module(data: Any) -> Any:
    return import_module("cupy") if hasattr(data, "__cuda_array_interface__") else np


def _spatial(items: Sequence[T]) -> tuple[T, T, T]:
    z, y, x = items[-3:]
    return z, y, x


def _file_store(path: Path) -> dict[str, str]:
    return {"driver": "file", "path": f"{path}/"}


def _ome_metadata(spatial: AnisotropyConfig, has_channels: bool) -> dict[str, Any]:
    axes = [{"name": axis, "type": "space", "unit": "nanometer"} for axis in "zyx"]
    scale = list(spatial.voxel_resolution_nm)
    translation = list(spatial.physical_size_nm(spatial.voxel_offset))
    if has_channels:
        axes.insert(0, {"name": "c", "type": "channel"})
        scale.insert(0, 1.0)
        translation.insert(0, 0.0)
    return {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "axes": axes,
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": scale},
                                    {"type": "translation", "translation": translation},
                                ],
                            }
                        ],
                    }
                ],
            }
        },
    }


def _zarr_spec(path: Path, shape: tuple[int, ...], dtype: str, io: IOConfig) -> dict[str, Any]:
    prefix = shape[:1] if len(shape) == 4 else ()
    codecs: list[dict[str, Any]] = [{"name": "bytes", "configuration": {"endian": "little"}}]
    if io.codec == "zstd":
        codecs.append({"name": "zstd", "configuration": {"level": io.zstd_level}})
    elif io.codec == "gzip":
        codecs.append({"name": "gzip", "configuration": {"level": 6}})
    grid_shape = prefix + io.chunk_shape
    if io.sharded:
        codecs = [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": grid_shape,
                    "codecs": codecs,
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"},
                    ],
                    "index_location": "end",
                },
            }
        ]
        grid_shape = prefix + io.shard_shape
    return {
        "driver": "zarr3",
        "kvstore": _file_store(path),
        "metadata": {
            "shape": shape,
            "data_type": dtype,
            "codecs": codecs,
            "dimension_names": list("czyx" if prefix else "zyx"),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": grid_shape}},
        },
    }


def _open_ome(root: Path) -> tuple[Path, AnisotropyConfig, tuple[str, ...]]:
    with (root / "zarr.json").open(encoding="utf-8") as source:
        ome = json.load(source)["attributes"]["ome"]
    if ome["version"] != "0.5":
        raise ValueError("only OME-NGFF 0.5 volumes are supported")
    (multiscale,) = ome["multiscales"]
    axes = tuple(axis["name"] for axis in multiscale["axes"])
    if axes not in (tuple("zyx"), tuple("czyx")) or any(
        axis.get("unit") != "nanometer" for axis in multiscale["axes"][-3:]
    ):
        raise ValueError("expected ZYX or CZYX axes with nanometer spatial units")
    dataset = multiscale["datasets"][0]
    path = (root / dataset["path"]).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("OME array path must be inside the dataset")
    length = len(axes)
    scale = [1.0] * length
    origin = [0.0] * length
    # Dataset transforms are applied first, followed by any group transforms.
    for transforms in (
        dataset["coordinateTransformations"],
        multiscale.get("coordinateTransformations", []),
    ):
        for transform in transforms:
            if transform["type"] == "scale":
                values = transform["scale"]
                scale = [a * b for a, b in zip(scale, values, strict=True)]
                origin = [a * b for a, b in zip(origin, values, strict=True)]
            elif transform["type"] == "translation":
                origin = [a + b for a, b in zip(origin, transform["translation"], strict=True)]
            else:
                raise ValueError("expected only scale and translation transforms")
    spatial = AnisotropyConfig(voxel_resolution_nm=_spatial(scale))
    offsets = [
        translation / spacing
        for translation, spacing in zip(origin[-3:], spatial.voxel_resolution_nm, strict=True)
    ]
    if any(not np.isclose(value, round(value), rtol=0, atol=1e-8) for value in offsets):
        raise ValueError("OME translation does not correspond to an integer voxel offset")
    spatial = AnisotropyConfig(
        voxel_resolution_nm=spatial.voxel_resolution_nm,
        voxel_offset=_spatial([round(value) for value in offsets]),
    )
    return path, spatial, axes


@dataclass(frozen=True, slots=True)
class TileBatch:
    data: Array
    core_origin: Index3
    core_shape: Index3
    halo_zyx: Index3
    valid_slices: Slices3
    is_pinned: bool = False

    @property
    def core_slices(self) -> Slices3:
        return _spatial([slice(h, h + n) for h, n in zip(self.halo_zyx, self.core_shape)])


class VolumeStore:
    """The public array order is ZYX (one channel) or CZYX (channel axis present).

    Spatial region origins start at (0, 0, 0), independent of the physical voxel
    offset. `shape` is spatial only; `array_shape` includes channels if present.
    """

    def __init__(
        self,
        root: Path,
        array_path: Path,
        storage_format: StorageFormat,
        array: ts.TensorStore,
        spatial: AnisotropyConfig,
    ) -> None:
        self.path = root
        self._array_path = array_path
        self.format = storage_format
        self._array = array
        self.resolution_nm = spatial.voxel_resolution_nm
        self.voxel_offset = spatial.voxel_offset
        self.array_shape: tuple[int, ...] = array.shape
        self.shape = _spatial(self.array_shape)
        self.dtype: np.dtype[np.generic] = array.dtype.numpy_dtype
        self._channel_prefix = (slice(None),) if array.ndim == 4 else ()

    @classmethod
    def create(
        cls,
        path: str | Path,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        *,
        resolution_nm: Length3,
        voxel_offset: Index3 = (0, 0, 0),
        io: IOConfig | None = None,
        layer_type: Literal["image", "segmentation"] = "image",
    ) -> Self:
        """Create a local volume. Shape is ZYX or CZYX; Precomputed uses raw encoding."""
        io = io or IOConfig()
        if len(shape) not in (3, 4) or any(n <= 0 for n in shape):
            raise ValueError("shape must be positive ZYX or CZYX")
        if io.format == "precomputed" and len(shape) == 4 and shape[0] == 1:
            raise ValueError("single-channel Precomputed volumes use ZYX shape")
        root = Path(path).resolve()
        spatial = AnisotropyConfig(voxel_resolution_nm=resolution_nm, voxel_offset=voxel_offset)
        dtype_name = np.dtype(dtype).name
        if io.format == "zarr3":
            if (root / "zarr.json").exists() or (root / "info").exists():
                raise FileExistsError(root)
            array_path = root / "0"
            spec = _zarr_spec(array_path, shape, dtype_name, io)
            array = ts.open(spec, create=True).result()
            with (root / "zarr.json").open("x", encoding="utf-8") as target:
                json.dump(_ome_metadata(spatial, len(shape) == 4), target)
        else:
            if (root / "zarr.json").exists() or (root / "info").exists():
                raise FileExistsError(root)
            array_path = root
            spec = {
                "driver": "neuroglancer_precomputed",
                "kvstore": _file_store(root),
                "multiscale_metadata": {
                    "type": layer_type,
                    "data_type": dtype_name,
                    "num_channels": shape[0] if len(shape) == 4 else 1,
                },
                "scale_metadata": {
                    "size": _spatial(shape)[::-1],
                    "resolution": spatial.voxel_resolution_nm[::-1],
                    "voxel_offset": spatial.voxel_offset[::-1],
                    "chunk_size": io.chunk_shape[::-1],
                    "encoding": "raw",
                },
            }
            array = cls._precomputed_view(ts.open(spec, create=True).result())
        return cls(root, array_path, io.format, array, spatial)

    @classmethod
    def open(cls, path: str | Path, *, format: StorageFormat | None = None) -> Self:
        """Open an OME-Zarr or Precomputed volume, autodetecting when unspecified."""
        root = Path(path).resolve()
        if format is None:
            if (root / "zarr.json").is_file():
                format = "zarr3"
            elif (root / "info").is_file():
                format = "precomputed"
            else:
                raise FileNotFoundError(f"no zarr.json or Precomputed info in {root}")
        if format == "zarr3":
            array_path, spatial, axes = _open_ome(root)
            array = ts.open({"driver": "zarr3", "kvstore": _file_store(array_path)}).result()
            if array.domain.labels != axes:
                raise ValueError("Zarr dimension_names must match OME axes")
        else:
            array_path = root
            with (root / "info").open(encoding="utf-8") as source:
                scale = json.load(source)["scales"][0]
            spatial = AnisotropyConfig(
                voxel_resolution_nm=tuple(reversed(scale["resolution"])),
                voxel_offset=tuple(reversed(scale.get("voxel_offset", [0, 0, 0]))),
            )
            array = cls._precomputed_view(
                ts.open(
                    {
                        "driver": "neuroglancer_precomputed",
                        "kvstore": _file_store(root),
                        "scale_index": 0,
                    }
                ).result()
            )
        return cls(root, array_path, format, array, spatial)

    @staticmethod
    def _precomputed_view(array: ts.TensorStore) -> ts.TensorStore:
        array = array[ts.d[:].translate_to[0]].T  # XYZC -> CZYX
        return array[0] if array.shape[0] == 1 else array

    def _region(self, origin: Index3, shape: Index3) -> Slices3:
        if (
            len(origin) != 3
            or len(shape) != 3
            or any(
                start < 0 or n <= 0 or start + n > limit
                for start, n, limit in zip(origin, shape, self.shape)
            )
        ):
            raise ValueError(f"region {origin=} {shape=} is outside volume shape {self.shape}")
        return _spatial([slice(start, start + n) for start, n in zip(origin, shape)])

    def _read(self, index: tuple[slice, ...]) -> Array:
        return self._array[index].read().result()

    def _write(self, index: tuple[slice, ...], data: Array) -> None:
        self._array[index].write(data).result()

    def read_region(self, origin_zyx: Index3, shape_zyx: Index3) -> Array:
        return self._read(self._channel_prefix + self._region(origin_zyx, shape_zyx))

    def read_channel(self, channel: int, origin_zyx: Index3, shape_zyx: Index3) -> Array:
        """Read a scalar ZYX region without loading other channels."""
        region = self._region(origin_zyx, shape_zyx)
        if not 0 <= channel < (self.array_shape[0] if self._channel_prefix else 1):
            raise ValueError(f"channel {channel} is outside volume shape {self.array_shape}")
        if not self._channel_prefix:
            return self._read(region)
        return self._array[(channel, *region)].read().result()

    def write_region(self, origin_zyx: Index3, data: Array) -> None:
        if data.ndim != len(self.array_shape) or data.shape[:-3] != self.array_shape[:-3]:
            raise ValueError(f"data axes/channels do not match volume shape {self.array_shape}")
        self._write(self._channel_prefix + self._region(origin_zyx, _spatial(data.shape)), data)

    def read_halo_tile(
        self,
        core_origin: Index3,
        core_shape: Index3,
        halo_zyx: Index3,
        pad_mode: PadMode | Literal["clip"] = "reflect",
    ) -> TileBatch:
        """Pad at true volume boundaries, or clip the halo with `pad_mode="clip"`."""
        self._region(core_origin, core_shape)
        if len(halo_zyx) != 3 or any(h < 0 for h in halo_zyx):
            raise ValueError("halo must contain three nonnegative widths")
        if pad_mode not in ("reflect", "symmetric", "edge", "constant", "wrap", "clip"):
            raise ValueError(f"unsupported pad mode: {pad_mode}")
        if pad_mode == "clip":
            origin = _spatial([max(0, o - h) for o, h in zip(core_origin, halo_zyx)])
            shape = _spatial(
                [
                    min(limit, o + n + h) - first
                    for o, n, h, first, limit in zip(
                        core_origin, core_shape, halo_zyx, origin, self.shape
                    )
                ]
            )
            left_halo = _spatial([o - first for o, first in zip(core_origin, origin)])
            valid_window = _spatial([slice(0, n) for n in shape])
            return TileBatch(
                self.read_region(origin, shape), core_origin, core_shape, left_halo, valid_window
            )
        start: list[int] = []
        sizes: list[int] = []
        valid: list[slice] = []
        pads: list[tuple[int, int]] = []
        indices: list[NDArray[np.intp] | None] = []
        for o, n, h, limit in zip(core_origin, core_shape, halo_zyx, self.shape):
            low, high = o - h, o + n + h
            first, last = max(0, low), min(limit, high)
            left, right = first - low, high - last
            valid.append(slice(left, left + last - first))
            pads.append((left, right))
            index = None
            if (left or right) and pad_mode != "constant":
                index = np.arange(low, high, dtype=np.intp)
                if pad_mode == "edge" or limit == 1:
                    np.clip(index, 0, limit - 1, out=index)
                elif pad_mode == "wrap":
                    index %= limit
                else:
                    edge = limit if pad_mode == "symmetric" else limit - 1
                    index %= 2 * edge
                    index = np.minimum(index, 2 * edge - (limit == edge) - index)
                first, last = int(index.min()), int(index.max()) + 1
                index -= first
            start.append(first)
            sizes.append(last - first)
            indices.append(index)
        data = self.read_region(_spatial(start), _spatial(sizes))
        xp = array_module(data)
        if pad_mode == "constant" and any(left or right for left, right in pads):
            data = xp.pad(data, [(0, 0)] * len(self._channel_prefix) + pads)
        else:
            for axis, index in enumerate(indices, start=len(self._channel_prefix)):
                if index is not None:
                    data = xp.take(data, xp.asarray(index), axis=axis)
        return TileBatch(data, core_origin, core_shape, halo_zyx, _spatial(valid))

    def iter_chunk_grid(self, chunk_shape: Index3) -> Iterator[Chunk]:
        """Yield volume-relative (origin, shape) pairs, clipping edge chunks."""
        if len(chunk_shape) != 3 or any(n <= 0 for n in chunk_shape):
            raise ValueError("chunk shape must contain three positive widths")
        for origin in product(*(range(0, n, c) for n, c in zip(self.shape, chunk_shape))):
            yield (
                _spatial(origin),
                _spatial([min(c, n - o) for o, c, n in zip(origin, chunk_shape, self.shape)]),
            )

    def build_release_manifest(
        self,
        *,
        dataset_id: str,
        layer_name: str,
        revision: str,
        license: str,
        visibility: Visibility,
        layer_uri: str | None = None,
        io: IOConfig | None = None,
        producer_version: str = __version__,
    ) -> ReleaseManifest:
        digest, size = _directory_fingerprint(self.path)
        return ReleaseManifest(
            dataset_id=dataset_id,
            layer_name=layer_name,
            layer_uri=layer_uri or self.path.as_uri(),
            upstream_platform=io.release_platform if io else "boss_db",
            revision=revision,
            storage_format=self.format,
            voxel_resolution_nm=self.resolution_nm,
            voxel_offset=self.voxel_offset,
            volume_shape=self.shape,
            dtype=self.dtype.name,
            total_bytes=size,
            blake3_hex=digest,
            license=license,
            visibility=visibility,
            producer_version=producer_version,
            created_at_utc=datetime.now(UTC),
        )
