"""Optional GPUDirect backend for local Zarr v3 volumes."""

from __future__ import annotations

from json import loads
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Self

from numpy.typing import DTypeLike

from em_recon.config import Index3, IOConfig, Length3, StorageFormat
from em_recon.io.store import Array, VolumeStore

_zarr_setup_lock = Lock()


def _bind_prototype(prototype: Any, cupy: Any, index: int) -> Any:
    # Zarr allocates in its event-loop thread, and KvikIO allocates and reads
    # in an additional executor. Binding only the caller doesn't reach either.
    def bind() -> None:
        cupy.cuda.Device(index).use()

    class DeviceBuffer(prototype.buffer):
        def __init__(self, array: Any) -> None:
            bind()
            super().__init__(array)

        @classmethod
        def create_zero_length(cls) -> Any:
            bind()
            return super().create_zero_length()

        @classmethod
        def from_array_like(cls, array_like: Any) -> Any:
            bind()
            return super().from_array_like(array_like)

        @classmethod
        def from_bytes(cls, bytes_like: Any) -> Any:
            bind()
            return super().from_bytes(bytes_like)

    class DeviceNDBuffer(prototype.nd_buffer):
        def __init__(self, array: Any) -> None:
            bind()
            super().__init__(array)

        @classmethod
        def create(cls, *args: Any, **kwargs: Any) -> Any:
            bind()
            return super().create(*args, **kwargs)

        @classmethod
        def empty(cls, *args: Any, **kwargs: Any) -> Any:
            bind()
            return super().empty(*args, **kwargs)

        @classmethod
        def from_numpy_array(cls, array_like: Any) -> Any:
            bind()
            return super().from_numpy_array(array_like)

        def __setitem__(self, key: Any, value: Any) -> None:
            bind()
            super().__setitem__(key, value)

    return type(prototype)(buffer=DeviceBuffer, nd_buffer=DeviceNDBuffer)


class KvikIOStore(VolumeStore):
    """Prefer device-resident KvikIO reads; fall back to TensorStore on read failure."""

    backend: Literal["kvikio", "tensorstore_fallback"] = "tensorstore_fallback"
    fallback_reason: str | None = None
    _gds_array: Any = None
    _prototype: Any = None
    _cupy: Any = None
    _cuda_device_index: int | None = None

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
        store = super().create(
            path,
            shape,
            dtype,
            resolution_nm=resolution_nm,
            voxel_offset=voxel_offset,
            io=io,
            layer_type=layer_type,
        )
        store._configure(io)
        return store

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        format: StorageFormat | None = None,
        io: IOConfig | None = None,
        cuda_device_index: int | None = None,
    ) -> Self:
        store = super().open(path, format=format)
        store._cuda_device_index = cuda_device_index
        store._configure(io)
        return store

    def _configure(self, io: IOConfig | None) -> None:
        if io is None or not io.use_gds:
            self.fallback_reason = "GDS disabled (io.use_gds is false)"
            return
        if self.format != "zarr3":
            self.fallback_reason = "GDS requires a Zarr v3 volume"
            return
        # Only the raw bytes codec is verified to keep the data path on device.
        # This also rejects nested/sharding codecs unless verified end to end.
        codecs = loads((self._array_path / "zarr.json").read_text())["codecs"]
        unsupported = [codec["name"] for codec in codecs if codec["name"] != "bytes"]
        if unsupported:
            self.fallback_reason = (
                f"Zarr host-only or unverified GPU codecs: {', '.join(unsupported)}; "
                "using TensorStore"
            )
            return
        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() == 0:
                self.fallback_reason = "CUDA device unavailable"
                return
            if self._cuda_device_index is None:
                self._cuda_device_index = cupy.cuda.runtime.getDevice()
            cupy.cuda.Device(self._cuda_device_index).use()

            import zarr
            from kvikio.defaults import is_compat_mode_preferred
            from kvikio.zarr import GDSStore
            from zarr.core.buffer import default_buffer_prototype

            if is_compat_mode_preferred():
                self.fallback_reason = "KvikIO reports GPUDirect Storage unavailable (compat mode)"
                return
            # Zarr's settings are process-wide. Capture the GPU prototype once and pass
            # it explicitly rather than leaving GPU mode enabled for unrelated arrays.
            with _zarr_setup_lock, zarr.config.enable_gpu():
                prototype = _bind_prototype(
                    default_buffer_prototype(), cupy, self._cuda_device_index
                )
                gds = zarr.open_array(store=GDSStore(root=self._array_path), mode="r+")
        except (ImportError, OSError, RuntimeError, AttributeError, NotImplementedError) as exc:
            self.fallback_reason = f"GDS unavailable: {type(exc).__name__}: {exc}"
            return
        self._gds_array = gds
        self._prototype = prototype
        self._cupy = cupy
        self.backend = "kvikio"

    def _read(self, index: tuple[slice, ...]) -> Array:
        gds = self._gds_array
        if gds is None:
            return super()._read(index)
        # CuPy's selected CUDA device is thread-local, including in prefetch workers.
        if self._cuda_device_index is not None:
            self._cupy.cuda.Device(self._cuda_device_index).use()
        try:
            return gds.get_basic_selection(index, prototype=self._prototype)
        except (OSError, RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
            self.fallback_reason = f"GDS read failed: {type(exc).__name__}: {exc}"
            self._gds_array = None
            self.backend = "tensorstore_fallback"
            return super()._read(index)

    def _write(self, index: tuple[slice, ...], data: Array) -> None:
        if self._gds_array is None:
            super()._write(index, data)
            return
        self._gds_array.set_basic_selection(
            index,
            self._cupy.asarray(data),
            prototype=self._prototype,
        )
