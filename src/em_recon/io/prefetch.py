"""Bounded CPU prefetch, with optional CUDA-pinned NumPy tiles."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from queue import Queue
from threading import Condition
from types import TracebackType
from typing import Literal, Self

import numpy as np

from em_recon.config import Index3
from em_recon.io.store import Array, Chunk, PadMode, TileBatch, VolumeStore, array_module


def _cuda_pinner() -> Callable[[Array], Array] | None:
    try:
        import torch

        if torch.version.cuda is None or not torch.cuda.is_available():
            return None
    except (ImportError, OSError, RuntimeError):
        return None

    def pin(array: Array) -> Array:
        return torch.from_numpy(array).pin_memory().numpy()

    return pin


class PinnedPrefetcher(Iterator[TileBatch]):
    """Single-use context manager yielding tiles in completion order.

    By default a yielded tile no longer counts against the limit. Set
    `hold_slots=True` to keep each slot until downstream calls `release()`.
    """

    def __init__(
        self,
        store: VolumeStore,
        chunks: Iterable[Chunk],
        halo_zyx: Index3,
        *,
        max_in_flight: int = 8,
        num_workers: int = 2,
        pin_memory: bool = True,
        pad_mode: PadMode | Literal["clip"] = "reflect",
        hold_slots: bool = False,
    ) -> None:
        if max_in_flight <= 0 or num_workers <= 0:
            raise ValueError("max_in_flight and num_workers must be positive")
        self._store = store
        self._chunks = iter(chunks)
        self._halo = halo_zyx
        self._pad_mode = pad_mode
        self._pin_memory = pin_memory
        self._pin: Callable[[Array], Array] | None = None
        self._workers = min(num_workers, max_in_flight)
        self._remaining = 0
        self._slots = max_in_flight
        self._hold_slots = hold_slots
        self._held_slots = 0
        self._condition = Condition()
        self._queue: Queue[TileBatch] = Queue(maxsize=max_in_flight)
        self._pool: ThreadPoolExecutor | None = None
        self._error: BaseException | None = None
        self._closed = False

    def __enter__(self) -> Self:
        if self._pool is not None or self._closed:
            raise RuntimeError("prefetcher is single-use")
        self._pin = _cuda_pinner() if self._pin_memory else None
        self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="em-prefetch")
        with self._condition:
            self._remaining = self._workers
        for _ in range(self._workers):
            self._pool.submit(self._worker)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        with self._condition:
            while not self._queue.empty():
                self._queue.get_nowait()
            self._chunks = iter(())
            self._error = None

    def __next__(self) -> TileBatch:
        if self._pool is None and not self._closed:
            raise RuntimeError("enter the prefetcher context before iterating")
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._closed
                    or self._error is not None
                    or not self._queue.empty()
                    or self._remaining == 0
                )
            )
            if self._closed:
                raise StopIteration
            if self._error is not None:
                raise self._error
            if self._queue.empty():
                raise StopIteration
            tile = self._queue.get_nowait()
            if self._hold_slots:
                self._held_slots += 1
            else:
                self._slots += 1
                self._condition.notify()
        return tile

    def release(self) -> None:
        """Return one slot after downstream processing of a yielded tile."""
        with self._condition:
            if not self._held_slots:
                raise RuntimeError("no yielded prefetch slot to release")
            self._held_slots -= 1
            self._slots += 1
            self._condition.notify()

    def _worker(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or self._error is not None or self._slots > 0
                    )
                    if self._closed or self._error is not None:
                        return
                    chunk = next(self._chunks, None)
                    if chunk is None:
                        return
                    self._slots -= 1
                tile = self._store.read_halo_tile(*chunk, self._halo, pad_mode=self._pad_mode)
                xp = array_module(tile.data)
                data = xp.ascontiguousarray(tile.data)
                if xp is not np:
                    # Hand a completed device buffer to the consumer thread.
                    xp.cuda.get_current_stream().synchronize()
                elif self._pin is not None:
                    if not data.flags.writeable:
                        data = data.copy()
                    data = self._pin(data)
                    tile = replace(tile, data=data, is_pinned=True)
                if not tile.is_pinned and data is not tile.data:
                    tile = replace(tile, data=data)
                with self._condition:
                    if self._closed or self._error is not None:
                        return
                    self._queue.put_nowait(tile)
                    self._condition.notify_all()
                del tile, data  # Keep no worker references to a tile after publishing it.
        except BaseException as exc:
            with self._condition:
                if self._error is None and not self._closed:
                    self._error = exc
        finally:
            with self._condition:
                self._remaining -= 1
                self._condition.notify_all()
