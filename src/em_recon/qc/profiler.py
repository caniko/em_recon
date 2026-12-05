"""Wall-clock stage telemetry and host/device resource accounting."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from resource import RUSAGE_SELF, getrusage
from sys import modules, platform
from threading import Lock
from time import perf_counter, time
from types import TracebackType
from typing import Any, Literal, Self


@dataclass(slots=True)
class _Stage:
    lane: Literal["gpu", "cpu"]
    calls: int = 0
    elapsed: float = 0.0
    peak_rss_bytes: int = 0
    peak_vram_bytes: int | None = None


def _peak_rss() -> int:
    return int(getrusage(RUSAGE_SELF).ru_maxrss) * (1 if platform == "darwin" else 1024)


class StageProfiler:
    """Single-run profiler. Intersections use lane unions, not summed CPU-worker time.

    Peak RSS is the OS process high-water mark. VRAM is PyTorch's allocated
    high-water mark, not total device/RMM allocations. Allocators without
    peak counters report None.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._stages: dict[str, _Stage] = {}
        self._intervals: dict[str, list[tuple[float, float]]] = {"cpu": [], "gpu": []}
        self._start: float | None = None
        self._end: float | None = None
        self._clock_offset = 0.0
        self._voxels = 0
        self._pcie = 0
        self._affinity = 0
        self._dense_affinity_crossed = 0
        self._seam_affinity_payload = 0
        self._seam_affinity_pcie = 0
        self._continuous_crossed = 0
        self._device_peak: int | None = None
        self._host_peak = 0

    def __enter__(self) -> Self:
        self._start = perf_counter()
        self._clock_offset = self._start - time()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._end = perf_counter()
        self._host_peak = max(self._host_peak, _peak_rss())

    @contextmanager
    def stage(self, name: str, *, lane: Literal["gpu", "cpu"] = "cpu") -> Iterator[None]:
        start = perf_counter()
        torch: Any = modules.get("torch") if lane == "gpu" else None
        cuda = torch.cuda if torch is not None and torch.cuda.is_available() else None
        vram: int | None = 0 if cuda is None else None
        if cuda is not None:
            try:
                cuda.reset_peak_memory_stats()
            except (RuntimeError, NotImplementedError):
                cuda = None
        try:
            yield
        finally:
            end = perf_counter()
            if cuda is not None:
                try:
                    vram = int(cuda.max_memory_allocated())
                except (RuntimeError, NotImplementedError):
                    pass
            rss = _peak_rss()
            self._record_stage(name, lane, start, end, rss, vram)

    def _record_stage(
        self,
        name: str,
        lane: Literal["gpu", "cpu"],
        start: float,
        end: float,
        rss: int,
        vram: int | None,
    ) -> None:
        with self._lock:
            stage = self._stages.setdefault(name, _Stage(lane))
            stage.calls += 1
            stage.elapsed += end - start
            stage.peak_rss_bytes = max(stage.peak_rss_bytes, rss)
            if vram is not None:
                stage.peak_vram_bytes = max(stage.peak_vram_bytes or 0, vram)
            self._intervals[lane].append((start, end))

    def record_remote_stage(
        self,
        name: str,
        *,
        lane: Literal["gpu", "cpu"],
        start_utc_s: float,
        duration_s: float,
        peak_rss_bytes: int,
        peak_vram_bytes: int | None = 0,
    ) -> None:
        """Record a worker's monotonic duration using a synchronized wall-clock anchor."""
        start = start_utc_s + self._clock_offset
        self._record_stage(name, lane, start, start + duration_s, peak_rss_bytes, peak_vram_bytes)

    def record_work(
        self,
        *,
        voxels: int,
        pcie_bytes: int,
        affinity_bytes_in_vram: int,
        dense_affinity_bytes_crossed_pcie: int,
        seam_affinity_payload_bytes: int,
        seam_affinity_pcie_bytes: int,
        continuous_bytes_crossed_pcie: int,
        worker_peak_vram: int | None = None,
        worker_peak_rss: int = 0,
    ) -> None:
        with self._lock:
            self._voxels += voxels
            self._pcie += pcie_bytes
            self._affinity += affinity_bytes_in_vram
            self._dense_affinity_crossed += dense_affinity_bytes_crossed_pcie
            self._seam_affinity_payload += seam_affinity_payload_bytes
            self._seam_affinity_pcie += seam_affinity_pcie_bytes
            self._continuous_crossed += continuous_bytes_crossed_pcie
            if worker_peak_vram is not None:
                self._device_peak = max(self._device_peak or 0, worker_peak_vram)
            self._host_peak = max(self._host_peak, worker_peak_rss)

    @staticmethod
    def _union_time(intervals: list[tuple[float, float]]) -> float:
        total = end = 0.0
        for start, stop in sorted(intervals):
            total += max(0.0, stop - max(start, end))
            end = max(end, stop)
        return total

    def to_json_dict(self) -> dict[str, Any]:
        with self._lock:
            start = self._start if self._start is not None else perf_counter()
            end = self._end or perf_counter()
            wall = end - start
            gpu, cpu = (
                self._union_time(
                    [
                        (max(start, a), min(end, b))
                        for a, b in self._intervals[lane]
                        if a < end and b > start
                    ]
                )
                for lane in ("gpu", "cpu")
            )
            overlap = (
                min(1.0, max(0.0, (gpu + cpu - wall) / min(gpu, cpu))) if min(gpu, cpu) else 0.0
            )
            peaks = (s.peak_vram_bytes for s in self._stages.values() if s.lane == "gpu")
            peak_vram = max((peak for peak in peaks if peak is not None), default=self._device_peak)
            if self._device_peak is not None:
                peak_vram = max(peak_vram or 0, self._device_peak)
            elif peak_vram is None and not self._intervals["gpu"]:
                peak_vram = 0
            return {
                "wall_seconds": wall,
                "peak_rss_bytes": max(self._host_peak, _peak_rss()),
                "peak_vram_bytes": peak_vram,
                "voxels": self._voxels,
                "mvox_per_second": self._voxels / (1e6 * wall) if wall else 0.0,
                "pcie_bytes_transferred": self._pcie,
                "affinity_bytes_in_vram": self._affinity,
                "dense_affinity_bytes_crossed_pcie": self._dense_affinity_crossed,
                "seam_affinity_payload_bytes": self._seam_affinity_payload,
                "seam_affinity_pcie_bytes": self._seam_affinity_pcie,
                "continuous_bytes_crossed_pcie": self._continuous_crossed,
                "pcie_transfer_ratio": self._pcie / self._affinity if self._affinity else None,
                "overlap_efficiency": overlap,
                "stages": {
                    name: {
                        "lane": stage.lane,
                        "calls": stage.calls,
                        "wall_seconds": stage.elapsed,
                        "peak_rss_bytes": stage.peak_rss_bytes,
                        "peak_vram_bytes": stage.peak_vram_bytes,
                    }
                    for name, stage in self._stages.items()
                },
            }
