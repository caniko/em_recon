"""Run with `.venv/bin/python tests/benchmark_throughput.py` or pytest."""

from json import dumps
from pathlib import Path
from typing import Any

from synthetic_em import generate_synthetic_em_phantom

from em_recon.config import AnisotropyConfig, HardwareConfig, IOConfig, PipelineConfig
from em_recon.io.store import VolumeStore
from em_recon.orchestration.hybrid_runner import benchmark_pipeline


def run_throughput(directory: Path | None = None) -> dict[str, Any]:
    config = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=(40, 4, 4)),
        io=IOConfig(sharded=False, chunk_shape=(12, 32, 32), pin_memory=False),
        hardware=HardwareConfig(device="cpu", max_in_flight_chunks=2),
    )
    if directory is None:
        return benchmark_pipeline(config)
    phantom = generate_synthetic_em_phantom((24, 64, 64))
    source = VolumeStore.create(
        directory / "phantom",
        phantom.raw_em.shape,
        phantom.raw_em.dtype,
        io=config.io,
        resolution_nm=config.anisotropy.voxel_resolution_nm,
    )
    source.write_region((0, 0, 0), phantom.raw_em)
    return benchmark_pipeline(config, source, directory=directory)


def test_benchmark_smoke(tmp_path: Path) -> None:
    stats = run_throughput(tmp_path)
    assert stats["voxels"] == 24 * 64 * 64 and stats["chunks_processed"] == 8
    assert stats["mvox_per_second"] > 0 and stats["peak_rss_bytes"] > 0
    assert (
        stats["dense_affinity_bytes_crossed_pcie"]
        == stats["peak_vram_bytes"]
        == stats["pcie_bytes_transferred"]
        == 0
    )
    assert stats["pcie_transfer_ratio"] is None and 0 <= stats["overlap_efficiency"] <= 1


if __name__ == "__main__":
    print(dumps(run_throughput(), indent=2, sort_keys=True))
