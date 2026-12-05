import sys
from io import BytesIO
from pathlib import Path
from resource import RLIMIT_NOFILE, getrlimit, setrlimit
from struct import unpack_from
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from em_recon.config import (
    AnisotropyConfig,
    HardwareConfig,
    Index3,
    IOConfig,
    Length3,
    PipelineConfig,
    SegmentationConfig,
)
from em_recon.io.store import VolumeStore
from em_recon.meshing.cpu_zmesh_lod import _base_meshes, _draco_object, _levels
from em_recon.meshing.mesh_types import TriangleMesh
from em_recon.orchestration.hybrid_runner import (
    ChunkCheckpointStore,
    CPUAgglomActor,
    HybridPipelineRunner,
    PipelineRelease,
)
from em_recon.postproc.cpu_agglom import (
    AgglomerationSolver,
    ChunkLocalOutput,
    SolverName,
    stitch_and_relabel_chunks,
)
from em_recon.postproc.gpu_local import LocalPostProcessor
from em_recon.qc.metrics import check_seam_continuity
from em_recon.qc.profiler import StageProfiler
from em_recon.segmentation.models import FloatArray, OutputMode


@pytest.mark.parametrize("method,error", [("reset", RuntimeError), ("read", NotImplementedError)])
def test_pluggable_allocator_without_peak_counters(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    error: type[Exception],
) -> None:
    reset = Mock(side_effect=error("CUDAPluggableAllocator") if method == "reset" else None)
    read = Mock(
        return_value=4096, side_effect=error("CUDAPluggableAllocator") if method == "read" else None
    )
    cuda = SimpleNamespace(
        is_available=lambda: True, reset_peak_memory_stats=reset, max_memory_allocated=read
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with StageProfiler() as profiler:
        with profiler.stage("inference", lane="gpu"), profiler.stage("checkpoint"):
            pass
        profiler.record_work(
            voxels=4,
            pcie_bytes=0,
            affinity_bytes_in_vram=0,
            dense_affinity_bytes_crossed_pcie=0,
            seam_affinity_payload_bytes=0,
            seam_affinity_pcie_bytes=0,
            continuous_bytes_crossed_pcie=0,
            worker_peak_vram=profiler.to_json_dict()["peak_vram_bytes"],
        )
    result = profiler.to_json_dict()
    assert result["stages"]["inference"]["peak_vram_bytes"] is None
    assert result["peak_vram_bytes"] is None
    assert result["voxels"] == 4


@pytest.mark.parametrize("native", [False, True])
def test_zmesh_padding_does_not_shift_world_coordinates(native: bool) -> None:
    spacing: Length3 = (40.0, 8.0, 4.0)
    offset: Index3 = (5, -3, 11)
    labels = np.zeros((5, 6, 7), np.uint64)
    labels[2, 2, 2] = 1
    grid_vertices = np.array(
        [
            (2, 2.5, 2.5),
            (3, 2.5, 2.5),
            (2.5, 2, 2.5),
            (2.5, 3, 2.5),
            (2.5, 2.5, 2),
            (2.5, 2.5, 3),
        ]
    )
    if native:
        zmesh = pytest.importorskip("zmesh")
    else:
        zmesh = ModuleType("zmesh")
        mesher = Mock()
        mesher.ids.return_value = [1]
        mesher.get.return_value = SimpleNamespace(
            vertices=(grid_vertices + 1) * spacing[::-1], faces=[[0, 2, 4]]
        )
        zmesh.Mesher = Mock(return_value=mesher)  # type: ignore[attr-defined]
    (mesh,) = _base_meshes(labels, spacing, offset, zmesh, 0)
    expected = (grid_vertices + offset[::-1]) * spacing[::-1]
    np.testing.assert_array_equal(np.unique(mesh.vertices_nm, axis=0), np.unique(expected, axis=0))


@pytest.mark.parametrize("name", ["mutex_watershed", "rag_hierarchical"])
@pytest.mark.parametrize("tie,expected", [(0.5, [1, 1, 1, 1]), (0.0, [1, 1, 2, 2])])
def test_affinity_tie_is_independent_of_chunk_boundary(
    name: SolverName, tie: float, expected: list[int]
) -> None:
    prediction = np.zeros((3, 1, 1, 4), dtype=np.float32)
    prediction[2, 0, 0] = [0, 1, tie, 1]
    processor = LocalPostProcessor((1, 1, 1), affinity_threshold=tie)
    solver = AgglomerationSolver(name, merge_threshold=tie, mutex_threshold=tie)
    for spans in ([(0, 4)], [(0, 2), (2, 4)]):
        parts = []
        for start, stop in spans:
            origin: Index3 = (0, 0, start)
            result = processor.process(
                prediction,
                chunk_origin_zyx=origin,
                core_slices=(slice(0, 1), slice(0, 1), slice(start, stop)),
            )
            parts.append(ChunkLocalOutput(origin, result.local_labels, result.seam_packet))
        np.testing.assert_array_equal(
            stitch_and_relabel_chunks(parts, solver=solver).global_labels,
            np.array(expected).reshape(1, 1, 4),
        )


def _tube(start: float, end: float, y: float, *, closed: bool = False) -> TriangleMesh:
    vertices = np.array(
        [(x, y + a, b) for x in (start, end) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    )
    faces = []
    for j in range(4):
        k = (j + 1) % 4
        faces.extend([(j, k, k + 4), (j, k + 4, j + 4)])
    if closed:
        faces.extend([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)])
    return TriangleMesh(1, vertices, np.array(faces, dtype=np.uint32))


@pytest.mark.parametrize("one_mesh_per_side", [False, True])
def test_seam_qc_checks_cracked_rim_beside_exact_crossing(one_mesh_per_side: bool) -> None:
    lower, upper = _tube(-1, 0, 0), _tube(0, 1, 0)
    cracked_lower, cracked_upper = _tube(-1, -0.1, 10), _tube(0.1, 1, 10)
    if one_mesh_per_side:
        meshes = [
            TriangleMesh(
                1,
                np.vstack((a.vertices_nm, b.vertices_nm)),
                np.vstack((a.faces, b.faces + len(a.vertices_nm))),
            )
            for a, b in [(lower, cracked_lower), (upper, cracked_upper)]
        ]
    else:
        meshes = [lower, upper, cracked_lower, cracked_upper]
    result = check_seam_continuity(meshes, [(0, 0.0)], 0.01)
    assert not result.passed and not result.inconclusive
    assert result.max_seam_gap_nm == pytest.approx(0.2)
    assert result.unmatched_boundary_vertices == 8


def test_seam_qc_closed_boxes_cannot_prove_continuity() -> None:
    result = check_seam_continuity(
        [_tube(-1, 0, 0, closed=True), _tube(0, 1, 0, closed=True)], [(0, 0.0)], 0.01
    )
    assert not result.passed and result.inconclusive
    assert result.max_seam_gap_nm is None


def _neck(extent: int) -> TriangleMesh:
    vertices = []
    for z, xlo, xhi in [
        (0, 0, extent),
        (8, 0, extent),
        (16, 28, 36),
        (32, 28, 36),
        (40, 0, extent),
        (48, 0, extent),
    ]:
        vertices.extend([(xlo, 0, z), (xhi, 0, z), (xhi, 8, z), (xlo, 8, z)])
    faces = [(0, 2, 1), (0, 3, 2), (20, 21, 22), (20, 22, 23)]
    for j in range(5):
        for k in range(4):
            a, b = 4 * j + k, 4 * j + (k + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    return TriangleMesh(1, np.array(vertices, dtype=np.float64), np.array(faces, dtype=np.uint32))


@pytest.mark.parametrize("native", [False, True])
def test_quantization_rejects_unrepresentable_base_and_stops_before_collapsed_lod(
    native: bool,
) -> None:
    if native:
        draco = pytest.importorskip("DracoPy")
    else:
        draco = ModuleType("DracoPy")
        draco.encode = Mock(return_value=b"encoded-fragment")  # type: ignore[attr-defined]
    out = BytesIO(bytes(16))
    out.seek(16)
    wide = _neck(1048576)
    assert wide.validate_manifold()
    with pytest.raises(ValueError, match="quantization collapses base mesh for label 1"):
        _draco_object(out, _levels(wide, 1, 0.5, None), draco)
    assert out.tell() == 16

    base = _neck(524288)
    offset, _, counts = _draco_object(out, (base, base), draco)
    assert counts == (len(base.faces),)
    payload = out.getvalue()
    assert unpack_from("<I", payload, 16 + offset + 24) == (1,)
    if native:
        decoded = draco.decode(payload[16 : 16 + offset])
        mesh = TriangleMesh(1, decoded.points.astype(np.float64), decoded.faces.astype(np.uint32))
        assert len(mesh.faces) == len(base.faces) and mesh.validate_manifold()
    else:
        assert payload[16 : 16 + offset] == b"encoded-fragment"


@pytest.mark.parametrize(
    "mode,product", [("neurite_aff_lsd", "segmentation"), ("organelle_continuous", "continuous")]
)
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_retry_checks_published_product_not_only_receipts(
    tmp_path: Path,
    mode: OutputMode,
    product: str,
    damage: str,
) -> None:
    config = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=(1, 1, 1)),
        io=IOConfig(sharded=False, chunk_shape=(1, 1, 4)),
        hardware=HardwareConfig(device="cpu"),
        segmentation=SegmentationConfig(
            model_window_shape=(1, 1, 4), halo_zyx=(1, 1, 1), mode=mode
        ),
    )
    source = VolumeStore.create(
        tmp_path / "raw", (1, 1, 4), np.uint8, resolution_nm=(1, 1, 1), io=config.io
    )
    source.write_region((0, 0, 0), np.array([[[160, 180, 160, 180]]], np.uint8))

    def predictor(batch: FloatArray) -> FloatArray:
        return np.ones((1, 13 if mode == "neurite_aff_lsd" else 1, *batch.shape[-3:]), np.float32)

    runner = HybridPipelineRunner(
        config, predictor_factory=lambda: predictor, model_revision="audit"
    )
    checkpoint = ChunkCheckpointStore(tmp_path / "checkpoints")
    release = PipelineRelease("sample", "r1", "CC0-1.0")
    out = tmp_path / "out"
    first = runner.run(source, out, checkpoint, release, export_geometry=False)
    assert (
        runner.run(source, out, checkpoint, release, export_geometry=False, finalize=True).manifest
        == first.manifest
    )
    volume = out / product
    if damage == "missing":
        volume.rename(tmp_path / "saved-product")
    else:
        metadata = volume / "zarr.json"
        data = metadata.read_bytes()
        metadata.write_bytes(bytes([data[0] ^ 1]) + data[1:])  # Same byte count, different BLAKE3.
    with pytest.raises(ValueError, match="published product.*(missing|does not match)"):
        runner.run(source, out, checkpoint, release, export_geometry=False, finalize=True)


def test_finalization_fits_fd_limit_smaller_than_chunk_count(tmp_path: Path) -> None:
    shape: Index3 = (1, 1, 2)
    config = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=(1, 1, 1)),
        io=IOConfig(sharded=False, chunk_shape=shape),
    )
    checkpoints = ChunkCheckpointStore(tmp_path / "checkpoints")
    prediction = np.zeros((3, *shape), np.float32)
    prediction[2, 0, 0, 1] = 1
    processor = LocalPostProcessor((1, 1, 1))
    chunks = []
    for x in range(0, 144, 2):
        origin: Index3 = (0, 0, x)
        result = processor.process(prediction, chunk_origin_zyx=origin)
        checkpoints.save(ChunkLocalOutput(origin, result.local_labels, result.seam_packet))
        chunks.append((origin, shape))
    soft, hard = getrlimit(RLIMIT_NOFILE)
    output = tmp_path / "segmentation"
    try:
        setrlimit(RLIMIT_NOFILE, (40 if soft < 0 else min(40, soft), hard))
        CPUAgglomActor(checkpoints.path).agglomerate(
            chunks, (1, 1, 144), config, output, PipelineRelease("sample", "r1", "CC0-1.0")
        )
    finally:
        setrlimit(RLIMIT_NOFILE, (soft, hard))
    volume = VolumeStore.open(output)
    np.testing.assert_array_equal(
        volume.read_region((0, 0, 0), volume.shape).ravel(),
        np.repeat(np.arange(1, 73, dtype=np.uint64), 2),
    )
