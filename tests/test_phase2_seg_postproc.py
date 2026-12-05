from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray
from synthetic_em import SyntheticEMPhantom, generate_synthetic_em_phantom

from em_recon.config import HardwareConfig, Index3
from em_recon.postproc import (
    LocalPostProcessor,
    SeamNeighbor,
    gpu_local,
    init_unified_gpu_allocator,
    torch_to_cupy_zero_copy,
)
from em_recon.segmentation import (
    AnalyticalEMPredictor,
    DefectMasker,
    ResidualUNet3D,
    SlidingWindowInferer,
    build_torch_residual_unet3d,
    hann_window_3d,
)
from em_recon.segmentation.models import SHORT_RANGE_OFFSETS, FloatArray, OutputMode, edge_slices

RESOLUTION = (40.0, 4.0, 4.0)


@pytest.fixture(scope="module")
def phantom() -> SyntheticEMPhantom:
    return generate_synthetic_em_phantom((24, 64, 64), RESOLUTION)


def test_hann_symmetry_and_overlap_reconstructs_voxels() -> None:
    tile, halo = (8, 11, 12), (2, 3, 4)
    window = hann_window_3d(tile, halo)
    assert window.min() >= np.finfo(np.float32).eps
    np.testing.assert_array_equal(window, window[::-1, :, :])
    np.testing.assert_array_equal(window, window[:, ::-1, :])
    np.testing.assert_array_equal(window, window[:, :, ::-1])
    assert window[0, 5, 6] < window[4, 5, 6] == 1
    raw = np.random.default_rng(42).standard_normal((11, 23, 24), dtype=np.float32)
    model = ResidualUNet3D(mode="organelle_continuous")

    def identity(batch: FloatArray) -> FloatArray:
        return batch

    result = SlidingWindowInferer(model, tile, halo)(raw, identity)
    np.testing.assert_allclose(result.prediction[0], raw, rtol=2e-6)
    assert result.telemetry.tile_count > 1


@pytest.mark.parametrize("mode", ["neurite_aff_lsd", "organelle_continuous"])
def test_anisotropic_sliding_inference(phantom: SyntheticEMPhantom, mode: OutputMode) -> None:
    model = ResidualUNet3D(mode=mode, organelle_channels=2, long_range_offsets=((0, 0, 4),))
    predictor = AnalyticalEMPredictor(model)
    result = SlidingWindowInferer(model, (16, 40, 40), (3, 8, 8))(phantom.raw_em, predictor)
    raw = phantom.raw_em.astype(np.float32) / np.float32(255)
    expected = predictor(raw[None, None])[0]
    assert result.prediction.shape[1:] == raw.shape
    telemetry = result.telemetry
    assert telemetry.tile_count == 8
    assert telemetry.voxels_processed == 8 * 16 * 40 * 40
    assert telemetry.device == "cpu"
    assert telemetry.amp_dtype is None
    if mode == "neurite_aff_lsd":
        affinities, lsds = result.affinities, result.lsds
        assert affinities is not None and lsds is not None
        assert affinities.shape == (4, *raw.shape)
        assert telemetry.affinity_tensor_bytes == affinities.nbytes
        # All contributing tiles contain both endpoints in this overlap interior.
        interior = (slice(None), slice(10, 14), slice(28, 32), slice(28, 32))
        np.testing.assert_allclose(affinities[interior], expected[:4][interior], rtol=2e-6)
        np.testing.assert_allclose(lsds, expected[4:], rtol=2e-6)
        assert result.organelle_continuous is None
    else:
        assert result.affinities is None
        assert telemetry.affinity_tensor_bytes == 0
        continuous = result.organelle_continuous
        assert continuous is not None
        np.testing.assert_allclose(continuous, expected, rtol=2e-6)
        local = LocalPostProcessor(RESOLUTION)(result)
        np.testing.assert_array_equal(local.organelle_continuous, result.organelle_continuous)


def test_torch_model_handles_odd_anisotropic_and_isotropic_tiles() -> None:
    torch = pytest.importorskip("torch")
    raw = np.random.default_rng(0).random((5, 9, 11), dtype=np.float32)
    cases: tuple[tuple[OutputMode, tuple[Index3, ...], int], ...] = (
        ("neurite_aff_lsd", ((1, 2, 2), (1, 2, 2)), 14),
        ("organelle_continuous", ((2, 2, 2), (2, 2, 2)), 2),
    )
    for mode, strides, channels in cases:
        config = ResidualUNet3D(
            mode=mode,
            strides=strides,
            features=(2, 4, 4),
            organelle_channels=2,
            long_range_offsets=((0, -3, 0),),
        )
        model = build_torch_residual_unet3d(config)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(-2)
        result = SlidingWindowInferer(config, (5, 9, 11), (0, 0, 0), device="cpu")(raw, model)
        assert result.prediction.shape == (channels, *raw.shape)
        np.testing.assert_allclose(result.prediction, 1 / (1 + np.exp(2)) if channels == 14 else -2)


def test_defects_mask_both_endpoints_without_damaging_other_neurites(
    phantom: SyntheticEMPhantom,
) -> None:
    raw = phantom.raw_em.copy()
    raw[0] = 0
    raw[-1] = 255
    raw[-2] = 155
    defects = DefectMasker.detect_defects(raw)
    assert np.all(defects[0]) and np.all(defects[-2:])
    assert np.all(defects[phantom.defect_mask])
    assert np.count_nonzero(defects[1:-2]) < 2 * np.count_nonzero(phantom.defect_mask)
    offsets = (*SHORT_RANGE_OFFSETS, (0, 0, 4))
    affinities = np.concatenate((phantom.affinities, np.ones_like(phantom.affinities[:1])))
    original = affinities.copy()
    masked = DefectMasker.apply_defect_mask_to_affinities(affinities, defects, offsets)
    for i, offset in enumerate(offsets):
        src, dst = edge_slices((24, 64, 64), offset)
        touches = defects[src] | defects[dst]
        assert np.all(masked[i][src][touches] == 0)
        np.testing.assert_array_equal(masked[i][src][~touches], original[i][src][~touches])
    result = LocalPostProcessor(RESOLUTION).process(
        masked, affinity_offsets=offsets, defect_mask=defects
    )
    assert not result.local_labels[defects].any()
    assert result.local_labels[phantom.spine_info.shaft_voxel] != 0


@pytest.mark.parametrize("missing", ["torch", "cuda", "cupy", "rmm"])
def test_allocator_falls_back_when_gpu_unavailable(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    def load(name: str) -> SimpleNamespace:
        if name == missing:
            raise ModuleNotFoundError(name)
        return SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: missing != "cuda",
                is_initialized=lambda: False,
                device_count=lambda: 1,
                runtime=SimpleNamespace(getDevice=lambda: 0),
            )
        )

    monkeypatch.setattr(gpu_local, "import_module", load)
    monkeypatch.setattr(gpu_local, "_RMM_INIT_STATE", None)
    status = init_unified_gpu_allocator(HardwareConfig())
    assert status.backend == "cpu_fallback"
    assert status.reason is not None and missing in status.reason.lower()


@pytest.mark.parametrize("failure", [False, True])
def test_allocator_initializes_once_after_pytorch_accepts_binding(
    monkeypatch: pytest.MonkeyPatch,
    failure: bool,
) -> None:
    torch_allocator, cupy_allocator, previous = object(), object(), object()
    reinitialize, cupy_bind = Mock(), Mock()
    cupy_device = Mock(return_value=0)
    torch_initialized = False

    def lazy_current_device() -> int:
        nonlocal torch_initialized
        torch_initialized = True
        return 0

    def swap_torch_allocator(alloc: object) -> None:
        if torch_initialized:
            raise RuntimeError("Can't swap an already initialized allocator")
        if failure:
            raise RuntimeError("PyTorch allocator already in use")

    torch_bind = Mock(side_effect=swap_torch_allocator)
    libraries = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: torch_initialized,
                memory=SimpleNamespace(change_current_allocator=torch_bind),
                current_device=lazy_current_device,
                device_count=lambda: 2,
            )
        ),
        "cupy": SimpleNamespace(
            cuda=SimpleNamespace(
                set_allocator=cupy_bind,
                get_allocator=lambda: previous,
                runtime=SimpleNamespace(getDevice=cupy_device),
            )
        ),
        "rmm": SimpleNamespace(reinitialize=reinitialize),
        "rmm.allocators.torch": SimpleNamespace(rmm_torch_allocator=torch_allocator),
        "rmm.allocators.cupy": SimpleNamespace(rmm_cupy_allocator=cupy_allocator),
    }
    monkeypatch.setattr(gpu_local, "import_module", libraries.__getitem__)
    monkeypatch.setattr(gpu_local, "_RMM_INIT_STATE", None)
    config = HardwareConfig(rmm_initial_pool_size_mb=32)
    if failure:
        status = init_unified_gpu_allocator(config)
        assert status.backend == "cpu_fallback"
        assert status.reason is not None and "already in use" in status.reason
        reinitialize.assert_not_called()
        cupy_bind.assert_called_with(previous)
        return
    status = init_unified_gpu_allocator(config)
    assert status.backend == "rmm"
    assert not torch_initialized
    assert init_unified_gpu_allocator(config) is status
    with pytest.raises(RuntimeError, match="different CUDA device or pool"):
        init_unified_gpu_allocator(HardwareConfig(rmm_initial_pool_size_mb=64))
    cupy_device.return_value = 1
    with pytest.raises(RuntimeError, match="different CUDA device or pool"):
        init_unified_gpu_allocator(config)
    reinitialize.assert_called_once_with(
        pool_allocator=True, initial_pool_size=32 * 1024**2, devices=[0]
    )
    torch_bind.assert_called_once_with(torch_allocator)
    cupy_bind.assert_called_once_with(cupy_allocator)


def test_dlpack_handoff_uses_detached_cuda_tensor_without_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detached, view = object(), object()
    from_dlpack = Mock(return_value=view)
    device = Mock(side_effect=lambda _: nullcontext())
    cupy = SimpleNamespace(from_dlpack=from_dlpack, cuda=SimpleNamespace(Device=device))
    monkeypatch.setattr(gpu_local, "import_module", {"cupy": cupy}.__getitem__)
    tensor = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        detach=Mock(return_value=detached),
        device=SimpleNamespace(index=1),
    )
    assert torch_to_cupy_zero_copy(tensor) is view
    device.assert_called_once_with(1)
    from_dlpack.assert_called_once_with(detached)
    tensor.is_contiguous = lambda: False
    with pytest.raises(ValueError, match="contiguous CUDA"):
        torch_to_cupy_zero_copy(tensor)
    from_dlpack.assert_called_once()


def _affinities(labels: NDArray[np.uint32]) -> FloatArray:
    z, y, x = labels.shape
    affinities = np.zeros((3, z, y, x), dtype=np.float32)
    for i, offset in enumerate(SHORT_RANGE_OFFSETS):
        src, dst = edge_slices((z, y, x), offset)
        affinities[i][src] = (labels[src] != 0) & (labels[src] == labels[dst])
    return affinities


def test_anisotropic_dust_filter_preserves_spine_neck(phantom: SyntheticEMPhantom) -> None:
    affinities = phantom.affinities.copy()
    affinities[2, 0, 2, 3] = 1  # Two connected voxels, exactly 1280 nm³.
    affinities[2, 0, 5, 3:5] = 1  # Three voxels, exactly 1920 nm³.
    result = LocalPostProcessor(RESOLUTION, min_physical_volume_nm3=1920).process(affinities)
    labels = result.local_labels
    assert result.dust_removed == 1
    assert not labels[0, 2, 2:4].any()
    assert labels[0, 5, 2] == labels[0, 5, 4] != 0
    spine = phantom.spine_info
    parent = labels[spine.shaft_voxel]
    assert labels[spine.head_voxel] == parent != 0
    z, y, x = spine.neck_coordinates.T
    assert np.all(labels[z, y, x] == parent)
    assert result.num_supervoxels == np.count_nonzero(np.unique(labels))


def test_bounded_cavities_preserve_invaginations_and_large_or_ambiguous_holes() -> None:
    source = np.zeros((9, 15, 17), dtype=np.uint32)
    source[1:-1, 1:-1, 1:-1] = 1
    source[3, 4, 4] = 0  # Section-confined hole, exactly one voxel.
    source[3:5, 5, 6] = 0  # Enclosed 3D hole, exactly two voxels.
    source[3:6, 8, 8] = 0  # Too large even though enclosed.
    source[:5, 10, 10] = 0  # Open invagination with a closed XY outline.
    source[1, 12, 12] = 0  # Small but open to exterior through Z.
    source[3, 8, 4] = 0  # Defect-masked even though otherwise fillable.
    source[3, 10, 4] = 0
    source[3:5, 10, 5] = 2  # A second owner touches the cavity.
    defect = np.zeros_like(source, dtype=np.bool_)
    defect[3, 8, 4] = True
    result = LocalPostProcessor(RESOLUTION, max_cavity_volume_nm3=1280).process(
        _affinities(source),
        defect_mask=defect,
    )
    labels = result.local_labels
    owner = labels[2, 3, 3]
    assert owner != 0 and labels[3, 4, 4] == owner
    assert np.all(labels[3:5, 5, 6] == owner)
    assert result.cavities_filled == 2
    for region in (
        labels[3:6, 8, 8],
        labels[:5, 10, 10],
        labels[1, 12, 12],
        labels[3, 8, 4],
        labels[3, 10, 4],
    ):
        assert not np.any(region)
    assert owner != labels[3, 10, 5] != 0


def test_single_section_cavity_uses_xy_exterior() -> None:
    source = np.ones((1, 7, 7), dtype=np.uint32)
    source[0, 3, 3] = 0
    source[0, 0:2, 1] = 0
    result = LocalPostProcessor(RESOLUTION, max_cavity_volume_nm3=1280).process(_affinities(source))
    assert result.cavities_filled == 1
    assert result.local_labels[0, 3, 3] != 0
    assert not result.local_labels[0, 0:2, 1].any()


def test_organelle_sdf_is_preserved_and_instances_are_optional(phantom: SyntheticEMPhantom) -> None:
    sdf = phantom.organelle_sdf[None]
    result = LocalPostProcessor(RESOLUTION).process(sdf, mode="organelle_continuous")
    assert result.organelle_continuous is not None
    assert result.organelle_continuous.dtype == np.float32
    np.testing.assert_array_equal(result.organelle_continuous, sdf)
    np.testing.assert_array_equal(result.local_labels != 0, sdf[0] < 0)
    assert result.num_supervoxels > 0
    disabled = LocalPostProcessor(RESOLUTION, extract_organelle_instances=False).process(
        sdf, mode="organelle_continuous"
    )
    assert disabled.num_supervoxels == 0 and not disabled.local_labels.any()
    np.testing.assert_array_equal(disabled.organelle_continuous, sdf)


def test_seam_packet_only_exports_compact_positive_samples() -> None:
    affinities = np.zeros((3, 1, 3, 4), dtype=np.float32)
    affinities[2, 0, :, 3] = [0.8, 0.3, 0.9]
    result = LocalPostProcessor(RESOLUTION).process(
        affinities,
        core_slices=(slice(0, 1), slice(0, 3), slice(0, 3)),
    )
    packet = result.seam_packet
    assert (result.local_labels[0, :, -1] != 0).tolist() == [True, False, True]
    assert len(set(result.local_labels[0, (0, 2), -1])) == 2
    assert packet.faces["x_max"].cross_boundary
    np.testing.assert_array_equal(
        packet.faces["x_max"].outgoing_samples, affinities[2, 0, (0, 2), 3]
    )
    assert all(
        face.outgoing_samples is None for name, face in packet.faces.items() if name != "x_max"
    )
    assert result.telemetry.seam_packet_bytes == packet.nbytes
    assert result.telemetry.seam_affinity_payload_bytes == 8
    assert result.telemetry.seam_affinity_pcie_bytes == 0
    assert result.telemetry.dense_affinity_bytes_crossed_pcie == 0
    assert result.telemetry.pcie_bytes_transferred == 0  # CPU execution.


def test_seam_halo_connections_do_not_merge_core_components() -> None:
    affinities = np.zeros((3, 1, 2, 2), dtype=np.float32)
    affinities[2, 0, :, 1] = 1  # Both core voxels touch the right halo.
    affinities[1, 0, 1, 1] = 1  # Only the halo voxels connect along Y.
    result = LocalPostProcessor(RESOLUTION).process(
        affinities,
        core_slices=(slice(0, 1), slice(0, 2), slice(0, 1)),
    )
    assert result.local_labels.ravel().tolist() == [1, 2]


def test_positive_seam_uses_actual_crossing_samples_when_neighbor_is_available() -> None:
    affinities = _affinities(np.ones((3, 4, 5), dtype=np.uint32))
    neighbor = np.repeat(np.array([[7], [9], [9]], dtype=np.uint32), 4, axis=1)
    outgoing = np.array(
        [[0.2, 0.4, 0.6, 0.8], [0.25, 0.25, 0.25, 0.25], [0.75, 0.75, 0.75, 0.75]], dtype=np.float32
    )
    result = LocalPostProcessor(RESOLUTION).process(
        affinities,
        seam_neighbors={"x_max": SeamNeighbor(neighbor, outgoing)},
    )
    face = result.seam_packet.faces["x_max"]
    assert face.cross_boundary
    np.testing.assert_array_equal(face.label_pairs, [[1, 7], [1, 9]])
    np.testing.assert_allclose(face.mean_affinity, [0.5, 0.5])
    np.testing.assert_allclose(face.quantile_affinity, [0.35, 0.25])
