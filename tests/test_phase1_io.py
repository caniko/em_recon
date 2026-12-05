import json
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from threading import Event, Lock, local
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from blake3 import blake3
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy import ndimage
from synthetic_em import SyntheticEMPhantom, generate_synthetic_em_phantom
from typer.testing import CliRunner

from em_recon.config import Index3, IOConfig, PipelineConfig
from em_recon.io import (
    KvikIOStore,
    PinnedPrefetcher,
    ReleaseManifest,
    TileBatch,
    VolumeStore,
    compute_directory_blake3,
)
from em_recon.io.store import Chunk, PadMode
from em_recon.orchestration.cli import app

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SHAPE = (5, 7, 9)
RESOLUTION = (40.5, 4.25, 3.75)
OFFSET = (9, -5, 3)


def settings() -> IOConfig:
    return IOConfig(chunk_shape=(2, 3, 4), shard_shape=(4, 6, 8))


@pytest.mark.parametrize(
    ("name", "resolution", "volume", "ratio"),
    [("fibsem_isotropic", (8, 8, 8), 512, 1), ("sstem_anisotropic", (40, 4, 4), 640, 10)],
)
def test_config_round_trip(
    tmp_path: Path,
    name: str,
    resolution: tuple[float, float, float],
    volume: float,
    ratio: float,
) -> None:
    path = CONFIGS / f"{name}.yaml"
    config = PipelineConfig.from_yaml(path)
    assert config.anisotropy.voxel_resolution_nm == resolution
    assert config.anisotropy.voxel_volume_nm3() == volume
    assert config.anisotropy.physical_size_nm((2, 3, 4)) == (
        2 * resolution[0],
        3 * resolution[1],
        4 * resolution[2],
    )
    assert config.anisotropy.anisotropy_ratio() == ratio
    out = tmp_path / "roundtrip.yaml"
    config.to_yaml(out)
    assert PipelineConfig.from_yaml(out) == config
    result = CliRunner().invoke(app, ["validate-config", str(path)])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["anisotropy"]["voxel_resolution_nm"] == list(resolution)


@pytest.mark.parametrize("res", [(0, 4, 4), (float("inf"), 4, 4), (4, 4)])
def test_invalid_resolution(res: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError, match="voxel_resolution_nm"):
        PipelineConfig.model_validate({"anisotropy": {"voxel_resolution_nm": res}})


def test_shard_dimensions_must_be_divisible() -> None:
    with pytest.raises(ValidationError, match="multiple"):
        IOConfig(chunk_shape=(3, 4, 4), shard_shape=(8, 8, 8))


@pytest.mark.parametrize(
    ("sharded", "codec", "channels"),
    [
        (True, "zstd", 0),
        (False, "gzip", 0),
        (False, "raw", 2),
        (True, "raw", 1),
    ],
)
def test_zarr_ome_round_trip(tmp_path: Path, sharded: bool, codec: str, channels: int) -> None:
    root = tmp_path / "data.zarr"
    io = IOConfig.model_validate({**settings().model_dump(), "sharded": sharded, "codec": codec})
    shape = (channels, *SHAPE) if channels else SHAPE
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    store = VolumeStore.create(
        root, shape, data.dtype, resolution_nm=RESOLUTION, voxel_offset=OFFSET, io=io
    )
    store.write_region((0, 0, 0), data)
    opened = VolumeStore.open(root)
    assert (opened.shape, opened.array_shape, opened.dtype) == (SHAPE, shape, data.dtype)
    assert opened.voxel_offset == OFFSET
    assert opened.resolution_nm == RESOLUTION
    np.testing.assert_array_equal(
        opened.read_region((1, 2, 3), (3, 4, 5)), data[..., 1:4, 2:6, 3:8]
    )
    group = json.loads((root / "zarr.json").read_text())
    assert group["node_type"] == "group"
    assert group["zarr_format"] == 3
    ome = group["attributes"]["ome"]
    assert ome["version"] == "0.5"
    (image,) = ome["multiscales"]
    (array_ref,) = image["datasets"]
    axis_names = list("czyx" if channels else "zyx")
    assert [axis["name"] for axis in image["axes"]] == axis_names
    assert [axis["unit"] for axis in image["axes"][-3:]] == ["nanometer"] * 3
    assert array_ref["coordinateTransformations"] == [
        {"type": "scale", "scale": ([1.0] if channels else []) + list(RESOLUTION)},
        {
            "type": "translation",
            "translation": ([0.0] if channels else [])
            + [v * d for v, d in zip(OFFSET, RESOLUTION)],
        },
    ]
    meta = json.loads((root / array_ref["path"] / "zarr.json").read_text())
    assert meta["dimension_names"] == axis_names
    prefix = [channels] if channels else []
    chunk_shape = prefix + list(io.chunk_shape)
    codecs = meta["codecs"]
    grid = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if sharded:
        assert grid == prefix + list(io.shard_shape)
        (shard,) = codecs
        assert shard["name"] == "sharding_indexed"
        assert shard["configuration"]["chunk_shape"] == chunk_shape
        codecs = shard["configuration"]["codecs"]
    else:
        assert grid == chunk_shape
    assert [entry["name"] for entry in codecs] == ["bytes"] + ([] if codec == "raw" else [codec])


@pytest.mark.parametrize("channels", [0, 3])
def test_precomputed_nonzero_origin_and_axis_order(tmp_path: Path, channels: int) -> None:
    root = tmp_path / "volume"
    shape = (channels, *SHAPE) if channels else SHAPE
    store = VolumeStore.create(
        root,
        shape,
        np.uint64,
        resolution_nm=RESOLUTION,
        voxel_offset=OFFSET,
        io=IOConfig(format="precomputed", chunk_shape=(2, 3, 4)),
        layer_type="segmentation",
    )
    shape_write = (channels, 3, 4, 5) if channels else (3, 4, 5)
    values = np.arange(1, 1 + np.prod(shape_write), dtype=np.uint64).reshape(shape_write)
    store.write_region((1, 2, 3), values)
    opened = VolumeStore.open(root)
    assert opened.voxel_offset == OFFSET
    assert opened.resolution_nm == RESOLUTION
    assert opened.array_shape == shape
    expected = np.zeros(shape, dtype=np.uint64)
    expected[..., 1:4, 2:6, 3:8] = values
    np.testing.assert_array_equal(opened.read_region((0, 0, 0), SHAPE), expected)
    info = json.loads((root / "info").read_text())
    assert info["type"] == "segmentation"
    (scale,) = info["scales"]
    assert scale["resolution"] == list(RESOLUTION[::-1])
    assert scale["voxel_offset"] == list(OFFSET[::-1])
    assert scale["size"] == list(SHAPE[::-1])
    # Check native file voxel order independently of the wrapper's read method.
    raw_file = root / scale["key"] / "3-7_-5--2_9-11"
    assert (
        np.fromfile(raw_file, dtype="<u8")
        .reshape((channels, 2, 3, 4) if channels else (2, 3, 4))
        .tolist()
        == expected[..., :2, :3, :4].tolist()
    )


@pytest.fixture
def volume(tmp_path: Path) -> tuple[VolumeStore, NDArray[np.uint16]]:
    store = VolumeStore.create(
        tmp_path / "volume",
        SHAPE,
        "uint16",
        io=settings(),
        resolution_nm=RESOLUTION,
        voxel_offset=OFFSET,
    )
    data = np.arange(np.prod(SHAPE), dtype=np.uint16).reshape(SHAPE)
    store.write_region((0, 0, 0), data)
    return store, data


@pytest.mark.parametrize("mode", ["reflect", "edge", "constant", "symmetric", "wrap"])
def test_halo_matches_volume_padding(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
    mode: PadMode,
) -> None:
    store, data = volume
    core_origin, core_shape, halo = (0, 1, 7), (2, 3, 2), (3, 2, 4)
    tile = store.read_halo_tile(core_origin, core_shape, halo, mode)
    padded = np.pad(data, [(h, h) for h in halo], mode=mode)
    np.testing.assert_array_equal(tile.data, padded[:8, 1:8, 7:17])
    np.testing.assert_array_equal(tile.data[tile.core_slices], data[:2, 1:4, 7:9])
    np.testing.assert_array_equal(tile.data[tile.valid_slices], data[:5, :6, 3:9])


def test_large_halo_with_singleton_axis(tmp_path: Path) -> None:
    data = np.arange(6, dtype=np.uint8).reshape((1, 2, 3))
    store = VolumeStore.create(
        tmp_path / "volume", data.shape, data.dtype, resolution_nm=RESOLUTION, io=settings()
    )
    store.write_region((0, 0, 0), data)
    tile = store.read_halo_tile((0, 0, 0), (1, 1, 1), (3, 4, 5))
    padded = np.pad(data, [(3, 3), (4, 4), (5, 5)], mode="reflect")
    np.testing.assert_array_equal(tile.data, padded[:7, :9, :11])


def test_chunk_grid_covers_once_and_rejects_out_of_bounds(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
) -> None:
    store, data = volume
    visited = np.zeros(SHAPE, dtype=np.uint8)
    for (z, y, x), (dz, dy, dx) in store.iter_chunk_grid((2, 3, 4)):
        visited[z : z + dz, y : y + dy, x : x + dx] += 1
    assert np.all(visited == 1)
    with pytest.raises(ValueError, match="outside volume"):
        store.read_region((0, 0, -1), SHAPE)
    with pytest.raises(ValueError, match="outside volume"):
        store.write_region((1, 0, 0), data)
    with pytest.raises(ValueError, match="nonnegative"):
        store.read_halo_tile((0, 0, 0), SHAPE, (0, 0, -1))


@pytest.mark.parametrize("enabled", [False, True])
def test_kvikio_fallback(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)
    store, data = volume
    adapted = KvikIOStore.open(store.path, io=IOConfig(use_gds=enabled))
    assert adapted.backend == "tensorstore_fallback"
    assert adapted.fallback_reason is not None
    assert ("TensorStore" if enabled else "disabled") in adapted.fallback_reason
    adapted.write_region((0, 0, 0), np.full((1, 1, 1), 81, dtype=data.dtype))
    assert store.read_region((0, 0, 0), (1, 1, 1)).item() == 81
    np.testing.assert_array_equal(adapted.read_region((1, 0, 0), (4, 7, 9)), data[1:])


def test_kvikio_create_without_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace(getDeviceCount=lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    store = KvikIOStore.create(
        tmp_path / "volume",
        SHAPE,
        "uint8",
        resolution_nm=RESOLUTION,
        io=IOConfig(use_gds=True, sharded=False, codec="raw"),
    )
    assert store.backend == "tensorstore_fallback"
    assert store.fallback_reason == "CUDA device unavailable"
    store.write_region((0, 0, 0), np.full((1, 1, 1), 81, dtype=np.uint8))
    assert store.read_region((0, 0, 0), (1, 1, 1)).item() == 81


def test_kvikio_preserves_device_buffer_and_falls_back_after_read_failure(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, data = volume
    adapted = KvikIOStore.open(store.path)
    device_buffer = object()
    reads = 0

    def select(index: tuple[slice, ...], *, prototype: object) -> object:
        nonlocal reads
        reads += 1
        if reads == 1:
            return device_buffer
        raise OSError("read unsupported")

    monkeypatch.setattr(adapted, "_gds_array", SimpleNamespace(get_basic_selection=select))
    monkeypatch.setattr(adapted, "backend", "kvikio")
    assert adapted.read_region((0, 0, 0), SHAPE) is device_buffer
    np.testing.assert_array_equal(adapted.read_region((0, 0, 0), SHAPE), data)
    np.testing.assert_array_equal(adapted.read_region((0, 0, 0), SHAPE), data)
    assert reads == 2 and adapted.backend == "tensorstore_fallback"
    assert adapted.fallback_reason is not None and "read unsupported" in adapted.fallback_reason


@pytest.fixture
def fake_device_io(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    state = local()
    reads: list[int] = []

    def device(index: int) -> SimpleNamespace:
        return SimpleNamespace(use=lambda: setattr(state, "index", index))

    class Buffer:
        def __init__(self, array: NDArray[np.uint8]) -> None:
            self.array = array

    class NDBuffer(Buffer):
        @classmethod
        def create(cls, *, shape: tuple[int, ...]) -> "NDBuffer":
            reads.append(getattr(state, "index", 0))
            return cls(np.full(shape, 42, dtype=np.uint8))

        @classmethod
        def empty(cls, shape: tuple[int, ...], dtype: Any = np.uint8) -> "NDBuffer":
            reads.append(getattr(state, "index", 0))
            return cls(np.full(shape, 42, dtype=dtype))

    def select(index: tuple[slice, ...], *, prototype: Any) -> NDArray[np.uint8]:
        reads.append(getattr(state, "index", 0))
        shape = tuple(s.stop - s.start for s in index)
        with ThreadPoolExecutor(max_workers=1) as pool_a:
            out = pool_a.submit(prototype.nd_buffer.empty, shape, np.uint8).result()
        with ThreadPoolExecutor(max_workers=1) as pool_b:
            created = pool_b.submit(prototype.nd_buffer.create, shape=shape).result()
        return out.array if out.array.shape == created.array.shape else created.array

    @contextmanager
    def enable_gpu() -> Iterator[None]:
        yield

    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(getDeviceCount=lambda: 2, getDevice=lambda: 0),
                Device=device,
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "zarr",
        SimpleNamespace(
            config=SimpleNamespace(enable_gpu=enable_gpu),
            open_array=lambda **kwargs: SimpleNamespace(get_basic_selection=select),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "zarr.core.buffer",
        SimpleNamespace(
            default_buffer_prototype=lambda: SimpleNamespace(buffer=Buffer, nd_buffer=NDBuffer),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "kvikio.defaults", SimpleNamespace(is_compat_mode_preferred=lambda: False)
    )
    monkeypatch.setitem(
        sys.modules, "kvikio.zarr", SimpleNamespace(GDSStore=lambda **kwargs: object())
    )
    return reads


def test_gds_routes_host_codecs_to_tensorstore(tmp_path: Path, fake_device_io: list[int]) -> None:
    codecs: tuple[Literal["zstd", "raw"], ...] = ("zstd", "raw")
    for codec in codecs:
        io = IOConfig(use_gds=True, sharded=False, codec=codec)
        store = VolumeStore.create(
            tmp_path / codec, SHAPE, "uint8", resolution_nm=RESOLUTION, io=io
        )
        store.write_region((0, 0, 0), np.full(SHAPE, 81, dtype=np.uint8))
        adapted = KvikIOStore.open(store.path, io=io)
        if codec == "zstd":
            assert adapted.backend == "tensorstore_fallback"
            assert adapted.fallback_reason is not None
            assert "zstd" in adapted.fallback_reason and "TensorStore" in adapted.fallback_reason
            assert adapted.read_region((0, 0, 0), (1, 1, 1)).item() == 81
            assert not fake_device_io
        else:
            assert adapted.backend == "kvikio"
            assert adapted.read_region((0, 0, 0), (1, 1, 1)).item() == 42


def test_prefetched_gds_tile_reads_on_selected_cuda_device(
    tmp_path: Path, fake_device_io: list[int]
) -> None:
    io = IOConfig(use_gds=True, sharded=False, codec="raw")
    store = VolumeStore.create(tmp_path / "input", SHAPE, "uint8", resolution_nm=RESOLUTION, io=io)
    adapted = KvikIOStore.open(store.path, io=io, cuda_device_index=1)
    chunks = [((0, 0, 0), SHAPE)]
    with PinnedPrefetcher(adapted, chunks, (0, 0, 0), pin_memory=False) as tiles:
        (tile,) = list(tiles)
    assert tile.data[0, 0, 0] == 42
    assert fake_device_io == [1, 1, 1]


def test_prefetch_bounds_live_reads_and_early_exit(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _ = volume
    halo = (1, 2, 3)
    read_halo = store.read_halo_tile
    hit_limit, release = Event(), Event()
    count_lock = Lock()
    started = 0

    def read(origin: Index3, shape: Index3, halo: Index3, pad_mode: PadMode) -> TileBatch:
        nonlocal started
        with count_lock:
            started += 1
            if started == 2:
                hit_limit.set()
        assert release.wait(5)
        return read_halo(origin, shape, halo, pad_mode)

    monkeypatch.setattr(store, "read_halo_tile", read)
    monkeypatch.setattr("em_recon.io.prefetch._cuda_pinner", lambda: None)
    with PinnedPrefetcher(
        store, store.iter_chunk_grid((2, 3, 4)), halo, max_in_flight=2, num_workers=6
    ) as prefetch:
        try:
            assert hit_limit.wait(5)
            with count_lock:
                assert started == 2
            assert prefetch._queue.maxsize == 2
        finally:
            release.set()
        tile = next(prefetch)
        assert tile.data.flags.c_contiguous and not tile.is_pinned
        expected = read_halo(tile.core_origin, tile.core_shape, halo)
        np.testing.assert_array_equal(tile.data, expected.data)
    assert started <= 3
    assert prefetch._queue.empty()
    assert list(prefetch) == []


def test_prefetch_all_chunks_or_propagates_source_failure(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
) -> None:
    store, _ = volume
    chunks = list(store.iter_chunk_grid((3, 4, 5)))
    with PinnedPrefetcher(store, chunks, (0, 0, 0), pin_memory=False) as prefetch:
        assert sorted((tile.core_origin, tile.core_shape) for tile in prefetch) == chunks

    def broken_chunks() -> Iterator[Chunk]:
        yield chunks[0]
        raise OSError("chunk source failed")

    with PinnedPrefetcher(store, broken_chunks(), (0, 0, 0), pin_memory=False) as prefetch:
        with pytest.raises(OSError, match="chunk source failed"):
            list(prefetch)
    with PinnedPrefetcher(store, [((99, 0, 0), SHAPE)], (0, 0, 0), pin_memory=False) as prefetch:
        with pytest.raises(ValueError, match="outside volume"):
            next(prefetch)


def test_directory_fingerprint_is_path_sensitive_and_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "b").write_bytes(b"abc")
    (first / "a").write_bytes(b"xy")
    expected = blake3()
    for name, body in [(b"a", b"xy"), (b"b", b"abc")]:
        expected.update(len(name).to_bytes(8, "little") + name)
        expected.update(len(body).to_bytes(8, "little") + blake3(body).digest())
        (second / name.decode()).write_bytes(body)
    assert (
        compute_directory_blake3(first) == compute_directory_blake3(second) == expected.hexdigest()
    )
    (second / "a").rename(second / "c")
    assert compute_directory_blake3(second) != expected.hexdigest()
    (first / "link").symlink_to(second / "b")
    with pytest.raises(ValueError, match="symlink"):
        compute_directory_blake3(first)


def test_flat_manifest_uses_syndb_platform_and_zyx_wire_frame(
    volume: tuple[VolumeStore, NDArray[np.uint16]],
) -> None:
    store, _ = volume
    manifest = store.build_release_manifest(
        dataset_id="sample",
        layer_name="labels",
        revision="v1",
        license="CC0-1.0",
        visibility="embargoed",
        io=IOConfig(input_platform="s3", release_platform="web_knossos"),
    )
    assert manifest.blake3_hex == compute_directory_blake3(store.path)
    assert manifest.total_bytes == sum(
        p.stat().st_size for p in store.path.rglob("*") if p.is_file()
    )
    assert manifest.volume_shape == SHAPE
    assert manifest.dtype == "uint16"
    assert manifest.created_at_utc.utcoffset() == timedelta(0)
    assert ReleaseManifest.model_validate_json(manifest.model_dump_json()) == manifest
    wire = manifest.model_dump(mode="json")
    assert wire["upstream_platform"] == "web_knossos"
    assert wire["axis_order"] == "zyx"
    assert wire["voxel_resolution_nm"] == list(RESOLUTION)
    assert wire["voxel_offset"] == list(OFFSET)
    assert wire["volume_shape"] == list(SHAPE)
    assert wire["storage_format"] == "zarr3"
    assert wire["visibility"] == "embargoed"
    for unsupported in ("s3", "local", "bossdb", "webknossos"):
        with pytest.raises(ValidationError, match="upstream_platform"):
            ReleaseManifest.model_validate({**wire, "upstream_platform": unsupported})


@pytest.fixture(scope="module")
def phantom() -> SyntheticEMPhantom:
    return generate_synthetic_em_phantom()


def test_phantom_spine_has_only_one_two_by_two_connection(phantom: SyntheticEMPhantom) -> None:
    spine = phantom.spine_info
    (z, y, x), (ze, ye, xe) = spine.neck_bbox
    assert spine.neck_width_voxels == ye - y == xe - x == 2
    labels = phantom.neurite_labels
    assert len(spine.neck_coordinates) == (ze - z) * 4
    assert np.all(labels[tuple(spine.neck_coordinates.T)] == spine.label_id)
    parent = labels == spine.label_id
    cc, components = ndimage.label(parent)
    assert components == 1
    assert cc[spine.head_voxel] == cc[spine.shaft_voxel] != 0
    parent[z:ze, y:ye, x:xe] = False
    cut_cc, _ = ndimage.label(parent)
    assert cut_cc[spine.head_voxel] != cut_cc[spine.shaft_voxel]
    assert cut_cc[spine.head_voxel] and cut_cc[spine.shaft_voxel]


def test_phantom_touching_branching_affinities_and_contrast(phantom: SyntheticEMPhantom) -> None:
    labels, raw = phantom.neurite_labels, phantom.raw_em
    assert (raw.dtype, labels.dtype, phantom.affinities.dtype) == (np.uint8, np.uint64, np.float32)
    ids = set(np.unique(labels)) - {0}
    assert len(ids) >= 4
    for label in ids:
        assert ndimage.label(labels[:, :, 0] == label)[1] >= 2  # Split tips.
        assert ndimage.label(labels == label)[1] == 1  # Connected through the volume.
    touching: set[int] = set()
    membrane = np.zeros(labels.shape, dtype=np.bool_)
    for axis in range(3):
        high = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
        low = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
        a, b = labels[high], labels[low]
        np.testing.assert_array_equal(phantom.affinities[axis][high], (a == b) & (a != 0))
        assert not np.take(phantom.affinities[axis], 0, axis=axis).any()
        contact = (a != b) & (a != 0) & (b != 0)
        touching.update(np.unique(a[contact]))
        touching.update(np.unique(b[contact]))
        if axis > 0:
            membrane[high] |= a != b
            membrane[low] |= a != b
    assert touching == ids
    assert raw[membrane].mean() < raw[(labels != 0) & ~membrane].mean() - 15
    assert phantom.defect_mask.dtype == np.bool_
    assert 0 < phantom.defect_mask.sum() < raw.size / 100


def test_phantom_sdf_is_physical_and_crosses_chunk_boundaries(phantom: SyntheticEMPhantom) -> None:
    sdf, labels = phantom.organelle_sdf, phantom.organelle_labels
    assert sdf.dtype == np.float32 and labels.dtype == np.uint64
    assert np.all(np.isfinite(sdf))
    np.testing.assert_array_equal(sdf < 0, labels != 0)
    assert np.all(sdf[labels == 0] > 0)
    for label in [1, 2]:
        parent = np.unique(phantom.neurite_labels[labels == label])
        assert len(parent) == 1 and parent[0] != 0
    assert phantom.chunk_grid_shape == (32, 128, 128)
    for axis, boundary in enumerate(phantom.chunk_grid_shape):
        for field in [phantom.neurite_labels, labels]:
            left, right = np.take(field, boundary - 1, axis), np.take(field, boundary, axis)
            assert np.any((left == right) & (left != 0))
    profile = sdf[31, :, 127]
    crossing = np.flatnonzero((profile[:-1] < 0) & (profile[1:] > 0))
    hit = int(crossing[0])
    assert abs(profile[hit + 1] - profile[hit]) <= 4.0
    assert sdf.max() > 5 * abs(sdf[31, hit, 127])


def test_phantom_seed_and_optional_defects() -> None:
    def make(seed: int) -> SyntheticEMPhantom:
        return generate_synthetic_em_phantom(shape=(24, 64, 64), seed=seed, include_defect=False)

    first, second, other = make(9), make(9), make(10)
    assert not first.defect_mask.any()
    assert set(np.unique(first.organelle_labels)) == {0, 1, 2}
    np.testing.assert_array_equal(first.organelle_sdf < 0, first.organelle_labels != 0)
    np.testing.assert_array_equal(first.raw_em, second.raw_em)
    np.testing.assert_array_equal(first.neurite_labels, other.neurite_labels)
    assert not np.array_equal(first.raw_em, other.raw_em)
