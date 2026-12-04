import json
import struct
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from synthetic_em import SyntheticEMPhantom, generate_synthetic_em_phantom

from em_recon.config import IOConfig
from em_recon.io.manifest import compute_directory_blake3
from em_recon.io.store import VolumeStore
from em_recon.meshing import (
    SurfaceNetsOptions,
    TriangleMesh,
    export_glb,
    export_ply,
    mesh_labels,
    mesh_lod_pyramid,
    mesh_volume_store,
)
from em_recon.meshing.cpu_zmesh_lod import _levels
from em_recon.postproc.cpu_agglom import (
    AgglomerationSolver,
    ChunkLocalOutput,
    SolverName,
    agglomerate_to_store,
    stitch_and_relabel_chunks,
)
from em_recon.postproc.gpu_local import LocalPostProcessor
from em_recon.qc.metrics import assert_spine_neck_preserved, check_mesh_geometry
from em_recon.skeleton import export_precomputed_skeleton_bytes, export_swc, skeletonize_labels

RESOLUTION = (40.0, 4.0, 4.0)


@pytest.fixture(scope="module")
def phantom() -> SyntheticEMPhantom:
    return generate_synthetic_em_phantom((24, 64, 64), include_defect=False)


@pytest.fixture(scope="module")
def chunked() -> tuple[SyntheticEMPhantom, list[ChunkLocalOutput]]:
    phantom = generate_synthetic_em_phantom((34, 64, 136), include_defect=False)
    z, y, x = phantom.neurite_labels.shape
    dz, dy, dx = phantom.chunk_grid_shape
    local = LocalPostProcessor(RESOLUTION)
    chunks = []
    for i, j, k in product(range(0, z, dz), range(0, y, dy), range(0, x, dx)):
        origin = i, j, k
        end = min(i + dz, z), min(j + dy, y), min(k + dx, x)
        hi = min(end[0] + 1, z), min(end[1] + 1, y), min(end[2] + 1, x)
        tile = phantom.affinities[:, i : hi[0], j : hi[1], k : hi[2]]
        result = local.process(
            tile,
            chunk_origin_zyx=origin,
            core_slices=(slice(0, end[0] - i), slice(0, end[1] - j), slice(0, end[2] - k)),
        )
        chunks.append(ChunkLocalOutput(origin, result.local_labels, result.seam_packet))
    return phantom, chunks


@pytest.mark.parametrize("solver_name", ["mutex_watershed", "rag_hierarchical"])
def test_stitch_phantom_order_independent(
    chunked: tuple[SyntheticEMPhantom, list[ChunkLocalOutput]],
    solver_name: SolverName,
) -> None:
    phantom, chunks = chunked
    solver = AgglomerationSolver(solver_name)
    result = stitch_and_relabel_chunks(chunks, solver=solver, resolution_nm=RESOLUTION)
    shuffled = stitch_and_relabel_chunks(reversed(chunks), solver=solver, resolution_nm=RESOLUTION)
    labels = result.global_labels
    assert isinstance(labels, np.ndarray) and labels.dtype == np.uint64
    np.testing.assert_array_equal(labels, shuffled.global_labels)
    assert result.local_to_global == shuffled.local_to_global
    assert result.num_seam_merges > 0
    assert result.num_global_objects == 4
    assert result.solver_used == solver_name
    np.testing.assert_array_equal(labels == 0, phantom.neurite_labels == 0)
    assert {int(np.unique(labels[phantom.neurite_labels == i]).item()) for i in range(1, 5)} == {
        1,
        2,
        3,
        4,
    }
    first = result.local_to_global[chunks[0].chunk_origin_zyx]
    assert list(first.values()) == [1, 2, 3, 4]


def test_mutex_and_hierarchical_linkage_are_not_threshold_components() -> None:
    # A and B merge first; their low/high contacts with C then conflict.
    edges = [(0, 1, 1.0, 10.0), (1, 2, 0.8, 1.0), (0, 2, 0.1, 9.0)]
    mutex = AgglomerationSolver("mutex_watershed")
    rag = AgglomerationSolver("rag_hierarchical", edge_score="mean")
    for solver in (mutex, rag):
        a, b, c = solver.solve(3, edges)
        assert a == b != c
    assert len(set(mutex.solve(3, [(0, 1, 1.0, 10.0), (1, 2, 0.95, 1.0), (0, 2, 0.1, 9.0)]))) == 1
    assert len(set(rag.solve(3, [(0, 1, 1.0, 10.0), (1, 2, 0.8, 9.0), (0, 2, 0.1, 1.0)]))) == 1


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_seam_scores_each_remote_label_separately(axis: int) -> None:
    # One incoming object touches two outgoing objects with different affinities.
    # Pooling the incoming face by its local label loses the distinction.
    local = LocalPostProcessor(RESOLUTION)
    low = np.zeros((3, 1, 3, 2), dtype=np.float32)
    high = np.zeros_like(low)
    low[2, 0, :, 1] = high[2, 0, :, 1] = 1
    low[1, 0, 2, :] = high[1, 0, 1:, :] = 1
    high[2, 0, :, 0] = [1, 0, 0]
    axis_order = list(range(3))
    axis_order[2], axis_order[axis] = axis_order[axis], axis_order[2]
    chunks = []
    # Include the following tile's first sample plane, which owns negative-X predictions.
    low = np.concatenate((low, high[..., :1]), axis=3)
    core_shape = tuple((1, 3, 2)[i] for i in axis_order)
    for x, tile in enumerate((low, high)):
        z, y, x_axis = (2 * x if i == axis else 0 for i in range(3))
        origin = z, y, x_axis
        permuted = tile[axis_order].transpose(0, *(i + 1 for i in axis_order))
        processed = local.process(
            permuted,
            chunk_origin_zyx=origin,
            core_slices=(slice(0, core_shape[0]), slice(0, core_shape[1]), slice(0, core_shape[2])),
        )
        chunks.append(ChunkLocalOutput(origin, processed.local_labels, processed.seam_packet))
    result = stitch_and_relabel_chunks(chunks, solver=AgglomerationSolver(merge_threshold=0.9))
    assert result.num_seam_merges == 1
    assert isinstance(result.global_labels, np.ndarray)
    labels = result.global_labels.swapaxes(axis, 2)
    assert labels[0, 0, 1] == labels[0, 0, 2]
    assert labels[0, 1, 1] != labels[0, 1, 2]


@pytest.mark.parametrize("storage", ["zarr3", "precomputed"])
def test_write_stitched_release(
    tmp_path: Path,
    chunked: tuple[SyntheticEMPhantom, list[ChunkLocalOutput]],
    storage: str,
) -> None:
    phantom, chunks = chunked
    path = tmp_path / "release"
    io = IOConfig(
        format="zarr3" if storage == "zarr3" else "precomputed",
        sharded=False,
        chunk_shape=phantom.chunk_grid_shape,
    )
    result = agglomerate_to_store(
        chunks,
        path,
        resolution_nm=RESOLUTION,
        io=io,
        dataset_id="phantom",
        layer_name="neurites",
        revision="test-v1",
        license="CC0-1.0",
        visibility="public",
        voxel_offset=(1, 2, 3),
    )
    assert isinstance(result.global_labels, VolumeStore)
    reopened = VolumeStore.open(path)
    np.testing.assert_array_equal(
        reopened.read_region((0, 0, 0), reopened.shape),
        stitch_and_relabel_chunks(chunks).global_labels,
    )
    assert reopened.dtype == np.uint64
    if storage == "zarr3":
        info = json.loads((path / "0" / "zarr.json").read_text())
        assert info["zarr_format"] == 3
        assert "zstd" in {codec["name"] for codec in info["codecs"]}
    else:
        assert json.loads((path / "info").read_text())["type"] == "segmentation"
    manifest = result.manifest
    assert manifest is not None
    assert manifest.blake3_hex == compute_directory_blake3(path)
    assert manifest.voxel_offset == (1, 2, 3)
    assert manifest.upstream_platform == "boss_db"


def _flat_z(mesh: TriangleMesh) -> int:
    return int(np.count_nonzero(np.ptp(mesh.vertices_nm[mesh.faces, 2], axis=1) < 1e-8))


def test_anisotropic_surfacenets_keeps_spine_and_extracts_contacts(
    phantom: SyntheticEMPhantom,
) -> None:
    labels = phantom.neurite_labels
    spine = phantom.spine_info
    assert spine.neck_width_voxels == 2
    raw = mesh_labels(
        labels, RESOLUTION, options=SurfaceNetsOptions(smoothing_iterations=0, backend="numpy")
    )
    smooth = mesh_labels(labels, RESOLUTION, options=SurfaceNetsOptions(backend="numpy"))
    mesh = smooth.meshes[spine.label_id]
    assert mesh.num_connected_components() == 1
    assert _flat_z(mesh) < _flat_z(raw.meshes[spine.label_id])
    assert mesh.signed_volume_nm3() > 0
    voxel_xyz = np.asarray(RESOLUTION[::-1])
    dual = np.rint(mesh.vertices_nm / voxel_xyz) * voxel_xyz
    assert np.all(np.abs(mesh.vertices_nm - dual) <= voxel_xyz * 0.35 + 1e-9)
    contact = smooth.contacts[1, 2]
    assert contact.area_nm2 > 0 and len(contact.faces) > 0
    assert mesh.boundary_labels is not None
    assert np.count_nonzero(np.all(mesh.boundary_labels == [1, 2], axis=1)) == len(contact.faces)


def _open_edges(mesh: TriangleMesh) -> np.ndarray:
    edges = np.sort(mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return mesh.vertices_nm[unique[counts == 1]]


@pytest.mark.parametrize("backend", ["numpy", "vtk"])
def test_core_clipping_and_welding_has_no_open_seams(
    tmp_path: Path,
    phantom: SyntheticEMPhantom,
    backend: str,
) -> None:
    if backend == "vtk":
        pytest.importorskip("vtk")
    io = IOConfig(chunk_shape=(12, 32, 32), sharded=False)
    store = VolumeStore.create(
        tmp_path / "labels",
        phantom.neurite_labels.shape,
        np.uint64,
        resolution_nm=RESOLUTION,
        io=io,
        voxel_offset=(-3, 5, 11),
    )
    store.write_region((0, 0, 0), phantom.neurite_labels)
    opts = SurfaceNetsOptions(backend="vtk" if backend == "vtk" else "numpy")
    whole = mesh_labels(
        phantom.neurite_labels, RESOLUTION, voxel_offset=store.voxel_offset, options=opts
    )
    tiled = mesh_volume_store(store, io.chunk_shape, options=opts)
    for label, mesh in tiled.meshes.items():
        # Some VTK versions split non-manifold cells even in a single tile.
        # Welding must not introduce additional boundaries or open seam edges.
        open_edges = _open_edges(mesh)
        reference_edges = _open_edges(whole.meshes[label])
        assert np.linalg.norm(open_edges[:, 1] - open_edges[:, 0], axis=1).sum() == pytest.approx(
            np.linalg.norm(reference_edges[:, 1] - reference_edges[:, 0], axis=1).sum(),
        )
        for axis, (offset, width, resolution) in enumerate(
            zip(
                store.voxel_offset[::-1],
                io.chunk_shape[::-1],
                RESOLUTION[::-1],
                strict=True,
            )
        ):
            seam = (offset + width) * resolution
            assert not np.any(np.all(open_edges[:, :, axis] == seam, axis=1))
        assert mesh.num_connected_components() == whole.meshes[label].num_connected_components()
        assert mesh.surface_area_nm2() == pytest.approx(whole.meshes[label].surface_area_nm2())
    for pair, contact in whole.contacts.items():
        assert tiled.contacts[pair].area_nm2 == pytest.approx(contact.area_nm2)


def test_fractional_spacing_mesh_matches_whole_topology(tmp_path: Path) -> None:
    labels = np.zeros((6, 7, 8), np.uint64)
    labels[1:5, 1:6, 1:7] = 1
    labels[3:5, 2:6, 2:6] = 0
    resolution = (40.1, 4.1, 3.1)
    offset = (25000, -50000, 89999)
    store = VolumeStore.create(
        tmp_path / "labels", labels.shape, np.uint64, resolution_nm=resolution, voxel_offset=offset
    )
    store.write_region((0, 0, 0), labels)
    opts = SurfaceNetsOptions(backend="numpy", smoothing_iterations=2)
    whole = mesh_labels(labels, resolution, voxel_offset=offset, options=opts).meshes[1]
    tiled = mesh_volume_store(store, (3, 4, 4), options=opts).meshes[1]
    assert check_mesh_geometry(tiled) == check_mesh_geometry(whole)
    assert tiled.validate_manifold() and len(tiled.faces) == len(whole.faces)
    assert tiled.surface_area_nm2() == pytest.approx(whole.surface_area_nm2())


def test_mesh_exports_binary_layout_and_closed_manifold(tmp_path: Path) -> None:
    large_id = 2**53 + 19
    mesh = mesh_labels(
        np.full((2, 2, 2), large_id, np.uint64),
        (1, 1, 1),
        options=SurfaceNetsOptions(smoothing_iterations=0, backend="numpy"),
    ).meshes[large_id]
    assert mesh.validate_manifold()
    assert mesh.signed_volume_nm3() == pytest.approx(8)
    assert mesh.surface_area_nm2() == pytest.approx(24)
    ply, glb = tmp_path / "mesh.ply", tmp_path / "mesh.glb"
    export_ply(mesh, ply)
    export_glb(mesh, glb)
    header, data = ply.read_bytes().split(b"end_header\n", 1)
    assert header.startswith(b"ply\nformat binary_little_endian")
    assert len(data) == 24 * len(mesh.vertices_nm) + 13 * len(mesh.faces)
    binary = glb.read_bytes()
    magic, version, length, json_length, kind = struct.unpack_from("<4sIII4s", binary)
    assert (magic, version, length, kind) == (b"glTF", 2, len(binary), b"JSON")
    metadata = json.loads(binary[20 : 20 + json_length])
    bin_len, bin_tag = struct.unpack_from("<I4s", binary, 20 + json_length)
    assert bin_tag == b"BIN\0"
    assert (
        bin_len
        == metadata["buffers"][0]["byteLength"]
        == 12 * (len(mesh.vertices_nm) + len(mesh.faces))
    )


def test_cpu_lod_levels_expose_valid_legacy_fragment_sources(
    tmp_path: Path, phantom: SyntheticEMPhantom
) -> None:
    result = mesh_lod_pyramid(
        phantom.neurite_labels, tmp_path, RESOLUTION, use_optional_backends=False
    )
    catalog = json.loads(result.manifest_path.read_text())
    assert any(len(counts) > 1 for counts in result.triangle_counts.values())
    assert result.backend == "numpy_surfacenets+vertex_clustering+legacy_precomputed"
    for label, counts in result.triangle_counts.items():
        assert all(a > b > 0 for a, b in zip(counts, counts[1:]))
        for i, triangles in enumerate(counts):
            root = tmp_path / catalog["sources"][i]
            assert json.loads((root / "info").read_text())["@type"] == "neuroglancer_legacy_mesh"
            (fragment,) = json.loads((root / f"{label}:0").read_text())["fragments"]
            data = (root / fragment).read_bytes()
            (vertices,) = struct.unpack_from("<I", data)
            indices = np.frombuffer(data, dtype="<u4", offset=4 + 12 * vertices)
            assert len(indices) == triangles * 3 and indices.max() < vertices


def test_cpu_lod_never_severs_a_two_voxel_neck() -> None:
    n = 12
    labels = np.zeros((n, n, 3 * n), np.uint64)
    labels[1:-1, 1:-1, 1:n] = 1
    labels[1:-1, 1:-1, 2 * n : -1] = 1
    labels[n // 2 : n // 2 + 2, n // 2 : n // 2 + 2, n : 2 * n] = 1
    base = mesh_labels(labels, RESOLUTION, options=SurfaceNetsOptions(backend="numpy")).meshes[1]
    levels = list(_levels(base, 3, 0.25, None))
    head = (2.5 * n * RESOLUTION[2], n / 2 * RESOLUTION[1], n / 2 * RESOLUTION[0])
    shaft = (0.5 * n * RESOLUTION[2], n / 2 * RESOLUTION[1], n / 2 * RESOLUTION[0])
    assert all(assert_spine_neck_preserved(level, head, shaft).passed for level in levels)


def test_anisotropic_teasar_branch_morphometrics_and_export(tmp_path: Path) -> None:
    labels = np.zeros((7, 5, 16), dtype=np.uint64)
    labels[1:6, 2, 7] = 1
    labels[3, 2, 7:14] = 1
    labels[1:6, 4, 1] = 2
    skeletons = skeletonize_labels(labels, RESOLUTION, backend="scipy", dust_threshold=1)
    branched = skeletons[1]
    assert branched.backend == "scipy_teasar"
    assert branched.morphometrics.branch_points == 1
    assert branched.morphometrics.end_points == 3
    assert branched.morphometrics.num_components == 1
    assert branched.morphometrics.cable_length_nm == 184
    assert branched.morphometrics.tortuosity == pytest.approx(1)
    assert skeletons[2].morphometrics.cable_length_nm == 160
    path = tmp_path / "branch.swc"
    export_swc(branched, path, units="nm")
    rows = np.loadtxt(path)
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
    assert np.count_nonzero(rows[:, 6] == -1) == 1
    assert np.all(rows[:, 6] < rows[:, 0])
    swc_child = rows[rows[:, 6] > 0]
    parents = rows[swc_child[:, 6].astype(np.intp) - 1]
    assert np.linalg.norm(swc_child[:, 2:5] - parents[:, 2:5], axis=1).sum() == 184
    assert np.all(rows[:, 5] == 4)
    blob = export_precomputed_skeleton_bytes(branched)
    n, m = struct.unpack_from("<II", blob)
    assert len(blob) == 8 + n * 12 + m * 8
    np.testing.assert_array_equal(
        np.frombuffer(blob, "<f4", count=n * 3, offset=8).reshape(-1, 3), branched.vertices_nm
    )
    np.testing.assert_array_equal(
        np.frombuffer(blob, "<u4", offset=8 + n * 12).reshape(-1, 2), branched.edges
    )


def test_teasar_phantom_and_disconnected_dust(phantom: SyntheticEMPhantom) -> None:
    result = skeletonize_labels(
        phantom.neurite_labels, RESOLUTION, backend="scipy", dust_threshold=2
    )
    spine = result[1]
    assert spine.morphometrics.num_components == 1
    assert spine.morphometrics.branch_points > 0
    assert spine.morphometrics.tortuosity > 1
    labels = np.zeros((3, 5, 10), dtype=np.uint64)
    labels[0, 0, :4] = labels[2, 0, :3] = labels[1, 4, 0] = 1
    skel = skeletonize_labels(labels, RESOLUTION, backend="scipy", dust_threshold=1)[1]
    assert skel.morphometrics.num_components == 2
    assert skel.morphometrics.cable_length_nm == 20


def test_native_vtk_preserves_anisotropic_contact_and_neck(phantom: SyntheticEMPhantom) -> None:
    pytest.importorskip("vtk")
    vtk = mesh_labels(phantom.neurite_labels, RESOLUTION, options=SurfaceNetsOptions(backend="vtk"))
    assert vtk.backend == "vtk_surfacenets"
    assert vtk.meshes[phantom.spine_info.label_id].num_connected_components() == 1
    assert vtk.contacts[1, 2].area_nm2 > 0


def test_native_draco_shard_can_be_decoded(tmp_path: Path) -> None:
    pytest.importorskip("zmesh")
    pytest.importorskip("pyfqmr")
    draco = pytest.importorskip("DracoPy")
    labels = np.zeros((10, 12, 14), np.uint64)
    labels[1:9, 2:10, 2:12] = 1
    labels[3:7, 0:2, 4:8] = 5
    result = mesh_lod_pyramid(labels, tmp_path, RESOLUTION, num_lods=3, shard_bits=2)
    assert result.backend == "zmesh+pyfqmr+dracopy_sharded"
    assert (
        result.triangle_counts[1][0] > result.triangle_counts[1][1] > result.triangle_counts[1][2]
    )
    info = json.loads(result.info_path.read_text())
    assert info["@type"] == "neuroglancer_multilod_draco"
    data = (tmp_path / "1.shard").read_bytes()
    start, end = struct.unpack_from("<QQ", data)
    assert end - start == 2 * 24 and end + 16 == len(data)
    ids, offsets, sizes = np.frombuffer(data[16 + start :], "<u8").reshape(3, -1)
    assert np.cumsum(ids).tolist() == [1, 5]
    previous_end = 16
    for label, offset, size in zip((1, 5), offsets.tolist(), sizes.tolist(), strict=True):
        manifest_start = previous_end + offset
        previous_end = manifest_start + size
        index = data[manifest_start:previous_end]
        (lods,) = struct.unpack_from("<I", index, 24)
        assert lods == len(result.triangle_counts[label])
        lengths = [
            struct.unpack_from("<I", index, 28 + 20 * lods + 16 * i + 12)[0] for i in range(lods)
        ]
        cursor = manifest_start - sum(lengths)
        for lod, fragment in enumerate(lengths):
            decoded = draco.decode(data[cursor : cursor + fragment])
            position = decoded.get_attribute_by_type(draco.AttributeType.POSITION)
            assert position["data_type"] == draco.DataType.DT_INT32
            assert 0 <= decoded.points.min() <= decoded.points.max() <= 65535
            assert len(decoded.faces) == result.triangle_counts[label][lod]
            cursor += fragment


def test_native_kimimaro_returns_physical_xyz() -> None:
    pytest.importorskip("kimimaro")
    labels = np.zeros((7, 5, 5), dtype=np.uint64)
    labels[1:6, 2, 2] = 1
    skel = skeletonize_labels(labels, RESOLUTION, backend="kimimaro", voxel_offset=(2, 3, 4))[1]
    assert skel.backend == "kimimaro"
    assert skel.morphometrics.cable_length_nm == 160
    np.testing.assert_array_equal(skel.vertices_nm.min(axis=0), [26, 22, 140])
    np.testing.assert_array_equal(skel.vertices_nm.max(axis=0), [26, 22, 300])
