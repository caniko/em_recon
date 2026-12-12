from json import dumps, loads
from pathlib import Path
from subprocess import PIPE, run
from sys import executable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tifffile import imwrite
from typer.testing import CliRunner

from em_recon.config import IOConfig, StorageFormat
from em_recon.io.manifest import ReleaseManifest, file_fingerprint, tree_fingerprint
from em_recon.io.publishing import publish_release
from em_recon.io.store import VolumeStore
from em_recon.orchestration.cli import app
from em_recon.segmentation.instances import ExtractionOptions, extract_instances

_SPACING = (10.0, 20.0, 30.0)
_OFFSET = (-3, 5, 9)


def _release(
    root: Path,
    values: NDArray[np.float32],
    kind: str = "logits",
    *,
    format: StorageFormat = "zarr3",
) -> Path:
    io = IOConfig(format=format, chunk_shape=(4, 8, 8), shard_shape=(8, 16, 16))
    store = VolumeStore.create(
        root / "continuous",
        values.shape,
        values.dtype,
        resolution_nm=_SPACING,
        voxel_offset=_OFFSET,
        io=io,
    )
    store.write_region((0, 0, 0), values)
    (store.path / "field.json").write_text(dumps({"field_kind": kind}))
    (store.path / "coverage.json").write_text(dumps({"is_complete_global": True}))
    manifest = store.build_release_manifest(
        dataset_id="EMPIAR-12581",
        layer_name="continuous",
        revision="v1",
        license="CC0-1.0",
        visibility="public",
    )
    (root / "run.json").write_text(dumps({"output_kind": "global"}))
    (root / "release-manifest.json").write_text(manifest.model_dump_json())
    return root


def _invoke(source: Path, output: Path, *args: str) -> dict[str, Any]:
    result = CliRunner().invoke(
        app,
        ["extract-instances", "--input-release", str(source), "--output-store", str(output), *args],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    return loads(result.stdout)


def test_two_spheres_with_syn_db_handoff(tmp_path: Path) -> None:
    shape = (72, 22, 24)
    z, y, x = np.ogrid[:72, :22, :24]
    first = (z - 9) ** 2 + (y - 7) ** 2 + (x - 7) ** 2 <= 9
    second = (z - 64) ** 2 + (y - 11) ** 2 + (x - 12) ** 2 <= 16
    logits = np.full((2, *shape), -1, dtype=np.float32)
    logits[0] = 1  # Selecting the wrong channel would produce one giant component.
    logits[1, first | second] = 0
    logits[1, 0, 0, 0] = 1
    source = _release(tmp_path / "source", logits)
    before = tree_fingerprint(source).tree_blake3
    (source / ".ready").write_text(dumps({"tree_blake3": before}))
    output = tmp_path / "derived"
    handoff = tmp_path / "handoff.json"
    uri = "s3://syndb-etl/em-recon-releases/EMPIAR-12581/derived/segmentation"
    args = ("--channel", "1", "--layer-uri", uri, "--emit-syndb-manifest", str(handoff))

    report = _invoke(source, output, *args)
    assert report["instance_count"] == 2
    assert report["min_voxels"] == 64
    assert report["threshold"] == 0.0
    assert report["total_foreground_voxels"] == 123 + 257
    assert report["largest_instance_voxels"] == 257
    assert report["largest_instance_fraction"] == pytest.approx(257 / 380)
    assert report["foreground_fraction"] == pytest.approx(380 / np.prod(shape))
    assert report["instance_volume_um3"] == pytest.approx(
        {"min": 123 * 6e-6, "median": 190 * 6e-6, "max": 257 * 6e-6}
    )

    path = output / "segmentation"
    labels = VolumeStore.open(path)
    actual = labels.read_region((0, 0, 0), labels.shape)
    assert actual.dtype == np.uint32
    expected = first.astype(np.uint32) + 2 * second.astype(np.uint32)
    np.testing.assert_array_equal(actual, expected)
    metadata = loads((path / "zarr.json").read_text())
    assert metadata["zarr_format"] == 3
    ome = metadata["attributes"]["ome"]
    assert ome["version"] == "0.5"
    assert [axis["name"] for axis in ome["multiscales"][0]["axes"]] == list("zyx")
    assert labels.resolution_nm == _SPACING
    assert labels.voxel_offset == _OFFSET

    manifest = ReleaseManifest.model_validate_json(handoff.read_text())
    assert manifest == ReleaseManifest.model_validate_json(
        (output / "release-manifest.json").read_text()
    )
    assert (manifest.layer_uri, manifest.dtype, manifest.axis_order) == (uri, "uint32", "zyx")
    assert (manifest.dataset_id, manifest.revision, manifest.license) == (
        "EMPIAR-12581",
        "v1",
        "CC0-1.0",
    )
    assert (manifest.voxel_resolution_nm, manifest.voxel_offset, manifest.volume_shape) == (
        _SPACING,
        _OFFSET,
        shape,
    )
    fingerprint = tree_fingerprint(path)
    assert (manifest.blake3_hex, manifest.total_bytes) == (
        fingerprint.tree_blake3,
        fingerprint.total_bytes,
    )
    receipt = loads((output / "release_fingerprint.json").read_text())
    assert receipt["tree_blake3"] == tree_fingerprint(output).tree_blake3
    assert receipt["run_id"] == "derived"
    assert not (output / ".ready").exists()
    assert loads((output / "run.json").read_text())["source_release"]["tree_blake3"] == before
    assert tree_fingerprint(source).tree_blake3 == before
    assert _invoke(source, output, *args) == report
    assert loads((output / "release_fingerprint.json").read_text()) == receipt


def test_precomputed_continuous_release(tmp_path: Path) -> None:
    values = np.array([[[1, 1, -1, 1]]], dtype=np.float32)
    source = _release(tmp_path / "source", values, format="precomputed")
    output = tmp_path / "instances"
    _invoke(source, output, "--min-voxels", "1")

    labels = VolumeStore.open(output / "segmentation")
    assert labels.dtype == np.uint32
    assert (labels.shape, labels.resolution_nm, labels.voxel_offset) == (
        values.shape,
        _SPACING,
        _OFFSET,
    )
    np.testing.assert_array_equal(labels.read_region((0, 0, 0), labels.shape), [[[1, 1, 0, 2]]])
    assert loads((labels.path / "zarr.json").read_text())["attributes"]["ome"]["version"] == "0.5"


@pytest.mark.parametrize(("kind", "sign"), [("logits", 1), ("sdf", -1)])
def test_seeded_flood_separates_bridge_and_excludes_unseeded_island(
    tmp_path: Path, kind: str, sign: int
) -> None:
    values = np.full((71, 2, 2), -1, dtype=np.float32)
    values[60:68, 0, 0] = 0.25
    values[[60, 67, 70], 0, 0] = [2, 2, 0.25]
    source = _release(tmp_path / "source", sign * values, kind)
    output = tmp_path / "derived"
    args = ("--seed-threshold", str(sign), "--min-voxels", "1")
    report = _invoke(source, output, *args)
    assert report["instance_count"] == 2
    assert report["largest_instance_fraction"] == 0.5
    labels = VolumeStore.open(output / "segmentation")
    expected = np.zeros(values.shape, dtype=np.uint32)
    expected[60:64, 0, 0] = 1
    expected[64:68, 0, 0] = 2
    np.testing.assert_array_equal(labels.read_region((0, 0, 0), labels.shape), expected)
    assert _invoke(source, output, *args, "--max-instance-fraction", "0.5") == report
    with pytest.raises(ValueError, match="unrelated"):
        extract_instances(source, output, run_id="derived", options=ExtractionOptions(min_voxels=1))
    with pytest.raises(ValueError, match="strictly inside"):
        extract_instances(
            source,
            tmp_path / "invalid",
            run_id="bad",
            options=ExtractionOptions(seed_threshold=-sign),
        )


@pytest.mark.parametrize("value", [-1, 1])
def test_qc_blocks_empty_and_dominant_releases_on_retry(tmp_path: Path, value: int) -> None:
    source = _release(tmp_path / "source", np.full((4, 4, 4), value, dtype=np.float32))
    output = tmp_path / "derived"
    handoff = tmp_path / "handoff.json"
    args = [
        "extract-instances",
        "--input-release",
        str(source),
        "--output-store",
        str(output),
        "--max-instance-fraction",
        "0.90",
        "--emit-syndb-manifest",
        str(handoff),
    ]
    for _ in range(2):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 65
        assert ("nonempty" if value < 0 else "100.00%") in result.output
        assert not handoff.exists()
        assert not (output / ".ready").exists()
    report = loads((output / "instance-summary.json").read_text())
    assert report["largest_instance_fraction"] == (None if value < 0 else 1.0)


def test_seeded_flood_tie_and_no_seeds(tmp_path: Path) -> None:
    values = np.array([[[2, 0, 0, 0, 2]]], dtype=np.float32)
    source = _release(tmp_path / "source", values)
    output = tmp_path / "derived"
    _invoke(source, output, "--min-voxels", "1", "--seed-threshold", "2")
    labels = VolumeStore.open(output / "segmentation")
    np.testing.assert_array_equal(labels.read_region((0, 0, 0), labels.shape), [[[1, 1, 2, 2, 2]]])
    empty = _invoke(source, tmp_path / "empty", "--min-voxels", "1", "--seed-threshold", "3")
    assert empty["total_foreground_voxels"] == 0
    assert empty["largest_instance_fraction"] is None


def test_publish_rejects_missing_continuous_layer_target(tmp_path: Path) -> None:
    source = _release(tmp_path / "source", np.ones((2, 2, 2), dtype=np.float32))
    path = source / "release-manifest.json"
    prefix = "s3://bucket/release/"
    path.write_text(dumps({**loads(path.read_text()), "layer_uri": prefix + "segmentation"}))
    with pytest.raises(ValueError, match="missing release layer"):
        publish_release(
            source, prefix, "http://unused", "run", tree_fingerprint(source).tree_blake3
        )
    assert not (source / ".ready").exists()


def test_corrupt_source_does_not_create_release(tmp_path: Path) -> None:
    source = _release(tmp_path / "source", np.ones((2, 2, 2), dtype=np.float32))
    digest = tree_fingerprint(source).tree_blake3
    (source / ".ready").write_text(dumps({"tree_blake3": digest}))
    (source / "continuous" / "field.json").write_text(dumps({"field_kind": "sdf"}))
    output = tmp_path / "derived"
    with pytest.raises(ValueError, match="readiness fingerprint"):
        extract_instances(source, output, run_id="derived", options=ExtractionOptions())
    assert not output.exists()


@pytest.mark.parametrize(("sign", "inside"), [("negative", (0, 1)), ("positive", (1, 2))])
def test_sdf_sign(tmp_path: Path, sign: str, inside: tuple[int, int]) -> None:
    source = _release(tmp_path / "source", np.array([[[-1, 0, 1]]], dtype=np.float32), "sdf")
    output = tmp_path / "derived"
    _invoke(source, output, "--sdf-inside", sign, "--min-voxels", "1")
    labels = VolumeStore.open(output / "segmentation")
    expected = np.zeros(3, dtype=np.uint32)
    expected[list(inside)] = 1
    np.testing.assert_array_equal(labels.read_region((0, 0, 0), labels.shape).ravel(), expected)


@pytest.mark.parametrize(("neighbors", "count"), [(6, 3), (18, 2), (26, 1)])
def test_connectivity(tmp_path: Path, neighbors: int, count: int) -> None:
    logits = np.full((3, 3, 3), -1, dtype=np.float32)
    logits[0, 0, 0] = logits[0, 1, 1] = logits[1, 2, 2] = 2
    source = _release(tmp_path / "source", logits)
    report = _invoke(
        source,
        tmp_path / "derived",
        "--threshold",
        "1.5",
        "--connectivity",
        str(neighbors),
        "--min-voxels",
        "1",
    )
    assert report["instance_count"] == count


@pytest.mark.parametrize("format", ["ome", "tiff"])
def test_ground_truth_binary_overlap(tmp_path: Path, format: str) -> None:
    values = np.full((2, 2, 3), -1, dtype=np.float32)
    values[0, 0, :2] = 1
    values[1, 1, 2] = 1  # Filtered prediction at a GT-positive voxel.
    source = _release(tmp_path / "source", values)
    truth = np.zeros(values.shape, dtype=np.uint16)
    truth[0, 0, 0] = 300
    truth[1, 1, 2] = 600
    gt = tmp_path / "gt"
    if format == "ome":
        store = VolumeStore.create(
            gt, truth.shape, truth.dtype, resolution_nm=_SPACING, voxel_offset=_OFFSET
        )
        store.write_region((0, 0, 0), truth)
    else:
        gt = gt.with_suffix(".tif")
        imwrite(gt, truth, photometric="minisblack")
    report = _invoke(source, tmp_path / "derived", "--gt", str(gt), "--min-voxels", "2")
    assert report["ground_truth_qc"] == pytest.approx(
        {"dice": 0.5, "iou": 1 / 3, "intersection_voxels": 1, "ground_truth_foreground_voxels": 2}
    )


def test_publish_model_only_writes_verified_json_to_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "s5cmd"
    cli.write_text(
        f"#!{executable}\n"
        + """
import sys
from pathlib import Path
from shutil import copyfile

command = sys.argv[3]
if command == 'cp':
    copyfile(sys.argv[-2], Path(sys.argv[-1]).name)
    print('cp', sys.argv[-2], sys.argv[-1])
elif command == 'cat':
    sys.stdout.buffer.write(Path(Path(sys.argv[-1]).name).read_bytes())
elif command != '--json':
    raise SystemExit(2)
"""
    )
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.pt"
    weights.write_bytes(b"fixture model")
    receipt = model / "train-receipt.json"
    receipt.write_text(dumps({"model_blake3": file_fingerprint(weights)[0]}))
    entry = "from em_recon.orchestration.cli import app; app()"
    command = [
        executable,
        "-c",
        entry,
        "publish-model",
        "--path",
        str(model),
        "--destination",
        "s3://bucket/model/",
        "--endpoint-url",
        "http://unused",
    ]
    with (tmp_path / "publish-receipt.json").open("w") as target:
        result = run(command, cwd=tmp_path, stdout=target, stderr=PIPE, check=True, text=True)
    published = loads((tmp_path / "publish-receipt.json").read_text())
    assert (
        published
        == loads((tmp_path / ".ready").read_text())
        == {
            "model_blake3": file_fingerprint(weights)[0],
            "receipt_blake3": file_fingerprint(receipt)[0],
        }
    )
    assert "cp " in result.stderr
