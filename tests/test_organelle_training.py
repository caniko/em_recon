from json import dumps, loads
from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts
from blake3 import blake3
from tifffile import imwrite
from typer.testing import CliRunner

from em_recon.io.store import VolumeStore
from em_recon.orchestration.cli import app
from em_recon.orchestration.hybrid_runner import load_torch_predictor
from em_recon.segmentation.models import ResidualUNet3D
from em_recon.segmentation.training import _masked_loss, _open_volume


def test_train_organelle_cli_export_and_validate(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    z, y, x = np.indices((11, 8, 8))
    labels = np.where((y >= 3) & (x >= 4), 500 + z, 0).astype(np.uint16)
    raw = np.where(labels != 0, 220, 32).astype(np.uint8)
    labels[:, :2, :] = 255
    labels[10] = np.where(x[10] % 2, labels[10], 255)
    raw_path = tmp_path / "raw.tif"
    imwrite(raw_path, raw, photometric="minisblack", compression="deflate")
    label_dir = tmp_path / "labels"
    label_dir.mkdir()
    for i, plane in enumerate(labels):
        imwrite(label_dir / f"slice{i}.tif", plane)

    runner = CliRunner()
    output = tmp_path / "training"
    args = [
        "train-organelle",
        "--raw",
        str(raw_path),
        "--labels",
        str(label_dir),
        "--output-dir",
        str(output),
        "--dataset-id",
        "synthetic",
        "--revision",
        "v1",
        "--license",
        "CC0-1.0",
        "--unknown-sentinel",
        "255",
        "--patch-shape",
        "3,8,8",
        "--val-fraction",
        "0.36",
        "--epochs",
        "2",
        "--steps-per-epoch",
        "2",
        "--seed",
        "42",
        "--device",
        "cpu",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    receipt = loads((output / "train-receipt.json").read_text())
    weights = output / "model.pt"
    assert receipt["model_blake3"] == blake3(weights.read_bytes()).hexdigest()
    architecture = ResidualUNet3D(mode="organelle_continuous")
    model = load_torch_predictor(weights, architecture).eval()
    state = torch.load(weights, weights_only=True)
    keys = model.load_state_dict(state, strict=True)
    assert keys.missing_keys == keys.unexpected_keys == []

    # Evaluate the exported epoch independently, including a one-plane tail tile.
    normalized = torch.from_numpy(raw[None, None].astype(np.float32) / 255)
    with torch.inference_mode():
        pred = torch.cat((model(normalized[:, :, 7:10]), model(normalized[:, :, 10:])), dim=2)
    known = labels[7:] != 255
    pred_mask = (pred.numpy()[0, 0] >= 0) & known
    truth = (labels[7:] > 0) & known
    best = receipt["validation"]["best"]
    intersection = np.count_nonzero(pred_mask & truth)
    assert best["dice"] == pytest.approx(2 * intersection / (pred_mask.sum() + truth.sum()))
    assert best["iou"] == pytest.approx(intersection / np.count_nonzero(pred_mask | truth))
    assert best["supervised_voxels"] == np.count_nonzero(known)

    again = tmp_path / "same-seed"
    args[args.index(str(output))] = str(again)
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    repeat = torch.load(again / "model.pt", weights_only=True)
    assert all(torch.equal(value, repeat[name]) for name, value in state.items())


def test_unknown_logits_do_not_contribute_loss_or_gradient() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([-1.0, 4.0, 2.0], requires_grad=True)
    target = torch.tensor([0.0, 0.0, 1.0])
    known = torch.tensor([True, False, True])
    loss = _masked_loss(torch, logits, target, known)
    observed = logits[known].sigmoid()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits[known], target[known])
    expected = bce + 1 - (2 * observed[1] + 1) / (observed.sum() + 2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad[1] == 0
    assert logits.grad[0] > 0 > logits.grad[2]


@pytest.mark.parametrize("train_known", [True, False])
def test_training_rejects_unsupervised_split(tmp_path: Path, train_known: bool) -> None:
    pytest.importorskip("torch")
    raw = np.zeros((4, 4, 4), dtype=np.uint8)
    labels = np.full_like(raw, 255)
    labels[: 2 if train_known else 0] = 1
    raw_path, labels_path = tmp_path / "raw.tif", tmp_path / "labels.tif"
    imwrite(raw_path, raw, photometric="minisblack")
    imwrite(labels_path, labels, photometric="minisblack")
    output = tmp_path / "output"
    result = CliRunner().invoke(
        app,
        [
            "train-organelle",
            "--raw",
            str(raw_path),
            "--labels",
            str(labels_path),
            "--output-dir",
            str(output),
            "--dataset-id",
            "synthetic",
            "--revision",
            "v1",
            "--license",
            "CC0-1.0",
            "--unknown-sentinel",
            "255",
            "--patch-shape",
            "2,4,4",
            "--val-fraction",
            "0.5",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
        ],
    )
    assert result.exit_code == 2, result.output
    expected = (
        "validation split has no labeled foreground"
        if train_known
        else "too few supervised patches"
    )
    assert expected in " ".join(result.output.split())
    assert not output.exists()


@pytest.mark.parametrize("version", [2, 3])
def test_organelle_reads_ome_level_patches(tmp_path: Path, version: int) -> None:
    path = tmp_path / "sample.ome.zarr"
    data = np.arange(60, dtype=np.uint16).reshape(1, 3, 4, 5)
    if version == 3:
        store = VolumeStore.create(path, data.shape, data.dtype, resolution_nm=(5, 5, 5))
        store.write_region((0, 0, 0), data)
    else:
        level = path / "scale0"
        array = ts.open(
            {
                "driver": "zarr",
                "kvstore": {"driver": "file", "path": f"{level}/"},
                "metadata": {"shape": data.shape, "chunks": (1, 2, 3, 3), "dtype": "<u2"},
            },
            create=True,
        ).result()
        array.write(data).result()
        (path / ".zattrs").write_text(
            dumps(
                {
                    "multiscales": [
                        {
                            "version": "0.4",
                            "axes": [{"name": axis} for axis in "czyx"],
                            "datasets": [{"path": "scale0"}],
                        }
                    ]
                }
            )
        )
    region = (slice(1, 3), slice(1, 4), slice(2, 5))
    source = _open_volume(path)
    np.testing.assert_array_equal(source.read(region), data[0][region])
