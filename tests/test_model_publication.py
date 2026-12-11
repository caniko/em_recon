from json import dumps, loads
from pathlib import Path
from sys import executable

import pytest
import yaml
from blake3 import blake3

from em_recon.config import PipelineConfig
from em_recon.io.publishing import publish_model

ROOT = Path(__file__).resolve().parents[1]


def test_fibsem_5nm_nautilus_preset_matches_pipeline_config() -> None:
    deploy = ROOT / "deploy/nautilus"
    filename = "fibsem_5nm_isotropic.yaml"
    presets = yaml.safe_load((deploy / "em-recon-configmap.yaml").read_text())["data"]
    cluster = PipelineConfig.model_validate(yaml.safe_load(presets[filename]))
    local = PipelineConfig.from_yaml(ROOT / "configs" / filename)
    assert cluster.model_dump(exclude={"hardware"}) == local.model_dump(exclude={"hardware"})
    assert local.anisotropy.voxel_resolution_nm == (5.0, 5.0, 5.0)


def test_publish_model_verifies_remote_bytes_before_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the s5cmd process boundary with a filesystem transport, no S3 calls.
    remote = tmp_path / "remote"
    remote.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "s5cmd"
    cli.write_text(
        f"#!{executable}\n"
        + """
import json
import os
import sys
from pathlib import Path

args = sys.argv[3:]
root = Path(os.environ['FAKE_S3'])
if args[:2] == ['--json', 'ls']:
    prefix = args[-1][:-1]
    for obj in root.iterdir():
        print(json.dumps({'key': prefix + obj.name, 'size': obj.stat().st_size}))
elif args[0] == 'cp':
    source, dest = args[-2:]
    name = dest.rsplit('/', 1)[-1]
    data = Path(source).read_bytes()
    if os.getenv('CORRUPT_RECEIPT') and name == 'train-receipt.json':
        data = b'!' + data[1:]
    (root / name).write_bytes(data)
elif args[0] == 'cat':
    sys.stdout.buffer.write((root / args[-1].rsplit('/', 1)[-1]).read_bytes())
else:
    raise SystemExit(args)
"""
    )
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.setenv("FAKE_S3", str(remote))
    root = tmp_path / "artifacts"
    root.mkdir()
    model = b"model contents"
    model_hash = blake3(model).hexdigest()
    (root / "model.pt").write_bytes(model)
    receipt = root / "train-receipt.json"
    receipt.write_text(dumps({"model_blake3": "a" * 64}))
    uri, endpoint = "s3://syndb-etl/models/fixture/", "http://unused"
    with pytest.raises(ValueError, match="does not match the BLAKE3"):
        publish_model(root, uri, endpoint)
    assert not list(remote.iterdir())

    receipt.write_text(dumps({"model_blake3": model_hash}))
    monkeypatch.setenv("CORRUPT_RECEIPT", "1")
    with pytest.raises(ValueError, match="remote model artifact checksum mismatch: train-receipt"):
        publish_model(root, uri, endpoint)
    assert not (remote / ".ready").exists()

    monkeypatch.delenv("CORRUPT_RECEIPT")
    publish_model(root, uri, endpoint)
    assert loads((remote / ".ready").read_text()) == {
        "model_blake3": model_hash,
        "receipt_blake3": blake3(receipt.read_bytes()).hexdigest(),
    }
    # An already-ready artifact must be verified, never silently overwritten.
    (remote / "model.pt").write_bytes(b"!" + model[1:])
    with pytest.raises(ValueError, match="remote model artifact checksum mismatch: model.pt"):
        publish_model(root, uri, endpoint)
    assert (remote / "model.pt").read_bytes() == b"!" + model[1:]
