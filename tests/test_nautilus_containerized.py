"""CPU-sized qualification of the Nautilus CLI, artifact contract and job templates."""

from json import dumps, loads
from pathlib import Path
from sys import modules
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import tensorstore as ts
import yaml
from blake3 import blake3
from tifffile import imwrite
from typer.testing import CliRunner

from em_recon.config import AnisotropyConfig, HardwareConfig, IOConfig, PipelineConfig
from em_recon.io.manifest import ReleaseManifest
from em_recon.io.staging import fingerprint_tree, stage_input, stage_tiff_stack_to_zarr
from em_recon.io.store import VolumeStore
from em_recon.orchestration.cli import app
from em_recon.orchestration.hybrid_runner import (
    ChunkCheckpointStore,
    HybridPipelineRunner,
    PipelineRelease,
)

_SPACING = (8.0, 8.0, 8.0)


def test_fingerprint_canonical_bytes_and_exclusions(tmp_path: Path) -> None:
    files = {"a": b"alpha", "nested/.ready": b"included", "nested/é": b"xy"}
    one, two = tmp_path / "one", tmp_path / "two"
    for root, entries in [(one, files), (two, dict(reversed(list(files.items()))))]:
        for name, body in entries.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
    for name in (
        ".ready",
        "input_fingerprint.json",
        "release_fingerprint.json",
        "nested/.tmp-data",
    ):
        (two / name).write_bytes(b"not hashed")
    expected = blake3(b"em-recon-tree-v1\n")
    for name in sorted(files, key=str.encode):
        body = files[name]
        expected.update(f"{name}\0{len(body)}\0{blake3(body).hexdigest()}\n".encode())
    assert fingerprint_tree(one) == fingerprint_tree(two) == expected.hexdigest()
    (two / ".ready").unlink()
    (two / ".ready").symlink_to(one / "a")
    with pytest.raises(ValueError, match="symlink"):
        fingerprint_tree(two)


def test_stage_tiff_and_zarr_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "tiffs"
    source.mkdir()
    voxels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    imwrite(source / "slice10.tiff", voxels[1:], photometric="minisblack", metadata={"axes": "ZYX"})
    imwrite(source / "slice2.tif", voxels[0], photometric="minisblack", compression="lzw")
    output = tmp_path / "staged"
    receipt = stage_tiff_stack_to_zarr(source, output, _SPACING)
    fingerprint = fingerprint_tree(output)
    assert receipt == loads((output / "input_fingerprint.json").read_text())
    assert receipt["algorithm"] == "em-recon-tree-v1"
    assert receipt["tree_blake3"] == receipt["input_tree_blake3"] == fingerprint
    assert receipt["file_count"] == 3
    assert receipt["shape"] == [3, 4, 5] and receipt["dtype"] == "uint16"
    assert loads((output / ".ready").read_text()) == {"tree_blake3": fingerprint}
    assert stage_tiff_stack_to_zarr(source, output, _SPACING) == receipt
    copied = tmp_path / "copied"
    stage_input(
        "zarr", str(output), copied, _SPACING, dataset_id="em", run_id="run-1", revision="v1"
    )
    for root in (output, copied):
        store = VolumeStore.open(root)
        assert store.resolution_nm == _SPACING
        np.testing.assert_array_equal(store.read_region((0, 0, 0), store.shape), voxels)
        group = loads((root / "zarr.json").read_text())
        assert group["attributes"]["ome"]["version"] == "0.5"
        array = loads((root / "0/zarr.json").read_text())
        assert array["codecs"][0]["name"] == "sharding_indexed"


def _write_tczyx(root: Path, version: str, values: np.ndarray) -> None:
    root.mkdir()
    axes = list("tczyx")
    multiscale = {
        "axes": [
            {"name": name, "type": axis_type}
            for name, axis_type in zip(
                axes, ("time", "channel", "space", "space", "space"), strict=True
            )
        ],
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 8, 5, 5]}],
            }
        ],
    }
    metadata: dict[str, object]
    if version == "0.4":
        (root / ".zgroup").write_text(dumps({"zarr_format": 2}))
        (root / ".zattrs").write_text(dumps({"multiscales": [multiscale | {"version": version}]}))
        driver = "zarr"
        metadata = {"shape": values.shape, "chunks": values.shape, "dtype": "<u2"}
    else:
        ome = {"version": version, "multiscales": [multiscale]}
        (root / "zarr.json").write_text(
            dumps({"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}})
        )
        driver = "zarr3"
        metadata = {"shape": values.shape, "data_type": "uint16", "dimension_names": axes}
    array = ts.open(
        {
            "driver": driver,
            "kvstore": {"driver": "file", "path": f"{root / '0'}/"},
            "metadata": metadata,
        },
        create=True,
    ).result()
    array.write(values).result()


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_stage_single_timepoint_tczyx(tmp_path: Path, version: str) -> None:
    source = tmp_path / "dauer_E2.zarr"
    voxels = np.arange(60, dtype=np.uint16).reshape(1, 1, 3, 4, 5)
    _write_tczyx(source, version, voxels)
    output = tmp_path / "staged"
    spacing = (8.0, 5.0, 5.0)
    receipt = stage_input("zarr", str(source), output, spacing)
    store = VolumeStore.open(output)
    assert receipt["shape"] == [1, 3, 4, 5]
    assert (store.array_shape, store.shape, store.resolution_nm) == (
        (1, 3, 4, 5),
        (3, 4, 5),
        spacing,
    )
    np.testing.assert_array_equal(store.read_region((0, 0, 0), store.shape), voxels[0])


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_stage_rejects_multiple_timepoints(tmp_path: Path, version: str) -> None:
    source = tmp_path / "time_series.zarr"
    _write_tczyx(source, version, np.zeros((2, 1, 3, 4, 5), dtype=np.uint16))
    output = tmp_path / "staged"
    with pytest.raises(ValueError, match="requires T=1, got T=2"):
        stage_input("zarr", str(source), output, _SPACING)
    assert not output.exists()


def test_stage_requires_extracted_ome_zarr(tmp_path: Path) -> None:
    source = tmp_path / "dauer_E2.zarr.zip"
    with ZipFile(source, "w"):
        pass
    with pytest.raises(ValueError, match="extract the ZIP archive and pass the OME-Zarr directory"):
        stage_input("zarr", str(source), tmp_path / "staged", _SPACING)


@pytest.fixture
def pipeline(tmp_path: Path) -> tuple[PipelineConfig, VolumeStore]:
    config = PipelineConfig(
        anisotropy=AnisotropyConfig(voxel_resolution_nm=_SPACING),
        io=IOConfig(chunk_shape=(2, 4, 4), shard_shape=(4, 4, 4), pin_memory=False),
        hardware=HardwareConfig(device="cpu", num_cpu_workers=1),
    )
    store = VolumeStore.create(tmp_path / "input", (4, 4, 4), np.uint8, resolution_nm=_SPACING)
    store.write_region((0, 0, 0), np.full((4, 4, 4), 170, dtype=np.uint8))
    return config, store


def _run_options(tmp_path: Path, source: VolumeStore) -> list[str]:
    return [
        "run",
        "--config",
        str(tmp_path / "config.yaml"),
        "--input-store",
        str(source.path),
        "--output-store",
        str(tmp_path / "release"),
        "--checkpoint-dir",
        str(tmp_path / "checkpoints"),
        "--dataset-id",
        "em",
        "--revision",
        "v1",
        "--license",
        "CC0-1.0",
        "--no-geometry",
    ]


@pytest.mark.parametrize("product", ["continuous", "segmentation"])
def test_chunks_only_then_weightless_finalize(
    product: str,
    pipeline: tuple[PipelineConfig, VolumeStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, source = pipeline
    if product == "continuous":
        settings = config.segmentation.model_copy(update={"mode": "organelle_continuous"})
        config = config.model_copy(update={"segmentation": settings})
    path = tmp_path / "config.yaml"
    runner = CliRunner()
    config.to_yaml(path)
    fingerprint = fingerprint_tree(source.path)
    common = [
        *_run_options(tmp_path, source),
        "--input-fingerprint",
        fingerprint,
        "--orchestrator",
        "k8s_indexed",
        "--release-uri",
        "s3://bucket/em/run/",
    ]
    for index in range(2):
        result = runner.invoke(
            app,
            [
                *common,
                "--reference-predictor",
                "--chunks-only",
                "--shard-count",
                "2",
                "--shard-index",
                str(index),
            ],
        )
        assert result.exit_code == 0, result.exception
    assert not (tmp_path / "release").exists()
    assert not list(tmp_path.rglob("*.pt"))
    config.model_copy(update={"hardware": HardwareConfig(device="cuda")}).to_yaml(path)
    monkeypatch.setitem(
        modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    result = runner.invoke(app, [*common, "--finalize-only", "--model-revision", "reference-v1"])
    assert result.exit_code == 0, result.exception
    release = tmp_path / "release"
    manifest_bytes = (release / "release-manifest.json").read_bytes()
    manifest = ReleaseManifest.model_validate_json(manifest_bytes)
    assert manifest.volume_shape == source.shape and manifest.voxel_resolution_nm == _SPACING
    assert manifest.layer_name == product
    assert manifest.layer_uri == f"s3://bucket/em/run/{product}"
    labels = release / product
    assert loads((labels / "zarr.json").read_text())["attributes"]["ome"]["version"] == "0.5"
    assert loads((labels / "0/zarr.json").read_text())["codecs"][0]["name"] == "sharding_indexed"
    assert manifest.blake3_hex == fingerprint_tree(labels)
    assert loads((release / "qc.json").read_text())["chunks_expected"] == 2
    assert loads((release / "run.json").read_text())["input_tree_blake3"] == fingerprint
    retry = runner.invoke(app, [*common, "--finalize-only", "--model-revision", "reference-v1"])
    assert retry.exit_code == 0, retry.exception
    assert (release / "release-manifest.json").read_bytes() == manifest_bytes
    both = runner.invoke(app, [*common, "--finalize-only", "--chunks-only"])
    assert both.exit_code == 2 and "mutually exclusive" in both.output
    conflict = runner.invoke(app, [*common, "--layer-uri", "s3://bucket/em/other"])
    assert conflict.exit_code == 2 and "mutually exclusive" in conflict.output


def test_checkpoint_rejects_replaced_bytes_at_same_path(
    pipeline: tuple[PipelineConfig, VolumeStore],
    tmp_path: Path,
) -> None:
    config, source = pipeline
    config.to_yaml(tmp_path / "config.yaml")
    runner = CliRunner()
    options = [*_run_options(tmp_path, source), "--chunks-only", "--reference-predictor"]
    first = runner.invoke(app, options)
    assert first.exit_code == 0, first.exception
    prior = fingerprint_tree(source.path)
    source.write_region((0, 0, 0), np.full((4, 4, 4), 150, dtype=np.uint8))
    stale = runner.invoke(app, [*options, "--input-fingerprint", prior])
    assert isinstance(stale.exception, ValueError)
    assert "--input-fingerprint does not match" in str(stale.exception)
    stale = runner.invoke(app, options)
    assert isinstance(stale.exception, ValueError)
    assert "different input_tree_blake3" in str(stale.exception)
    metadata = loads((tmp_path / "checkpoints/pipeline.json").read_text())
    assert metadata["input_tree_blake3"] == prior and not (tmp_path / "release").exists()


def test_cuda_fails_before_checkpointing(
    pipeline: tuple[PipelineConfig, VolumeStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, source = pipeline
    config = config.model_copy(update={"hardware": HardwareConfig(device="cuda")})
    monkeypatch.setitem(
        modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    checkpoints = ChunkCheckpointStore(tmp_path / "checkpoints")
    with pytest.raises(RuntimeError, match=r"torch\.cuda\.is_available\(\) is False"):
        HybridPipelineRunner(config, model_revision="v1").run(
            source,
            tmp_path / "release",
            checkpoints,
            PipelineRelease("em", "v1", "CC0-1.0"),
            chunks_only=True,
        )
    assert not checkpoints.path.exists()


def test_nautilus_manifests() -> None:
    directory = Path(__file__).resolve().parents[1] / "deploy/nautilus"
    docs = {path.stem: yaml.safe_load(path.read_text()) for path in directory.glob("*.yaml")}
    assert all(doc["metadata"]["namespace"] == "syndb" for doc in docs.values())
    pvc = docs["em-recon-pvc"]
    assert pvc["metadata"]["name"] == "em-recon-shared-rwx"
    assert pvc["kind"] == "PersistentVolumeClaim"
    assert pvc["spec"]["accessModes"] == ["ReadWriteMany"]
    assert pvc["spec"]["storageClassName"] == "rook-cephfs"
    assert pvc["spec"]["resources"]["requests"]["storage"] == "500Gi"
    config = docs["em-recon-configmap"]
    assert config["kind"] == "ConfigMap"
    assert {"fibsem_isotropic.yaml", "sstem_anisotropic.yaml"} <= config["data"].keys()
    for body in config["data"].values():
        parsed = PipelineConfig.model_validate(yaml.safe_load(body))
        assert parsed.hardware.device == "cuda" and parsed.io.sharded

    images = set()
    for name in ("stage-input", "indexed", "finalize", "train-organelle", "extract-instances"):
        doc = docs[f"em-recon-{name}-job"]
        assert doc["apiVersion"] == "batch/v1" and doc["kind"] == "Job"
        pod = doc["spec"]["template"]["spec"]
        assert pod["imagePullSecrets"] == [{"name": "dockerhub-credentials"}]
        assert any(
            volume.get("persistentVolumeClaim", {}).get("claimName") == "em-recon-shared-rwx"
            for volume in pod["volumes"]
        )
        (container,) = pod["containers"]
        images.add(container["image"])
        env = {entry["name"]: entry for entry in container["env"]}
        assert env["S3_ENDPOINT_URL"]["value"] == "http://rook-ceph-rgw-nautiluss3.rook"
        for var, key in [
            ("AWS_ACCESS_KEY_ID", "s3_access_key_id"),
            ("AWS_SECRET_ACCESS_KEY", "s3_secret_key"),
        ]:
            assert env[var]["valueFrom"]["secretKeyRef"] == {
                "name": "syndb-api-secrets",
                "key": key,
            }
        script = container["args"][0]
        if name == "indexed":
            assert doc["spec"]["completionMode"] == "Indexed"
            assert "--chunks-only" in script and '"/shared/$RUN_ID/input"' in script
            assert ' --input-fingerprint "$INPUT_TREE_BLAKE3"' in script
            assert env["JOB_COMPLETION_COUNT"]["value"] == str(doc["spec"]["completions"])
        if name == "train-organelle":
            assert pod["priorityClassName"] == "opportunistic"
            volumes = {volume["name"]: volume for volume in pod["volumes"]}
            assert volumes["dshm"]["emptyDir"] == {"medium": "Memory", "sizeLimit": "8Gi"}
        if name in {"indexed", "train-organelle"}:
            node_affinity = pod["affinity"]["nodeAffinity"]
            required = node_affinity["requiredDuringSchedulingIgnoredDuringExecution"]
            assert required["nodeSelectorTerms"][0]["matchExpressions"][0] == {
                "key": "nvidia.com/gpu.memory",
                "operator": "Gt",
                "values": ["15000"],
            }
            preferred = node_affinity["preferredDuringSchedulingIgnoredDuringExecution"]
            assert preferred[0]["preference"]["matchExpressions"][0] == {
                "key": "nvidia.com/gpu.product",
                "operator": "In",
                "values": [
                    "NVIDIA-A100-SXM4-80GB",
                    "NVIDIA-A100-80GB-PCIe",
                    "NVIDIA-L40S",
                    "NVIDIA-RTX-A6000",
                    "NVIDIA-A40",
                    "NVIDIA-GeForce-RTX-4090",
                    "NVIDIA-GeForce-RTX-3090",
                ],
            }
            assert container["resources"] == {
                "requests": {
                    "cpu": "5",
                    "memory": "30Gi",
                    "ephemeral-storage": "30Gi",
                    "nvidia.com/gpu": "1",
                },
                "limits": {
                    "cpu": "6",
                    "memory": "36Gi",
                    "ephemeral-storage": "36Gi",
                    "nvidia.com/gpu": "1",
                },
            }
        else:
            assert all(
                "nvidia.com/gpu" not in resources for resources in container["resources"].values()
            )
        if name == "finalize":
            assert '--finalize-only --model-revision "$MODEL_BLAKE3"' in script
            assert "--model " not in script and "MODEL_URI" not in env
            assert "em-recon publish-release" in script
    assert len(images) == 1 and next(iter(images)).startswith("docker.io/caniko/em-recon@sha256:")

    build = docs["em-recon-image-build-job"]["spec"]["template"]["spec"]
    (kaniko,) = build["containers"]
    assert kaniko["image"] == "gcr.io/kaniko-project/executor:v1.23.2"
    assert "--digest-file=/dev/termination-log" in kaniko["args"]
    assert kaniko["securityContext"] == {
        "runAsUser": 0,
        "allowPrivilegeEscalation": False,
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    assert build["volumes"][0]["secret"]["secretName"] == "dockerhub-push"
    assert kaniko["volumeMounts"][0]["mountPath"] == "/kaniko/.docker/config.json"
