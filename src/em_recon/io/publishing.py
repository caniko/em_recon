"""Publish immutable releases and trained models to S3 after content verification."""

from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_EX, flock
from json import dumps, loads
from os import replace
from pathlib import Path
from re import fullmatch
from shlex import join
from subprocess import PIPE, Popen, check_output, run
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from blake3 import blake3

from em_recon.io.manifest import ReleaseManifest, file_fingerprint, tree_files, tree_fingerprint

_RELEASE_RECEIPT = "release_fingerprint.json"
_READY = ".ready"


def _list_objects(s5: list[str], prefix: str) -> dict[str, int]:
    result = run([*s5, "--json", "ls", f"{prefix}*"], capture_output=True, text=True)
    if result.returncode and not result.stdout:
        errors = [loads(line) for line in result.stderr.splitlines()]
        if errors and all(record.get("error") == "no object found" for record in errors):
            return {}
    result.check_returncode()
    return {
        item["key"].removeprefix(prefix): item.get("size", 0)
        for item in map(loads, result.stdout.splitlines())
    }


def _remote_fingerprint(s5: list[str], uri: str) -> tuple[str, int]:
    with Popen([*s5, "cat", "--raw", "--concurrency", "1", uri], stdout=PIPE) as process:
        digest = blake3()
        size = 0
        assert process.stdout is not None
        while block := process.stdout.read(1024 * 1024):
            digest.update(block)
            size += len(block)
        if code := process.wait():
            raise RuntimeError(f"s5cmd cat failed ({code}): {uri}")
    return digest.hexdigest(), size


def _s3_prefix(destination: str) -> str:
    address = urlsplit(destination)
    if (
        address.scheme != "s3"
        or not address.netloc
        or address.query
        or address.fragment
        or not fullmatch(r"(?:/[A-Za-z0-9._-]+)+/?", address.path)
        or any(part in {".", ".."} for part in address.path.split("/"))
    ):
        raise ValueError("destination must be an unambiguous s3://bucket/release-prefix/")
    return destination.rstrip("/") + "/"


def publish_release(
    root: Path,
    destination: str,
    endpoint_url: str,
    run_id: str,
    expected_digest: str,
) -> None:
    """Publish a run's release once; a retry verifies an already committed release."""
    prefix = _s3_prefix(destination)
    s5 = ["s5cmd", "--endpoint-url", endpoint_url]
    # The lock is outside the release. Retries on other pods share the same RWX filesystem.
    with (root.parent / f".{root.name}.publish.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        fingerprint = tree_fingerprint(root)
        if fingerprint.tree_blake3 != expected_digest:
            raise ValueError("release tree does not match the expected BLAKE3 fingerprint")
        manifest = ReleaseManifest.model_validate_json((root / "release-manifest.json").read_text())
        if loads((root / "run.json").read_text())["output_kind"] != "global":
            raise ValueError("only finalized global releases can be published")
        if manifest.layer_uri.startswith(prefix):
            product = manifest.layer_uri.removeprefix(prefix).rstrip("/")
            if product not in {"continuous", "segmentation"} or not (root / product).is_dir():
                raise ValueError(
                    f"manifest points to a missing release layer: {manifest.layer_uri}"
                )
        sidecar = fingerprint.sidecar(
            dataset_id=manifest.dataset_id, run_id=run_id, revision=manifest.revision
        )
        ready = {"tree_blake3": fingerprint.tree_blake3}
        with TemporaryDirectory(dir=root.parent, prefix=".tmp-publish-") as temporary:
            work = Path(temporary)
            receipt = work / _RELEASE_RECEIPT
            receipt.write_text(dumps(sidecar, sort_keys=True) + "\n")
            marker = work / _READY
            marker.write_text(dumps(ready, sort_keys=True) + "\n")
            sources = {relative.as_posix(): root / relative for relative in tree_files(root)}
            sources[_RELEASE_RECEIPT] = receipt
            remote = _list_objects(s5, prefix)
            committed = _READY in remote
            if committed:
                remote_ready = loads(check_output([*s5, "cat", "--raw", prefix + _READY]))
                if remote_ready != ready:
                    raise ValueError("destination already contains a different immutable release")
            else:
                if remote.keys() - sources.keys():
                    raise ValueError(
                        "destination contains unexpected objects; use a new run prefix"
                    )
                batch = work / "upload.s5cmd"
                with batch.open("w") as commands:
                    for key, path in sources.items():
                        commands.write(
                            join(["cp", "--raw", "--concurrency", "1", str(path), prefix + key])
                            + "\n"
                        )
                run([*s5, "--numworkers", "16", "run", str(batch)], check=True)
                remote = _list_objects(s5, prefix)
            expected_sizes = {key: path.stat().st_size for key, path in sources.items()}
            if committed:
                remote.pop(_READY)
            if remote != expected_sizes:
                raise ValueError(
                    "remote release object names, count or sizes differ from the manifest"
                )

            def verify(key: str) -> None:
                if _remote_fingerprint(s5, prefix + key) != file_fingerprint(sources[key]):
                    raise ValueError(f"remote release object checksum mismatch: {key}")

            with ThreadPoolExecutor(max_workers=12) as pool:
                for _ in pool.map(verify, sources):
                    pass
            replace(receipt, root / _RELEASE_RECEIPT)
            if not committed:
                run([*s5, "cp", "--raw", str(marker), prefix + _READY], check=True)
            replace(marker, root / _READY)


def publish_model(root: Path, destination: str, endpoint_url: str) -> dict[str, str]:
    """Upload a training export and publish readiness only after remote BLAKE3 checks."""
    prefix = _s3_prefix(destination)
    s5 = ["s5cmd", "--endpoint-url", endpoint_url]
    weights = root / "model.pt"
    receipt = root / "train-receipt.json"
    with (root.parent / f".{root.name}.publish.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        expected = {path.name: file_fingerprint(path) for path in (weights, receipt)}
        if loads(receipt.read_text())["model_blake3"] != expected[weights.name][0]:
            raise ValueError("model.pt does not match the BLAKE3 in its training receipt")
        ready = {
            "model_blake3": expected[weights.name][0],
            "receipt_blake3": expected[receipt.name][0],
        }
        remote = _list_objects(s5, prefix)
        committed = _READY in remote
        if remote.keys() - (expected.keys() | {_READY}):
            raise ValueError("destination contains unexpected objects; use a new run prefix")
        if committed:
            if loads(check_output([*s5, "cat", "--raw", prefix + _READY])) != ready:
                raise ValueError("destination already contains a different immutable model")
        else:
            for name in expected:
                # Keep the CLI's stdout reserved for the JSON receipt.
                run([*s5, "cp", "--raw", str(root / name), prefix + name], check=True, stdout=2)
        for name, fingerprint in expected.items():
            if _remote_fingerprint(s5, prefix + name) != fingerprint:
                raise ValueError(f"remote model artifact checksum mismatch: {name}")
        if not committed:
            with TemporaryDirectory(dir=root.parent, prefix=".tmp-model-publish-") as temporary:
                marker = Path(temporary) / _READY
                marker.write_text(dumps(ready, sort_keys=True) + "\n")
                run([*s5, "cp", "--raw", str(marker), prefix + _READY], check=True, stdout=2)
    return ready
