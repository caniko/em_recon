"""Flat per-volume manifest for SynDB's EmReconManifestV1 importer."""

from pathlib import Path
from typing import Annotated, Literal

from blake3 import blake3
from pydantic import AwareDatetime, Field

from em_recon.config import Index3, Resolution, Settings, Shape, StorageFormat, UpstreamPlatform

Visibility = Literal["public", "private", "embargoed"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SizeBytes = Annotated[int, Field(ge=0, le=2**64 - 1)]


class ReleaseManifest(Settings):
    dataset_id: str
    layer_name: str
    upstream_platform: UpstreamPlatform
    layer_uri: str
    revision: str
    storage_format: StorageFormat
    voxel_resolution_nm: Resolution
    voxel_offset: Index3
    volume_shape: Shape
    axis_order: Literal["zyx"] = "zyx"
    dtype: str
    total_bytes: SizeBytes
    blake3_hex: Digest
    license: str
    visibility: Visibility
    producer_version: str
    created_at_utc: AwareDatetime


def _directory_fingerprint(path: str | Path) -> tuple[str, int]:
    """Hash sorted file records: path byte length, path, byte size, BLAKE3 digest.

    Lengths are unsigned little-endian uint64; paths are POSIX-relative UTF-8.
    Empty directories are ignored. Snapshot the tree before hashing if it has writers.
    """
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(root)
    digest = blake3()
    total_bytes = 0
    for entry in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if entry.is_symlink():
            raise ValueError(f"release trees cannot contain symlinks: {entry}")
        if entry.is_dir():
            continue
        if not entry.is_file():
            raise ValueError(f"release trees must contain only regular files: {entry}")
        name = entry.relative_to(root).as_posix().encode()
        content = blake3()
        size = 0
        with entry.open("rb") as source:
            while block := source.read(1024 * 1024):
                content.update(block)
                size += len(block)
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        digest.update(size.to_bytes(8, "little"))
        digest.update(content.digest())
        total_bytes += size
    return digest.hexdigest(), total_bytes


def compute_directory_blake3(path: str | Path) -> str:
    """Return a deterministic BLAKE3 fingerprint covering file names and bytes."""
    return _directory_fingerprint(path)[0]
