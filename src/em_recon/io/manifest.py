"""Flat per-volume manifest for SynDB's EmReconManifestV1 importer."""

from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG
from typing import Annotated, Literal

from blake3 import blake3
from pydantic import AwareDatetime, Field

from em_recon.config import Index3, Resolution, Settings, Shape, StorageFormat, UpstreamPlatform

Visibility = Literal["public", "private", "embargoed"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SizeBytes = Annotated[int, Field(ge=0, le=2**64 - 1)]
TREE_ALGORITHM = "em-recon-tree-v1"
_TREE_SIDECARS = {".ready", "input_fingerprint.json", "release_fingerprint.json"}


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


def tree_files(root: Path) -> list[Path]:
    """Return regular files sorted by POSIX-relative path."""
    if root.is_symlink():
        raise ValueError(f"tree root cannot be a symlink: {root}")
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = []
    for entry in root.rglob("*"):
        relative = entry.relative_to(root)
        mode = entry.lstat().st_mode
        if S_ISLNK(mode):
            raise ValueError(f"tree cannot contain symlinks: {entry}")
        if S_ISDIR(mode):
            continue
        if not S_ISREG(mode):
            raise ValueError(f"tree must contain only regular files and directories: {entry}")
        if not entry.name.startswith(".tmp") and not (
            len(relative.parts) == 1 and relative.name in _TREE_SIDECARS
        ):
            files.append(relative)
    return sorted(files, key=Path.as_posix)


def file_fingerprint(path: Path) -> tuple[str, int]:
    content = blake3()
    size = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            content.update(block)
            size += len(block)
    return content.hexdigest(), size


@dataclass(frozen=True, slots=True)
class TreeFingerprint:
    tree_blake3: str
    file_count: int
    total_bytes: int

    def sidecar(
        self, *, dataset_id: str | None, run_id: str | None, revision: str | None
    ) -> dict[str, int | str | None]:
        return {
            "schema_version": 1,
            "algorithm": TREE_ALGORITHM,
            "tree_blake3": self.tree_blake3,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "dataset_id": dataset_id,
            "run_id": run_id,
            "revision": revision,
        }


def tree_fingerprint(path: str | Path) -> TreeFingerprint:
    """Hash UTF-8 POSIX paths, decimal lengths and lowercase BLAKE3 file digests."""
    root = Path(path)
    digest = blake3(f"{TREE_ALGORITHM}\n".encode())
    total_bytes = 0
    files = tree_files(root)
    for relative in files:
        content, size = file_fingerprint(root / relative)
        digest.update(f"{relative.as_posix()}\0{size}\0{content}\n".encode())
        total_bytes += size
    return TreeFingerprint(digest.hexdigest(), len(files), total_bytes)


def _directory_fingerprint(path: str | Path) -> tuple[str, int]:
    result = tree_fingerprint(path)
    return result.tree_blake3, result.total_bytes


def compute_directory_blake3(path: str | Path) -> str:
    """Return a deterministic BLAKE3 fingerprint covering file names and bytes."""
    return _directory_fingerprint(path)[0]
