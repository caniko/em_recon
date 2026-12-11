"""Stage one immutable, scalar TIFF stack or OME-Zarr level for reconstruction."""

from collections.abc import Iterator
from html.parser import HTMLParser
from json import dumps, loads
from os import environ, replace
from pathlib import Path, PurePosixPath
from re import split
from subprocess import check_output, run
from tempfile import TemporaryDirectory
from typing import Any, Literal
from urllib.parse import quote, unquote, urljoin, urlsplit

import numpy as np
import tensorstore as ts
from tifffile import TiffFile

from em_recon.config import AnisotropyConfig, IOConfig, Length3
from em_recon.io.manifest import tree_fingerprint
from em_recon.io.store import Array, VolumeStore

SourceKind = Literal["tiff-dir", "zarr", "empiar-ftp"]
INPUT_RECEIPT = "input_fingerprint.json"
_TIFF_SUFFIXES = {".tiff", ".tif"}


def fingerprint_tree(root: Path) -> str:
    """Hash relative paths, lengths and file bytes, excluding readiness and scratch files.

    The root input receipt is excluded because it contains this fingerprint.
    """
    return tree_fingerprint(root).tree_blake3


def _tiff_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _TIFF_SUFFIXES]
    if not files:
        raise ValueError(f"no TIFF files found in {root}")
    # Natural order: slice2.tif precedes slice10.tif, with a deterministic tie break.
    return sorted(
        files,
        key=lambda p: (
            [int(x) if i % 2 else x for i, x in enumerate(split(r"(\d+)", p.name.lower()))],
            p.name,
        ),
    )


def _tiff_series(path: Path) -> Iterator[Array]:
    with TiffFile(path) as source:
        series = source.series[0]
        if series.ndim == 2:
            yield series.asarray()
            return
        first = series.pages[0]
        if first is not None and first.ndim == 2 and len(series.pages) == series.shape[0]:
            for page in series.pages:
                if page is None:
                    raise ValueError(f"missing TIFF page in {path}")
                yield page.asarray()
        else:
            yield from series.asarray()  # A single volumetric TIFF page.


def _stage_tiffs(source: Path, output: Path, spacing: Length3) -> VolumeStore:
    files = _tiff_files(source)
    schema = None
    depth = 0
    for path in files:
        with TiffFile(path) as tif:
            if len(tif.series) != 1:
                raise ValueError(f"expected one TIFF series: {path}")
            series = tif.series[0]
            if series.axes not in {"YX", "ZYX", "QYX", "IYX"}:
                raise ValueError(f"expected scalar YX or ZYX TIFF data: {path} ({series.axes})")
            height, width = series.shape[-2:]
            current = (height, width, series.dtype)
            if schema is not None and current != schema:
                raise ValueError(f"TIFF shape or dtype differs within the stack: {path}")
            schema = current
            depth += 1 if series.ndim == 2 else series.shape[0]
    assert schema is not None
    height, width, dtype = schema
    # Write full-depth slabs so a shard is encoded once, without loading the stack.
    slab = min(depth, 16, max(1, (256 * 1024**2) // (height * width * dtype.itemsize)))
    store = VolumeStore.create(
        output,
        (depth, height, width),
        dtype,
        resolution_nm=spacing,
        io=IOConfig(chunk_shape=(slab, 128, 128), shard_shape=(slab, 256, 256)),
    )
    buffer = np.empty((slab, height, width), dtype=dtype)
    count = 0
    for path in files:
        for plane in _tiff_series(path):
            buffer[count % slab] = plane
            count += 1
            if count % slab == 0:
                store.write_region((count - slab, 0, 0), buffer)
    if count != depth:
        raise ValueError("TIFF stack changed during staging")
    if tail := count % slab:
        store.write_region((count - tail, 0, 0), buffer[:tail])
    return store


def open_ome_array(source: Path, *, require_zero_translation: bool = False) -> ts.TensorStore:
    """Open the first OME-NGFF 0.4/0.5 level, dropping a singleton time axis."""
    if source.suffix.lower() == ".zip" and source.is_file():
        raise ValueError(f"extract the ZIP archive and pass the OME-Zarr directory: {source}")
    source = source.resolve()
    v3 = (source / "zarr.json").is_file()
    root = loads((source / ("zarr.json" if v3 else ".zattrs")).read_text())
    ome = root["attributes"]["ome"] if v3 else root
    version = ome.get("version") if v3 else ome["multiscales"][0].get("version")
    if version != ("0.5" if v3 else "0.4"):
        raise ValueError("expected OME-NGFF 0.4 or 0.5")
    (multiscale,) = ome["multiscales"]
    axes = tuple(axis["name"] for axis in multiscale["axes"])
    if axes not in (tuple("zyx"), tuple("czyx"), tuple("tczyx")):
        raise ValueError("expected ZYX, CZYX or TCZYX OME-Zarr axes")
    dataset = multiscale["datasets"][0]
    if require_zero_translation:
        for metadata in (multiscale, dataset):
            if any(
                t["type"] != "scale" and (t["type"] != "translation" or any(t["translation"]))
                for t in metadata.get("coordinateTransformations", ())
            ):
                raise ValueError("staging requires OME-Zarr with zero translation")
    level = (source / dataset["path"]).resolve()
    if not level.is_relative_to(source) or level == source:
        raise ValueError("OME array path must be inside the dataset")
    array = ts.open(
        {"driver": "zarr3" if v3 else "zarr", "kvstore": {"driver": "file", "path": f"{level}/"}}
    ).result()
    if array.ndim != len(axes) or (v3 and any(array.domain.labels) and array.domain.labels != axes):
        raise ValueError("Zarr dimensions must match OME axes")
    if axes == tuple("tczyx"):
        if array.shape[0] != 1:
            raise ValueError(f"TCZYX OME-Zarr requires T=1, got T={array.shape[0]}")
        return array[0]
    return array


def _stage_zarr(source: Path, output: Path, spacing: Length3) -> VolumeStore:
    array = open_ome_array(source, require_zero_translation=True)
    io = IOConfig()
    store = VolumeStore.create(
        output, array.shape, array.dtype.numpy_dtype, resolution_nm=spacing, io=io
    )
    prefix = (slice(None),) if array.ndim == 4 else ()
    for origin, shape in store.iter_chunk_grid(io.shard_shape):
        region = tuple(slice(o, o + n) for o, n in zip(origin, shape, strict=True))
        store.write_region(origin, array[prefix + region].read().result())
    return store


class _DirectoryLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value is not None)


def _download_empiar(source: str, output: Path) -> None:
    address = urlsplit(source)
    if address.scheme not in {"ftp", "https"} or not address.hostname or address.username:
        raise ValueError("use a public ftp:// or https:// TIFF file or stack-directory URL")
    curl = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--retry",
        "3",
        "--retry-connrefused",
        "--connect-timeout",
        "30",
    ]
    if PurePosixPath(address.path).suffix.lower() in _TIFF_SUFFIXES:
        urls = [source]
    else:
        base = source.rstrip("/") + "/"
        if address.scheme == "ftp":
            names = check_output([*curl, "--list-only", "--", base], text=True).splitlines()
            links = [quote(name) for name in names]
        else:
            listing = _DirectoryLinks()
            listing.feed(check_output([*curl, "--", base], text=True))
            links = listing.links
        urls = sorted(
            {
                urljoin(base, link)
                for link in links
                if (
                    unquote(link) == PurePosixPath(unquote(link)).name
                    and PurePosixPath(unquote(link)).suffix.lower() in _TIFF_SUFFIXES
                    and not urlsplit(link).netloc
                )
            }
        )
    for url in urls:
        name = PurePosixPath(unquote(urlsplit(url).path)).name
        run([*curl, "--output", str(output / name), "--", url], check=True)


def stage_input(
    source_kind: SourceKind,
    source: str,
    output_dir: Path,
    voxel_size_nm: Length3,
    *,
    dataset_id: str | None = None,
    run_id: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Stage into a sibling temporary directory, then atomically expose the ready tree."""
    spacing = AnisotropyConfig(voxel_resolution_nm=voxel_size_nm).voxel_resolution_nm
    provenance = {
        "source_kind": source_kind,
        "source": source,
        "voxel_size_nm": list(spacing),
        "dataset_id": dataset_id,
        "run_id": run_id,
        "revision": revision,
    }
    if output_dir.exists():
        receipt = loads((output_dir / INPUT_RECEIPT).read_text())
        fingerprint = tree_fingerprint(output_dir)
        expected = fingerprint.sidecar(dataset_id=dataset_id, run_id=run_id, revision=revision)
        if (
            all(receipt.get(k) == v for k, v in (expected | provenance).items())
            and loads((output_dir / ".ready").read_text())
            == {"tree_blake3": fingerprint.tree_blake3}
            and receipt["input_tree_blake3"] == fingerprint.tree_blake3
        ):
            return receipt
        raise ValueError(f"refusing to overwrite staged input at {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".tmp-stage-") as temporary:
        work = Path(temporary)
        local = Path(source)
        if source_kind == "empiar-ftp" or source.startswith("s3://"):
            local = work / "source"
            local.mkdir()
            if source_kind == "empiar-ftp":
                _download_empiar(source, local)
            else:
                run(
                    [
                        "s5cmd",
                        "--endpoint-url",
                        environ["S3_ENDPOINT_URL"],
                        "cp",
                        f"{source.rstrip('/')}/*",
                        f"{local}/",
                    ],
                    check=True,
                )
        staged = work / "input"
        convert = _stage_zarr if source_kind == "zarr" else _stage_tiffs
        store = convert(local, staged, spacing)
        fingerprint = tree_fingerprint(staged)
        receipt = {
            **fingerprint.sidecar(dataset_id=dataset_id, run_id=run_id, revision=revision),
            **provenance,
            "input_tree_blake3": fingerprint.tree_blake3,
            "shape": list(store.array_shape),
            "dtype": store.dtype.name,
        }
        sidecar = staged / ".tmp-input_fingerprint.json"
        sidecar.write_text(dumps(receipt, indent=2, sort_keys=True) + "\n")
        replace(sidecar, staged / INPUT_RECEIPT)
        marker = staged / ".tmp-ready"
        marker.write_text(dumps({"tree_blake3": fingerprint.tree_blake3}) + "\n")
        replace(marker, staged / ".ready")
        replace(staged, output_dir)
        return receipt


def stage_tiff_stack_to_zarr(
    source: Path,
    output_dir: Path,
    voxel_size_nm: Length3,
) -> dict[str, Any]:
    return stage_input("tiff-dir", str(source), output_dir, voxel_size_nm)
