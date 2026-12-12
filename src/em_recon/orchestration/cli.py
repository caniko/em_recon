"""CLI for reconstruction, targeted ROI extraction and informational QC."""

import logging
from dataclasses import asdict
from functools import partial
from json import dumps, loads
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import numpy as np
import typer

from em_recon.config import Index3, Length3, PipelineConfig
from em_recon.io.manifest import Visibility, file_fingerprint
from em_recon.io.publishing import publish_model, publish_release
from em_recon.io.staging import SourceKind, fingerprint_tree, stage_input
from em_recon.io.store import VolumeStore
from em_recon.meshing.gpu_sparse_roi import ROIBackend, mesh_sparse_roi, require_roi_coverage
from em_recon.meshing.mesh_types import TriangleMesh, export_glb, export_ply
from em_recon.orchestration.hybrid_runner import (
    ChunkCheckpointStore,
    HybridPipelineRunner,
    PipelineRelease,
    PredictorFactory,
    benchmark_pipeline,
    load_torch_predictor,
    write_json,
)
from em_recon.qc.metrics import (
    assert_spine_neck_preserved,
    check_mesh_geometry,
    check_seam_continuity,
    expected_run_length,
    to_syndb_hitl_qc_summary,
    to_syndb_measurement_observations,
    variation_of_information,
)
from em_recon.segmentation.instances import ExtractionOptions, extract_instances
from em_recon.segmentation.models import AnalyticalEMPredictor, FloatArray, ResidualUNet3D
from em_recon.segmentation.training import (
    TrainingDataset,
    TrainingDevice,
    TrainingOptions,
    train_organelle,
)

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Anisotropy-aware EM volume utilities."""


@app.command()
def validate_config(path: Path) -> None:
    """Validate a pipeline YAML file and print the resolved configuration."""
    typer.echo(PipelineConfig.from_yaml(path).model_dump_json(indent=2))


@app.command("fingerprint-tree")
def fingerprint_tree_command(path: Annotated[Path, typer.Option()]) -> None:
    """Print the canonical BLAKE3 fingerprint of a tree."""
    typer.echo(fingerprint_tree(path))


@app.command("stage-input")
def stage_input_command(
    source_kind: Annotated[SourceKind, typer.Option()],
    source: Annotated[str, typer.Option()],
    output_dir: Annotated[Path, typer.Option()],
    voxel_size_nm: Annotated[str, typer.Option(help="Positive Z,Y,X spacing in nm.")],
    dataset_id: Annotated[str | None, typer.Option()] = None,
    run_id: Annotated[str | None, typer.Option()] = None,
    revision: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Stage an immutable sharded OME-Zarr v0.5 input and publish its readiness marker."""
    try:
        z, y, x = map(float, voxel_size_nm.split(","))
    except ValueError as exc:
        raise typer.BadParameter("expected positive Z,Y,X values in nm") from exc
    if not all(isfinite(n) and n > 0 for n in (z, y, x)):
        raise typer.BadParameter("expected positive Z,Y,X values in nm")
    receipt = stage_input(
        source_kind,
        source,
        output_dir,
        (z, y, x),
        dataset_id=dataset_id,
        run_id=run_id,
        revision=revision,
    )
    typer.echo(dumps(receipt, sort_keys=True))


@app.command("publish-release")
def publish_release_command(
    path: Annotated[Path, typer.Option()],
    destination: Annotated[str, typer.Option()],
    endpoint_url: Annotated[str, typer.Option()],
    run_id: Annotated[str, typer.Option()],
    release_fingerprint: Annotated[str, typer.Option()],
) -> None:
    """Upload a finalized release and verify it before marking it ready."""
    publish_release(path, destination, endpoint_url, run_id, release_fingerprint)


@app.command("publish-model")
def publish_model_command(
    path: Annotated[Path, typer.Option()],
    destination: Annotated[str, typer.Option()],
    endpoint_url: Annotated[str, typer.Option()],
) -> None:
    """Publish trained weights and their receipt, verifying both before readiness."""
    typer.echo(dumps(publish_model(path, destination, endpoint_url), sort_keys=True))


@app.command("extract-instances")
def extract_instances_command(
    input_release: Annotated[Path, typer.Option()],
    output_store: Annotated[Path, typer.Option()],
    run_id: Annotated[str | None, typer.Option()] = None,
    source_uri: Annotated[str | None, typer.Option()] = None,
    layer_uri: Annotated[str | None, typer.Option()] = None,
    channel: Annotated[int, typer.Option(min=0)] = 0,
    threshold: Annotated[float, typer.Option()] = 0.0,
    seed_threshold: Annotated[
        float | None, typer.Option(help="Grow separate high-confidence cores inside foreground.")
    ] = None,
    max_instance_fraction: Annotated[
        float | None, typer.Option(min=0, max=1, help="Block handoff above this foreground share.")
    ] = None,
    connectivity: Annotated[int, typer.Option(help="Voxel neighbors: 6, 18, or 26.")] = 6,
    min_voxels: Annotated[int, typer.Option(min=1)] = 64,
    sdf_inside: Annotated[Literal["negative", "positive"], typer.Option()] = "negative",
    gt: Annotated[Path | None, typer.Option(help="Aligned scalar OME-Zarr or ZYX TIFF.")] = None,
    emit_syndb_manifest: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Derive a new instance-label release from a finalized continuous release."""
    if max_instance_fraction is not None and not isfinite(max_instance_fraction):
        raise typer.BadParameter("--max-instance-fraction must be finite")
    if emit_syndb_manifest is not None and any(
        emit_syndb_manifest.resolve().is_relative_to(root.resolve())
        for root in (input_release, output_store)
    ):
        raise typer.BadParameter("--emit-syndb-manifest must be outside both release trees")
    manifest = extract_instances(
        input_release,
        output_store,
        run_id=run_id if run_id is not None else output_store.resolve().name,
        source_uri=source_uri,
        layer_uri=layer_uri,
        options=ExtractionOptions(
            channel, threshold, connectivity, min_voxels, sdf_inside, seed_threshold
        ),
        ground_truth=gt,
    )
    summary = (output_store / "instance-summary.json").read_text().rstrip()
    typer.echo(summary)
    if max_instance_fraction is not None:
        share = loads(summary).get("largest_instance_fraction")
        if share is None or share > max_instance_fraction:
            reason = (
                "QC requires a nonempty release with instance fractions"
                if share is None
                else f"largest instance occupies {share:.2%} of foreground, exceeding "
                f"{max_instance_fraction:.2%}; review the extraction before handoff"
            )
            typer.echo(reason, err=True)
            # EX_DATAERR: retrying the same immutable input cannot correct a QC failure.
            raise typer.Exit(code=65)
    if emit_syndb_manifest is not None:
        write_json(emit_syndb_manifest, manifest.model_dump(mode="json"))


@app.command("train-organelle")
def train_organelle_command(
    raw: Annotated[Path, typer.Option()],
    labels: Annotated[Path, typer.Option()],
    output_dir: Annotated[Path, typer.Option(help="New directory for weights and receipt.")],
    dataset_id: Annotated[str, typer.Option()],
    revision: Annotated[str, typer.Option(help="Immutable dataset revision.")],
    license: Annotated[str, typer.Option(help="Dataset license.")],
    raw_source: Annotated[str | None, typer.Option(help="Original raw source URI.")] = None,
    labels_source: Annotated[str | None, typer.Option(help="Original label source URI.")] = None,
    unknown_sentinel: Annotated[int | None, typer.Option()] = None,
    patch_shape: Annotated[str, typer.Option(help="Patch dimensions in Z,Y,X order.")] = "16,64,64",
    split_axis: Annotated[Literal["z", "y", "x"], typer.Option()] = "z",
    val_fraction: Annotated[float, typer.Option(min=0.0, max=1.0, clamp=False)] = 0.2,
    epochs: Annotated[int, typer.Option(min=1)] = 30,
    steps_per_epoch: Annotated[int, typer.Option(min=1)] = 128,
    learning_rate: Annotated[float, typer.Option()] = 1e-3,
    seed: Annotated[int, typer.Option(min=0)] = 0,
    device: Annotated[TrainingDevice, typer.Option()] = "cpu",
) -> None:
    """Train a single-channel organelle logit model on aligned 3D EM and labels."""
    try:
        z, y, x = map(int, patch_shape.split(","))
        options = TrainingOptions(
            patch_shape=(z, y, x),
            split_axis=split_axis,
            val_fraction=val_fraction,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
            unknown_sentinel=unknown_sentinel,
        )
        dataset = TrainingDataset(
            dataset_id=dataset_id,
            revision=revision,
            license=license,
            raw_source=raw_source or str(raw.resolve()),
            labels_source=labels_source or str(labels.resolve()),
        )
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        receipt = train_organelle(raw, labels, output_dir, dataset, options)
    except (ValueError, OSError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(dumps(receipt, sort_keys=True))


def _predictor(
    model: Path | None,
    reference: bool,
    model_revision: str | None,
    architecture: ResidualUNet3D,
    *,
    finalize: bool = False,
) -> tuple[PredictorFactory | None, str]:
    if model is not None and not reference:
        revision, _ = file_fingerprint(model)
        if model_revision is not None and model_revision != revision:
            raise typer.BadParameter("--model-revision does not match model BLAKE3")
        return partial(load_torch_predictor, model, architecture), revision
    if model is None and reference:
        if model_revision not in (None, "reference-v1"):
            raise typer.BadParameter("--reference-predictor has fixed model revision reference-v1")
        return partial(AnalyticalEMPredictor, architecture), "reference-v1"
    if finalize and model is None and model_revision:
        return None, model_revision
    raise typer.BadParameter(
        "use exactly one of --model or --reference-predictor (not a trained model)"
    )


@app.command()
def run(
    config: Annotated[Path, typer.Option()],
    input_store: Annotated[Path, typer.Option()],
    output_store: Annotated[Path, typer.Option()],
    checkpoint_dir: Annotated[Path, typer.Option()],
    dataset_id: Annotated[str, typer.Option()],
    revision: Annotated[str, typer.Option(help="Immutable source/reconstruction revision.")],
    license: Annotated[str, typer.Option(help="Dataset license, not a package license.")],
    model: Annotated[Path | None, typer.Option()] = None,
    reference_predictor: Annotated[bool, typer.Option()] = False,
    model_revision: Annotated[str | None, typer.Option()] = None,
    orchestrator: Annotated[Literal["local", "k8s_indexed", "ray"] | None, typer.Option()] = None,
    visibility: Annotated[Visibility, typer.Option()] = "private",
    shard_index: Annotated[int | None, typer.Option()] = None,
    shard_count: Annotated[int | None, typer.Option()] = None,
    finalize_only: Annotated[
        bool, typer.Option(help="Stitch all checkpointed chunks without inference.")
    ] = False,
    chunks_only: Annotated[
        bool, typer.Option(help="Persist chunk checkpoints without publishing a volume.")
    ] = False,
    input_fingerprint: Annotated[str | None, typer.Option()] = None,
    geometry: Annotated[bool, typer.Option("--geometry/--no-geometry")] = True,
    layer_uri: Annotated[str | None, typer.Option()] = None,
    release_uri: Annotated[
        str | None, typer.Option(help="Release root; append the configured product directory.")
    ] = None,
    emit_syndb_manifest: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run the hybrid pipeline and write its output and manifest."""
    settings = PipelineConfig.from_yaml(config)
    continuous = settings.segmentation.mode == "organelle_continuous"
    if release_uri is not None:
        if layer_uri is not None:
            raise typer.BadParameter("--release-uri and --layer-uri are mutually exclusive")
        product = "continuous" if continuous else "segmentation"
        layer_uri = f"{release_uri.rstrip('/')}/{product}"
    if orchestrator is not None:
        settings = settings.model_copy(
            update={"hardware": settings.hardware.model_copy(update={"orchestrator": orchestrator})}
        )
    if emit_syndb_manifest is not None and (
        chunks_only or (settings.hardware.orchestrator == "k8s_indexed" and not finalize_only)
    ):
        raise typer.BadParameter("emit a SynDB manifest only for a finalized release")
    if emit_syndb_manifest is not None and continuous:
        raise typer.BadParameter(
            "--emit-syndb-manifest requires single-channel unsigned instance labels; "
            "use em-recon extract-instances on the finalized continuous release"
        )
    if chunks_only and finalize_only:
        raise typer.BadParameter("--finalize-only and --chunks-only are mutually exclusive")
    architecture = ResidualUNet3D(
        mode=settings.segmentation.mode, organelle_channels=settings.segmentation.organelle_channels
    )
    factory, fingerprint = _predictor(
        model, reference_predictor, model_revision, architecture, finalize=finalize_only
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runner = HybridPipelineRunner(
        settings, predictor_factory=factory, architecture=architecture, model_revision=fingerprint
    )
    result = runner.run(
        input_store,
        output_store,
        ChunkCheckpointStore(checkpoint_dir),
        PipelineRelease(dataset_id, revision, license, visibility, layer_uri=layer_uri),
        shard_index=shard_index,
        shard_count=shard_count,
        finalize=finalize_only,
        export_geometry=geometry,
        chunks_only=chunks_only,
        input_fingerprint=input_fingerprint,
    )
    if emit_syndb_manifest is not None and result.manifest is not None:
        write_json(emit_syndb_manifest, result.manifest.model_dump(mode="json"))
    typer.echo(dumps({"output": str(result.output_dir), **result.telemetry}, sort_keys=True))


def _box(value: str) -> tuple[Index3, Index3]:
    try:
        z, y, x, nz, ny, nx = map(int, value.split(","))
    except ValueError as exc:
        raise typer.BadParameter("expected z,y,x,nz,ny,nx") from exc
    return (z, y, x), (nz, ny, nx)


@app.command()
def mesh_roi(
    input_store: Annotated[Path, typer.Option()],
    object_ids: Annotated[
        str, typer.Option(help="Comma-separated positive IDs; channels follow this order.")
    ],
    bbox: Annotated[str, typer.Option(help="Volume-relative z,y,x,nz,ny,nx.")],
    output: Annotated[Path, typer.Option(help=".ply or .glb; multiple objects get ID suffixes.")],
    backend: Annotated[ROIBackend, typer.Option()] = "cpu_narrowband_sdf",
    field_kind: Annotated[Literal["labels", "sdf", "logits"] | None, typer.Option()] = None,
    telemetry_out: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Extract a physical zero isosurface from a targeted ROI."""
    origin, shape = _box(bbox)
    try:
        ids = [int(value) for value in object_ids.split(",")]
    except ValueError as exc:
        raise typer.BadParameter("expected comma-separated integer object IDs") from exc
    if output.suffix not in (".ply", ".glb"):
        raise typer.BadParameter("--output must end in .ply or .glb")
    store = VolumeStore.open(input_store)
    field_metadata = store.path / "field.json"
    stored_field = field_metadata.is_file()
    if stored_field:
        kind = loads(field_metadata.read_text())["field_kind"]
        if kind not in ("sdf", "logits"):
            raise typer.BadParameter("continuous store metadata must identify sdf or logits")
        if field_kind is not None and field_kind != kind:
            raise typer.BadParameter("--field-kind does not match the continuous store")
        field_kind = kind
        try:
            require_roi_coverage(store.path, origin, shape)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif field_kind is None:
        field_kind = "labels"
    data = store.read_region(origin, shape)
    labels = data if field_kind == "labels" else None
    continuous: FloatArray | dict[int, FloatArray] | None = None
    if field_kind != "labels":
        fields = cast(FloatArray, data)
        if stored_field:
            channels = fields if fields.ndim == 4 else fields[None]
            if any(not 1 <= label <= len(channels) for label in ids):
                raise typer.BadParameter(
                    "continuous store object IDs are one-based channel numbers"
                )
            continuous = {label: channels[label - 1] for label in ids}
        else:
            continuous = dict(zip(ids, fields, strict=True)) if fields.ndim == 4 else fields
    meshes = mesh_sparse_roi(
        ids,
        origin,
        shape,
        store.resolution_nm,
        labels=labels,
        continuous=continuous,
        voxel_offset=store.voxel_offset,
        backend=backend,
        field_kind="logits" if field_kind == "logits" else "sdf",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    telemetry = {}
    for label, (mesh, stats) in meshes.items():
        path = output if len(ids) == 1 else output.with_stem(f"{output.stem}-{label}")
        if not len(mesh.faces):
            raise typer.BadParameter(
                f"object {label} has no extractable zero isosurface in the ROI"
            )
        (export_glb if output.suffix == ".glb" else export_ply)(mesh, path)
        telemetry[label] = {"mesh_path": str(path), **asdict(stats)}
    write_json(telemetry_out or output.with_suffix(".telemetry.json"), telemetry)


@app.command()
def benchmark(
    config: Annotated[Path, typer.Option()],
    input_store: Annotated[Path | None, typer.Option()] = None,
    model: Annotated[Path | None, typer.Option()] = None,
    output: Annotated[Path | None, typer.Option()] = None,
    output_format: Annotated[Literal["json", "table"], typer.Option("--format")] = "json",
) -> None:
    """Benchmark inference through checkpointing and agglomeration."""
    settings = PipelineConfig.from_yaml(config)
    architecture = ResidualUNet3D(
        mode=settings.segmentation.mode, organelle_channels=settings.segmentation.organelle_channels
    )
    factory = None if model is None else partial(load_torch_predictor, model, architecture)
    stats = benchmark_pipeline(settings, input_store, predictor_factory=factory)
    if output is not None:
        write_json(output, stats)
    if output_format == "json":
        typer.echo(dumps(stats, indent=2, sort_keys=True))
    else:
        for key, value in stats.items():
            if key != "stages":
                typer.echo(f"{key:32} {value}")


def _read_mesh(path: Path) -> TriangleMesh:
    label = int(path.stem) if path.stem.isdigit() else 1
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return TriangleMesh(
                label, data["vertices_nm"], data["faces"].astype(np.uint32, copy=False)
            )
    # Read the binary PLY layout exported by mesh_types.export_ply.
    with path.open("rb") as source:
        if (
            source.readline() != b"ply\n"
            or source.readline() != b"format binary_little_endian 1.0\n"
        ):
            raise typer.BadParameter("QC expects em-recon binary PLY or a mesh NPZ")
        vb = source.readline().split()
        vertex_properties = b"property double x\nproperty double y\nproperty double z\n"
        if (
            vb[:2] != [b"element", b"vertex"]
            or source.read(len(vertex_properties)) != vertex_properties
        ):
            raise typer.BadParameter("unexpected em-recon PLY vertex layout")
        fb = source.readline().split()
        if (
            fb[:2] != [b"element", b"face"]
            or source.readline() != b"property list uchar uint vertex_indices\n"
            or source.readline() != b"end_header\n"
        ):
            raise typer.BadParameter("unexpected em-recon PLY face layout")
        vertices = np.fromfile(source, dtype="<f8", count=int(vb[2]) * 3).reshape(-1, 3)
        faces = np.fromfile(
            source, dtype=[("count", "u1"), ("indices", "<u4", 3)], count=int(fb[2])
        )
        if len(vertices) != int(vb[2]) or len(faces) != int(fb[2]) or np.any(faces["count"] != 3):
            raise typer.BadParameter("invalid binary PLY payload")
        return TriangleMesh(label, vertices, faces["indices"])


def _point(value: str) -> Length3:
    try:
        x, y, z = map(float, value.split(","))
    except ValueError as exc:
        raise typer.BadParameter("expected x,y,z in nm") from exc
    if not all(map(isfinite, (x, y, z))):
        raise typer.BadParameter("coordinates must be finite")
    return x, y, z


@app.command()
def qc(
    output: Annotated[Path, typer.Option()],
    gt: Annotated[Path | None, typer.Option()] = None,
    prediction: Annotated[Path | None, typer.Option()] = None,
    mesh: Annotated[
        list[Path] | None,
        typer.Option(help="em-recon PLY or NPZ containing vertices_nm and faces."),
    ] = None,
    seam_plane: Annotated[
        list[str] | None, typer.Option(help="Repeat for each seam, e.g. x:128.")
    ] = None,
    tolerance_nm: Annotated[float, typer.Option()] = 1e-5,
    spine_head: Annotated[
        str | None, typer.Option(help="x,y,z in nm; requires exactly one mesh.")
    ] = None,
    shaft: Annotated[str | None, typer.Option(help="x,y,z in nm.")] = None,
    pre_smoothing_volume_nm3: Annotated[float | None, typer.Option()] = None,
    syndb_hitl_qc_out: Annotated[Path | None, typer.Option()] = None,
    measurements_out: Annotated[Path | None, typer.Option()] = None,
    dataset_id: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Write QC observations without authorizing release."""
    report: dict[str, Any] = {}
    if gt is not None and prediction is not None:
        a, b = VolumeStore.open(gt), VolumeStore.open(prediction)
        if (a.resolution_nm, a.voxel_offset, a.shape) != (b.resolution_nm, b.voxel_offset, b.shape):
            raise typer.BadParameter("GT and prediction coordinate frames differ")
        expected, actual = a.read_region((0, 0, 0), a.shape), b.read_region((0, 0, 0), b.shape)
        report["voi"] = asdict(variation_of_information(expected, actual))
        report["erl"] = asdict(
            expected_run_length(
                expected.astype(np.uint64, copy=False),
                actual,
                a.resolution_nm,
                voxel_offset=a.voxel_offset,
            )
        )
    elif gt is not None or prediction is not None:
        raise typer.BadParameter("--gt and --prediction are required together")
    meshes = [_read_mesh(path) for path in mesh or ()]
    if meshes:
        report["geometry"] = [
            asdict(check_mesh_geometry(item, pre_smoothing_volume_nm3)) for item in meshes
        ]
    if seam_plane:
        if not meshes:
            raise typer.BadParameter("--seam-plane requires a --mesh")
        planes = []
        for plane in seam_plane:
            try:
                axis, value = plane.split(":")
                if axis not in ("x", "y", "z"):
                    raise ValueError(axis)
                planes.append(("xyz".index(axis), float(value)))
            except ValueError as exc:
                raise typer.BadParameter("seam planes use x:nm, y:nm or z:nm") from exc
        report["seams"] = asdict(check_seam_continuity(meshes, planes, tolerance_nm))
    if spine_head is not None or shaft is not None:
        if len(meshes) != 1 or spine_head is None or shaft is None:
            raise typer.BadParameter("supply both --spine-head and --shaft with exactly one mesh")
        report["spine_neck"] = asdict(
            assert_spine_neck_preserved(meshes[0], _point(spine_head), _point(shaft))
        )
    if not report:
        raise typer.BadParameter("supply GT/prediction stores or at least one mesh")
    if measurements_out is not None and dataset_id is None:
        raise typer.BadParameter("--measurements-out requires --dataset-id")
    write_json(output, report)
    if syndb_hitl_qc_out is not None:
        write_json(syndb_hitl_qc_out, to_syndb_hitl_qc_summary(report))
    if measurements_out is not None and dataset_id is not None:
        write_json(measurements_out, to_syndb_measurement_observations(dataset_id, report))
