# em-recon

Reconstruct anisotropic EM volumes from OME-Zarr v3 or Neuroglancer Precomputed stores. The pipeline stitches neurite labels across chunk boundaries, welds Surface Nets meshes, and exports mesh LODs and skeletons. A separate ROI command extracts a zero isosurface from raw float32 organelle predictions or a neurite label mask.

## Install

```sh
python -m pip install -e '.[dev]'
```

The base package runs on CPU. Install PyTorch separately for trained CPU inference. The `gpu` extra lists the CUDA 12 stack. Optional extras: `mesh` for native mesh and skeleton backends, `agglom` for native mutex watershed, `ray` for a GPU cluster, and `roi-gpu` for fVDB. Install Kaolin separately using its [CUDA wheel instructions](https://kaolin.readthedocs.io/en/latest/notes/installation.html); use a matching PyTorch/CUDA build that includes FlexiCubes. See the [fVDB wheel instructions](https://fvdb-core.readthedocs.io/) for matching builds. Use `cpu_narrowband_sdf` to run ROI extraction without CUDA.

## Run and inspect

```sh
em-recon run --config configs/sstem_anisotropic.yaml --input-store /data/em \
  --output-store /data/release --checkpoint-dir /data/checkpoints \
  --model /models/neurites.pt --dataset-id example --revision input-v1 \
  --license CC-BY-4.0 --emit-syndb-manifest /data/em-recon.json
em-recon mesh-roi --input-store /data/organelle-sdf --field-kind sdf \
  --object-ids 1 --bbox 0,0,0,24,64,64 --output mitochondrion.ply
em-recon benchmark --config configs/sstem_anisotropic.yaml --format table
em-recon qc --gt /data/ground-truth --prediction /data/release/segmentation \
  --mesh /data/release/meshes/1.ply --output qc.json --syndb-hitl-qc-out hitl-qc.json
```

`run` accepts a state dict for the default `ResidualUNet3D` neurite architecture. `--reference-predictor` exercises the pipeline without a trained model; do not use its labels as biological predictions. `mesh-roi --backend gpu_sparse_roi` selects CUDA and `--field-kind logits` treats positive logits as inside. The ROI box is volume-relative ZYX; mesh vertices are XYZ (nm in PLY, meters in GLB). Use an ROI with background padding if you need a closed mesh.

For continuous organelle models, set `segmentation.mode: organelle_continuous`, `organelle_kind: sdf` (or `logits`), and `organelle_channels` to match the model head. `run` writes float32 predictions to `<output-store>/continuous`, separate from discrete labels. Point `mesh-roi --input-store` there; it reads the field kind from the store and treats object IDs as one-based channel numbers.

Indexed continuous outputs record which chunks were written. `mesh-roi` rejects boxes that intersect unwritten chunks; finalize the run to mesh across shard boundaries.

Set `segmentation.model_window_shape` independently of the I/O chunk size to blend predictions on a volume-wide window grid, and `segmentation.use_torch_compile: true` to compile PyTorch inference once per worker. `io.use_gds: true` requests direct GPU reads for supported CUDA workers and uncompressed local Zarr arrays. Arrays with unverified GPU codecs (including Zstd and gzip) and failed GDS reads use TensorStore.

The benchmark uses a fixed CPU phantom by default. Supply `--input-store` and `--model` to benchmark a trained model on the configured device. PCIe accounting covers the explicitly transferred model inputs, blending weights and compact postprocessing results; it excludes model load and scalar device synchronization. Peak VRAM is PyTorch's allocated peak, not total device/RMM consumption.

## Train an organelle model

Install a compatible PyTorch wheel, then pass aligned scalar ZYX raw EM and label volumes:

```sh
em-recon train-organelle --device cpu --raw raw.tif --labels labels.ome.zarr \
  --dataset-id example --revision v1 --license CC-BY-4.0 \
  --unknown-sentinel 255 --patch-shape 16,64,64 --output-dir model-run
```

Inputs can be OME-Zarr v2/v3 (first level), TIFF volumes, or directories of
scalar TIFF planes in natural filename order. Unsigned raw data is scaled by
its dtype maximum, as in inference; floats must already be in `[0, 1]`.
Label `0` is background and positive IDs are foreground. Set
`--unknown-sentinel` only when that ID is unlabeled; it is excluded from
BCE, Dice and IoU. The last `--val-fraction` of `--split-axis` is held out
before patches are sampled; it must contain labeled foreground. Validation
counts each held-out voxel once. `--seed` controls initialization and patch
sampling; CUDA AMP is not guaranteed bitwise reproducible.

The output contains the best validation-Dice `model.pt` and
`train-receipt.json` with dataset provenance, settings, held-out Dice/IoU and
the raw BLAKE3 of the weights. Pass `model.pt` directly to `run --model` with
`segmentation.mode: organelle_continuous`, `organelle_kind: logits` and
`organelle_channels: 1`. Use `configs/fibsem_5nm_isotropic.yaml` for the
5 × 5 × 5 nm ZYX grid of EMPIAR-12675; it is an inference preset, not the
training data.

For SynDB instance handoff, threshold the single prediction channel at a tuned
probability cutoff (0.5 corresponds to logits ≥ 0), run 3D 6-connected
components (`scipy.ndimage.label`), and remove components smaller than a
chosen minimum voxel count (`numpy.bincount` on the component IDs). Keep
background as zero and store surviving IDs as unsigned integers in a scalar
ZYX volume with the original physical coordinates. Run connected components
across the whole volume, or reconcile IDs across chunk faces. Touching
mitochondria can merge; validate these labels before handing them off.

```sh
em-recon extract-instances --input-release continuous-release --output-store instance-release \
  --channel 0 --min-voxels 64 --emit-syndb-manifest syndb-handoff.json
```

By default, logits ≥ 0 and SDF ≤ 0 are foreground. Use `--threshold` to tune
the cutoff, `--sdf-inside positive` for the opposite SDF sign, and
`--connectivity` to select 6, 18, or 26 neighbors. `--gt` accepts an aligned
scalar OME-Zarr or ZYX TIFF label volume and reports binary Dice and IoU after
filtering; TIFF alignment is the caller's responsibility.

For touching objects, `--seed-threshold` starts a separate label at each
connected high-confidence core. Use a higher cutoff for logits or positive
SDF interiors, a lower one for negative interiors. Each step grows labels
one voxel neighbor within the foreground. The higher ID wins ties. Growth
uses voxel steps, not physical distance. Unseeded islands drop out and the
minimum size applies after growth. Check splits against reviewed instances:
binary Dice and IoU cannot distinguish a merge from a correct split.

The Nautilus extraction Job stops before upload on empty output or when one
instance exceeds `MAX_INSTANCE_FRACTION` (default `0.90`) of retained foreground.
This is a review threshold, not a measure of accuracy. The CLI applies it only
with `--max-instance-fraction`. On rejection the CLI keeps the local summary,
emits no SynDB handoff and exits with code 65. The Job does not retry that
exit code. Set `SEED_THRESHOLD` only after calibration.

The new release holds `segmentation/`, `instance-summary.json`, and
`release-manifest.json` (the SynDB handoff schema). The source is not modified.
On Nautilus, use the [CPU extraction Job](deploy/nautilus/em-recon-extract-instances-job.yaml)
after the continuous release is ready. Set a distinct `INSTANCE_RUN_ID` and
size memory for global labeling (9 bytes per voxel, 10 with seeds, plus
component tables and I/O buffers) and scratch for the source. The Job verifies the source
fingerprint and writes the derived release's `.ready` only after verifying
the uploaded objects.

### Train on Nautilus

Pin the protected-main CUDA image digest and set a unique Job name and
`MODEL_RUN_ID` in [the training Job](deploy/nautilus/em-recon-train-organelle-job.yaml).
Use the [shared PVC](deploy/nautilus/em-recon-pvc.yaml). The Job downloads the
[CC0 Lucchi++ TIFF pair](https://www.ebi.ac.uk/empiar/EMPIAR-10982/) in the pod.
To use other data, set `RAW_SOURCE`, `LABELS_SOURCE`, and their dataset
metadata. Sources can be HTTPS/S3 TIFF objects or S3 prefixes ending in `/`
that contain a TIFF stack or an OME-Zarr root. Set `UNKNOWN_SENTINEL` if needed.
After training, retries reuse the export on `/shared`; use a new run ID for
any change to inputs, settings or image.

The Job uploads `model.pt` and `train-receipt.json` under
`s3://syndb-etl/models/$MODEL_RUN_ID/`, checks both objects by BLAKE3 and
writes `.ready` last. Wait for Job success. Pass the published model URI and
the marker's `model_blake3` as `MODEL_URI` and `MODEL_BLAKE3` in the Indexed Job.
Use the same preset and `--release-uri` in the Indexed Job and finalizer.
Pass the release root, not a layer path. `run` appends `continuous` for
organelle fields and `segmentation` for labels. Use `--layer-uri` instead
only when you need to specify the full layer address.

## Indexed jobs on Nautilus

1. Publish the CUDA image with [the Docker Hub workflow](.github/workflows/docker-publish.yaml) or submit [the Kaniko Job](deploy/nautilus/em-recon-image-build-job.yaml) with the full source commit and its short SHA. Use the resulting `sha256:…` to pin **all three** pipeline Jobs.
2. Apply [the RWX claim](deploy/nautilus/em-recon-pvc.yaml) and [config presets](deploy/nautilus/em-recon-configmap.yaml). Give each run a unique `RUN_ID`. Submit [stage-input](deploy/nautilus/em-recon-stage-input-job.yaml) with the dataset, revision and Z,Y,X spacing. Supply a directory of TIFFs, a public EMPIAR TIFF or stack-directory URL, or an OME-Zarr store. The stage writes `/shared/$RUN_ID/input` and reports its BLAKE3 fingerprint in the container termination message.
   For OME-Zarr 0.4 or 0.5, `TCZYX` input must have exactly one time point. Staging drops `T` and keeps `C`. Extract `.zarr.zip` archives first and pass the extracted store directory.
3. Pass that fingerprint to [the GPU Indexed Job](deploy/nautilus/em-recon-indexed-job.yaml) and to [the CPU finalizer](deploy/nautilus/em-recon-finalize-job.yaml). Keep the run metadata, config preset and model revision identical. GPU pods read the staged input on RWX and write per-chunk checkpoints; they download only the model into pod scratch. The 36 GiB memory limit includes the 8 GiB `/dev/shm` tmpfs.
4. Submit the finalizer after all indexes succeed. `--finalize-only` needs the model's revision but not the weights. The finalizer merges into `/shared/$RUN_ID/release`, reuses that output on upload retries, and checks every remote object's name, size and BLAKE3 before writing `.ready` to `s3://syndb-etl/em-recon-releases/$DATASET_ID/$RUN_ID/`. Hand off the run ID and release fingerprint from the finalizer's termination message. Use a new run ID rather than modifying a published prefix.

The Nautilus finalizer publishes labels and QC without meshes or skeletons. To enable geometry, remove `--no-geometry` and size the CPU worker for global meshes and dense skeleton/LOD passes. Ray is an alternative for HPC clusters with shared checkpoint/output paths and CUDA workers; use `--orchestrator ray` and `RAY_ADDRESS`. Keep worker clocks synchronized for cross-node overlap measurements.

## SynDB handoff

Publish the immutable `segmentation/` tree at the declared `--layer-uri` before handing `--emit-syndb-manifest` to `syndb etl platforms plan-upload --from-em-recon`. The manifest records the directory fingerprint, ZYX coordinate frame and source revision. `io.release_platform` selects the SynDB target (default `boss_db`); `io.input_platform` records input provenance independently. `syndb etl organelle-stream` consumes single-channel unsigned instance-label volumes. Continuous float32 SDF or logit fields feed `em-recon mesh-roi` and cannot use `--emit-syndb-manifest`. ROI PLY/GLB are mesh artifacts, not instance tables. `em-recon qc --syndb-hitl-qc-out` writes an informational attachment for `syndb etl platforms hitl-packet --qc-summary`. It sets `authorizes_release` to `false`; it does not replace human signoff.

Use a SynDB build that includes `etl platforms`; older builds do not recognize that subcommand.

## Nix, containers and CI

This repository uses [Harbor Python (`harbor.lib.python`)](https://github.com/caniko/harbor) and [Simit](https://github.com/caniko/simit) for reproducible development shells, checks, OCI images and GitHub Actions workflows:

```sh
# CPU dev shell (Python 3.12, uv, s5cmd, treefmt, pre-commit hooks)
nix develop

# NVIDIA CUDA toolkit dev shell (x86_64-linux)
nix develop .#nvidia

# Run all flake checks (flake-eval, formatting, lint, offline-tests, typecheck, oci-em-recon-check)
nix flake check

# Build the reproducible CPU OCI image (includes em-recon and s5cmd)
nix build .#oci-em-recon
```

The [Docker Hub workflow](.github/workflows/docker-publish.yaml) publishes both variants to `docker.io/caniko/em-recon` as `cpu-<commit>` and `cuda-<commit>`, with additional `cpu-v*` and `cuda-v*` tags on releases. Set `DOCKERHUB_USERNAME` and `DOCKERHUB_PAT` in GitHub Actions to enable publication. The CUDA image uses [deploy/Dockerfile.cuda](deploy/Dockerfile.cuda).

Verify generated Simit wiring and CI workflows after editing `simit.toml` or `flake.nix`:

```sh
simit init flake --check --diff
simit init ci --platform github --ci-provider actions --runtime nix --check --diff
```
