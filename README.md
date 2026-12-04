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

## Indexed jobs on Nautilus

Edit [the Indexed Job template](deploy/nautilus/em-recon-indexed-job.yaml) with the pinned image and S3 input/model locations, credentials, config, and RWX claim. Treat the input prefix as immutable; for BossDB, stage a pinned exported volume in S3 first. Each pod stages its input locally and writes distinct shard outputs and restart checkpoints on the shared claim. No resident Ray cluster is required. `/dev/shm` uses pod RAM; the template budgets 8 GiB for it within 36 GiB. If the staged input exceeds disk scratch, use the per-pod `linstor-csus` RWO option, not a single RWO claim shared by every pod.

Shard labels are shard-local and shard manifests are not release inputs. After all indexes succeed, run `em-recon run --orchestrator k8s_indexed --finalize` with the same staged input path and frame, checkpoint directory, release flags and model (or `--model-revision <BLAKE3>`), but with a **separate** output directory. Finalization merges original seam evidence across all indexes before generating global geometry. Size that worker for the merged mesh and dense skeleton/LOD passes, or use `--no-geometry` to publish labels alone. Ray is an alternative for HPC clusters with shared checkpoint/output paths and CUDA workers; use `--orchestrator ray` and `RAY_ADDRESS`. Keep worker clocks synchronized for cross-node overlap measurements.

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

For NVIDIA GPU pods on Nautilus, build the CUDA 12.4 container from [deploy/Dockerfile.cuda](deploy/Dockerfile.cuda):

```sh
docker build -f deploy/Dockerfile.cuda -t ghcr.io/caniko/em-recon:cuda .
```

Verify generated Simit wiring and CI workflows after editing `simit.toml` or `flake.nix`:

```sh
simit init flake --check --diff
simit init ci --platform github --ci-provider actions --runtime nix --check --diff
```
