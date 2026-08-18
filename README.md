# RAVEN

Install the recorded Python dependencies, extract the Zenodo checkpoint archive at the repository
root, and run either root-level entry point.  It contains no raw MRI volumes
or HDF5 training data.

This is research software, not a clinical device.  Validate image geometry,
intensity behavior, and output quality for the specific data before using any
result in a scientific analysis.

## Repository layout

| Path | Purpose |
| --- | --- |
| `inference.py` | Latest v18 inference entry point used by the audited RAVEN v1.3 image. |
| `inference_runtime/` | Vendored v1.3 model and helper modules required by `inference.py`. |
| `train.py` | Root-level training entry point (the portable name for `main_hdf5_3d_v6_5.py`). |
| `train_launcher.py` | Optional safer launcher that distinguishes weights-only initialization from stateful resume. |
| `configs/raven.yaml` | v18 inference model configuration. |
| `configs/raven_*.yaml` | Eight historical training configuration proxies with portable manifest paths. |
| `checkpoints/` | Zenodo payload destination; its manifest identifies one selected checkpoint per network architecture. |
| `data_generation/` | NIfTI-to-HDF5 preparation and manifest-building utilities. |
| `inference/raven_v1_3/` | Preserved audited image-source snapshot and checksum provenance. |

The large `logs/`, HDF5 datasets, downloaded VGG16 cache, generated outputs,
and `*.ckpt` files are ignored by Git.  They should not be added to a GitHub
repository containing this source release.

## Installation

Use Python 3.10 in an isolated environment.  The requirements are a practical
source-environment specification; the Apptainer image receipt under
`inference/raven_v1_3/` remains the record for exact image parity.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL> raven
cd raven
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-raven.txt
```

`SimpleITK` preserves the input image geometry during v18 inference.  CUDA use
also requires a PyTorch build and driver compatible with the machine; CPU mode
is supported with `--no_cuda`.

## Download the Zenodo checkpoints

Create `raven_checkpoints.zip` so that it contains a top-level `checkpoints/`
directory (not only loose `.ckpt` files).  Replace the placeholder record ID
once the Zenodo record is published.  Extracting to `.` then places the
payload at the required `checkpoints/` path.

```bash
# Placeholder URL: replace <ZENODO_RECORD_ID> before publishing this README.
wget -O raven_checkpoints.zip \
  "https://zenodo.org/records/<ZENODO_RECORD_ID>/files/raven_checkpoints.zip?download=1"

# For a file copied from another machine instead, use:
# cp /path/to/raven_checkpoints.zip raven_checkpoints.zip

unzip -q raven_checkpoints.zip -d .
test -f checkpoints/raven.ckpt
(cd checkpoints && sha256sum --check checkpoints.sha256)
```

`checkpoints/raven.ckpt` is the default v18 inference checkpoint.  The archive
also includes one selected checkpoint for each other distinct generator
architecture.  See `checkpoints/checkpoint_manifest.json` for source lineage,
SHA-256 values, and the selection rationale.

## Inference

The root script is the v18 source used by the latest audited RAVEN v1.3 image.
It deliberately imports `inference_runtime/` before the historical training
modules, because the v18 image uses the newer `AutoencoderKL3DMRI` runtime.

```bash
TORCH_HOME="$PWD/weights/torch" \
python inference.py \
  --in_name input.nii.gz \
  --out_name output_raven.nii.gz \
  --name raven \
  --model_path checkpoints \
  --scale_xyz 2,2,2
```

For a CPU-only run, add `--no_cuda --cpu_threads auto --num_workers auto
--batch_size auto`.  Write to a new output path: this historical inference
script can overwrite an existing requested output.  Image/header geometry and
CLI scale values use `x,y,z`; NumPy patch sizes and strides use `Z,Y,X`.
Continuous MRI intensities use the selected interpolation (linear by default).
Do not use this default processing unchanged for label maps; discrete labels
need nearest-neighbor interpolation and a separate scientific review.

Outside the audited image, `TORCH_HOME` points torchvision to its local cache.
If `weights/torch/hub/checkpoints/vgg16-397923af.pth` is absent, torchvision
may download it on first use.  Do not commit that cache.

## Training

Prepare local data first.  The CSV's first column must contain one NIfTI path
per row; accepted headers are `path`, `file`, `filename`, `image`, or `nifti`.
The supplied manifests are intentionally empty, so no training starts until
you generate HDF5 data and rebuild them.

```bash
python data_generation/create_hdf5.py \
  --input-csv inputs/train.csv \
  --output data/hdf5/train/train.hdf5
python data_generation/create_hdf5.py \
  --input-csv inputs/val.csv \
  --output data/hdf5/val/val.hdf5
python data_generation/build_manifests.py --require-nonempty

python train.py \
  --base configs/raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune.yaml \
  --train True --no-test True
```

`train.py` is intentionally the historical script under its requested public
name.  For clear checkpoint semantics and a preflight, use the optional
wrapper instead:

```bash
python train_launcher.py --dry-run
python train_launcher.py --init-checkpoint checkpoints/raven.ckpt
# A stateful Lightning continuation uses --resume-checkpoint instead.
```

The eight training YAML files are best-matched central configuration proxies:
none of the historical runs saved a run-local YAML.  They are suitable for
reproducible starting points, not proof of exactly how every archived run was
launched.  Read `configs/README.md` before comparing their losses.

## Integrity and provenance

```bash
# Verifies static source files installed by this release.
sha256sum --check SHA256SUMS

# Does not require the private experiment archive or optional checkpoints.
python tests/validate_bundle.py .

# Requires and hashes the extracted Zenodo checkpoint payload.
python tests/validate_bundle.py . --verify-checkpoints
```

The latest image-source snapshot is retained under `inference/raven_v1_3/`.
Its README records the image hash, package receipt, privacy-only redactions,
v18 geometry/intensity contract, and the observed non-strict checkpoint load
warning (25 missing keys for later MRI-conditioning modules).  This repository
preserves that behavior; it does not claim those later modules were trained.
