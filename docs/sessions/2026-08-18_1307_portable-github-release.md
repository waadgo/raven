# Session record: portable GitHub and Zenodo release

## Objective and scope

Convert `/scratch20/raven` from a local research snapshot into a
GitHub-portable source repository.  The requested public entry points are
root-level `train.py` (the relocated historical training script) and
`inference.py` (the v18 script from the latest audited RAVEN v1.3 image).
Publish only one best checkpoint per distinct generator architecture through a
separate Zenodo archive; do not add experiment logs, research data, downloaded
weights, or checkpoint binaries to GitHub.

## Documentation level and implementation decision

Selected documentation level: **ULTRA**.  The relocation-specific code blocks,
new validator, configuration routing, and documentation received source-local
explanations and were self-audited for consistency.  The two historical entry
points were deliberately not broadly rewritten or recommented: preserving
their verified behavior required only the documented import-path/callback-name
changes.  Their existing extensive v18 inference documentation is retained.

No reusable template was used, updated, or created.  This is a
repository-specific packaging and provenance operation.

## Important decisions

- `inference.py` prepends `inference_runtime/` to `sys.path`.  That runtime is
  the privacy-sanitized v1.3 image source and provides
  `AutoencoderKL3DMRI`; the historical root training tree must not shadow it.
- `train.py` is copied from `main_hdf5_3d_v6_5.py`.  Callback defaults and the
  eight portable training YAML data targets refer to `train.*`.  The old file
  remains for archived command compatibility; `train_launcher.py` preserves
  the prior friendly initialization/resume CLI.
- Retain exactly four checkpoints, one per generator architecture.  The
  primary v18 `raven.ckpt` is the minimum finite `val_rec_loss` from the final
  intended f2/64-channel GAN fine-tune.  Do not compare no-degradation or
  continuation losses with that degradation-to-ground-truth objective.
- `checkpoints/` contains metadata and checksums under Git, while `*.ckpt`,
  logs, HDF5 data, generated outputs, and downloaded VGG cache are ignored.
- Added `SimpleITK==2.4.0` because v18 inference imports it directly to read,
  resample, and preserve 3D image geometry.

## Inputs and outputs

Inputs are user-supplied NIfTI images for inference and user-generated HDF5
patch datasets plus text manifests for training.  Raw source data are not
bundled.  The Zenodo zip must contain a top-level `checkpoints/` directory and
be extracted at the repository root.

Outputs are the root entry points, `inference_runtime/`, portable configs,
checkpoint manifest/checksums, release README, `.gitignore`, and a
release-aware validator.  Checkpoint artifacts total 2,282,310,164 bytes:
`raven.ckpt`, `raven_f2_v3_best.ckpt`, `raven_f2_v5_nfg32_best.ckpt`, and
`raven_f4_v5_best.ckpt`.

## Commands and validation

Executed from `/scratch20/raven`:

```bash
(cd checkpoints && sha256sum --check checkpoints.sha256)
PYTHONDONTWRITEBYTECODE=1 python tests/validate_bundle.py . --verify-checkpoints --runtime-imports
PYTHONDONTWRITEBYTECODE=1 python tests/validate_bundle.py . --verify-experiment-archive --allow-hdf5
PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
import importlib
from pathlib import Path
import yaml
for config_path in sorted(Path("configs").glob("raven_*.yaml")):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for target in (config["data"]["target"], config["data"]["params"]["train"]["target"], config["data"]["params"]["validation"]["target"]):
        module_name, class_name = target.rsplit(".", 1)
        assert getattr(importlib.import_module(module_name), class_name)
PY
TORCH_HOME=/scratch20/raven/weights/torch PYTHONDONTWRITEBYTECODE=1 python inference.py --in_name /tmp/raven-v1_3-audit-output.nii.gz --out_name /tmp/raven-root-v18-smoke-output.nii.gz --name raven --model_path checkpoints --scale_xyz 1,1,1 --no_cuda --cpu_threads 1 --num_workers 0 --batch_size 1 --max_patch_size 32,32,32 --target_overlap 15,15,15
```

Results:

- all four copied checkpoints matched their source-derived SHA-256 digests;
- both public entry points returned success for `--help` in isolated processes;
- the release validator passed with four checkpoint artifacts and eight
  portable training configs;
- all 24 data-module/dataset targets from the eight training configs imported
  successfully from the public `train.py` module;
- the optional historical archive audit passed for eight runs, 150 files, 134
  historical checkpoints, and 80,689,915,871 bytes;
- root-level v18 inference completed on a de-identified `32x32x32` NIfTI
  smoke input with `scale_xyz=1,1,1`; output was finite, had the same shape,
  1 mm voxel sizes, and affine as the input, with output range
  1.4740933--255.0.

The expected non-strict v18 checkpoint load reported 25 missing keys for later
contextual/SynthSeg/metadata modules, as documented by the audited image.  It
is not evidence that those modules were trained.

## Limitations and follow-up

The primary and historical training configs are best-matched central proxies;
the original runs did not save run-local YAML files.  The v18 source path was
tested with the available environment, whose Lightning version emitted a
newer-checkpoint compatibility warning.  The published README intentionally
uses a placeholder Zenodo record ID until the archive is created and uploaded.

An isolated one-step CPU training probe of the renamed script successfully
constructed the reduced test model, the Lightning trainer, and the relocated
callback targets, but did not produce a checkpoint in this environment.  The
historical code changes into the script directory before creating its log
directory; in a normal writable Git clone this is the repository root.  The
prior 2026-08-13 audit completed the full two-batch/one-optimizer-step synthetic
training smoke test with the unchanged training implementation.  This release
therefore verifies the renamed module/config routing directly, but does not
claim a second full optimizer-step run after the filename-only relocation.

The canonical session archive path required by the research-assistant policy
was checked after this record was written.  It is not available in this
environment if the copy cannot be completed; this outcome must be reported.
