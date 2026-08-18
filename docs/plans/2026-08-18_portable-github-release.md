# ExecPlan: portable GitHub and Zenodo release

## Objective

Make the RAVEN snapshot publishable as a portable source repository, with
root-level training and latest-image inference entry points plus a small,
architecture-aware Zenodo checkpoint payload.

## Steps

1. Preserve the historical source and image-parity runtime as provenance.
2. Install `train.py` as the relocated historical training script and update
   public training YAML import targets to `train.*`.
3. Install root-level `inference.py` from the v18 image entry point and prepend
   `inference_runtime/` to its import path.
4. Copy one best checkpoint for each distinct generator architecture, generate
   a manifest/checksum file, and exclude all model binaries from Git.
5. Provide public installation, Zenodo extraction, inference, training, and
   verification documentation.
6. Validate source entry points, YAML imports, checkpoint hashes, and the
   release-aware bundle validator.

## Non-goals

Do not alter historical logs, raw data, legacy configuration snapshots, model
weights, inference operations, or model architecture behavior.
