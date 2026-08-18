# ExecPlan: RAVEN training and latest-image inference audit

This ExecPlan is a living record for the 2026-08-13 audit and repository update.
No repository-level `PLANS.md` was present, so this file records the required
execution plan directly.

## Purpose

Determine whether the clean `/scratch20/raven` bundle can progress from its
promoted YAML configs through a real training optimizer step, identify the
newest available RAVEN Apptainer image, and make its inference implementation
available without changing the historical training runtime or retaining
privacy-sensitive examples.

## Progress

- [x] Inspect applicable instructions, repository documentation, filesystem
  layout, Git status, configs, scripts, manifests, checkpoints, and validation
  receipts.
- [x] Run the existing structural validator with runtime imports.
- [x] Generate de-identified synthetic NIfTI and HDF5 fixtures using the bundled
  data-generation scripts.
- [x] Run the promoted default AEv5 config through two training batches, one
  generator optimizer step, validation, and checkpoint creation.
- [x] Discover and inspect all available RAVEN SIF versions and select
  `raven_v1_3.sif` as the newest image.
- [x] Inspect image labels, definition, embedded file hashes, package versions,
  checkpoint identity, and inference entry point.
- [x] Run the image on its de-identified 32-cubed smoke input and inspect output
  geometry and values.
- [x] Stage a versioned copy of the v1.3 inference source and its runtime
  modules, with a relative link to the existing checkpoint and separate image
  versus privacy-sanitized source manifests.
- [x] Install the staged update into `/scratch20/raven`.
- [x] Run final source hashes, syntax checks, bundle validation, checkpoint-link
  validation, promoted-config dry runs, and repository-source CPU inference.
- [x] Regenerate the 538-entry repository-wide checksum manifest after the
  final documentation update and verify the final changed records explicitly.
- [x] Check the canonical session archive. The configured root is unavailable
  because `/home/walterag` is not mounted on this host, so no copy can be made.

## Surprises and discoveries

- `/scratch20/raven` is a snapshot bundle, not a Git checkout. Its three data
  manifests are intentionally empty, so an unqualified real launch is blocked
  until local data are generated.
- The bundle's existing `infer.py` is a clean portable interface, but it is not
  the entry point embedded in the newest SIF.
- `raven_v1_3.sif` embeds
  `autoencoder_eval_3D_patches_v18_cpuaware_cascade.py`, not the v16 cascade
  script in the older `RAVEN_v1.1` release directory.
- The image's checkpoint is byte-identical to the bundle's promoted best finite
  checkpoint.
- The image runtime config targets `AutoencoderKL3DMRI`, while the training
  configs target `AutoencoderKL3DV5`. Loading the historical checkpoint into the
  newer class produces 25 missing-key warnings for untrained extension modules.
- The workstation environment has Pillow 9.0.1, below the repository's pinned
  Pillow 10.4.0. A first smoke run therefore failed only when TensorBoard tried
  to use `PIL.Image.Resampling`. Disabling image logging for the synthetic smoke
  run allowed the core training/validation/checkpoint path to complete.
- Standalone v1.3 source execution must set `TORCH_HOME="$PWD/weights/torch"`.
  Otherwise torchvision ignores the bundled VGG16 cache and attempts a network
  download. The corrected offline command completed successfully.
- The image help text contained a legacy filename resembling a participant
  identifier, and four runtime files contained private absolute paths. These
  were redacted without changing inference logic. Original image hashes remain
  in `IMAGE_SHA256SUMS`; local hashes are in `SOURCE_SHA256SUMS`.

## Decision log

1. Keep the v1.3 inference modules under `inference/raven_v1_3/runtime/` rather
   than overwriting root `taming/`, `ldm/`, or training configs. This preserves
   historical training behavior while keeping the image-era inference logic.
2. Reuse the existing best checkpoint with a relative symbolic link. The link
   avoids a redundant 650 MB copy and remains valid when the whole bundle moves.
3. Preserve 92 image-derived files byte-for-byte. Sanitize only the v18 help
   examples, training-only config paths, an unused visualization default, and
   an unused VS Code debug profile. Retain the 96 original image hashes in a
   separately protected manifest so provenance remains auditable without
   retaining sensitive text.
4. Record the image's package versions as an environment receipt, not a generic
   pip lock, because CUDA-tagged PyTorch builds require compatible drivers and a
   suitable package index.
5. Use synthetic, de-identified data only. No participant MRI or identifier was
   copied into the repository, logs, or documentation.
6. Document `TORCH_HOME` explicitly in both inference command examples so the
   repository copy remains runnable without network access.

## Context and interfaces

Training is launched through `train.py`, which builds a command for
`main_hdf5_3d_v6_5.py`. Promoted configs read HDF5 paths from
`data/manifests/train.txt` and `data/manifests/val.txt`. The HDF5 schema requires
`orig_dataset_imgs`, three voxel-size arrays, and optional subject strings.

The image-equivalent inference command accepts native SimpleITK `x,y,z`
geometry through `--scale_xyz` or `--target_voxel_size_xyz`. Patch arguments use
NumPy `Z,Y,X` order. The runtime checkpoint stem is `raven`, searched under the
provided `--model_path`, and its matching config is `configs/raven.yaml`.

## Validation and acceptance criteria

The work is accepted when all of the following are true:

1. All promoted YAML files parse, their target classes import, and `train.py`
   constructs commands for them.
2. The default promoted config completes a synthetic optimizer step, validation,
   and checkpoint save without changing its model architecture.
3. The image entry point, helper, config, and checkpoint hashes match values read
   from `/opt/raven` inside `raven_v1_3.sif`.
4. The local source manifest verifies all 96 repository files, while the fixed
   image manifest preserves all 96 original `/opt/raven` hashes.
5. The inference checkpoint link resolves to the default bundle checkpoint.
6. The SIF smoke output is finite and retains the expected shape, voxel sizes,
   orientation, and affine.
7. The repository-wide `SHA256SUMS` and `tests/validate_bundle.py` pass after the
   update.

## Idempotence and recovery

The target inference directory did not exist before this task. Installation
must fail rather than silently merge if that directory appears unexpectedly.
Root files are staged separately and compared before replacement. The source
logs and checkpoint payloads are never modified. If installation is interrupted,
the staged copy under `/tmp/raven-repo-update-20260813` can be revalidated and
installed again after comparing the destination.
