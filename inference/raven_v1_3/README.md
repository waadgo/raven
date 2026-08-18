# RAVEN v1.3 container-parity inference snapshot

This directory preserves the inference source and runtime modules embedded in
the latest RAVEN Apptainer image found during the 2026-08-13 audit:

```text
/data/dadmah/gonwal2/containers/raven_v1_3.sif
```

The image was built on 2026-06-03 and identifies its inference entry point as
`autoencoder_eval_3D_patches_v18_cpuaware_cascade.py`. The audited image hashes
are:

```text
24b694a6e4822f2c75a390d5c0ac9a9071ce71339c64c7255b22239f3bb1dd89  raven_v1_3.sif
a7dd1c5054a7f06861f0539e7fcb0fb230b77ac0a60ead622ac2833f69f281a3  raven_v1_3.def
```

The runtime began as a byte-identical copy of `/opt/raven` inside that image.
`IMAGE_SHA256SUMS` retains the original image hashes. Four text files received
the minimal privacy/portability redactions documented below;
`SOURCE_SHA256SUMS` verifies the installed, sanitized files. The checkpoint is
not duplicated: `runtime/checkpoints/raven.ckpt` is a relative symbolic link to
the bundle's existing best finite checkpoint. That checkpoint has SHA-256
`b9bb02305ad8df49295153f84f481557b6d167dcfa8838f024d34b80f2d12eee`,
which is also the hash of `/opt/raven/checkpoints/raven.ckpt` in the image.

## Why this runtime is separate from the training tree

The promoted training configs use the historical
`taming.models.autoencoders.AutoencoderKL3DV5` implementation. The v1.3 image
instead embeds a newer runtime config whose target is
`taming.models.mri_autoencoders.AutoencoderKL3DMRI`. Its `taming/` tree contains
inference-era additions that are absent from the clean training snapshot.

Keeping the runtime under this versioned directory prevents those later model
modules from silently changing historical training behavior. Do not merge this
`taming/` tree into the repository root unless a separate compatibility study
shows that every promoted training config and checkpoint behaves identically.

## Privacy and portability redactions

The image source contained a legacy example filename resembling a participant
identifier and private absolute research paths. Those strings are unsuitable
for a clean, shareable repository. The repository copy therefore makes only
these non-inference changes:

- The v18 entry point's help examples use generic `input`/`output` names and the
  current repository-relative v18 script path.
- The config's training-only manifest paths use
  `data/manifests/train.txt` and `data/manifests/val.txt`. The inference loader
  does not read these data fields.
- The unused visualization helper defaults to a relative `snapshots` directory.
- The unused VS Code debug profile uses `${workspaceFolder}` instead of a
  private source-tree path.

No model class, network operation, inference default, checkpoint weight, image
geometry operation, or intensity transformation was changed. The original
pre-redaction hashes remain in `IMAGE_SHA256SUMS`; the fixed hash of that
manifest is enforced by `tests/validate_bundle.py`.

## Preferred execution: use the audited image

The image supplies its exact Python environment, embedded config, checkpoint,
and wrapper defaults:

```bash
apptainer run --nv /data/dadmah/gonwal2/containers/raven_v1_3.sif \
  --in_name input.nii.gz \
  --out_name output.nii.gz \
  --scale_xyz 2,2,2
```

CPU execution is also supported:

```bash
apptainer run /data/dadmah/gonwal2/containers/raven_v1_3.sif \
  --in_name input.nii.gz \
  --out_name output.nii.gz \
  --scale_xyz 2,2,2 \
  --no_cuda \
  --cpu_threads auto \
  --num_workers auto \
  --batch_size auto
```

Use a new output path. The embedded legacy script does not require a separate
`--overwrite` flag. `--skip_existing` prevents processing when the requested
output already exists, but it is not an overwrite confirmation mechanism.

## Running the copied source outside the image

Run from the repository root so the relative checkpoint link remains valid:

```bash
TORCH_HOME="$PWD/weights/torch" \
python inference/raven_v1_3/runtime/autoencoder_eval_3D_patches_v18_cpuaware_cascade.py \
  --in_name input.nii.gz \
  --out_name output.nii.gz \
  --name raven \
  --model_path inference/raven_v1_3/runtime/checkpoints \
  --scale_xyz 2,2,2
```

`TORCH_HOME` is required for offline execution outside the image. It points
torchvision to the repository's verified
`weights/torch/hub/checkpoints/vgg16-397923af.pth` cache. Without this setting,
torchvision may try to download the same VGG16 weights even though the file is
already included in the bundle.

`CONTAINER_PACKAGES.txt` records the exact package versions observed inside the
image. This is an environment receipt, not a universal pip lock: the CUDA-tagged
PyTorch wheels may require the matching PyTorch package index and compatible GPU
driver. The Apptainer image remains the reproducible execution method.

## Geometry and intensity contract

The v18 script documents two deliberate axis conventions:

- SimpleITK geometry and CLI scale/spacing arguments use native `x,y,z` order.
- NumPy arrays, patches, strides, overlaps, and taper widths use `Z,Y,X` order.

The script preserves the input direction matrix rather than canonicalizing the
image to RAS. Continuous MRI intensities are resampled with the interpolation
selected by `--order`; the default is linear interpolation. This runtime is not
appropriate for discrete label maps unless nearest-neighbor interpolation is
selected and all other intensity-changing operations are reviewed.

Default v18 intensity behavior includes robust 0.2/99.8 percentile clipping and
masked nonlinear histogram matching. These are scientifically meaningful
transformations. Disable or change them only deliberately and record the exact
flags with the output provenance.

## Known load-time warning retained from the image

The image's checkpoint predates `AutoencoderKL3DMRI`. Loading it reports 25
missing keys for the newer contextual, SynthSeg-prior, and metadata-conditioning
modules. The audited image deliberately allows this non-strict load. Inference
behavior is preserved here; this snapshot does not claim
that the extra MRI modules were trained in the embedded checkpoint.

## Integrity checks

From this directory, verify the installed privacy-sanitized files:

```bash
sha256sum --check SOURCE_SHA256SUMS
```

`IMAGE_SHA256SUMS` is a provenance receipt for the original `/opt/raven`
regular files. It is not expected to validate the three redacted local files.

The main entry point, helper, config, and checkpoint hashes observed inside the
image were:

```text
8842dcab6e8b9c4a556e2813721263746e1c2edb74f7e77febaef371ff14ec87  autoencoder_eval_3D_patches_v18_cpuaware_cascade.py
77431766bd1ea071c9a856eeb980dd7f265947dec139a50f36b2eff6a2aedd1a  utils_v2.py
28e4fd6bc2b34689b5f074c1461e27ac777d60772bf2f7cd7949547e34db7f4e  main_hdf5.py
feabab2072ac1053376de7f6b270945cbb4687743c8c5108a17d3abe7de43477  configs/raven.yaml
b9bb02305ad8df49295153f84f481557b6d167dcfa8838f024d34b80f2d12eee  checkpoints/raven.ckpt
```

The 2026-08-13 audit also ran the image on its de-identified `32x32x32` NIfTI
fixture using CPU inference. The run completed successfully, produced only
finite values, preserved the `32x32x32` shape, 1 mm voxel sizes, RAS orientation,
and affine, and produced values in the expected 0--255 domain.
