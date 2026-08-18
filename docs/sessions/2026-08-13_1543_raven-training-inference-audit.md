# Session record: RAVEN training and inference audit

## Objective

Audit whether `/scratch20/raven` can execute training from its available configs
and training scripts, identify the latest RAVEN SIF, and add its inference
source/runtime with auditable provenance and required privacy redactions.

## Scope

The task covered repository structure, documentation, promoted and legacy
configs, training launchers, data generation, HDF5/manifests, model/loss imports,
checkpoint lineage, synthetic training, SIF discovery and inspection, embedded
runtime hashes, package versions, CPU inference, geometry validation, and a
versioned inference-source addition. No real participant data and no SLURM job
were used.

## Documentation level

`DOC_LEVEL=ULTRA` was applied to new project-authored documentation and the
validator additions were documented adjacent to their logic. Of the 96
image-derived regular files, 92 remain byte-identical. Four received minimal
privacy/portability edits: de-identified help examples, relative training-only
manifest paths, a relative visualization-output default, and a portable VS Code
debug profile. Their original hashes are retained separately, so the exception
remains auditable without keeping sensitive example text.

## Assumptions

- “Latest image” means the highest-version, newest-built RAVEN SIF found in the
  accessible container directory. The selected image was `raven_v1_3.sif`, built
  2026-06-03, after v1.1 and v1.2.
- Synthetic data can validate software connectivity, tensor flow, optimizer
  stepping, and file writing, but cannot validate convergence or biological
  performance.
- The promoted YAMLs are historical proxy configs with low provenance
  confidence, as already documented by the bundle.
- CPU overrides used only for the smoke test do not represent recommended
  production hyperparameters.

## Important decisions and rationale

- The image runtime was placed under `inference/raven_v1_3/runtime/` rather than
  merged into root modules. The SIF's `AutoencoderKL3DMRI` additions differ from
  the historical AEv5 training code, so a merge could silently alter training.
- The image checkpoint was linked to the existing best checkpoint instead of
  copied. Both have SHA-256
  `b9bb02305ad8df49295153f84f481557b6d167dcfa8838f024d34b80f2d12eee`.
- The image source lineage and exact definition were protected with
  `IMAGE_SHA256SUMS`; `SOURCE_SHA256SUMS` protects the sanitized local files.
  The validator fixes both manifest provenance and critical local hashes.
- The SIF is the preferred exact-runtime execution path. Its package receipt is
  recorded separately because the root training environment and image
  inference environment are intentionally different.

## Inputs and expected structures

- Repository: `/scratch20/raven`
- Latest image: `/data/dadmah/gonwal2/containers/raven_v1_3.sif`
- Image definition: `/data/dadmah/gonwal2/containers/raven_v1_3.def`
- Image source tree at build time:
  `/data/dadmah/gonwal2/Documents/SuperResolution/networks/taming-transformers3d_local`
- Synthetic fixture: one de-identified NIfTI volume with shape `(192,192,32)`,
  converted by the repository to the documented HDF5 schema.
- Training HDF5 schema: `orig_dataset_imgs`, `orig_zooms_x`, `orig_zooms_y`,
  `orig_zooms_z`, and `subject`.
- Image smoke fixture: de-identified `(32,32,32)` NIfTI supplied next to the SIF.

## Outputs

- Versioned container-parity inference source and runtime under
  `inference/raven_v1_3/`.
- A relative inference checkpoint link to the existing default checkpoint.
- Updated root usage/provenance documentation.
- Updated structural validator with image-source hash and link checks.
- Updated repository checksums.
- This session record and the associated ExecPlan.

## Files created or modified

- `README.md` (modified)
- `tests/validate_bundle.py` (modified)
- `SHA256SUMS` (mechanically regenerated)
- `docs/plans/2026-08-13_raven-training-inference-audit.md` (created)
- `docs/sessions/2026-08-13_1543_raven-training-inference-audit.md` (created)
- `inference/raven_v1_3/README.md` (created)
- `inference/raven_v1_3/CONTAINER_PACKAGES.txt` (created)
- `inference/raven_v1_3/IMAGE_SHA256SUMS` (created; original image hashes)
- `inference/raven_v1_3/SOURCE_SHA256SUMS` (created)
- `inference/raven_v1_3/raven_v1_3.def` (byte-identical copy)
- `inference/raven_v1_3/runtime/` (96 image-derived regular files, including
  four documented text redactions, plus one checkpoint symbolic link)

## Exact execution commands

Structural and dry-run validation:

```bash
cd /scratch20/raven
python train.py --dry-run
python tests/validate_bundle.py . --runtime-imports
```

Synthetic data creation used the repository's `create_hdf5.py` twice and
`build_manifests.py --require-nonempty` in an isolated temporary copy. The final
successful optimizer smoke launch was:

```bash
python -u train.py \
  --accelerator cpu \
  --devices 1 \
  --precision 32-true \
  --seed 23 \
  --name synthetic_optimizer_smoke \
  --set 'data.params.num_workers=0' \
  --set 'data.params.lazy_loading=true' \
  --set 'data.params.crop_size=[64,32,64]' \
  --set 'lightning.trainer.strategy=auto' \
  --set 'lightning.trainer.max_epochs=1' \
  --set 'lightning.trainer.limit_train_batches=2' \
  --set 'lightning.trainer.limit_val_batches=1' \
  --set 'lightning.trainer.num_sanity_val_steps=0' \
  --set 'lightning.trainer.enable_model_summary=false' \
  --set 'lightning.trainer.log_every_n_steps=1' \
  --set 'lightning.callbacks.image_logger.params.max_images=0'
```

All eight promoted configs were also checked with the launcher's dry-run mode
in the populated synthetic copy:

```bash
for config_path in configs/*.yaml; do
  python train.py --config "$config_path" --dry-run
done
```

The exact image smoke command was:

```bash
apptainer run /data/dadmah/gonwal2/containers/raven_v1_3.sif \
  --in_name /data/dadmah/gonwal2/containers/smoke_input.nii.gz \
  --out_name /tmp/raven-v1_3-audit-output.nii.gz \
  --scale_xyz 1,1,1 \
  --no_cuda \
  --cpu_threads 2 \
  --num_workers 0 \
  --batch_size 1 \
  --max_patch_size 32,32,32 \
  --target_overlap 4,4,4 \
  --no_multi_orientation_avg \
  --histogram_matching_mode none \
  --no_robust_rescale_input
```

The installed source snapshot was then exercised offline with the same fixture:

```bash
TORCH_HOME="$PWD/weights/torch" \
python -u inference/raven_v1_3/runtime/autoencoder_eval_3D_patches_v18_cpuaware_cascade.py \
  --in_name /data/dadmah/gonwal2/containers/smoke_input.nii.gz \
  --out_name /tmp/raven-v1_3-repository-output.nii.gz \
  --name raven \
  --model_path inference/raven_v1_3/runtime/checkpoints \
  --scale_xyz 1,1,1 \
  --no_cuda \
  --cpu_threads 2 \
  --num_workers 0 \
  --batch_size 1 \
  --max_patch_size 32,32,32 \
  --target_overlap 4,4,4 \
  --no_multi_orientation_avg \
  --histogram_matching_mode none \
  --no_robust_rescale_input
```

## Environment information

- Host: Linux `dnpws08`, x86-64, kernel `6.18.10-zabbly+`
- Host Python: 3.9.12
- Host smoke-test packages included PyTorch 2.8.0, torchvision 0.23.0+cu128,
  PyTorch Lightning 2.2.5, and Pillow 9.0.1. This is not the pinned repository
  environment.
- The exact SIF package receipt is stored at
  `inference/raven_v1_3/CONTAINER_PACKAGES.txt`; key versions include PyTorch
  2.11.0+cu128, torchvision 0.26.0+cu128, Lightning 1.9.5, NumPy 1.26.4, and
  SimpleITK 2.4.0.
- Random seed: 23 for data generation and training smoke tests.
- No claim of bitwise GPU determinism is made; the successful training smoke
  used CPU execution.

## Tests and validation results

- Existing bundle validator with runtime imports: passed before modification.
- All eight promoted configs parsed and their unique runtime targets imported.
- All eight promoted configs produced valid training commands in dry-run mode
  against non-empty synthetic manifests.
- Default training config dry run: passed and correctly reported empty manifests
  in the published bundle.
- Synthetic HDF5 generation: passed; expected datasets, `uint8` image storage,
  `(192,192,32)` patch shape, voxel-size metadata, and subject strings were
  present.
- Synthetic training: passed with two batches, one generator optimizer step,
  validation, `global_step=1`, finite losses, and a saved checkpoint.
- Image metadata and embedded-file inspection: passed.
- SIF CPU inference: passed in 7.53 seconds; output was finite, shape
  `(32,32,32)`, spacing `(1,1,1)` mm, RAS, affine-preserving, and within 0--255.
- Installed local source manifest: all 96 privacy-sanitized regular files passed
  SHA-256 verification; the immutable image manifest retains all 96 original
  hashes; all 91 Python files compiled successfully.
- Installed checkpoint link: resolved to the promoted default checkpoint and
  matched SHA-256
  `b9bb02305ad8df49295153f84f481557b6d167dcfa8838f024d34b80f2d12eee`.
- Enhanced bundle validator with runtime imports: passed; eight historical run
  directories, 150 files, 134 checkpoints, and 80,689,915,871 bytes matched the
  published receipt.
- Repository-source CPU inference: passed offline after setting `TORCH_HOME` to
  the bundled VGG16 cache. Model execution took 47.64 seconds after the host's
  unusually slow cold imports. The output was finite, shape `(32,32,32)`, 1 mm
  isotropic, RAS, affine-preserving, float32, and ranged from 0.20047 to 255.
- Repository-wide `SHA256SUMS`: mechanically regenerated with 538 regular-file
  entries. The first complete hash pass succeeded; after this final record
  update, the changed documentation entries were recomputed before the final
  manifest was installed.
- Final exhaustive `sha256sum --check --quiet SHA256SUMS`: passed for all 538
  entries. This session record's checksum was then refreshed and checked
  separately because recording the successful result necessarily changed this
  file after the exhaustive pass.

## Known limitations and unresolved issues

- The published manifests are empty by design; real training still requires
  local MRI data, HDF5 generation, and manifest rebuilding.
- The successful training smoke used the default model architecture but a
  smaller crop, CPU precision, two batches, and disabled image logging. It does
  not test multi-GPU DDP, bf16, throughput, convergence, or a full epoch on real
  data.
- Only the promoted default AEv5 config ran the full optimizer smoke. The other
  promoted configs share validated targets and launcher structure but were not
  each trained end-to-end.
- The current workstation's Pillow 9.0.1 cannot execute the TensorBoard image
  callback's `Image.Resampling` call. The repository pins Pillow 10.4.0, where
  that API exists.
- The image loads the old checkpoint into `AutoencoderKL3DMRI` non-strictly and
  reports 25 missing keys. Exact behavior is preserved, but the extra modules
  must not be described as trained by this checkpoint.
- Standalone source execution requires `TORCH_HOME="$PWD/weights/torch"` to use
  the included VGG16 cache offline. This requirement is now in both READMEs.
- The standalone source smoke used the host's Lightning 2.2.5 rather than the
  image's Lightning 1.9.5. It passed, but the SIF remains the authoritative
  reproducible environment and produced a different compressed-output hash.
- Fresh host Python processes took approximately five minutes to import the
  PyTorch/Lightning stack during this audit. This was environment startup
  overhead; once loaded, the source inference reported 47.64 seconds end to end.
- Four image-source files required privacy/portability redaction. The changes
  affect help examples, training-only manifest paths, an unused plotting helper
  default, and an unused debug profile only; exact SIF execution remains the
  parity reference.
- The SIF smoke confirms execution and geometric integrity, not super-resolution
  accuracy or biological validity.

## Template reuse or promotion decision

No canonical template was reused, updated, or created. This work is a
repository-specific provenance audit and versioned runtime snapshot; promoting it
as a generic template would encode RAVEN-specific model, checkpoint, and image
assumptions.

## Archive status

The sanitized archive copy could not be created. The configured canonical path
`/home/walterag/links/projects/def-zeighami/walterag/dict/session_logs/` is
unavailable because `/home/walterag` is not mounted on this host. The project
copy is retained under `docs/sessions/`; this omission is reported explicitly
rather than silently skipped.
