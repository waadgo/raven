# Zenodo checkpoint payload

This directory is the extraction destination for the separately published
`raven_checkpoints.zip` archive.  The archive must contain this directory at
its top level, so users can run `unzip -q raven_checkpoints.zip -d .` from the
repository root and obtain `checkpoints/raven.ckpt`.

Only one checkpoint is retained for each distinct generator architecture:

- `raven.ckpt`: the primary RAVEN f2, 64-channel AEv5 checkpoint used by the
  latest v1.3 inference runtime;
- `raven_f2_v3_best.ckpt`: the selected f2 64-channel AutoencoderKL3DV3
  predecessor;
- `raven_f2_v5_nfg32_best.ckpt`: the selected f2 32-channel AEv5 generator;
- `raven_f4_v5_best.ckpt`: the selected f4 AEv5 generator with its distinct
  resizing position.

`checkpoint_manifest.json` is authoritative.  It records source lineage,
architecture identity, the observed validation reconstruction loss, file size,
and SHA-256 digest.  `checkpoints.sha256` supports an independent download
integrity check.

Selection is architecture-aware.  The no-degradation, learning-rate, warm-up,
and schedule variants are deliberately not compared as interchangeable model
scores: their objectives or continuation contexts differ.  The primary f2
64-channel checkpoint is the lowest finite `val_rec_loss` retained from the
final intended GAN fine-tune and is the checkpoint shipped in the audited v1.3
image.  The numerical losses in the manifest must not be interpreted as a
cross-network benchmark.
