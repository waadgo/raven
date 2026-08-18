# v18 inference support modules

This directory contains the sanitized support modules that accompanied the
v18 entry point in the audited RAVEN v1.3 Apptainer image.  `inference.py`
adds this directory to `sys.path` before importing its model, data-loader, and
utility modules.  This ordering is essential: the historical root training
tree does not contain the newer `AutoencoderKL3DMRI` implementation.

Run `python inference.py --help` from the repository root rather than invoking
files in this directory directly.  The full image-source provenance, including
the original and privacy-sanitized checksum manifests, remains under
`inference/raven_v1_3/`.
