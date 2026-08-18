# Portable configuration layout

`raven.yaml` is the v18 **inference-only** model configuration read by
`inference.py`.  Its model target resolves from `inference_runtime/`, which is
the source tree used by the latest audited RAVEN v1.3 image.

The eight `raven_*.yaml` files are historical **training** configuration
proxies.  Their data-module and dataset targets now use `train.*`, the public
root-level training filename.  Their train/validation manifest paths are
portable relative paths under `data/manifests/`.

The original retained runs did not save run-local YAML files.  These training
configs were matched to the best available central source configs and are
therefore useful starting points, but not byte-for-byte evidence of every
archived run.  `legacy/` is retained unchanged for historical reference.
