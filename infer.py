#!/usr/bin/env python3
"""Deterministic generator-only inference for the portable RAVEN bundle."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Iterable


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = Path(
    "configs/raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_"
    "lrgtod0.5_3dlpips_AEv5_gan_finetune.yaml"
)
DEFAULT_CHECKPOINT = Path(
    "logs/2025-06-18T01-31-51_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_"
    "l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune/checkpoints/"
    "epoch=000022-step=248423-val_rec_loss=0.1845.ckpt"
)


def bundle_path(value: Path) -> Path:
    expanded = value.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def select_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def configure_runtime(seed: int) -> None:
    os.environ.setdefault("TORCH_HOME", str(ROOT / "weights" / "torch"))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    random.seed(seed)

    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def load_generator(config_path: Path, checkpoint_path: Path, device):
    """Instantiate only the generator graph and load its tensors safely on CPU."""
    import torch
    from omegaconf import OmegaConf

    from main_hdf5 import instantiate_from_config

    config = OmegaConf.load(config_path)
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.params.ckpt_path = None
    model_config.params.lossconfig = {
        "target": "taming.modules.losses.vqperceptual.DummyLoss"
    }
    model = instantiate_from_config(model_config)
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This bundle requires a torch version supporting torch.load(weights_only=True)."
        ) from exc
    state = payload.get("state_dict", payload)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint has no tensor state dictionary: {checkpoint_path}")
    generator_state = {key: value for key, value in state.items() if not key.startswith("loss.")}
    incompatible = model.load_state_dict(generator_state, strict=False)
    bad_missing = [key for key in incompatible.missing_keys if not key.startswith("loss.")]
    bad_unexpected = [key for key in incompatible.unexpected_keys if not key.startswith("loss.")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "Generator/config mismatch: "
            f"missing={bad_missing[:20]}, unexpected={bad_unexpected[:20]}"
        )
    model.eval().requires_grad_(False).to(device)
    return model, config


def normalize_uint8(array):
    import numpy as np

    clipped = np.clip(array, 0.0, 255.0).astype(np.float32)
    return clipped / 127.5 - 1.0, {"mode": "training_uint8", "low": 0.0, "high": 255.0}


def normalize_percentile(array, low_percentile: float, high_percentile: float):
    import numpy as np

    finite = array[np.isfinite(array)]
    if not finite.size:
        raise ValueError("Input has no finite values")
    low, high = np.percentile(finite, (low_percentile, high_percentile))
    if not high > low:
        raise ValueError(f"Degenerate normalization range: {low}..{high}")
    clipped = np.clip(array, low, high).astype(np.float32)
    return (clipped - low) / (high - low) * 2.0 - 1.0, {
        "mode": "percentile", "low": float(low), "high": float(high)
    }


def denormalize(array, metadata):
    import numpy as np

    low, high = metadata["low"], metadata["high"]
    return np.clip((array + 1.0) * 0.5, 0.0, 1.0) * (high - low) + low


def degrade(array, factor: int):
    """Apply the training-style anisotropic down/up sampling along the last axis."""
    import torch
    import torch.nn.functional as functional

    if factor <= 1:
        return array
    size = tuple(int(value) for value in array.shape[-3:])
    low = (size[0], size[1], max(1, size[2] // factor))
    reduced = functional.interpolate(array, size=low, mode="trilinear", align_corners=True)
    return functional.interpolate(reduced, size=size, mode="trilinear", align_corners=True)


def reconstruct_tensor(model, tensor, sample_posterior: bool):
    import torch

    with torch.inference_mode():
        output = model(tensor, sample_posterior=sample_posterior)
    reconstruction = output[0] if isinstance(output, (tuple, list)) else output
    if not torch.isfinite(reconstruction).all():
        raise RuntimeError("Inference produced NaN or Inf values")
    return reconstruction


def read_subject(dataset, index: int) -> str:
    if dataset is None:
        return ""
    value = dataset[index]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def write_hdf5_output(path: Path, records: list[dict]) -> None:
    import h5py
    import numpy as np

    with h5py.File(path, "w") as handle:
        handle.attrs["raven_inference_version"] = "1"
        for ordinal, record in enumerate(records):
            group = handle.create_group(str(ordinal))
            for key in ("input", "reconstruction", "target"):
                group.create_dataset(key, data=record[key], compression="gzip")
            group.create_dataset("zoom", data=np.asarray(record["zoom"], dtype=np.float32))
            group.attrs["source_index"] = record["source_index"]
            group.attrs["subject"] = record["subject"]
            group.attrs["normalization"] = json.dumps(record["normalization"], sort_keys=True)


def run_hdf5(args, model, device) -> None:
    import h5py
    import numpy as np
    import torch

    source = bundle_path(args.input)
    output = args.output.expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {output}; pass --overwrite explicitly")
    output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with h5py.File(source, "r") as handle:
        required = {"orig_dataset_imgs", "orig_zooms_x", "orig_zooms_y", "orig_zooms_z"}
        missing = sorted(required.difference(handle.keys()))
        if missing:
            raise KeyError(f"Missing RAVEN datasets in {source}: {missing}")
        count = len(handle["orig_dataset_imgs"])
        indices = args.index if args.index is not None else [0]
        for index in indices:
            normalized_index = index if index >= 0 else count + index
            if not 0 <= normalized_index < count:
                raise IndexError(f"Record {index} is outside dataset length {count}")
            target = np.asarray(handle["orig_dataset_imgs"][normalized_index])
            normalized, norm_meta = normalize_uint8(target)
            target_tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
            input_tensor = degrade(target_tensor, args.factor)
            reconstruction = reconstruct_tensor(model, input_tensor, args.sample_posterior)
            records.append({
                "source_index": normalized_index,
                "subject": read_subject(handle.get("subject"), normalized_index),
                "zoom": [
                    float(handle["orig_zooms_x"][normalized_index]),
                    float(handle["orig_zooms_y"][normalized_index]),
                    float(handle["orig_zooms_z"][normalized_index]),
                ],
                "input": input_tensor[0, 0].detach().cpu().numpy().astype(np.float32),
                "reconstruction": reconstruction[0, 0].detach().cpu().numpy().astype(np.float32),
                "target": normalized.astype(np.float32),
                "normalization": norm_meta,
            })
    if output.suffix.lower() == ".npz":
        arrays = {}
        metadata = []
        for ordinal, record in enumerate(records):
            for key in ("input", "reconstruction", "target"):
                arrays[f"{key}_{ordinal}"] = record[key]
            metadata.append({key: value for key, value in record.items()
                             if key not in {"input", "reconstruction", "target"}})
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
        np.savez_compressed(output, **arrays)
    elif output.suffix.lower() in {".h5", ".hdf5"}:
        write_hdf5_output(output, records)
    else:
        raise ValueError("HDF5 inference output must end in .h5, .hdf5, or .npz")
    print(json.dumps({"input": str(source), "output": str(output), "records": len(records)}, indent=2))


def window_starts(length: int, patch: int, overlap: float) -> list[int]:
    if length <= patch:
        return [0]
    stride = max(1, int(round(patch * (1.0 - overlap))))
    values = list(range(0, length - patch + 1, stride))
    final = length - patch
    if values[-1] != final:
        values.append(final)
    return values


def gaussian_window(shape: tuple[int, int, int]):
    import numpy as np

    axes = []
    for length in shape:
        coordinate = np.linspace(-1.0, 1.0, length, dtype=np.float32)
        axes.append(np.exp(-0.5 * (coordinate / 0.5) ** 2))
    result = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return np.maximum(result / result.max(), 1e-4).astype(np.float32)


def pad_volume(volume, patch: tuple[int, int, int]):
    import numpy as np

    padding = []
    for length, wanted in zip(volume.shape, patch):
        missing = max(0, wanted - length)
        before = missing // 2
        padding.append((before, missing - before))
    mode = "reflect" if all(length > 1 for length in volume.shape) else "edge"
    return np.pad(volume, padding, mode=mode), tuple(padding)


def unpad_volume(volume, padding):
    slices = tuple(slice(before, volume.shape[axis] - after if after else None)
                   for axis, (before, after) in enumerate(padding))
    return volume[slices]


def reconstruct_sliding(model, volume, patch: tuple[int, int, int], overlap: float,
                        factor: int, device, sample_posterior: bool):
    import numpy as np
    import torch

    padded, padding = pad_volume(volume, patch)
    result = np.zeros(padded.shape, dtype=np.float32)
    divisor = np.zeros(padded.shape, dtype=np.float32)
    weight = gaussian_window(patch)
    starts = [window_starts(padded.shape[axis], patch[axis], overlap) for axis in range(3)]
    for x in starts[0]:
        for y in starts[1]:
            for z in starts[2]:
                section = (slice(x, x + patch[0]), slice(y, y + patch[1]), slice(z, z + patch[2]))
                input_tensor = torch.from_numpy(padded[section]).unsqueeze(0).unsqueeze(0).to(device)
                degraded = degrade(input_tensor, factor)
                prediction = reconstruct_tensor(model, degraded, sample_posterior)[0, 0]
                prediction_np = prediction.detach().cpu().numpy().astype(np.float32)
                result[section] += prediction_np * weight
                divisor[section] += weight
    if np.any(divisor <= 0):
        raise RuntimeError("Sliding-window blending left uncovered voxels")
    return unpad_volume(result / divisor, padding)


def model_patch_shape(config) -> tuple[int, int, int]:
    crop = tuple(int(value) for value in config.data.params.crop_size)
    if len(crop) != 3:
        raise ValueError(f"Expected three crop dimensions, got {crop}")
    # Dataset interprets YAML as (H,W,D) and returns tensors in (D,H,W).
    return crop[2], crop[0], crop[1]


def run_nifti(args, model, config, device) -> None:
    import nibabel as nib
    from nibabel.processing import resample_to_output
    import numpy as np

    source = bundle_path(args.input)
    output = args.output.expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {output}; pass --overwrite explicitly")
    image = nib.as_closest_canonical(nib.load(source))
    if args.target_spacing:
        image = resample_to_output(image, voxel_sizes=tuple(args.target_spacing), order=3)
    volume = np.asarray(image.dataobj, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {volume.shape}")
    if args.normalization == "training_uint8":
        normalized, norm_meta = normalize_uint8(volume)
    else:
        normalized, norm_meta = normalize_percentile(
            volume, args.low_percentile, args.high_percentile
        )
    reconstruction = reconstruct_sliding(
        model,
        normalized,
        tuple(args.patch_size) if args.patch_size else model_patch_shape(config),
        args.overlap,
        args.factor,
        device,
        args.sample_posterior,
    )
    restored = denormalize(reconstruction, norm_meta).astype(np.float32)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(restored, image.affine, header), output)
    print(json.dumps({
        "input": str(source),
        "output": str(output),
        "shape": list(restored.shape),
        "zooms": [float(value) for value in image.header.get_zooms()[:3]],
        "normalization": norm_meta,
        "finite": bool(np.isfinite(restored).all()),
    }, indent=2, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument(
        "--sample-posterior", action="store_true",
        help="Sample the latent posterior (off by default for deterministic inference)",
    )
    subparsers = ap.add_subparsers(dest="command", required=True)

    hdf5 = subparsers.add_parser("hdf5", help="Infer from the established RAVEN HDF5 schema")
    hdf5.add_argument("input", type=Path)
    hdf5.add_argument("output", type=Path, help="Output .h5, .hdf5, or .npz")
    hdf5.add_argument("--index", action="append", type=int, help="Record index; repeat for several")
    hdf5.add_argument("--factor", type=int, default=2, help="Anisotropic input degradation factor")
    hdf5.add_argument("--overwrite", action="store_true")

    nifti = subparsers.add_parser("nifti", help="Sliding-window inference from NIfTI")
    nifti.add_argument("input", type=Path)
    nifti.add_argument("output", type=Path)
    nifti.add_argument("--target-spacing", nargs=3, type=float, metavar=("X", "Y", "Z"))
    nifti.add_argument(
        "--patch-size", nargs=3, type=int, metavar=("D", "H", "W"),
        help="Override the config-derived tensor patch (primarily for validation)",
    )
    nifti.add_argument("--normalization", choices=("training_uint8", "percentile"),
                       default="training_uint8")
    nifti.add_argument("--low-percentile", type=float, default=0.5)
    nifti.add_argument("--high-percentile", type=float, default=99.5)
    nifti.add_argument("--overlap", type=float, default=0.5)
    nifti.add_argument("--factor", type=int, default=2)
    nifti.add_argument("--overwrite", action="store_true")
    return ap


def main() -> int:
    args = parser().parse_args()
    if getattr(args, "factor", 1) < 1:
        raise SystemExit("--factor must be at least 1")
    if args.command == "nifti" and not 0.0 <= args.overlap < 1.0:
        raise SystemExit("--overlap must be in [0, 1)")
    configure_runtime(args.seed)
    config_path, checkpoint_path = bundle_path(args.config), bundle_path(args.checkpoint)
    if not config_path.is_file():
        raise SystemExit(f"Config does not exist: {config_path}")
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint does not exist: {checkpoint_path}")
    device = select_device(args.device)
    model, config = load_generator(config_path, checkpoint_path, device)
    if args.command == "hdf5":
        run_hdf5(args, model, device)
    else:
        run_nifti(args, model, config, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
