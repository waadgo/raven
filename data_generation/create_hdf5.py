#!/usr/bin/env python3
"""Create RAVEN-compatible 3D HDF5 patch datasets from NIfTI volumes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import nibabel as nib
import numpy as np


SCHEMA = (
    "orig_dataset_imgs",
    "orig_zooms_x",
    "orig_zooms_y",
    "orig_zooms_z",
    "subject",
)


def starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    values = list(range(0, length - patch + 1, stride))
    final = length - patch
    if values[-1] != final:
        values.append(final)
    return values


def foreground_bbox(mask: np.ndarray) -> tuple[slice, slice, slice]:
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        return tuple(slice(0, size) for size in mask.shape)  # type: ignore[return-value]
    low = coordinates.min(axis=0)
    high = coordinates.max(axis=0) + 1
    return tuple(slice(int(low[i]), int(high[i])) for i in range(3))  # type: ignore[return-value]


def pad_to_patch(volume: np.ndarray, mask: np.ndarray, patch: tuple[int, int, int]):
    padding = []
    for size, wanted in zip(volume.shape, patch):
        missing = max(0, wanted - size)
        before = missing // 2
        padding.append((before, missing - before))
    return (
        np.pad(volume, padding, mode="constant", constant_values=0),
        np.pad(mask, padding, mode="constant", constant_values=False),
    )


def iter_patches(volume: np.ndarray, mask: np.ndarray, patch: tuple[int, int, int],
                 stride: tuple[int, int, int], threshold: float):
    xs, ys, zs = (starts(volume.shape[i], patch[i], stride[i]) for i in range(3))
    for x in xs:
        for y in ys:
            for z in zs:
                section = (slice(x, x + patch[0]), slice(y, y + patch[1]), slice(z, z + patch[2]))
                patch_mask = mask[section]
                if float(patch_mask.mean()) > threshold:
                    yield volume[section]


def input_paths(csv_path: Path) -> list[Path]:
    paths: list[Path] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or not row[0].strip():
                continue
            value = row[0].strip()
            if value.lower() in {"path", "file", "filename", "image", "nifti"}:
                continue
            paths.append(Path(value).expanduser())
    return paths


def create_empty(handle: h5py.File, patch: tuple[int, int, int], compression: str):
    chunks = (1, *patch)
    handle.create_dataset(
        "orig_dataset_imgs",
        shape=(0, *patch),
        maxshape=(None, *patch),
        chunks=chunks,
        dtype=np.uint8,
        compression=compression,
    )
    for name in ("orig_zooms_x", "orig_zooms_y", "orig_zooms_z"):
        handle.create_dataset(name, shape=(0,), maxshape=(None,), chunks=True, dtype=np.float32,
                              compression=compression)
    handle.create_dataset(
        "subject",
        shape=(0,),
        maxshape=(None,),
        chunks=True,
        dtype=h5py.string_dtype(encoding="utf-8"),
        compression=compression,
    )


def append_record(handle: h5py.File, patch_data: np.ndarray,
                  zooms: tuple[float, float, float], subject: str):
    index = handle["orig_dataset_imgs"].shape[0]
    for name in SCHEMA:
        dataset = handle[name]
        dataset.resize((index + 1, *dataset.shape[1:]))
    handle["orig_dataset_imgs"][index] = patch_data
    handle["orig_zooms_x"][index] = zooms[0]
    handle["orig_zooms_y"][index] = zooms[1]
    handle["orig_zooms_z"][index] = zooms[2]
    handle["subject"][index] = subject


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-csv", required=True, type=Path, help="CSV whose first column contains NIfTI paths")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--patch-size", nargs=3, type=int, default=(192, 192, 32), metavar=("X", "Y", "Z"))
    ap.add_argument("--stride", nargs=3, type=int, default=(192, 192, 32), metavar=("X", "Y", "Z"))
    ap.add_argument("--intensity-threshold", type=float, default=15.0)
    ap.add_argument("--foreground-threshold", type=float, default=0.4)
    ap.add_argument("--compression", default="gzip", choices=("gzip", "lzf"))
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--failures", type=Path)
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main() -> int:
    args = parser().parse_args()
    np.random.seed(args.seed)
    source_csv = args.input_csv.expanduser().resolve()
    output = args.output.expanduser().resolve()
    failures_path = (args.failures or output.with_suffix(".failures.csv")).expanduser().resolve()
    patch = tuple(args.patch_size)
    stride = tuple(args.stride)
    if any(value <= 0 for value in (*patch, *stride)):
        raise SystemExit("Patch and stride dimensions must be positive")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {output}; pass --overwrite explicitly")
    if not source_csv.is_file():
        raise SystemExit(f"Input CSV does not exist: {source_csv}")
    output.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, str]] = []
    volumes = input_paths(source_csv)
    patch_count = 0
    with h5py.File(output, "w") as handle:
        create_empty(handle, patch, args.compression)
        handle.attrs["raven_schema_version"] = "1"
        handle.attrs["patch_size"] = patch
        handle.attrs["stride"] = stride
        handle.attrs["intensity_threshold"] = args.intensity_threshold
        handle.attrs["foreground_threshold"] = args.foreground_threshold
        handle.attrs["seed"] = args.seed
        for path in volumes:
            try:
                if not path.is_file():
                    raise FileNotFoundError(path)
                image = nib.as_closest_canonical(nib.load(str(path)))
                data = np.asarray(image.get_fdata(), dtype=np.float32)
                if data.ndim != 3:
                    raise ValueError(f"expected a 3D image, found shape {data.shape}")
                finite = np.isfinite(data)
                if not finite.all():
                    data = np.where(finite, data, 0.0)
                data = np.clip(data, 0.0, 255.0).astype(np.uint8)
                mask = data > args.intensity_threshold
                box = foreground_bbox(mask)
                data, mask = data[box], mask[box]
                data, mask = pad_to_patch(data, mask, patch)
                zooms = tuple(float(value) for value in image.header.get_zooms()[:3])
                found = 0
                for item in iter_patches(data, mask, patch, stride, args.foreground_threshold):
                    append_record(handle, item, zooms, path.name)
                    patch_count += 1
                    found += 1
                if not found:
                    failures.append((str(path), "no patch exceeded foreground threshold"))
            except Exception as exc:  # retain a complete failure ledger
                failures.append((str(path), f"{type(exc).__name__}: {exc}"))
        handle.flush()

    with failures_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "error"))
        writer.writerows(failures)
    receipt = {
        "output": str(output),
        "input_volumes": len(volumes),
        "patches": patch_count,
        "failures": len(failures),
        "failure_csv": str(failures_path),
        "schema": list(SCHEMA),
        "patch_size": patch,
    }
    print(json.dumps(receipt, indent=2))
    return 0 if patch_count else 1


if __name__ == "__main__":
    sys.exit(main())
