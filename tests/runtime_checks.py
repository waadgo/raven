#!/usr/bin/env python3
"""Optional expensive checkpoint and synthetic I/O checks for bundle release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile


CHECKPOINTS = (
    "logs/2025-06-18T01-31-51_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune/checkpoints/epoch=000022-step=248423-val_rec_loss=0.1845.ckpt",
    "logs/2025-06-18T01-31-51_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune/checkpoints/last.ckpt",
    "logs/2025-06-17T15-07-23_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_test_afterwarmup/checkpoints/last.ckpt",
    "logs/2025-05-31T12-47-50_raven_f2_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5/checkpoints/epoch=000015-step=172816-val_rec_loss=0.2399.ckpt",
)


def scan_checkpoint(path: Path) -> dict:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    generator = {key: value for key, value in state.items() if not key.startswith("loss.")}
    nonfinite = sum(int((~torch.isfinite(value)).sum()) for value in generator.values()
                    if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()))
    signature = {key: list(value.shape) for key, value in generator.items() if torch.is_tensor(value)}
    return {
        "path": path.as_posix(), "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"), "generator_tensor_count": len(signature),
        "generator_nonfinite_values": nonfinite, "shape_signature": signature,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--full-forward", action="store_true",
                    help="Also instantiate the default model and run deterministic HDF5/NIfTI fixtures")
    args = ap.parse_args()
    root = args.bundle.resolve()
    scans = [scan_checkpoint(root / relative) for relative in CHECKPOINTS]
    for record, relative in zip(scans, CHECKPOINTS):
        record["path"] = relative
    errors = []
    if any(record["generator_nonfinite_values"] for record in scans):
        errors.append("Non-finite generator checkpoint values found")
    # All three V5 nfg64 checkpoints must share the generator shape signature.
    reference = scans[0]["shape_signature"]
    for record in scans[1:]:
        if record["shape_signature"] != reference:
            errors.append(f"Generator shape signature differs: {record['path']}")
    forward = {"requested": args.full_forward, "status": "not run"}
    if args.full_forward:
        import h5py
        import nibabel as nib
        import numpy as np
        import subprocess
        import sys

        with tempfile.TemporaryDirectory(prefix="raven-runtime-") as name:
            temp = Path(name)
            source = temp / "synthetic.nii.gz"
            fixture = (np.indices((32, 32, 8)).sum(axis=0) % 256).astype(np.float32) + 32.0
            affine = np.diag([1.2, 1.1, 2.4, 1.0])
            nib.save(nib.Nifti1Image(fixture, affine), source)
            csv_path = temp / "inputs.csv"
            csv_path.write_text(f"path\n{source}\n", encoding="utf-8")
            default_hdf5_path = temp / "default-fixture.hdf5"
            subprocess.run([
                sys.executable, str(root / "data_generation" / "create_hdf5.py"),
                "--input-csv", str(csv_path), "--output", str(default_hdf5_path),
                "--foreground-threshold", "0",
            ], check=True, cwd=root)
            with h5py.File(default_hdf5_path, "r") as handle:
                if handle["orig_dataset_imgs"].shape != (1, 192, 192, 32):
                    errors.append("Default HDF5 patch shape is not (1,192,192,32)")
                if not np.allclose([
                    handle["orig_zooms_x"][0], handle["orig_zooms_y"][0],
                    handle["orig_zooms_z"][0]
                ], [1.2, 1.1, 2.4]):
                    errors.append("Default HDF5 voxel sizes do not match the NIfTI fixture")
                subject = handle["subject"][0]
                if isinstance(subject, bytes):
                    subject = subject.decode("utf-8")
                if subject != source.name:
                    errors.append("Default HDF5 subject metadata does not match the fixture")
            hdf5_path = temp / "fixture.hdf5"
            subprocess.run([
                sys.executable, str(root / "data_generation" / "create_hdf5.py"),
                "--input-csv", str(csv_path), "--output", str(hdf5_path),
                "--patch-size", "32", "32", "8", "--stride", "32", "32", "8",
                "--foreground-threshold", "0",
            ], check=True, cwd=root)
            with h5py.File(hdf5_path, "r") as handle:
                expected = {"orig_dataset_imgs", "orig_zooms_x", "orig_zooms_y", "orig_zooms_z", "subject"}
                if set(handle.keys()) != expected or handle["orig_dataset_imgs"].dtype != np.uint8:
                    errors.append("Synthetic HDF5 schema/dtype validation failed")
            out_hdf5 = temp / "inference.npz"
            subprocess.run([
                sys.executable, str(root / "infer.py"), "--device", "cpu",
                "hdf5", str(hdf5_path), str(out_hdf5), "--factor", "1",
            ], check=True, cwd=root)
            out_nifti_a, out_nifti_b = temp / "out-a.nii.gz", temp / "out-b.nii.gz"
            for output in (out_nifti_a, out_nifti_b):
                subprocess.run([
                    sys.executable, str(root / "infer.py"), "--device", "cpu",
                    "nifti", str(source), str(output), "--factor", "1",
                    "--patch-size", "32", "32", "8",
                ], check=True, cwd=root)
            a, b = nib.load(out_nifti_a), nib.load(out_nifti_b)
            if a.shape != fixture.shape or not np.allclose(a.affine, affine):
                errors.append("NIfTI shape/affine was not preserved")
            if not np.array_equal(np.asarray(a.dataobj), np.asarray(b.dataobj)):
                errors.append("Deterministic NIfTI inference outputs differ")
            forward = {
                "requested": True,
                "status": "passed" if not errors else "failed",
                "default_hdf5_patch_shape": [192, 192, 32],
                "inference_fixture_patch_shape": [32, 32, 8],
            }
    # Do not embed full shape maps in the short receipt.
    public_scans = [{key: value for key, value in record.items() if key != "shape_signature"}
                    for record in scans]
    receipt = {"status": "passed" if not errors else "failed", "checkpoints": public_scans,
               "full_forward": forward, "errors": errors}
    destination = root / "provenance" / "runtime_validation_receipt.json"
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
