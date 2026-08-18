#!/usr/bin/env python3
"""Portable launcher for RAVEN autoencoder training.

The historical code used ``--resume`` for weights-only initialization.  This
wrapper names that behavior ``--init-checkpoint`` and exposes a distinct
``--resume-checkpoint`` mode for restoring Lightning training state.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / (
    "raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_"
    "lrgtod0.5_3dlpips_AEv5_gan_finetune.yaml"
)


def bundle_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def referenced_manifests(config_path: Path) -> list[Path]:
    manifests: list[Path] = []
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().lstrip("-").strip()
        if stripped.endswith(".txt") and not stripped.startswith("#"):
            manifests.append(bundle_path(stripped))
    return manifests


def checkpoint_summary(path: Path) -> dict[str, object]:
    result: dict[str, object] = {"path": str(path), "exists": path.is_file()}
    if path.is_file():
        result["bytes"] = path.stat().st_size
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train or continue the RAVEN 3D autoencoder")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG.relative_to(ROOT)))
    checkpoint = ap.add_mutually_exclusive_group()
    checkpoint.add_argument(
        "--init-checkpoint",
        help="load model weights into a fresh run (historical fine-tune behavior)",
    )
    checkpoint.add_argument(
        "--resume-checkpoint",
        help="restore model, optimizer, epoch, and global-step state",
    )
    ap.add_argument("--name", default="", help="optional name for the timestamped run")
    ap.add_argument("--accelerator", default="gpu", choices=("gpu", "cpu", "auto"))
    ap.add_argument("--devices", default="-1")
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="validate and print without training")
    return ap


def main() -> int:
    args = parser().parse_args()
    config = bundle_path(args.config).resolve()
    if not config.is_file():
        raise SystemExit(f"Configuration does not exist: {config}")
    if ROOT not in config.parents:
        raise SystemExit("Configuration must be inside the RAVEN bundle")

    init_ckpt = bundle_path(args.init_checkpoint).resolve() if args.init_checkpoint else None
    resume_ckpt = bundle_path(args.resume_checkpoint).resolve() if args.resume_checkpoint else None
    selected_ckpt = init_ckpt or resume_ckpt
    if selected_ckpt and not selected_ckpt.is_file():
        raise SystemExit(f"Checkpoint does not exist: {selected_ckpt}")

    manifests = referenced_manifests(config)
    manifest_status = []
    for manifest in manifests:
        exists = manifest.is_file()
        lines = 0
        if exists:
            lines = sum(1 for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip())
        manifest_status.append({"path": str(manifest), "exists": exists, "entries": lines})

    command = [
        sys.executable,
        str(ROOT / "train.py"),
        "--base",
        str(config),
        "--train",
        "True",
        "--no-test",
        "True",
        "--seed",
        str(args.seed),
    ]
    if args.name:
        command.extend(("--name", args.name))
    if init_ckpt:
        command.extend(("--resume", str(init_ckpt)))
    if resume_ckpt:
        command.extend(("--resume-training-state", str(resume_ckpt)))
    command.extend(
        (
            f"lightning.trainer.accelerator={args.accelerator}",
            f"lightning.trainer.devices={args.devices}",
            f"lightning.trainer.precision={args.precision}",
        )
    )
    command.extend(args.set)

    report = {
        "bundle_root": str(ROOT),
        "config": str(config),
        "mode": "stateful-resume" if resume_ckpt else "weights-init" if init_ckpt else "fresh",
        "checkpoint": checkpoint_summary(selected_ckpt) if selected_ckpt else None,
        "manifests": manifest_status,
        "command": command,
    }
    print(json.dumps(report, indent=2))

    if args.dry_run:
        return 0
    empty = [item["path"] for item in manifest_status if not item["exists"] or not item["entries"]]
    if empty:
        raise SystemExit(
            "Training data manifests are absent or empty. Generate HDF5 data and run "
            f"data_generation/build_manifests.py first: {empty}"
        )

    environment = os.environ.copy()
    environment["TORCH_HOME"] = str(ROOT / "weights" / "torch")
    environment.setdefault("PYTHONPATH", str(ROOT))
    return subprocess.call(command, cwd=ROOT, env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
