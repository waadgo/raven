#!/usr/bin/env python3
"""Validate a portable RAVEN source release and its optional Zenodo payload.

The default check deliberately accepts a clean GitHub clone with no checkpoints,
experiment logs, downloaded VGG16 cache, or generated HDF5 datasets.  Add
``--verify-checkpoints`` after extracting the Zenodo archive to prove every
selected checkpoint's SHA-256 digest.  Add ``--verify-experiment-archive`` only
when the private historical log archive is intentionally present.

Examples
--------
python tests/validate_bundle.py .
python tests/validate_bundle.py . --verify-checkpoints
python tests/validate_bundle.py . --verify-experiment-archive --allow-hdf5
"""

from __future__ import annotations

# `argparse` supplies a documented command-line interface for this standalone
# validation script.  `hashlib` provides streaming integrity digests without
# reading large checkpoint files into RAM.  `subprocess` runs entry-point help
# in independent Python processes so training and inference module trees cannot
# contaminate one another through Python's module cache.
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


# These paths are source-release requirements.  Checkpoint binaries, logs,
# generated HDF5 data, and the torchvision cache are intentionally absent here.
REQUIRED_PATHS = (
    "README.md",
    ".gitignore",
    "train.py",
    "train_launcher.py",
    "inference.py",
    "inference_runtime/taming/models/mri_autoencoders.py",
    "inference_runtime/data_loader/load_neuroimaging_data_final.py",
    "inference_runtime/utils_v2.py",
    "configs/raven.yaml",
    "configs/README.md",
    "configs/legacy",
    "checkpoints/README.md",
    "checkpoints/checkpoint_manifest.json",
    "checkpoints/checkpoints.sha256",
    "data_generation/create_hdf5.py",
    "data_generation/build_manifests.py",
    "provenance/selected_runs.csv",
    "requirements-raven.txt",
    "inference/raven_v1_3/README.md",
    "inference/raven_v1_3/SOURCE_SHA256SUMS",
)

# The private experiment archive is optional in a GitHub release.  Its expected
# values are retained only for an explicit archive-integrity audit.
EXPECTED_LOGS = {
    "2025-06-18T01-31-51_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune": (28, 26, 16948537937),
    "2025-06-17T15-07-23_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_test_afterwarmup": (3, 1, 651744870),
    "2025-05-28T12-30-22_raven_f2_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_v2": (15, 13, 8547311947),
    "2025-05-31T12-47-50_raven_f2_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5": (20, 18, 11732089071),
    "2025-05-31T12-47-50_raven_f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5": (20, 18, 11734475893),
    "2025-05-31T12-48-11_raven_f4_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5": (33, 31, 21028703166),
    "2025-05-31T12-52-22_raven_f2_nfg32_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5": (24, 22, 6788930310),
    "2025-06-16T14-59-55_raven_f2_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5": (7, 5, 3258122677),
}


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 hex digest for one regular file.

    The fixed one-megabyte block bounds memory use while hashing multi-gigabyte
    checkpoints.  `path` must already have been checked as a regular file by
    the caller so a missing archive artifact gives a clear validation error.
    """

    # `hashlib.sha256()` creates an empty digest object updated below.
    digest = hashlib.sha256()

    # Binary read mode preserves the exact stored bytes used for the checksum.
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)

    # `hexdigest` renders the final 32-byte hash as portable lowercase text.
    return digest.hexdigest()


def load_json(path: Path, errors: list[str]) -> dict:
    """Load a JSON object, append a human-readable error, and return `{}` on failure."""

    try:
        loaded_value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Cannot read JSON {path}: {exc}")
        return {}
    if not isinstance(loaded_value, dict):
        errors.append(f"JSON root must be an object: {path}")
        return {}
    return loaded_value


def parse_checksum_file(path: Path, errors: list[str]) -> dict[str, str]:
    """Return `{filename: sha256}` from a conventional two-column checksum file."""

    digests: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or len(fields[0]) != 64:
            errors.append(f"Malformed checksum line {line_number} in {path}")
            continue
        digest, filename = fields
        if filename in digests:
            errors.append(f"Duplicate checkpoint checksum filename: {filename}")
            continue
        digests[filename] = digest
    return digests


def verify_checkpoint_manifest(root: Path, verify_binaries: bool, errors: list[str]) -> dict:
    """Validate checkpoint metadata and optionally hash every extracted binary."""

    checkpoint_root = root / "checkpoints"
    manifest_path = checkpoint_root / "checkpoint_manifest.json"
    checksum_path = checkpoint_root / "checkpoints.sha256"
    manifest = load_json(manifest_path, errors)
    checksums = parse_checksum_file(checksum_path, errors)
    artifacts = manifest.get("artifacts", [])
    details: dict = {
        "manifest_artifact_count": len(artifacts) if isinstance(artifacts, list) else None,
        "checksum_entry_count": len(checksums),
        "binaries_verified": verify_binaries,
    }

    if manifest.get("schema_version") != 1:
        errors.append("Checkpoint manifest schema_version must be 1")
    if manifest.get("primary_inference_checkpoint") != "raven.ckpt":
        errors.append("Checkpoint manifest must name raven.ckpt as the primary inference checkpoint")
    if not isinstance(artifacts, list) or len(artifacts) != 4:
        errors.append("Checkpoint manifest must describe exactly four architecture-distinct artifacts")
        return details

    manifest_filenames: set[str] = set()
    architecture_keys: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            errors.append("Each checkpoint manifest artifact must be an object")
            continue
        filename = artifact.get("filename")
        architecture_key = artifact.get("architecture_key")
        expected_digest = artifact.get("sha256")
        expected_size = artifact.get("size_bytes")
        if not isinstance(filename, str) or not filename.endswith(".ckpt"):
            errors.append(f"Invalid checkpoint filename in manifest: {filename!r}")
            continue
        if filename in manifest_filenames:
            errors.append(f"Duplicate checkpoint manifest filename: {filename}")
        manifest_filenames.add(filename)
        if not isinstance(architecture_key, str) or architecture_key in architecture_keys:
            errors.append(f"Architecture keys must be non-empty and unique: {architecture_key!r}")
        architecture_keys.add(architecture_key)
        if checksums.get(filename) != expected_digest:
            errors.append(f"Manifest/checksum digest mismatch for {filename}")
        if not isinstance(expected_size, int) or expected_size <= 0:
            errors.append(f"Invalid checkpoint byte count for {filename}")
        if verify_binaries:
            artifact_path = checkpoint_root / filename
            if not artifact_path.is_file():
                errors.append(f"Missing extracted checkpoint: {artifact_path.relative_to(root)}")
                continue
            actual_size = artifact_path.stat().st_size
            if actual_size != expected_size:
                errors.append(f"Checkpoint size mismatch for {filename}: expected {expected_size}, found {actual_size}")
            actual_digest = sha256_file(artifact_path)
            if actual_digest != expected_digest:
                errors.append(f"Checkpoint SHA-256 mismatch for {filename}")

    if set(checksums) != manifest_filenames:
        errors.append("Checkpoint checksum filenames do not exactly match manifest artifacts")
    return details


def verify_portable_configs(root: Path, errors: list[str]) -> dict:
    """Check YAML file count, portable paths, and public training import targets."""

    config_root = root / "configs"
    training_configs = sorted(config_root.glob("raven_*.yaml"))
    details = {"training_configs": [path.name for path in training_configs]}
    if len(training_configs) != 8:
        errors.append(f"Expected eight training configs named raven_*.yaml, found {len(training_configs)}")
    for config_path in training_configs:
        config_text = config_path.read_text(encoding="utf-8")
        if "/home/walterag/" in config_text or "/data/dadmah/" in config_text:
            errors.append(f"Private absolute path remains in {config_path.relative_to(root)}")
        if "data/manifests/train.txt" not in config_text or "data/manifests/val.txt" not in config_text:
            errors.append(f"Portable manifest paths missing in {config_path.relative_to(root)}")
        if "target: train.DataModuleFromConfig3D" not in config_text:
            errors.append(f"Training data module does not use public train.py in {config_path.name}")
        if "target: train.AsegDatasetWithAugmentation3D_v2" not in config_text:
            errors.append(f"Training dataset does not use public train.py in {config_path.name}")

    inference_config = config_root / "raven.yaml"
    inference_text = inference_config.read_text(encoding="utf-8") if inference_config.is_file() else ""
    if "target: taming.models.mri_autoencoders.AutoencoderKL3DMRI" not in inference_text:
        errors.append("configs/raven.yaml is not the v18 MRI inference configuration")
    return details


def verify_entry_point_help(root: Path, errors: list[str]) -> dict:
    """Run `--help` in separate processes to test import routing without data or weights."""

    details: dict[str, dict] = {}
    commands = {
        "train": [sys.executable, "train.py", "--help"],
        "inference": [sys.executable, "inference.py", "--help"],
    }
    for entry_name, command in commands.items():
        completed = subprocess.run(command, cwd=root, text=True, capture_output=True, check=False)
        details[entry_name] = {"returncode": completed.returncode}
        if completed.returncode != 0:
            stderr_tail = completed.stderr[-1000:].replace("\n", " ")
            errors.append(f"{entry_name}.py --help failed ({completed.returncode}): {stderr_tail}")
    return details


def verify_experiment_archive(root: Path, errors: list[str]) -> dict:
    """Audit retained logs only when explicitly requested for private archive validation."""

    log_root = root / "logs"
    actual_runs = sorted(path.name for path in log_root.iterdir() if path.is_dir()) if log_root.is_dir() else []
    if actual_runs != sorted(EXPECTED_LOGS):
        errors.append(f"Log folders differ: expected {sorted(EXPECTED_LOGS)}, found {actual_runs}")
    details: dict = {"run_count": len(actual_runs), "runs": {}}
    for run_name, expected_values in EXPECTED_LOGS.items():
        run_root = log_root / run_name
        files = [path for path in run_root.rglob("*") if path.is_file()] if run_root.is_dir() else []
        checkpoints = [path for path in files if path.suffix.lower() == ".ckpt"]
        actual_values = (len(files), len(checkpoints), sum(path.stat().st_size for path in files))
        details["runs"][run_name] = {
            "file_count": actual_values[0],
            "checkpoint_count": actual_values[1],
            "bytes": actual_values[2],
        }
        if actual_values != expected_values:
            errors.append(f"{run_name}: expected {expected_values}, found {actual_values}")
    return details


def main() -> int:
    """Parse options, run requested checks, print a JSON receipt, and return shell status."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-hdf5", action="store_true", help="permit local generated HDF5 datasets")
    parser.add_argument("--runtime-imports", action="store_true", help="run root train.py and inference.py help commands")
    parser.add_argument("--verify-checkpoints", action="store_true", help="require and SHA-256 verify the Zenodo checkpoint payload")
    parser.add_argument("--verify-experiment-archive", action="store_true", help="require and audit the local historical logs archive")
    parser.add_argument("--write-receipt", action="store_true", help="write provenance/validation_receipt.json")
    args = parser.parse_args()

    root = args.bundle.resolve()
    errors: list[str] = []
    details: dict = {}
    for relative_path in REQUIRED_PATHS:
        if not (root / relative_path).exists():
            errors.append(f"Missing required path: {relative_path}")

    details["checkpoints"] = verify_checkpoint_manifest(root, args.verify_checkpoints, errors)
    details["configs"] = verify_portable_configs(root, errors)

    # Generated HDF5 data is valid for a local training workspace but is invalid
    # in a clean public source-release audit unless the caller opts in.
    hdf5_paths = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    ]
    details["hdf5_payload_count"] = len(hdf5_paths)
    if hdf5_paths and not args.allow_hdf5:
        errors.append(f"Found HDF5 payload(s); use --allow-hdf5 for a local workspace: {hdf5_paths[:10]}")

    # The relative support link must name the public Zenodo checkpoint.  It is
    # intentionally allowed to be dangling until the archive is extracted.
    runtime_checkpoint_link = root / "inference_runtime" / "checkpoints" / "raven.ckpt"
    expected_link_target = Path("../../checkpoints/raven.ckpt")
    if not runtime_checkpoint_link.is_symlink() or runtime_checkpoint_link.readlink() != expected_link_target:
        errors.append("inference_runtime checkpoint link must be ../../checkpoints/raven.ckpt")

    if args.runtime_imports:
        details["entry_points"] = verify_entry_point_help(root, errors)
    if args.verify_experiment_archive:
        details["experiment_archive"] = verify_experiment_archive(root, errors)

    receipt = {
        "status": "passed" if not errors else "failed",
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "bundle": str(root),
        "options": {
            "allow_hdf5": args.allow_hdf5,
            "runtime_imports": args.runtime_imports,
            "verify_checkpoints": args.verify_checkpoints,
            "verify_experiment_archive": args.verify_experiment_archive,
        },
        "details": details,
        "errors": errors,
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))

    if args.write_receipt:
        receipt_path = root / "provenance" / "validation_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
