#!/usr/bin/env python3
"""Build relative train/validation/test HDF5 manifests for portable configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "hdf5")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data" / "manifests")
    ap.add_argument("--require-nonempty", action="store_true")
    args = ap.parse_args()
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, object] = {"data_root": str(data_root), "manifests": {}}
    missing = []
    mapping = (("train", "train.txt"), ("val", "val.txt"), ("test", "test.txt"))
    for split, filename in mapping:
        files = sorted((data_root / split).glob("*.hdf5")) if (data_root / split).is_dir() else []
        relative = []
        for path in files:
            try:
                relative.append(path.relative_to(ROOT).as_posix())
            except ValueError:
                relative.append(str(path))
        destination = output_dir / filename
        destination.write_text("".join(f"{item}\n" for item in relative), encoding="utf-8")
        receipt["manifests"][split] = {"path": str(destination), "files": len(relative)}
        if not relative:
            missing.append(split)
    print(json.dumps(receipt, indent=2))
    return 1 if args.require_nonempty and missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
