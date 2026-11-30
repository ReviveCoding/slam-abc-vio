"""Verify local EuRoC input bytes against the published inventory before replay."""
import argparse
import hashlib
from pathlib import Path
import sys

from development.integrated import PRIMARY
from development.launch import ROOT, read_json


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 differs: {path}")


def verify(root, entries, archive_dir=None):
    errors = []
    for entry in entries:
        flight = entry["sequence"]
        files = [(root / entry["metadata"], entry["metadata_sha256"]),
                 (root / entry["local_cache_candidate"], entry["recorded_cache_sha256"])]
        if archive_dir is not None:
            files.append((archive_dir / (flight + ".zip"), entry["recorded_archive_sha256"]))
        for path, expected in files:
            try:
                verify_file(path, expected)
            except (OSError, ValueError) as exc:
                errors.append(f"{flight}: {exc}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="include all 11 inventory flights (default: the seven paired restarts)")
    parser.add_argument("--archive-dir", type=Path, help="also verify the original <sequence>.zip files in this directory")
    args = parser.parse_args(argv)
    inventory = read_json(ROOT / "development/inventory.json")["datasets"]
    by_name = {entry["sequence"]: entry for entry in inventory}
    selected = inventory if args.all else [by_name[name] for name in PRIMARY]
    errors = verify(ROOT, selected, args.archive_dir)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    kinds = "sidecars, feature caches and original archives" if args.archive_dir else "sidecars and feature caches"
    print(f"Verified {kinds} for {len(selected)} flights.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
