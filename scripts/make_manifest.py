"""Write data/MANIFEST.sha256 (SHA-256 of every file in data/processed and data/reference) and check the
five main files against the prefixes recorded on 14 November 2026 (task 00).

Usage: python scripts/make_manifest.py [--check-only]
"""
from __future__ import annotations

import argparse
import sys

from caramel import paths
from caramel.manifest import compute_manifest, read_manifest, write_manifest

EXPECTED_PREFIX = {
    "data/processed/runs.parquet": "8ff61d41bbadbbfb",
    "data/processed/steps.parquet": "6839874ef9d6425d",
    "data/processed/splits.parquet": "75f3e83d0e5e58bc",
    "data/processed/tasks.parquet": "a841c0e9c4603ad2",
    "data/processed/prices.csv": "75ac496c087b3541",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="compare existing manifest, do not rewrite")
    args = ap.parse_args()

    entries = read_manifest() if args.check_only else compute_manifest()
    ok = True
    for rel, pref in EXPECTED_PREFIX.items():
        got = entries.get(rel, "")
        match = got.startswith(pref)
        ok &= match
        print(f"{'OK ' if match else 'BAD'} {rel}: {got[:16]} (expected {pref})")
    if not ok:
        print("Checksum mismatch: stop and report. Manifest not written.", file=sys.stderr)
        return 1
    if not args.check_only:
        write_manifest(entries)
        print(f"Wrote {paths.MANIFEST.relative_to(paths.ROOT).as_posix()} ({len(entries)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
