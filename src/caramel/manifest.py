"""SHA-256 manifest for data/processed and data/reference (read-only data, CLAUDE.md)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import paths

MANIFEST_DIRS = (paths.PROCESSED, paths.REFERENCE)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def iter_data_files() -> list[Path]:
    files = []
    for d in MANIFEST_DIRS:
        files += [p for p in d.rglob("*") if p.is_file()]
    return sorted(files, key=lambda p: p.relative_to(paths.ROOT).as_posix())


def compute_manifest() -> dict[str, str]:
    """{posix path relative to repo root: sha256}."""
    return {p.relative_to(paths.ROOT).as_posix(): sha256_file(p) for p in iter_data_files()}


def write_manifest(entries: dict[str, str], path: Path = paths.MANIFEST) -> None:
    lines = [f"{h}  {rel}\n" for rel, h in sorted(entries.items())]
    path.write_text("".join(lines), encoding="utf8", newline="\n")


def read_manifest(path: Path = paths.MANIFEST) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            out[rel] = h
    return out


def manifest_digest(path: Path = paths.MANIFEST) -> str:
    """Checksum of the manifest file itself (recorded in results manifest.json)."""
    return sha256_file(path)


def verify_files(rel_paths: list[str] | None = None, path: Path = paths.MANIFEST) -> None:
    """Raise if any listed file (default: all in manifest) differs from the manifest or is missing/extra."""
    expected = read_manifest(path)
    if rel_paths is None:
        actual_files = {p.relative_to(paths.ROOT).as_posix() for p in iter_data_files()}
        extra = actual_files - set(expected)
        if extra:
            raise RuntimeError(f"Files not in manifest: {sorted(extra)}")
        rel_paths = list(expected)
    bad = []
    for rel in rel_paths:
        p = paths.ROOT / rel
        if rel not in expected or not p.exists() or sha256_file(p) != expected[rel]:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Data checksum mismatch (stop and report): {bad}")
