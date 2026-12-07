"""Repo paths (pathlib, relative to the repo root so the code runs on Windows and POSIX)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # src/caramel/paths.py -> repo root

DATA = ROOT / "data"
PROCESSED = DATA / "processed"
REFERENCE = DATA / "reference"
MANIFEST = DATA / "MANIFEST.sha256"
STEP_TEXT = PROCESSED / "step_text"

CONFIGS = ROOT / "configs"
ARTIFACTS = ROOT / "artifacts"
FEATURES = ARTIFACTS / "features"
MODELS = ARTIFACTS / "models"
RESULTS = ROOT / "results"
