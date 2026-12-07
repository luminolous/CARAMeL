"""Prefix helpers (docs/feature_contract.md). Disalin dari repo D0 (src/prefix.py)."""
from __future__ import annotations

import pandas as pd


def trim_after_final_submit(steps: pd.DataFrame) -> pd.DataFrame:
    """Drop steps after the run's last submit (`after_final_submit`); they never enter a feature prefix."""
    return steps[~steps["after_final_submit"].astype(bool)]


def prefix(steps: pd.DataFrame, k: int) -> pd.DataFrame:
    """Steps 1..k of each run (rows ordered by step), after trimming post-submit steps."""
    s = trim_after_final_submit(steps)
    return s[s["step"] <= k]
