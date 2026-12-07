"""Rule-based deviation detectors (README §10.10.1), parameters in configs/deviation_rules.yaml.

Each detector maps one run's step sequence to a boolean per step: True from the first step where the rule is met
(onset) onward. Only steps <= k are used for the value at step k, so the flags are causal.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]  # repo root (src/caramel/deviation.py)


def load_rules(path: Path = ROOT / "configs/deviation_rules.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def loop_hits(args_hash, n: int, w: int) -> np.ndarray:
    """True at step k if some args_hash occurs >= n times among steps k-w+1..k."""
    out = np.zeros(len(args_hash), bool)
    win: deque = deque()
    counts: dict = {}
    for i, h in enumerate(args_hash):
        win.append(h)
        if h is not None:
            counts[h] = counts.get(h, 0) + 1
        if len(win) > w:
            old = win.popleft()
            if old is not None:
                counts[old] -= 1
        out[i] = h is not None and counts[h] >= n
    return out


def streak_hits(flag, n: int) -> np.ndarray:
    """True at step k if flag holds on n consecutive steps ending at k."""
    out = np.zeros(len(flag), bool)
    run = 0
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        out[i] = run >= n
    return out


def onset(hits: np.ndarray) -> int | None:
    """1-based step of the first hit, None if never."""
    idx = np.flatnonzero(hits)
    return int(idx[0]) + 1 if len(idx) else None


def detect_run(args_hash, obs_status, is_write, rules: dict) -> dict[str, np.ndarray]:
    """Per-step 'seen so far' flags for one run (steps in order)."""
    hits = {
        "loop": loop_hits(list(args_hash), rules["loop"]["n"], rules["loop"]["w"]),
        "error_streak": streak_hits([s == "error" for s in obs_status], rules["error_streak"]["n"]),
        "no_progress": streak_hits([not bool(x) for x in is_write], rules["no_progress"]["n"]),
    }
    return {k: np.maximum.accumulate(v) if len(v) else v for k, v in hits.items()}
