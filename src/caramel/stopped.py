"""X4 (task 07, EK19): objective per-run measures from the logs, on the full trajectory and on the prefix up to a stop.

All measures read steps.parquet (without `after_final_submit` steps) and runs.parquet; nothing is annotated. They
describe runs after the fact and are not model features. Deviation flags come from deviation.py and are heuristics
without measured precision (EK19).

Per-step inputs (one run, steps in order): args_hash, obs_status, is_write, action_category, test_result,
n_format_errors_before, c_tok.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .deviation import detect_run, onset

STEP_COLS = ["run_id", "step", "args_hash", "obs_status", "is_write", "action_category", "test_result",
             "n_format_errors_before", "c_tok"]
CATS = ("loop", "error_streak", "no_progress")
# measures available on the full run and on a prefix (suffix _full / _pre)
PREFIX_MEASURES = ["rep_frac", "max_err_streak", "steps_since_edit", "n_edits", "ran_test", "last_test_pass",
                   "n_format_errors", "err_frac"]


def repeated(args_hash) -> np.ndarray:
    """True at step i if args_hash[i] is not None and occurred at an earlier step of the run."""
    seen, out = set(), np.zeros(len(args_hash), bool)
    for i, h in enumerate(args_hash):
        if h is None:
            continue
        out[i] = h in seen
        seen.add(h)
    return out


def longest_streak(flag) -> int:
    best = run = 0
    for f in flag:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def prefix_measures(args_hash, obs_status, is_write, category, test_result, n_fe_before) -> dict:
    """Measures over the given steps (a whole run or its prefix 1..k)."""
    n = len(obs_status)
    if n == 0:
        return {m: np.nan for m in PREFIX_MEASURES}
    err = np.asarray([s == "error" for s in obs_status])
    wr = np.flatnonzero(np.asarray(is_write, bool))
    tests = [r for c, r in zip(category, test_result) if c == "test"]
    last = next((r for r in reversed(tests) if r is not None and not (isinstance(r, float) and np.isnan(r))), None)
    return {
        "rep_frac": float(repeated(args_hash).mean()),
        "max_err_streak": float(longest_streak(err)),
        "steps_since_edit": float(n - 1 - wr[-1]) if len(wr) else float(n),
        "n_edits": float(len(wr)),
        "ran_test": float(len(tests) > 0),
        "last_test_pass": np.nan if last is None else float(last == "pass"),
        "n_format_errors": float(np.nansum(np.asarray(n_fe_before, dtype="float64"))),
        "err_frac": float(err.mean()),
    }


def run_measures(steps: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Full-run measures and deviation flags/onsets, one row per run. `steps` sorted by (run_id, step)."""
    rows = []
    for rid, x in steps.groupby("run_id", sort=False):
        ah = x["args_hash"].astype(object).where(x["args_hash"].notna(), None).to_numpy()
        st, wr = x["obs_status"].to_numpy(), x["is_write"].astype(bool).to_numpy()
        row = {"run_id": rid}
        m = prefix_measures(ah, st, wr, x["action_category"].to_numpy(), x["test_result"].to_numpy(),
                            x["n_format_errors_before"].to_numpy())
        row.update({f"{k}_full": v for k, v in m.items()})
        flags = detect_run(ah, st, wr, rules)
        for c in CATS:
            o = onset(flags[c])
            row[f"onset_{c}"] = np.nan if o is None else float(x["step"].iloc[o - 1])
        rows.append(row)
    return pd.DataFrame(rows)


def stop_measures(steps: pd.DataFrame, stops: pd.Series) -> pd.DataFrame:
    """Prefix measures up to the stop step for stopped runs. `stops`: run_id -> stop step (no NaN)."""
    rows = []
    g = steps.groupby("run_id", sort=False)
    for rid, k in stops.items():
        x = g.get_group(rid)
        x = x[x["step"] <= k]
        ah = x["args_hash"].astype(object).where(x["args_hash"].notna(), None).to_numpy()
        m = prefix_measures(ah, x["obs_status"].to_numpy(), x["is_write"].astype(bool).to_numpy(),
                            x["action_category"].to_numpy(), x["test_result"].to_numpy(),
                            x["n_format_errors_before"].to_numpy())
        rows.append({"run_id": rid, **{f"{k_}_pre": v for k_, v in m.items()}})
    return pd.DataFrame(rows, columns=["run_id"] + [f"{m}_pre" for m in PREFIX_MEASURES])


def rank_biserial(x, y) -> tuple[float, float]:
    """Mann-Whitney two-sided p and rank-biserial r = P(X > Y) - P(X < Y) (positive: x tends larger)."""
    from scipy.stats import mannwhitneyu
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    if np.unique(np.r_[x, y]).size == 1:
        return 1.0, 0.0
    res = mannwhitneyu(x, y, alternative="two-sided")
    return float(res.pvalue), float(2 * res.statistic / (len(x) * len(y)) - 1)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out
