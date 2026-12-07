"""Metrics (evaluation-protocol.md, EK14, EK16).

`outcomes`: one row per (test run, config), from rules.run_outcomes plus columns `label` (y), `agent_id`,
`instance_id`. Only runs usable for the Success Head are evaluated (EK4); callers filter and report the count.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

from . import SEED
from .calibration import weighted_threshold
from .rules import Rule, critical_values, run_outcomes, stop_steps


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def savings(o: pd.DataFrame, unit: str = "tok") -> float:
    """1 - Σ cost / Σ U over the runs in `o` (unit tok | usd | usd_nocache)."""
    return float(1.0 - o[f"cost_{unit}"].sum() / o[f"U_{unit}"].sum())


def step_savings(o: pd.DataFrame) -> float:
    return float(1.0 - o["steps_used"].sum() / o["T"].sum())


def summarize(o: pd.DataFrame) -> dict:
    """Recall (+CP), savings (token / step / USD), failure precision, coverage for one set of outcomes."""
    y = o["label"].astype(int).to_numpy()
    st = o["stopped"].to_numpy(bool)
    n_succ = int(y.sum())
    kept = int((y.astype(bool) & ~st).sum())
    lo, hi = clopper_pearson(kept, n_succ)
    out = {
        "recall": kept / n_succ if n_succ else np.nan, "recall_ci_low": lo, "recall_ci_high": hi,
        "savings_tok": savings(o, "tok"),
        "savings_step": step_savings(o),
        "failure_precision": float((st & (y == 0)).sum() / st.sum()) if st.sum() else np.nan,
        "coverage_fail": float((st & (y == 0)).sum() / (y == 0).sum()) if (y == 0).sum() else np.nan,
        "coverage_all": float(st.mean()),
        "n_runs": int(len(o)), "n_success": n_succ,
    }
    for unit in ("usd", "usd_nocache"):
        if f"U_{unit}" in o.columns:
            out[f"savings_{unit}"] = savings(o, unit)
    return out


# --- sweeps on test (diagnostics) ---------------------------------------------------------------------------------

def _theta_grid(crit: np.ndarray, n: int = 400) -> np.ndarray:
    finite = crit[np.isfinite(crit)]
    if finite.size == 0:
        return np.array([0.0])
    qs = np.unique(np.quantile(finite, np.linspace(0, 1, n)))
    return qs


def sweep(test: pd.DataFrame, rule: Rule, k_min: int, n: int = 400) -> pd.DataFrame:
    """(theta, recall, savings_tok) on test rows (usable runs only) for one common theta across folds.

    Thetas are just above/below the quantiles of the test critical values so every curve point is attained.
    """
    s = rule.score(test)
    crit = critical_values(test, rule, k_min, score=s).to_numpy()
    grid = _theta_grid(crit, n)
    grid = np.nextafter(grid, np.inf) if rule.op == "lt" else grid  # lt: s < theta stops runs with crit == q
    labels = test.groupby("run_id", sort=False)["label"].first()
    rows = []
    for th in np.r_[grid, np.inf if rule.op == "ge" else -np.inf]:  # last point: never stop
        st = stop_steps(test, rule, th, k_min, score=s)
        o = run_outcomes(test, st, cost_cols=("c_tok",)).join(labels)
        y = o["label"].astype(bool).to_numpy()
        rows.append({"theta": th, "recall": float((y & ~o["stopped"].to_numpy()).sum() / y.sum()),
                     "savings_tok": savings(o, "tok")})
    return pd.DataFrame(rows)


def ausc(curve: pd.DataFrame, lo: float = 0.80, hi: float = 1.00) -> float:
    """Area under (recall, savings) for recall in [lo, hi], divided by (hi - lo). Savings interpolated linearly
    in recall; for each recall the best savings among curve points is used (upper envelope)."""
    c = curve.groupby("recall")["savings_tok"].max().sort_index()
    r, s = c.index.to_numpy(), c.to_numpy()
    # upper envelope: best savings achievable at recall >= r
    s = np.maximum.accumulate(s[::-1])[::-1]
    grid = np.linspace(lo, hi, 201)
    vals = np.interp(grid, r, s, left=np.nan, right=s[-1])
    if np.isnan(vals).any():  # curve does not reach down to `lo`: use the most aggressive point
        vals = np.where(np.isnan(vals), s[0], vals)
    return float(np.trapezoid(vals, grid) / (hi - lo))


def matched_recall(test: pd.DataFrame, rule: Rule, rho: float, k_min: int) -> dict:
    """Diagnostic, not deployable: theta chosen on test (unweighted) so test recall >= rho, most aggressive."""
    succ = test[test["label"] == 1]
    s = rule.score(succ)
    crit = critical_values(succ, rule, k_min, score=s).to_numpy()
    th = weighted_threshold(crit, np.ones_like(crit), rho, rule.op)
    st = stop_steps(test, rule, th, k_min)
    o = run_outcomes(test, st, cost_cols=("c_tok",)).join(test.groupby("run_id", sort=False)["label"].first())
    y = o["label"].astype(bool).to_numpy()
    return {"theta": th, "recall": float((y & ~o["stopped"].to_numpy()).sum() / y.sum()),
            "savings_tok": savings(o, "tok")}


def auroc_at_q(test: pd.DataFrame, col: str, q: float) -> float:
    """AUROC of `col` at step k = ceil(q · T_i), one row per run."""
    k = np.ceil(q * test["T"].to_numpy()).astype(int)
    rows = test[test["step"].to_numpy() == np.maximum(k, 1)]
    y = rows["label"].astype(int)
    if y.nunique() < 2:
        return np.nan
    return float(roc_auc_score(y, rows[col]))


def auroc_all_steps(test: pd.DataFrame, col: str) -> float:
    """Row-level AUROC over all steps, each run weighted equally (sanity check)."""
    y = test["label"].astype(int)
    if y.nunique() < 2:
        return np.nan
    w = 1.0 / test["run_id"].map(test["run_id"].value_counts())
    return float(roc_auc_score(y, test[col], sample_weight=w))


# --- paired bootstrap ---------------------------------------------------------------------------------------------

def paired_bootstrap(outcomes: pd.DataFrame, pairs: list[tuple[str, str]], configs: list[str] | None = None,
                     n_boot: int = 1000, seed: int = SEED, unit: str = "tok") -> pd.DataFrame:
    """Cluster bootstrap over instance_id (all runs of a sampled task come along), same resample for every config.

    outcomes needs columns config, run_id, instance_id, cost_<unit>, U_<unit>. Returns rows
    (name, value, ci_low, ci_high) for each config's savings and each pair difference (pp = fraction × 100 later).
    """
    configs = configs or sorted(outcomes["config"].unique())
    piv_cost = outcomes.pivot_table(index="instance_id", columns="config", values=f"cost_{unit}", aggfunc="sum")
    U = outcomes[outcomes["config"] == configs[0]].groupby("instance_id")[f"U_{unit}"].sum()
    piv_cost = piv_cost.reindex(U.index)
    rng = np.random.default_rng(seed)
    n = len(U)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype("float64")  # (B, n_inst)
    Ub = counts @ U.to_numpy()
    sav = {c: 1.0 - (counts @ piv_cost[c].to_numpy()) / Ub for c in configs if c in piv_cost}
    point = {c: 1.0 - piv_cost[c].sum() / U.sum() for c in sav}
    rows = []
    for c in sav:
        lo, hi = np.percentile(sav[c], [2.5, 97.5])
        rows.append({"name": c, "value": point[c], "ci_low": lo, "ci_high": hi})
    for x, z in pairs:
        if x in sav and z in sav:
            d = sav[x] - sav[z]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"name": f"{x}-{z}", "value": point[x] - point[z], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
