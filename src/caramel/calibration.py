"""Trajectory-level calibration (README §10.5, EK9, evaluation-protocol.md).

Per fold, on successful runs of role `calib`: each run has a critical value (rules.critical_values) and a weight.
The parameter is the most aggressive value whose weighted fraction of calib successes that are NOT stopped is
>= rho:
- op "ge" (stop iff theta <= crit_i; f, N): theta = smallest value with  sum w·1[crit_i < theta] >= rho · sum w
- op "lt" (stop iff theta >  crit_i; τ, -B): theta = largest value with sum w·1[crit_i >= theta] >= rho · sum w
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import Rule, critical_values


def stratified_weights(agent_ids: pd.Series) -> np.ndarray:
    """w_i = 1 / (number of successful calib runs of that agent) (EK9, main variant)."""
    return (1.0 / agent_ids.map(agent_ids.value_counts())).to_numpy(dtype="float64")


def weighted_threshold(crit, w, rho: float, op: str) -> float:
    """Most aggressive parameter keeping a weighted fraction >= rho of the runs un-stopped.

    op "ge": smallest theta with W(crit < theta) >= rho·W. Since crit < theta must hold for the covered runs, theta
             is the next float above the covering critical value v (ties: all runs with crit == v are covered).
    op "lt": largest theta with W(crit >= theta) >= rho·W, i.e. theta = the covering critical value itself.
    Runs with empty K_i carry crit = -inf (ge) / +inf (lt) and are never stopped.
    """
    crit = np.asarray(crit, dtype="float64")
    w = np.asarray(w, dtype="float64")
    if crit.size == 0:
        raise ValueError("no calibration runs")
    target = rho * w.sum()
    eps = 1e-12 * w.sum()  # float tolerance on the cumulative weight comparison
    if op == "ge":
        order = np.argsort(crit, kind="stable")
        c, cw = crit[order], np.cumsum(w[order])
        # cumulative weight of crit <= c[j], counting ties fully
        last_of_tie = np.r_[c[1:] != c[:-1], True]
        ok = np.flatnonzero(last_of_tie & (cw >= target - eps))
        v = c[ok[0]]
        return float(np.nextafter(v, np.inf))
    if op == "lt":
        order = np.argsort(-crit, kind="stable")
        c, cw = crit[order], np.cumsum(w[order])
        last_of_tie = np.r_[c[1:] != c[:-1], True]
        ok = np.flatnonzero(last_of_tie & (cw >= target - eps))
        return float(c[ok[0]])
    raise ValueError(op)


def calibration_runs(calib: pd.DataFrame) -> pd.DataFrame:
    """Rows of successful, usable calib runs."""
    m = calib["usable_for_success_head"].astype(bool) & (calib["label"] == 1)
    return calib[m]


def calibrate(calib: pd.DataFrame, rule: Rule, rho: float, k_min: int, weighting: str = "stratified") -> float:
    """Calibrate one rule on the calib rows of one fold. weighting: 'stratified' (EK9 main) or 'pooled' (w = 1)."""
    rows = calibration_runs(calib)
    if rows.empty:
        raise ValueError("no successful calib runs")
    crit = critical_values(rows, rule, k_min)
    agents = rows.groupby("run_id", sort=False)["agent_id"].first().reindex(crit.index)
    w = stratified_weights(agents) if weighting == "stratified" else np.ones(len(crit))
    return weighted_threshold(crit.to_numpy(), w, rho, rule.op)
