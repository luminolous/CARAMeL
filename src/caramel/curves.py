"""Exact savings-vs-recall curves on test rows, with cluster-bootstrap CIs (X1 diagnostics (ii) and (iii)).

A rule stops at the first k in K_i with x_k > v, where x = score (op "ge") or -score (op "lt") and v is a threshold.
Every distinct critical value of a successful run is a candidate v, so the curve has no grid approximation. Candidates
are sorted ascending: index 0 is the most aggressive, recall is non-decreasing and savings non-increasing along it.

One common threshold per scheme (all folds), chosen on test: a diagnostic, never a deployable result. In the bootstrap
the threshold is re-chosen inside every resample, so the CI includes the threshold selection. The resamples are the
same as in evaluation.paired_bootstrap (same seed, same instance_id order), hence paired across rules.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import SEED
from .rules import Rule, decision_mask

AUSC_LO, AUSC_HI, AUSC_N = 0.80, 1.00, 201


@dataclass
class Curve:
    v: np.ndarray            # candidate thresholds on x, ascending (first = -inf)
    inst: np.ndarray         # sorted instance_ids
    cost: np.ndarray         # (n_inst, n_v) token cost of the instance's runs under threshold v
    kept: np.ndarray         # (n_inst, n_v) successful runs of the instance not stopped
    U: np.ndarray            # (n_inst,) total tokens
    n_succ: np.ndarray       # (n_inst,)
    runs: pd.DataFrame       # run_id, label, agent_id, x_crit (max x over K_i, -inf if empty)


def build_curve(test: pd.DataFrame, rule: Rule, k_min: int, cost_col: str = "c_tok") -> Curve:
    """`test`: usable test rows, sorted by step within run; run_ids unique across folds of the scheme."""
    s = rule.score(test)
    x = s if rule.op == "ge" else -s
    code, run_ids = pd.factorize(test["run_id"], sort=False)
    first = test.groupby("run_id", sort=False)[["label", "agent_id", "instance_id"]].first().reindex(run_ids)
    last_cost = test.groupby("run_id", sort=False)[cost_col].last().reindex(run_ids).to_numpy(dtype="float64")
    inst, run_inst = np.unique(first["instance_id"].to_numpy(dtype=str), return_inverse=True)
    y = (first["label"].to_numpy(dtype="float64") == 1)
    n_run = len(run_ids)

    K = decision_mask(test, k_min)
    kc, kx = code[K], np.asarray(x, dtype="float64")[K]
    kcost = test[cost_col].to_numpy(dtype="float64")[K]
    # rows of a run must be contiguous: cummax and "previous cummax" per run
    cm = pd.Series(kx).groupby(kc, sort=False).cummax().to_numpy()
    prev = pd.Series(cm).groupby(kc, sort=False).shift(1).fillna(-np.inf).to_numpy()
    event = kx > prev  # strictly new running maximum: may be the first crossing for some v in [prev, kx)
    x_crit = np.full(n_run, -np.inf)
    np.maximum.at(x_crit, kc, kx)

    v = np.unique(np.r_[-np.inf, x_crit[y]])
    nv, ni = len(v), len(inst)
    d_cost = np.zeros((ni, nv + 1))
    d_kept = np.zeros((ni, nv + 1))
    lo = np.searchsorted(v, prev[event], "left")      # v >= prev
    hi = np.searchsorted(v, kx[event], "left")        # v < kx
    ri = run_inst[kc[event]]
    np.add.at(d_cost, (ri, lo), kcost[event])
    np.add.at(d_cost, (ri, hi), -kcost[event])
    un = np.searchsorted(v, x_crit, "left")           # never stopped for v >= x_crit
    un = np.where(np.isneginf(x_crit), 0, un)
    np.add.at(d_cost, (run_inst, un), last_cost)
    np.add.at(d_cost, (run_inst, np.full(n_run, nv)), -last_cost)
    np.add.at(d_kept, (run_inst[y], un[y]), 1.0)
    U = np.bincount(run_inst, weights=last_cost, minlength=ni)
    n_succ = np.bincount(run_inst, weights=y.astype(float), minlength=ni)
    runs = pd.DataFrame({"run_id": run_ids, "label": y, "agent_id": first["agent_id"].to_numpy(), "x_crit": x_crit})
    return Curve(v, inst, np.cumsum(d_cost, axis=1)[:, :nv], np.cumsum(d_kept, axis=1)[:, :nv], U, n_succ, runs)


def resample_counts(n_inst: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_inst, np.full(n_inst, 1.0 / n_inst), size=n_boot).astype("float64")


def recall_savings(c: Curve, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(recall, savings), shape (B, n_v); B = 1 (point estimate) without counts."""
    w = np.ones((1, len(c.inst))) if counts is None else counts
    rec = (w @ c.kept) / (w @ c.n_succ)[:, None]
    sav = 1.0 - (w @ c.cost) / (w @ c.U)[:, None]
    return rec, sav


def matched(rec: np.ndarray, sav: np.ndarray, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Most aggressive candidate with recall >= rho, per row: (index, savings). Same rule as matched_recall."""
    idx = np.argmax(rec >= rho - 1e-12, axis=1)
    return idx, sav[np.arange(len(sav)), idx]


def ausc_rows(rec: np.ndarray, sav: np.ndarray) -> np.ndarray:
    """AUSC per row: savings interpolated linearly in recall over [0.80, 1.00], divided by 0.20 (evaluation.ausc)."""
    grid = np.linspace(AUSC_LO, AUSC_HI, AUSC_N)
    out = np.empty(len(rec))
    for i in range(len(rec)):
        r, first = np.unique(rec[i], return_index=True)  # first = most aggressive point at that recall
        out[i] = np.trapezoid(np.interp(grid, r, sav[i][first]), grid) / (AUSC_HI - AUSC_LO)
    return out


def recall_by_agent(c: Curve, idx: int) -> pd.Series:
    r = c.runs[c.runs["label"]]
    return (r["x_crit"] <= c.v[idx]).groupby(r["agent_id"]).mean()


def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def diagnostics(test: pd.DataFrame, rules: list[str], rhos: list[float], pairs: list[tuple[str, str]], k_min: int,
                n_boot: int, get_rule, cost_col: str = "c_tok") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One scheme. Returns (per rule: matched savings/recall and AUSC with CI; pair differences; curve points)."""
    rows, boots, points, curves = [], {}, {}, []
    counts = None
    for name in rules:
        c = build_curve(test, get_rule(name), k_min, cost_col)
        if counts is None:
            counts = resample_counts(len(c.inst), n_boot)
        rec, sav = recall_savings(c)
        rb, sb = recall_savings(c, counts)
        for rho in rhos:
            idx, s0 = matched(rec, sav, rho)
            _, sb0 = matched(rb, sb, rho)
            pa = recall_by_agent(c, int(idx[0]))
            lo, hi = ci(sb0)
            rows.append({"config": name, "metric": "matched", "rho": rho, "value": float(s0[0]), "ci_low": lo,
                         "ci_high": hi, "recall": float(rec[0, idx[0]]), "recall_min_agent": float(pa.min()),
                         "recall_min_agent_id": pa.idxmin(), "threshold_x": float(c.v[idx[0]])})
            boots["matched", rho, name], points["matched", rho, name] = sb0, float(s0[0])
        a0, ab = float(ausc_rows(rec, sav)[0]), ausc_rows(rb, sb)
        lo, hi = ci(ab)
        rows.append({"config": name, "metric": "ausc", "rho": np.nan, "value": a0, "ci_low": lo, "ci_high": hi})
        boots["ausc", 0.0, name], points["ausc", 0.0, name] = ab, a0
        curves.append(pd.DataFrame({"config": name, "recall": rec[0], "savings_tok": sav[0]}))
    prs = []
    for kind, rho in [("matched", r) for r in rhos] + [("ausc", 0.0)]:
        for a, b in pairs:
            if (kind, rho, a) in boots and (kind, rho, b) in boots:
                lo, hi = ci(boots[kind, rho, a] - boots[kind, rho, b])
                prs.append({"pair": f"{a}-{b}", "metric": kind, "rho": rho if kind == "matched" else np.nan,
                            "value": points[kind, rho, a] - points[kind, rho, b], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows), pd.DataFrame(prs), pd.concat(curves, ignore_index=True)
