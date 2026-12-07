"""Stop rules (.agents/conventions/evaluation-protocol.md), on a per-step prediction frame.

The frame has one row per (run_id, step), sorted by step within run, with at least `run_id`, `step`, `T` (steps
used by the run) and whatever the rule's score needs (`p`, `p_stack`, `c_hat`, `C_tok`, `c_tok`, `label`, flags).

Every parameterised rule is a score s_k plus an operator:
- op "ge": stop at the first k in K_i with s_k >= theta   (critical value per run: max over K_i, -inf if empty)
- op "lt": stop at the first k in K_i with s_k <  theta   (critical value per run: min over K_i, +inf if empty)
with K_i = {k : k_min <= k <= T_i - 1}.

| rule          | score                         | op | theta |
| a             | 1 - p                         | ge | f     |
| b             | 1 - p_stack                   | ge | f     |
| c             | p / ĉ                         | lt | τ     |
| d             | p_stack / ĉ                   | lt | τ     |
| ocost         | p / C_tok (C = 0 -> +inf)     | lt | τ     |
| budget_step   | k                             | ge | N     |
| budget_token  | -c_tok   (c_k > B <=> -c_k < -B) | lt | -B  |
| rule_based    | any deviation flag            | ge | 1 (fixed) |
| ooutcome      | failures stop at k_min, successes never (fixed) |
| cost_only     | ĉ                             | ge | θ     |   (x0_diag)
| ocost_only    | C_tok (oracle)                | ge | θ     |   (x0_diag)
| ratio         | p · c_tok / ĉ                 | lt | τ     |   p < τ·ĉ/c (x0_diag)
| ocost_ratio   | p · c_tok / C_tok (C=0 -> inf)| lt | τ     |   oracle of ratio (x0_diag)
Cost-only rules on any cost column `col` (a head's ĉ, or `C_tok` for the oracle), op ge (X2):
| co:<col> | col                       | absolute    |
| cr:<col> | col / c_tok               | relative to tokens spent so far |
| cn:<col> | col / tok_in1             | normalised by tokens_in of step 1 (prompt size of the run) |
A threshold rule on any other probability column `col` is named `a:<col>` (score 1 - col, op ge); used for the
shortcut / identity baselines.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

C_HAT_MIN = 1.0
FLAG_COLUMNS = ("beh_flag_loop", "beh_flag_error_streak", "beh_flag_no_progress")


@dataclass(frozen=True)
class Rule:
    name: str
    op: str | None  # "ge", "lt", or None for fixed rules
    calibrated: bool = True

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return rule_score(self.name, df)


def rule_score(name: str, df: pd.DataFrame) -> np.ndarray:
    if name == "a":
        return 1.0 - df["p"].to_numpy(dtype="float64")
    if name == "b":
        return 1.0 - df["p_stack"].to_numpy(dtype="float64")
    if name.startswith("a:"):
        return 1.0 - df[name[2:]].to_numpy(dtype="float64")
    if name in ("c", "d"):
        p = df["p" if name == "c" else "p_stack"].to_numpy(dtype="float64")
        return p / np.clip(df["c_hat"].to_numpy(dtype="float64"), C_HAT_MIN, None)
    if name.startswith(("c:", "d:")):  # value rule with another cost column, e.g. "d:c_hat_H1"
        p = df["p" if name[0] == "c" else "p_stack"].to_numpy(dtype="float64")
        return p / np.clip(df[name[2:]].to_numpy(dtype="float64"), C_HAT_MIN, None)
    if name == "ocost":
        p = df["p"].to_numpy(dtype="float64")
        C = df["C_tok"].to_numpy(dtype="float64")
        with np.errstate(divide="ignore"):
            return np.where(C > 0, p / np.where(C > 0, C, 1.0), np.inf)
    if name == "cost_only":  # stop if ĉ_k >= θ
        return np.clip(df["c_hat"].to_numpy(dtype="float64"), C_HAT_MIN, None)
    if name == "ocost_only":  # stop if C_k >= θ (oracle)
        return df["C_tok"].to_numpy(dtype="float64")
    if name in ("ratio", "ocost_ratio"):  # stop if p_k < τ · ĉ_k / c_k  <=>  p_k · c_k / ĉ_k < τ
        p = df["p"].to_numpy(dtype="float64")
        c = df["c_tok"].to_numpy(dtype="float64")
        if name == "ratio":
            return p * c / np.clip(df["c_hat"].to_numpy(dtype="float64"), C_HAT_MIN, None)
        C = df["C_tok"].to_numpy(dtype="float64")
        with np.errstate(divide="ignore"):
            return np.where(C > 0, p * c / np.where(C > 0, C, 1.0), np.inf)
    if name.startswith(("co:", "cr:", "cn:")):
        x = df[name[3:]].to_numpy(dtype="float64")
        if name.startswith("co:"):
            return x
        den = df["c_tok" if name.startswith("cr:") else "tok_in1"].to_numpy(dtype="float64")
        return x / np.clip(den, 1.0, None)
    if name == "budget_step":
        return df["step"].to_numpy(dtype="float64")
    if name == "budget_token":
        return -df["c_tok"].to_numpy(dtype="float64")
    if name == "rule_based":
        return df[list(FLAG_COLUMNS)].to_numpy().max(axis=1).astype("float64")
    raise KeyError(name)


def get_rule(name: str) -> Rule:
    if name == "ooutcome":
        return Rule(name, None, calibrated=False)
    if name == "rule_based":
        return Rule(name, "ge", calibrated=False)
    if name in ("a", "b", "budget_step", "cost_only", "ocost_only") or name.startswith(("a:", "co:", "cr:", "cn:")):
        return Rule(name, "ge")
    if name in ("c", "d", "ocost", "budget_token", "ratio", "ocost_ratio") or name.startswith(("c:", "d:")):
        return Rule(name, "lt")
    raise KeyError(name)


def decision_mask(df: pd.DataFrame, k_min: int) -> np.ndarray:
    """Rows in K_i: k_min <= k <= T_i - 1."""
    k = df["step"].to_numpy()
    return (k >= k_min) & (k <= df["T"].to_numpy() - 1)


def critical_values(df: pd.DataFrame, rule: Rule, k_min: int, score: np.ndarray | None = None) -> pd.Series:
    """Per-run critical value of a calibrated rule (index run_id, in order of first appearance)."""
    s = rule.score(df) if score is None else score
    inK = decision_mask(df, k_min)
    if rule.op == "ge":
        v = pd.Series(np.where(inK, s, -np.inf), index=df.index)
        return v.groupby(df["run_id"], sort=False).max()
    v = pd.Series(np.where(inK, s, np.inf), index=df.index)
    return v.groupby(df["run_id"], sort=False).min()


def stop_rows(df: pd.DataFrame, rule: Rule, theta: float | None, k_min: int,
              score: np.ndarray | None = None) -> pd.DataFrame:
    """First stopping row per stopped run: columns run_id, stop_step (index = positions in df)."""
    inK = decision_mask(df, k_min)
    if rule.name == "ooutcome":
        cond = inK & (df["step"].to_numpy() == k_min) & (df["label"].to_numpy(dtype="float64") == 0)
    else:
        s = rule.score(df) if score is None else score
        th = 1.0 if rule.name == "rule_based" else theta
        cond = inK & ((s >= th) if rule.op == "ge" else (s < th))
    hit = df.loc[cond, ["run_id", "step"]]
    return hit.drop_duplicates("run_id", keep="first")


def stop_steps(df: pd.DataFrame, rule: Rule, theta: float | None, k_min: int,
               score: np.ndarray | None = None) -> pd.Series:
    """Stop step per run (NaN = never stopped), index = run_id of every run in df."""
    runs = pd.Index(df["run_id"].unique(), name="run_id")
    hit = stop_rows(df, rule, theta, k_min, score).set_index("run_id")["step"]
    return hit.reindex(runs).astype("float64")


def run_outcomes(df: pd.DataFrame, stop: pd.Series, cost_cols=("c_tok", "c_usd", "c_usd_nocache")) -> pd.DataFrame:
    """Per-run cost accounting (EK5): stopped at k -> cost c_k (incl. step k); not stopped -> total U = c_T."""
    last = df.groupby("run_id", sort=False).tail(1).set_index("run_id")
    out = pd.DataFrame(index=stop.index)
    out["stop_step"] = stop
    out["stopped"] = stop.notna()
    out["T"] = last["T"].reindex(stop.index)
    out["steps_used"] = np.where(out["stopped"], stop, out["T"])
    keyed = df.set_index(["run_id", "step"])
    stopped_idx = pd.MultiIndex.from_arrays([stop.index[out["stopped"]], stop[out["stopped"]].astype(int)])
    for c in cost_cols:
        if c not in df.columns:
            continue
        U = last[c].reindex(stop.index).to_numpy(dtype="float64")
        cost = U.copy()
        if len(stopped_idx):
            cost[out["stopped"].to_numpy()] = keyed.loc[stopped_idx, c].to_numpy(dtype="float64")
        name = c.replace("c_", "", 1)  # tok, usd, usd_nocache
        out[f"U_{name}"] = U
        out[f"cost_{name}"] = cost
    return out
