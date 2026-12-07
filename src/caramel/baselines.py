"""Shortcut / identity baselines (experiment-plan X1, X3; feature-spec `id_` group).

Learned baselines are Success Heads on a restricted feature set; their predictions go to column `p_<name>` and are
evaluated with the threshold rule `a:p_<name>`. Non-learned baselines (rule_based, budget_step, budget_token) are
rules in rules.py.

- task_identity: `id_task_resolve_rate` (resolve rate of the task among the fold's usable `train` runs of other
  agents; tasks not in train, i.e. every test task in P2, get the global train mean) + `beh_k`.
- len_cost: `beh_k` + `cost_log_c_tok`.
- model_identity: `id_agent` (categorical agent_id) + `beh_k`. Only meaningful in P2; in P1 the test agent is never
  seen in train, report it as not applicable there.
The `+ beh_k` variant of the identity baselines is chosen (feature-spec allows `id_` alone or `id_` + `beh_k`) so
the baseline score can change along the run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEARNED_BASELINES: dict[str, list[str]] = {
    "task_identity": ["id_task_resolve_rate", "beh_k"],
    "len_cost": ["beh_k", "cost_log_c_tok"],
    "model_identity": ["id_agent", "beh_k"],
}
NON_LEARNED = ("rule_based", "budget_step", "budget_token")


def add_id_features(frame: pd.DataFrame, train_mask, agents: list[str], families: list[str]) -> tuple[pd.DataFrame, dict]:
    """Add id_agent, id_family, id_task_resolve_rate. Resolve rates use usable train runs only."""
    train_mask = np.asarray(train_mask, bool)
    tr = frame.loc[train_mask & frame["usable_for_success_head"].astype(bool).to_numpy()]
    per_run = tr.groupby("run_id").agg(instance_id=("instance_id", "first"), agent_id=("agent_id", "first"),
                                       label=("label", "first"))
    global_mean = float(per_run["label"].mean())
    tot = per_run.groupby("instance_id")["label"].agg(["sum", "count"])
    own = per_run.groupby(["instance_id", "agent_id"])["label"].agg(["sum", "count"])
    out = frame.copy()
    out["id_agent"] = pd.Categorical(out["agent_id"], categories=agents)
    out["id_family"] = pd.Categorical(out["model_family"], categories=families)
    # leave-one-agent-out (experiment-plan X3): the row's own agent never contributes to its resolve rate, so a train
    # row's feature does not contain its own label
    k = pd.MultiIndex.from_arrays([out["instance_id"], out["agent_id"]])
    t = tot.reindex(out["instance_id"])
    o = own.reindex(k).fillna(0.0)
    n = t["count"].fillna(0.0).to_numpy() - o["count"].to_numpy()
    num = t["sum"].fillna(0.0).to_numpy() - o["sum"].to_numpy()
    r = pd.Series(np.where(n > 0, num / np.where(n > 0, n, 1.0), np.nan), index=out.index)
    out["id_task_resolve_rate"] = r.fillna(global_mean).astype("float64")
    info = {"global_train_resolve_rate": global_mean, "rows_filled_with_global_mean": int(r.isna().sum())}
    return out, info
