"""X3 diagnostics for summary.md, from the predictions of one finished run (nothing refitted).

  diag_shortcut_pairs.csv  main rules vs shortcut baselines S2/S3 on the same test rows (matched-recall, AUSC, paired CI)
  diag_p1_minus_p2.csv     P1 - P2 savings on the runs that are test runs in both schemes (matched-recall, paired CI)
  diag_usd_price.csv       rule (d) in USD, per agent: calibrated recall, savings, effective price per Mtok

Usage: python experiments/x3_diag.py --run-name <name>
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from caramel.curves import ausc_rows, build_curve, ci, diagnostics, matched, recall_savings, resample_counts
from caramel.evaluation import auroc_at_q, summarize
from caramel.paths import RESULTS
from caramel.pipeline import evaluate_fold
from caramel.rules import get_rule
from x3_validity import to_usd

BASE = ["fold_id", "run_id", "step", "agent_id", "instance_id", "C_tok", "c_tok", "T", "label"]
KEY = ["fold_id", "run_id", "step"]


def load_test(preds_dir, scheme, cols):
    ps = []
    for f in sorted(preds_dir.glob(f"{scheme}__*.parquet")):
        p = pd.read_parquet(f, columns=BASE + ["role", "usable_for_success_head"] + cols)
        ps.append(p.loc[(p["role"] == "test") & p["usable_for_success_head"].astype(bool), BASE + cols])
    return pd.concat(ps).sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    root = RESULTS / "x3_validity" / ap.parse_args().run_name
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf8"))
    x1 = RESULTS / cfg["x1_run"] / "preds"
    k_min, n_boot, rhos = cfg["k_min"], cfg["n_boot"], cfg["rhos"]
    main_cols, s_cols = ["p", "p_stack", "c_hat"], ["p_len_cost", "p_model_identity", "p_task_identity"]
    dirs = {"X1": x1, **{c: root / c / "preds" for c in cfg["model_conditions"]}, "S": root / "S" / "preds"}

    out = []
    for s in cfg["schemes"]:
        a = load_test(x1, s, main_cols)
        t = a.merge(load_test(dirs["S"], s, s_cols)[KEY + s_cols], on=KEY, how="left", validate="1:1")
        assert len(t) == len(a) and t[s_cols].notna().all().all()
        t = t.sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)
        pairs = [(r, f"a:{c}") for r in ("a", "b", "d") for c in ("p_len_cost", "p_model_identity")]
        _, g, _ = diagnostics(t, ["a", "b", "d"] + [f"a:{c}" for c in s_cols[:2]], rhos, pairs, k_min, n_boot, get_rule)
        out.append(g.assign(scheme=s))
    pd.concat(out).to_csv(root / "diag_shortcut_pairs.csv", index=False)

    rows = []
    for cond, d in dirs.items():
        cols = s_cols if cond == "S" else main_cols
        t1, t2 = load_test(d, "P1", cols), load_test(d, "P2", cols)
        common = set(t1["run_id"]) & set(t2["run_id"])
        t1, t2 = (t[t["run_id"].isin(common)].reset_index(drop=True) for t in (t1, t2))
        for rule in ([f"a:{c}" for c in s_cols] if cond == "S" else ["a", "b", "d"]):
            c1, c2 = (build_curve(t, get_rule(rule), k_min) for t in (t1, t2))
            assert (c1.inst == c2.inst).all()
            w = resample_counts(len(c1.inst), n_boot)
            (r1, s1), (r2, s2) = recall_savings(c1), recall_savings(c2)
            (b1, z1), (b2, z2) = recall_savings(c1, w), recall_savings(c2, w)
            for rho in rhos + ["ausc"]:
                f = (lambda r, z: ausc_rows(r, z)) if rho == "ausc" else (lambda r, z, rho=rho: matched(r, z, rho)[1])
                v1, v2 = float(f(r1, s1)[0]), float(f(r2, s2)[0])
                lo, hi = ci(f(b1, z1) - f(b2, z2))
                rows.append({"cond": cond, "rule": rule, "metric": "ausc" if rho == "ausc" else f"matched_{rho}",
                             "n_runs": len(common), "P1": v1, "P2": v2, "diff": v1 - v2, "ci_low": lo, "ci_high": hi})
        for c in s_cols if cond == "S" else ["p"]:
            au = [np.mean([auroc_at_q(g, c, 0.5) for _, g in t.groupby("agent_id")]) for t in (t1, t2)]
            rows.append({"cond": cond, "rule": c, "metric": "auroc50_mean_agent", "n_runs": len(common), "P1": au[0],
                         "P2": au[1], "diff": au[0] - au[1]})
    pd.DataFrame(rows).to_csv(root / "diag_p1_minus_p2.csv", index=False)

    rows = []
    for unit in ("usd", "usd_nocache"):
        for s in cfg["schemes"]:
            o = pd.concat([evaluate_fold(to_usd(pd.read_parquet(f), unit), ["b", "d:c_hat_usd"], [0.9], k_min,
                                         cfg["weighting"]) for f in sorted(x1.glob(f"{s}__*.parquet"))])
            r = []
            for ag, x in o[o["config"] == "d:c_hat_usd"].groupby("agent_id"):
                z = summarize(x)
                r.append({"unit": unit, "scheme": s, "agent_id": ag, "recall_d": z["recall"],
                          "savings_d": z[f"savings_{unit}"],
                          "usd_per_mtok": x[f"U_{unit}"].sum() / x["U_tok"].sum() * 1e6})
            r = pd.DataFrame(r)
            rows.append(r.assign(spearman_recall_price=spearmanr(r["recall_d"], r["usd_per_mtok"]).statistic))
    pd.concat(rows).to_csv(root / "diag_usd_price.csv", index=False)


if __name__ == "__main__":
    main()
