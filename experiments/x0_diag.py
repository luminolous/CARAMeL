"""Diagnostics for gate E0 (user request 2026-11-23). Writes to results/x0_diag/<run_name>/.

Part 1  Success Head on P2 folds, AUROC of p at 50% of the run (test rows; calib rows too), feature variants:
        all (tuned / EK10 default), no_task, no_task_txt, beh_cost (tuned / default), logreg on 6 simple features.
        Note: the main groups are beh_, cost_, txt_, task_, so "no_task_txt" and "beh_cost" are the same feature set;
        both are fitted (identical result expected, a determinism check).
Part 2  Bug checks from the gate run (no retraining): AUROC calib vs test per P2 fold; p distribution on test;
        top-15 gain importance of the saved gate Success Heads for 2 P2 folds; overlap of calib and train tasks.
Part 3  New rules on the gate predictions (no retraining): cost_only, ocost_only, ratio, ocost_ratio, next to
        a, b, ocost, budget caps. Savings@0.90 and recall pooled, minimum per-agent recall.

Usage: python experiments/x0_diag.py --run-name <name> [--parts 1 2 3] [--folds ...] [--resume]
Part 1 is resumable per fold (part1/<fold>.csv).
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from caramel import SEED, data
from caramel.evaluation import auroc_at_q, summarize
from caramel.features import MAIN_GROUPS, collapse_rare_categories
from caramel.heads import SuccessHead, load_lgbm_params, run_weights
from caramel.io import base_manifest, now_iso, prepare_run_dir, write_manifest_json
from caramel.paths import MODELS, RESULTS
from caramel.pipeline import FoldData, evaluate_fold, fold_safe, main_features, merge_config
from caramel.text import TextFeaturizer

GATE_RUN = "2026-11-23_gate"
SIMPLE6 = ["beh_k", "beh_n_edit", "beh_n_test", "beh_n_test_pass", "beh_streak_error", "cost_log_c_tok"]
PART3_RULES = ["a", "b", "ocost", "budget_step", "budget_token", "cost_only", "ocost_only", "ratio", "ocost_ratio"]


# --- part 1 -----------------------------------------------------------------------------------------------------

def part1_fold(fd: FoldData, fid: str, params: dict) -> list[dict]:
    frame = fd.frame(fid)
    tr = frame[frame.role == "train"].reset_index(drop=True)
    ev = frame[frame.role.isin(["calib", "test"])].reset_index(drop=True)
    tf = TextFeaturizer(**merge_config({})["text"]).fit(tr)
    tr = pd.concat([tr, tf.transform(tr).drop(columns=["run_id", "step"])], axis=1)
    ev = pd.concat([ev, tf.transform(ev).drop(columns=["run_id", "step"])], axis=1)
    col = collapse_rare_categories(pd.concat([tr, ev])[["beh_last_error_type"]].reset_index(drop=True),
                                   np.r_[np.ones(len(tr), bool), np.zeros(len(ev), bool)])
    tr["beh_last_error_type"], ev["beh_last_error_type"] = col[: len(tr)], col[len(tr):]
    tr = tr[tr.usable_for_success_head.astype(bool)].reset_index(drop=True)
    ev = ev[ev.usable_for_success_head.astype(bool)].reset_index(drop=True)
    allf = main_features(tr, merge_config({"feature_groups": list(MAIN_GROUPS)}))
    sets = {
        "all": allf,
        "no_task": [c for c in allf if not c.startswith("task_")],
        "no_task_txt": [c for c in allf if not c.startswith(("task_", "txt_"))],
        "beh_cost": [c for c in allf if c.startswith(("beh_", "cost_"))],
    }
    variants = [("all", "tuned"), ("all", "default"), ("no_task", "tuned"), ("no_task_txt", "tuned"),
                ("beh_cost", "tuned"), ("beh_cost", "default")]
    rows = []
    for fs, hp in variants:
        t0 = time.perf_counter()
        h = SuccessHead(sets[fs], params, use_overrides=(hp == "tuned")).fit(tr)
        ev["_p"] = h.predict(ev)
        rows.append(_eval_row(fid, f"{fs}|{hp}", ev, len(sets[fs]), h.booster_.best_iteration,
                              time.perf_counter() - t0))
    # (v) logistic regression on 6 simple features, scaler fitted on train rows only
    t0 = time.perf_counter()
    sc = StandardScaler().fit(tr[SIMPLE6].astype(float))
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(tr[SIMPLE6].astype(float)), tr.label.astype(int),
                                               sample_weight=run_weights(tr.run_id))
    ev["_p"] = lr.predict_proba(sc.transform(ev[SIMPLE6].astype(float)))[:, 1]
    rows.append(_eval_row(fid, "logreg6|-", ev, 6, None, time.perf_counter() - t0))
    return rows


def _eval_row(fid, variant, ev, n_feat, best_iter, secs) -> dict:
    out = {"fold_id": fid, "variant": variant, "n_features": n_feat, "best_iter": best_iter, "seconds": round(secs, 1)}
    for role in ("test", "calib"):
        e = ev[ev.role == role]
        out[f"{role}_auroc@0.5"] = auroc_at_q(e, "_p", 0.5)
        out[f"{role}_p_std@0.5"] = float(e.loc[e.step == np.maximum(np.ceil(0.5 * e["T"]), 1), "_p"].std())
    return out


def run_part1(run_dir, folds, resume: bool) -> pd.DataFrame:
    d = run_dir / "part1"
    d.mkdir(exist_ok=True)
    params = load_lgbm_params()
    fd = None
    for fid in folds:
        f = d / f"{fold_safe(fid)}.csv"
        if resume and f.exists():
            continue
        fd = fd or FoldData()
        t0 = time.perf_counter()
        rows = part1_fold(fd, fid, params)
        tmp = f.with_name(f.name + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(f)
        print(f"[part1] {fid}: {time.perf_counter() - t0:.0f} s", flush=True)
    res = pd.concat([pd.read_csv(d / f"{fold_safe(x)}.csv") for x in folds], ignore_index=True)
    res.to_csv(run_dir / "part1_fold_auroc.csv", index=False)
    return res


# --- part 2 -----------------------------------------------------------------------------------------------------

def run_part2(run_dir, gate_dir) -> dict:
    rows = []
    for f in sorted((gate_dir / "preds").glob("P2__*.parquet")):
        p = pd.read_parquet(f, columns=["fold_id", "run_id", "step", "role", "p", "label", "T", "usable_for_success_head"])
        p = p[p.usable_for_success_head.astype(bool)]
        r = {"fold_id": p.fold_id.iloc[0]}
        for role in ("calib", "test"):
            e = p[p.role == role]
            mid = e[e.step == np.maximum(np.ceil(0.5 * e["T"]), 1)]
            r[f"{role}_auroc@0.5"] = auroc_at_q(e, "p", 0.5)
            r[f"{role}_p_mean@0.5"] = mid.p.mean()
            r[f"{role}_p_std@0.5"] = mid.p.std()
            r[f"{role}_p_q05@0.5"], r[f"{role}_p_q95@0.5"] = mid.p.quantile([0.05, 0.95])
            r[f"{role}_n_runs"] = e.run_id.nunique()
        r["test_p_std_all_rows"] = p.loc[p.role == "test", "p"].std()
        rows.append(r)
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(run_dir / "part2_calib_vs_test.csv", index=False)

    # calib/train task overlap in P2 (is calib "unseen task"?)
    sp = data.load_splits("P2")
    ov = []
    for fid, g in sp.groupby("fold_id"):
        tr_t = set(g.loc[g.role == "train", "instance_id"])
        ca_t = set(g.loc[g.role == "calib", "instance_id"])
        te_t = set(g.loc[g.role == "test", "instance_id"])
        ov.append({"fold_id": fid, "calib_tasks": len(ca_t), "calib_tasks_in_train": len(ca_t & tr_t),
                   "test_tasks_in_train": len(te_t & tr_t), "calib_agents_eq_train_agents":
                   set(g.loc[g.role == "calib", "agent_id"]) == set(g.loc[g.role == "train", "agent_id"])})
    ov = pd.DataFrame(ov)
    ov.to_csv(run_dir / "part2_task_overlap.csv", index=False)

    # feature importance (gain) of the saved gate Success Heads
    imp = []
    for fid in ("P2:claude-4-5-sonnet-high:t0", "P2:gpt-5-mini:t0"):
        b = lgb.Booster(model_file=str(MODELS / "x0_gate" / GATE_RUN / fold_safe(fid) / "success.txt"))
        g = pd.Series(b.feature_importance("gain"), index=b.feature_name())
        g = (g / g.sum()).sort_values(ascending=False).head(15)
        imp += [{"fold_id": fid, "rank": i + 1, "feature": k, "gain_share": v, "n_trees": b.num_trees()}
                for i, (k, v) in enumerate(g.items())]
    imp = pd.DataFrame(imp)
    imp.to_csv(run_dir / "part2_importance_top15.csv", index=False)
    return {"per_fold": per_fold, "overlap": ov, "importance": imp}


# --- part 3 -----------------------------------------------------------------------------------------------------

def run_part3(run_dir, gate_dir, rho: float = 0.90, k_min: int = 3) -> pd.DataFrame:
    outs = []
    for f in sorted((gate_dir / "preds").glob("*.parquet")):
        p = pd.read_parquet(f)
        o = evaluate_fold(p, PART3_RULES, [rho], k_min, "stratified")
        o.insert(0, "fold_id", p.fold_id.iloc[0])
        outs.append(o)
    out = pd.concat(outs, ignore_index=True)
    out["scheme"] = out.fold_id.str[:2]
    out.to_parquet(run_dir / "part3_outcomes.parquet", index=False)
    rows = []
    for (s, c), g in out.groupby(["scheme", "config"]):
        d = summarize(g)
        pa = g.groupby("agent_id").apply(lambda x: summarize(x)["recall"], include_groups=False)
        rows.append({"scheme": s, "rule": c, "savings_tok": d["savings_tok"], "recall": d["recall"],
                     "recall_ci_low": d["recall_ci_low"], "recall_ci_high": d["recall_ci_high"],
                     "min_agent_recall": pa.min(), "min_agent": pa.idxmin(),
                     "failure_precision": d["failure_precision"], "coverage_all": d["coverage_all"]})
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "part3_rules.csv", index=False)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--folds", nargs="+", default=None, help="part 1 folds (default: all 60 P2 folds)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    folds = args.folds or data.fold_ids("P2")
    cfg = {"experiment": "x0_diag", "gate_run": f"x0_gate/{GATE_RUN}", "parts": args.parts, "part1_folds": folds,
           "simple6": SIMPLE6, "part3_rules": PART3_RULES, "rho": 0.90, "k_min": 3, "seed": SEED,
           "lgbm": load_lgbm_params()}
    run_dir, resumed = prepare_run_dir("x0_diag", args.run_name, cfg, args.resume)
    man = base_manifest(folds)
    gate_dir = RESULTS / "x0_gate" / GATE_RUN
    t0 = time.perf_counter()
    if 2 in args.parts:
        run_part2(run_dir, gate_dir)
        print("[part2] done", flush=True)
    if 3 in args.parts:
        run_part3(run_dir, gate_dir)
        print("[part3] done", flush=True)
    if 1 in args.parts:
        run_part1(run_dir, folds, args.resume)
        print("[part1] done", flush=True)
    man["finished_at"] = now_iso()
    man["seconds"] = round(time.perf_counter() - t0, 1)
    man["resumed"] = resumed
    write_manifest_json(run_dir, man)


if __name__ == "__main__":
    main()
