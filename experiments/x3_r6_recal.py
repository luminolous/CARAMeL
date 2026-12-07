"""X3 R6: recalibrate τ/θ on n labelled runs of the test agent (recal_pool), without retraining.

Per fold, n runs (n = 10, 25; nested: the first 10 of the same permutation) are drawn with seed EK3 from the test
agent's usable recal_pool runs (tasks disjoint from test). Their p, ĉ (H3), p' are predicted with the saved X1 fold
models; features are built exactly as in the X1 pipeline (rare error types collapsed on train rows only). These runs
replace the calib rows; rules (b), (d), cost-only H3 are recalibrated on them alone (token unit) and applied to the
same X1 test rows. R6_0 = X1 calibration (other agents' calib runs) with the same code, for comparison.

Usage: python experiments/x3_r6_recal.py --run-name <name>
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from caramel import SEED, data
from caramel.features import collapse_rare_categories
from caramel.io import base_manifest, now_iso, write_manifest_json
from caramel.paths import MODELS, RESULTS
from caramel.pipeline import EVAL_COLUMNS, FoldData, fold_safe, main_features, merge_config
from x3_validity import evaluate_condition, save_eval

X1 = "x1_main/2026-11-24_x1"
NS = (10, 25)
RULES = ["b", "d", "cost_only"]
PAIRS = [("d", "b"), ("d", "cost_only")]


def predict_rows(fd: FoldData, fid: str, cfg: dict, roles: tuple[str, ...]) -> pd.DataFrame:
    """p, ĉ H3, p' for the rows of the given roles with the saved X1 models of this fold."""
    frame = fd.frame(fid, roles=("train",) + roles)
    is_train = (frame["role"] == "train").to_numpy()
    train = frame[is_train].reset_index(drop=True)
    pred = frame[~is_train].reset_index(drop=True)
    both = pd.concat([train[["beh_last_error_type"]], pred[["beh_last_error_type"]]], ignore_index=True)
    col = collapse_rare_categories(both, np.r_[np.ones(len(train), bool), np.zeros(len(pred), bool)])
    pred["beh_last_error_type"] = col[len(train):]
    feats = main_features(train, cfg)
    del train, frame
    mdir = MODELS / "x1_main" / X1.split("/")[1] / fold_safe(fid)
    succ = lgb.Booster(model_file=str(mdir / "success.txt"))
    cost = lgb.Booster(model_file=str(mdir / "cost_H3.txt"))
    stk = lgb.Booster(model_file=str(mdir / "success_stack.txt"))
    state = json.loads((mdir / "cost_H3_state.json").read_text(encoding="utf8"))
    X = pred[feats]
    assert succ.feature_name() == feats and cost.feature_name() == feats
    out = pred[["run_id", "step", "role", "agent_id", "instance_id"] + [c for c in EVAL_COLUMNS if c in pred]
               + ["beh_flag_loop", "beh_flag_error_streak", "beh_flag_no_progress"]].copy()
    out["p"] = succ.predict(X)
    base = np.log1p(pred["c_tok"].to_numpy(dtype="float64"))
    out["c_hat"] = np.clip(np.exp(cost.predict(X) + base) * state["smear"] - 1, 1, None)
    out["p_stack"] = stk.predict(X.assign(stack_c_hat=np.log1p(out["c_hat"].to_numpy())))
    out.insert(0, "fold_id", fid)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    root = RESULTS / "x3_validity" / args.run_name
    root.mkdir(parents=True)  # refuses an existing run_name
    x3cfg = yaml.safe_load((RESULTS / "x3_validity/2026-11-24_x3/config.yaml").read_text(encoding="utf8"))
    cfg = {"experiment": "x3_validity/R6", "x1_run": X1, "n_recal": list(NS), "rules": RULES, "pairs": PAIRS,
           "seed": SEED, "rhos": x3cfg["rhos"], "k_min": x3cfg["k_min"], "unit": "tok",
           "weighting": "stratified (one agent: equal weights)", "n_boot": x3cfg["n_boot"],
           "sampling": "usable recal_pool runs of the test agent, permutation with default_rng(SEED) per fold, "
                       "sorted run_ids, first n (10 nested in 25)"}
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf8")
    manifest = base_manifest()
    x1_cfg = merge_config(yaml.safe_load((RESULTS / X1 / "config.yaml").read_text(encoding="utf8")))
    t0 = time.perf_counter()
    fd = FoldData()
    folds = [f for s in ("P1", "P2") for f in data.fold_ids(s)]
    dirs = {n: root / f"R6_{n}" / "preds" for n in NS}
    for d in dirs.values():
        d.mkdir(parents=True)
    info, check = {}, []
    for i, fid in enumerate(folds):
        x1p = pd.read_parquet(RESULTS / X1 / "preds" / f"{fold_safe(fid)}.parquet")
        rp = predict_rows(fd, fid, x1_cfg, ("recal_pool", "test") if i % 12 == 0 else ("recal_pool",))
        if i % 12 == 0:  # reproduction check on test rows of every 12th fold
            t = rp[rp.role == "test"].merge(x1p[["run_id", "step", "p", "c_hat", "p_stack"]], on=["run_id", "step"],
                                            suffixes=("", "_x1"))
            check.append(max(np.abs(t[c] - t[f"{c}_x1"]).max() / (1 if c != "c_hat" else t[c].abs().max())
                             for c in ("p", "c_hat", "p_stack")))
            rp = rp[rp.role == "recal_pool"]
        runs = rp[rp["usable_for_success_head"].astype(bool)].drop_duplicates("run_id")
        ids = np.random.default_rng(SEED).permutation(np.sort(runs["run_id"].to_numpy()))
        lab = runs.set_index("run_id")["label"]
        info[fid] = {"n_recal_pool_usable": int(len(ids))}
        for n in NS:
            pick = set(ids[:n])
            rec = rp[rp.run_id.isin(pick)].assign(role="calib")
            out = pd.concat([x1p[x1p.role == "test"], rec[x1p.columns]], ignore_index=True)
            out.to_parquet(dirs[n] / f"{fold_safe(fid)}.parquet", index=False)
            info[fid][f"n{n}_success"] = int(lab.reindex(list(pick)).sum())
        print(f"[{i + 1}/{len(folds)}] {fid} {info[fid]} {time.perf_counter() - t0:.0f} s", flush=True)
    manifest["reproduction_max_diff"] = float(max(check))
    manifest["fold_info"] = info
    write_manifest_json(root, manifest)

    for name, d in [("R6_0", RESULTS / X1 / "preds")] + [(f"R6_{n}", dirs[n]) for n in NS]:
        (root / name).mkdir(exist_ok=True)
        res = evaluate_condition(d, ["P1", "P2"], RULES, PAIRS, cfg["rhos"], cfg["k_min"], "stratified", "tok",
                                 cfg["n_boot"], ["p_stack"])
        save_eval(root / name, res)
        print(f"[eval] {name} {time.perf_counter() - t0:.0f} s", flush=True)
    manifest["finished_at"] = now_iso()
    write_manifest_json(root, manifest)


if __name__ == "__main__":
    main()
