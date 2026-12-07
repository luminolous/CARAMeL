"""X2 partial rerun: refit only B3 with the EK13b clip ([0, max C_tok of the fit rows]).

Copies every other prediction column of a finished X2 run, replaces `c_hat_B3` in preds/ and preds_val/, and reruns
the rule stage + summary in a new run dir. The source run is never modified.

Usage: python experiments/x2_b3_rerun.py --source 2026-11-23_x2 --run-name 2026-11-24_x2_b3clip
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import x2_cost_head as x2
from caramel import SEED
from caramel.heads import CostHead, internal_split
from caramel.io import (
    atomic_write_parquet, base_manifest, now_iso, prepare_run_dir, preds_path, read_manifest_json,
    write_manifest_json,
)
from caramel.paths import CONFIGS, RESULTS
from caramel.pipeline import EVAL_COLUMNS, FoldData, main_features, run_rule_stage

STRIP = [c for c in EVAL_COLUMNS if c != "c_tok"]


def b3(train: pd.DataFrame, pred: pd.DataFrame, groups, lgbm) -> tuple[pd.DataFrame, dict]:
    tr = train[train["usable_for_cost_head"].astype(bool)].reset_index(drop=True)
    feats = main_features(tr, {"feature_groups": groups, "drop_features": []})
    h = CostHead("B3", feats, lgbm).fit(tr)
    val = h.predict(pred)
    cap = h.state_["c_max"]
    if val.max() > cap:
        raise RuntimeError("B3 clip not applied")
    return pred[["run_id", "step"]].assign(c_hat_B3=val), {"c_max": cap, "frac_at_cap": float(np.mean(val >= cap))}


def replace(src_path, dst_path, new: pd.DataFrame) -> None:
    old = pd.read_parquet(src_path)
    m = old.drop(columns="c_hat_B3").merge(new, on=["run_id", "step"], how="left", validate="one_to_one")
    if m["c_hat_B3"].isna().any() or len(m) != len(old):
        raise RuntimeError(f"{src_path}: rows do not match")
    dst_path.parent.mkdir(exist_ok=True)
    atomic_write_parquet(m[list(old.columns)], dst_path)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x2_cost_head.yaml"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    cfg = x2.load_cfg(args.config)
    src = RESULTS / cfg["experiment"] / args.source
    src_man = read_manifest_json(src)
    folds = src_man["folds"]
    groups = next(h["groups"] for h in cfg["heads"] if h["name"] == "B3")
    man = base_manifest(folds)
    if src_man["data_manifest_sha256"] != man["data_manifest_sha256"]:
        raise RuntimeError("data checksum differs from the source run; stop and report")
    run_dir, _ = prepare_run_dir(cfg["experiment"], args.run_name,
                                 {**cfg, "folds": folds, "source_run": args.source, "refit": ["B3"]})
    # fold_seconds holds the source run's times (the summary reports them); b3_seconds the refit here
    man.update(source_run=args.source, refit=["B3"], gate_run=src_man["gate_run"], fold_info={}, b3_seconds={},
               fold_seconds=src_man["fold_seconds"])
    fd = FoldData()
    for fid in folds:
        t0 = time.perf_counter()
        frame = fd.frame(fid)
        is_train = (frame["role"] == "train").to_numpy()
        train = frame[is_train].reset_index(drop=True)
        new, info = b3(train, frame[~is_train].drop(columns=STRIP).reset_index(drop=True), groups, cfg["lgbm"])
        replace(preds_path(src, fid), preds_path(run_dir, fid), new)
        if x2.val_path(src, fid).exists():
            vm = internal_split(train["instance_id"], cfg["internal_val"]["frac"], SEED)
            nv, info["val"] = b3(train[~vm].reset_index(drop=True),
                                 train[vm].drop(columns=STRIP).reset_index(drop=True), groups, cfg["lgbm"])
            replace(x2.val_path(src, fid), x2.val_path(run_dir, fid), nv)
        info["h2_vs_gate_max_rel_diff"] = src_man["fold_info"][fid]["h2_vs_gate_max_rel_diff"]
        man["fold_info"][fid], man["b3_seconds"][fid] = info, round(time.perf_counter() - t0, 1)
        write_manifest_json(run_dir, man)
        print(f"[b3] {fid}: {man['b3_seconds'][fid]} s, cap {info['c_max']:,.0f}, at cap {info['frac_at_cap']:.4f}",
              flush=True)
    man["finished_at"] = now_iso()
    write_manifest_json(run_dir, man)
    run_rule_stage(run_dir, x2.stage_cfg(cfg))
    x2.write_summary(run_dir, cfg)
    print("done", flush=True)


if __name__ == "__main__":
    main()
