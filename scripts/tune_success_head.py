"""Task 02 (EK10): one small hyperparameter check for the Success Head on 2 P1 folds.

Selection metric = internal validation (10% of train instance_ids, unseen tasks), never calib/test. Reports
best_iteration, val AUROC (run-weighted, all steps) and val AUROC at q = 0.5. Feature-group variants are printed as
diagnostics only (feature groups are fixed by feature-spec; ablations belong to X3).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from caramel.evaluation import auroc_at_q
from caramel.features import collapse_rare_categories
from caramel.heads import SuccessHead, internal_split, load_lgbm_params
from caramel.pipeline import FoldData, main_features, merge_config
from caramel.text import TextFeaturizer

VARIANTS = {
    "default": {},
    "reg_mild": {"num_leaves": 31, "min_child_samples": 500},
    "reg_strong": {"num_leaves": 15, "min_child_samples": 2000, "feature_fraction": 0.5},
    "slow_lr": {"learning_rate": 0.01},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["P1:gpt-5-mini", "P1:claude-4-5-sonnet-high"])
    args = ap.parse_args()
    fd = FoldData()
    cfg = merge_config({})
    base_params = load_lgbm_params()
    rows = []
    for fid in args.folds:
        tr = fd.frame(fid, roles=("train",)).reset_index(drop=True)
        tf = TextFeaturizer(**cfg["text"]).fit(tr)
        tr = pd.concat([tr, tf.transform(tr).drop(columns=["run_id", "step"])], axis=1)
        tr["beh_last_error_type"] = collapse_rare_categories(tr, np.ones(len(tr), bool))
        tr = tr[tr["usable_for_success_head"].astype(bool)].reset_index(drop=True)
        val = internal_split(tr["instance_id"], base_params["val_frac"])
        vdf = tr[val]
        feats_all = main_features(tr, cfg)
        groups = {"all": feats_all,
                  "no_task": [c for c in feats_all if not c.startswith("task_")],
                  "beh_cost": [c for c in feats_all if c.startswith(("beh_", "cost_"))]}
        for vname, change in VARIANTS.items():
            for gname, feats in groups.items():
                if vname != "default" and gname != "all":
                    continue
                h = SuccessHead(feats, {**base_params, **change}, use_overrides=False).fit(tr)
                pv = vdf.assign(p=h.predict(vdf))
                w = 1.0 / pv["run_id"].map(pv["run_id"].value_counts())
                rows.append({"fold": fid, "variant": vname, "features": gname, "best_iter": h.booster_.best_iteration,
                             "val_auroc": roc_auc_score(pv["label"], pv["p"], sample_weight=w),
                             "val_auroc@0.5": auroc_at_q(pv, "p", 0.5), "val_auroc@0.75": auroc_at_q(pv, "p", 0.75)})
                print(json.dumps(rows[-1]), flush=True)
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
