"""Report a finished X2 run without some heads (EK13b final: B3 excluded). No refit and no rule stage.

Hard-links preds/ and preds_val/ of the source run, filters metrics.csv / per_agent.csv / outcomes.parquet and rewrites
the summary, quality and figure files in a new run dir. The source run is never modified.

Usage: python experiments/x2_drop_head.py --source 2026-11-24_x2_b3clip --drop B3 --run-name 2026-11-24_x2_nob3
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

import x2_cost_head as x2
from caramel.io import prepare_run_dir, read_manifest_json, write_manifest_json
from caramel.paths import CONFIGS, RESULTS


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x2_cost_head.yaml"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--drop", nargs="+", required=True)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    cfg = x2.load_cfg(args.config)
    src = RESULTS / cfg["experiment"] / args.source
    if set(args.drop) - set(x2.head_names(cfg)):
        raise SystemExit(f"unknown heads {args.drop}")
    cfg["heads"] = [h for h in cfg["heads"] if h["name"] not in args.drop]
    man = read_manifest_json(src)
    run_dir, _ = prepare_run_dir(cfg["experiment"], args.run_name,
                                 {**cfg, "folds": man["folds"], "source_run": args.source, "dropped_heads": args.drop})
    write_manifest_json(run_dir, {**man, "source_run": args.source, "dropped_heads": args.drop})
    for sub in ("preds", "preds_val"):
        (run_dir / sub).mkdir(exist_ok=True)
        for f in (src / sub).glob("*.parquet"):
            os.link(f, run_dir / sub / f.name)
    bad = [f"c_hat_{h}" for h in args.drop]

    def keep(col: pd.Series) -> pd.Series:
        # config names look like "co:c_hat_B3" or the pair "co:c_hat_B3-budget_token"
        return ~col.astype(str).apply(lambda c: any(p.split(":")[-1] in bad for p in c.split("-")))

    for name in ("metrics.csv", "per_agent.csv"):
        d = pd.read_csv(src / name)
        d[keep(d["config"])].to_csv(run_dir / name, index=False)
    d = pd.read_parquet(src / "outcomes.parquet")
    d[keep(d["config"])].to_parquet(run_dir / "outcomes.parquet", index=False)
    x2.write_summary(run_dir, cfg)
    print("done", flush=True)


if __name__ == "__main__":
    main()
