"""Task 01: time text fit + transform for one fold (train/calib/test rows) and report peak memory."""
from __future__ import annotations

import argparse
import json
import time

import psutil

from caramel.text import fit_fold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="P2:gpt-5-mini:t0")
    args = ap.parse_args()
    proc = psutil.Process()
    t0 = time.perf_counter()
    tf, rows = fit_fold(args.fold)
    t_fit = time.perf_counter() - t0
    feats = tf.transform(rows)
    t_all = time.perf_counter() - t0
    print(json.dumps({
        "fold": args.fold,
        "rows_total": len(rows),
        "rows_by_role": rows["role"].value_counts().to_dict(),
        "fit_rows": tf.n_fit_rows_,
        "fit_tasks": len(tf.fit_instance_ids_),
        "fit_seconds": round(t_fit, 1),
        "transform_seconds": round(t_all - t_fit, 1),
        "total_seconds": round(t_all, 1),
        "rss_gb_end": round(proc.memory_info().rss / 2 ** 30, 2),
        "txt_explained_var": round(float(tf.txt_.svd.explained_variance_ratio_.sum()), 4),
        "task_explained_var": round(float(tf.task_.svd.explained_variance_ratio_.sum()), 4),
        "null_frac": float(feats.isna().mean().max()),
    }, indent=2))


if __name__ == "__main__":
    main()
