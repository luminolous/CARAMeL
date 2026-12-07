"""Task 01: write results/features_summary.md (feature counts per group, null fractions, Spearman sanity check).

Spearman vs label is a sanity check only: train rows of fold P1:gpt-5-mini, step k = 10, runs usable for the
Success Head. Text features are fitted on that fold's train rows (EK7).
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
from scipy.stats import spearmanr

from caramel import data
from caramel.features import CATEGORICAL_FEATURES, feature_columns, load_base
from caramel.paths import RESULTS
from caramel.text import fit_fold

FOLD = "P1:gpt-5-mini"
K = 10


def main() -> None:
    base = load_base()
    beh = feature_columns(base, ("beh_",))
    cost = feature_columns(base, ("cost_",))

    tf, rows = fit_fold(FOLD)
    train = rows[rows["role"] == "train"]
    at_k = train[train["step"] == K]
    txt = tf.transform(at_k)
    runs = data.load_runs(["label", "usable_for_success_head"])
    df = (base.merge(at_k[["run_id", "step"]], on=["run_id", "step"])
          .merge(txt, on=["run_id", "step"])
          .merge(runs, on="run_id"))
    df = df[df["usable_for_success_head"].astype(bool)]
    y = df["label"].astype(int)

    num = [c for c in beh + cost + tf.txt_cols + tf.task_cols if c not in CATEGORICAL_FEATURES]
    rho = []
    for c in num:
        x = df[c]
        ok = x.notna()
        if ok.sum() < 30 or x[ok].nunique() < 2:
            continue
        r = spearmanr(x[ok], y[ok]).statistic
        rho.append((c, r, int(ok.sum())))
    rho = sorted(rho, key=lambda t: -abs(t[1]))[:10]

    nulls = base[beh + cost].isna().mean().sort_values(ascending=False).head(20)

    lines = [
        "# Ringkasan fitur (task 01)",
        "",
        f"Dibuat {dt.date.today().isoformat()} dari `artifacts/features/base.parquet` dan `scripts/features_summary.py`.",
        "",
        "## Jumlah fitur per grup",
        "",
        "| Grup | Jumlah | Catatan |",
        "|---|---|---|",
        f"| `beh_` | {len(beh)} | {len(CATEGORICAL_FEATURES)} kategorikal: {', '.join(f'`{c}`' for c in CATEGORICAL_FEATURES)} |",
        f"| `cost_` | {len(cost)} | log1p dan rasio dalam run (EK6) |",
        f"| `txt_` | {len(tf.txt_cols)} | SVD teks step k, fit per fold (EK7) |",
        f"| `task_` | {len(tf.task_cols)} | SVD `problem_statement`, fit per fold (EK7) |",
        f"| **Total grup utama** | {len(beh) + len(cost) + len(tf.txt_cols) + len(tf.task_cols)} | |",
        "",
        f"`base.parquet`: {len(base):,} baris, {base['run_id'].nunique():,} run (pool main, `after_final_submit` dibuang).",
        "",
        "## Fraksi null per fitur (top 20, `beh_`/`cost_`, semua baris)",
        "",
        "| Fitur | Fraksi null |",
        "|---|---|",
        *[f"| `{c}` | {v:.4f} |" for c, v in nulls.items()],
        "",
        "Null di `beh_first_*`/`beh_since_*` berarti event belum terjadi sampai step k (disengaja). "
        "`cost_ctx_growth_mean3` null hanya di step 1 (`ctx_growth_tok` tidak ada di step 1). "
        "`beh_last_rc_nonzero` null kalau `obs_returncode` null.",
        "",
        f"## Sanity check: Spearman terhadap label, step k = {K}, baris `train` fold `{FOLD}`",
        "",
        f"Bukan hasil. {len(df):,} run (usable Success Head, punya step {K}); resolve rate {y.mean():.3f}. "
        "Fitur kategorikal tidak diikutkan.",
        "",
        "| # | Fitur | Spearman ρ | n |",
        "|---|---|---|---|",
        *[f"| {i} | `{c}` | {r:+.3f} | {n:,} |" for i, (c, r, n) in enumerate(rho, 1)],
        "",
    ]
    out = RESULTS / "features_summary.md"
    out.write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
