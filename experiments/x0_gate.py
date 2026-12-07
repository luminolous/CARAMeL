"""Gate E0 (task 03, experiment-plan.md, EK12; rerun after EK7 revision with configs/x0_gate_behcost.yaml).

Usage:
  python experiments/x0_gate.py --config configs/x0_gate_behcost.yaml [--folds ...] [--run-name <name>] [--resume]
  python experiments/x0_gate.py --config <same config> --summary-only --run-name <name>   (rewrite summary.md)
Without --folds, every fold of the schemes in the config is run (P1: 12, P2: 60).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import yaml

from caramel import data
from caramel.evaluation import auroc_at_q
from caramel.io import default_run_name, prepare_run_dir
from caramel.paths import CONFIGS, RESULTS
from caramel.pipeline import merge_config, run_model_stage, run_rule_stage

RULE_LABEL = {"a": "(a) threshold", "b": "(b) threshold + stacking", "ocost": "O-cost (p/C)",
              "ocost_only": "O-cost-only (C ≥ θ)", "ooutcome": "O-outcome", "budget_step": "Budget cap (step)",
              "budget_token": "Budget cap (token)", "cost_only": "cost-only (ĉ ≥ θ)", "ratio": "rasio",
              "ocost_ratio": "O-rasio"}
PAIR_LABEL = {"ocost-b": "Δ1 = O-cost − (b)", "ocost-ocost_only": "Δ2 = O-cost − O-cost-only",
              "b-budget_token": "(b) − budget token", "b-a": "(b) − (a)"}


def pp(x: float) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.1f}"


def fold_auroc(run_dir) -> pd.DataFrame:
    """AUROC of p / p_stack at 25/50/75% per fold (test rows, usable runs); saved as diag_fold_auroc.csv."""
    rows = []
    for f in sorted((run_dir / "preds").glob("*.parquet")):
        p = pd.read_parquet(f, columns=["fold_id", "run_id", "step", "role", "p", "p_stack", "label", "T",
                                        "usable_for_success_head"])
        t = p[(p.role == "test") & p.usable_for_success_head.astype(bool)]
        r = {"fold_id": p.fold_id.iloc[0], "scheme": p.fold_id.iloc[0].split(":")[0]}
        for col in ("p", "p_stack"):
            for q in (0.25, 0.5, 0.75):
                r[f"{col}@{q}"] = auroc_at_q(t, col, q)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "diag_fold_auroc.csv", index=False)
    return df


def write_summary(run_dir, cfg: dict) -> str:
    m = pd.read_csv(run_dir / "metrics.csv")
    pa = pd.read_csv(run_dir / "per_agent.csv")
    out = pd.read_parquet(run_dir / "outcomes.parquet", columns=["scheme", "run_id"])
    fa = fold_auroc(run_dir)
    gate = cfg["gate"]
    get = lambda s, c, r, k: m[(m.scheme == s) & (m.config == c) & (np.isclose(m.rho, r)) & (m.metric == k)]  # noqa: E731
    v = lambda df, col="value": df[col].iloc[0] if len(df) else np.nan  # noqa: E731

    def min_agent(s, c, r):
        g = pa[(pa.scheme == s) & (pa.config == c) & np.isclose(pa.rho, r)]
        if g.empty:
            return "–"
        i = g.recall.idxmin()
        return f"{g.recall[i]:.3f} ({g.agent_id[i]})"

    L = [f"# Gerbang E0 — `{run_dir.name}`", "",
         f"Grup fitur model utama: {', '.join(f'`{g}`' for g in cfg['feature_groups'])}. Head: SuccessHead, "
         f"StackedSuccessHead, CostHead {cfg['heads']['cost']}. Kalibrasi {cfg['weighting']} per agent (EK9), "
         f"k_min = {cfg['k_min']}. Angka dari `metrics.csv`, `per_agent.csv`, `diag_fold_auroc.csv` run ini. "
         "Savings = % token (selisih dalam pp), CI bootstrap berpasangan per `instance_id` (1000×, EK14). "
         "Recall = fraksi run uji sukses yang tidak dihentikan, CI Clopper–Pearson 95%; recall agent minimum wajib "
         "(EK17).", ""]
    n_runs = out.drop_duplicates(["scheme", "run_id"]).groupby("scheme").size()
    L += ["Run uji yang dievaluasi (usable Success Head): " + ", ".join(f"{s} {n:,}" for s, n in n_runs.items()) + ".",
          ""]

    L += ["## Savings@ρ* dan recall", "",
          "| Skema | ρ* | Aturan | Savings (%) | CI bootstrap | Recall pooled [CP 95%] | Recall agent minimum |",
          "|---|---|---|---|---|---|---|"]
    for s in cfg["schemes"]:
        for r in cfg["rhos"]:
            for c in cfg["rules"]:
                sv = get(s, c, r, "savings_tok")
                if sv.empty:
                    continue
                bt, rc = get(s, c, r, "savings_tok_boot"), get(s, c, r, "recall")
                L.append(f"| {s} | {r:.2f} | {RULE_LABEL.get(c, c)} | {pp(v(sv))} | [{pp(v(bt, 'ci_low'))}, "
                         f"{pp(v(bt, 'ci_high'))}] | {v(rc):.3f} [{v(rc, 'ci_low'):.3f}, {v(rc, 'ci_high'):.3f}] | "
                         f"{min_agent(s, c, r)} |")
    L.append("")

    L += ["## Selisih savings (pp, CI 95% bootstrap berpasangan)", "",
          "| Skema | ρ* | " + " | ".join(PAIR_LABEL.get(f"{a}-{b}", f"{a}-{b}") for a, b in cfg["pairs"]) + " |",
          "|---|---|" + "---|" * len(cfg["pairs"])]
    for s in cfg["schemes"]:
        for r in cfg["rhos"]:
            cells = []
            for a, b in cfg["pairs"]:
                d = get(s, f"{a}-{b}", r, "gain_savings_tok")
                cells.append(f"{pp(v(d))} [{pp(v(d, 'ci_low'))}, {pp(v(d, 'ci_high'))}]")
            L.append(f"| {s} | {r:.2f} | " + " | ".join(cells) + " |")
    L.append("")
    d1 = get("P2", "ocost-b", 0.90, "gain_savings_tok")
    if not d1.empty:
        dv = 100 * v(d1)
        verdict = ("LANJUT ke X2/X1" if dv >= gate["proceed_pp"] else
                   "LANJUT DENGAN CATATAN, diskusikan dengan pembimbing" if dv >= gate["discuss_pp"] else
                   "BERHENTI, arah kontribusi didiskusikan ulang")
        L += [f"**EK12 (P2, ρ* = 0,90), dihitung mekanis dari Δ1:** {dv:.1f} pp [{pp(v(d1, 'ci_low'))}, "
              f"{pp(v(d1, 'ci_high'))}] → {verdict}. EK12 berstatus USULAN; keputusan di tangan user.", ""]

    L += ["## AUROC p (test, usable)", "",
          "| Skema | Kolom | @25% per fold, mean (SD) | @50% per fold, mean (SD) | @75% per fold, mean (SD) | "
          "@50% pooled |", "|---|---|---|---|---|---|"]
    for s in cfg["schemes"]:
        for col in ("p", "p_stack"):
            g = fa[fa.scheme == s]
            cells = [f"{g[f'{col}@{q}'].mean():.3f} ({g[f'{col}@{q}'].std():.3f})" for q in (0.25, 0.5, 0.75)]
            pooled = m[(m.scheme == s) & (m.config == col) & (m.metric == "auroc@0.5")]
            L.append(f"| {s} | {col} | " + " | ".join(cells) + f" | {v(pooled):.3f} |")
    L += ["", "Per fold = rata-rata AUROC dihitung di dalam tiap fold (12 fold P1, 60 fold P2). Pooled = semua fold "
          "digabung (dipengaruhi pergeseran level p antar fold).", ""]

    L += ["## Per agent, P2, ρ* = 0,90", "",
          "| Agent | " + " | ".join(f"{RULE_LABEL.get(c, c)} sav / rec" for c in ("a", "b", "ocost", "ocost_only",
                                                                               "budget_token")) + " |",
          "|---|" + "---|" * 5]
    sub = pa[(pa.scheme == "P2") & np.isclose(pa.rho, 0.90)]
    for agent, g in sub.groupby("agent_id"):
        cells = []
        for c in ("a", "b", "ocost", "ocost_only", "budget_token"):
            x = g[g.config == c]
            cells.append(f"{pp(v(x, 'savings_tok'))} / {v(x, 'recall'):.3f}" if len(x) else "–")
        L.append(f"| {agent} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Diagnostik lain (bukan hasil deployable)", "",
          "| Skema | Item | Metrik | Nilai |", "|---|---|---|---|"]
    for r in m[m.metric.isin(["mae_tok", "bias_tok", "ausc"])].itertuples():
        val = f"{r.value:,.0f}" if r.metric in ("mae_tok", "bias_tok") else f"{r.value:.3f}"
        L.append(f"| {r.scheme} | {r.config} | {r.metric} | {val} |")
    L += ["", "Matched-recall savings (θ dipilih di test, satu θ per skema):", "",
          "| Skema | ρ* | " + " | ".join(RULE_LABEL.get(c, c) for c in ("a", "b", "ocost", "ocost_only")) + " |",
          "|---|---|---|---|---|---|"]
    for s in cfg["schemes"]:
        for r in cfg["rhos"]:
            L.append(f"| {s} | {r:.2f} | " + " | ".join(
                pp(v(get(s, c, r, "matched_recall_savings_tok"))) for c in ("a", "b", "ocost", "ocost_only")) + " |")
    L.append("")

    L += ["## Recall pooled jauh dari target (selisih > 3 pp)", ""]
    flags = [f"- {r.scheme} {RULE_LABEL.get(r.config, r.config)} ρ*={r.rho:.2f}: recall {r.value:.3f}"
             for r in m[m.metric == "recall"].itertuples()
             if r.config != "ooutcome" and not pd.isna(r.rho) and abs(r.value - r.rho) > 0.03]
    L += flags or ["Tidak ada."]
    L += ["", "Recall per agent ada di `per_agent.csv`; minimumnya di tabel utama (EK17)."]
    text = "\n".join(L) + "\n"
    (run_dir / "summary.md").write_text(text, encoding="utf8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x0_gate_behcost.yaml"))
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--run-name", default=default_run_name("gate"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = merge_config(yaml.safe_load(open(args.config, encoding="utf8")))
    cfg["lgbm"] = yaml.safe_load((CONFIGS / "lgbm.yaml").read_text(encoding="utf8"))
    if args.summary_only:
        print(write_summary(RESULTS / cfg["experiment"] / args.run_name, cfg))
        return
    folds = args.folds or [f for s in cfg["schemes"] for f in data.fold_ids(s)]
    run_dir, resumed = prepare_run_dir(cfg["experiment"], args.run_name, {**cfg, "folds": folds}, args.resume)
    print(f"{'resuming' if resumed else 'starting'} {run_dir} ({len(folds)} folds)", flush=True)
    run_model_stage(cfg, folds, run_dir, args.run_name, resume=args.resume)
    run_rule_stage(run_dir, cfg)
    print(write_summary(run_dir, cfg))


if __name__ == "__main__":
    main()
