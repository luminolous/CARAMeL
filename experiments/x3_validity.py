"""X3 (task 06): validity and robustness.

Conditions:
  R1-R5  rule stage only, on the X1 predictions (nothing refitted).
  A1-A4  the X1 pipeline refitted on other feature groups (EK18).
  S      shortcut baselines (task identity, length/cost, model identity): one success head each.

Usage:
  python experiments/x3_validity.py --run-name <name> [--only A1 S ...] [--folds ...] [--resume] [--summary-only]
Each condition is evaluated as soon as its model stage is done; results in <run>/<condition>/eval_*.csv. The summary
covers every evaluated condition.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
import yaml

from caramel import data
from caramel.curves import diagnostics
from caramel.evaluation import auroc_at_q, paired_bootstrap, summarize
from caramel.heads import load_lgbm_params
from caramel.io import base_manifest, default_run_name, now_iso, prepare_run_dir, write_manifest_json
from caramel.paths import CONFIGS, RESULTS
from caramel.pipeline import evaluate_fold, merge_config, run_model_stage
from caramel.rules import get_rule

USD_SCALE = 1e6  # micro-USD, so ĉ stays above the rule's 1-unit floor
QS = (0.25, 0.5, 0.75)


def load_cfg(path) -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf8"))
    cfg["lgbm"] = load_lgbm_params()
    return cfg


# --- predictions ----------------------------------------------------------------------------------------------

def to_usd(p: pd.DataFrame, unit: str) -> pd.DataFrame:
    """ĉ in USD = ĉ tokens x the run's blended price up to step k (c_usd_k / c_tok_k, from official prices; causal)."""
    rate = p[f"c_{unit}"].to_numpy(dtype="float64") / np.clip(p["c_tok"].to_numpy(dtype="float64"), 1.0, None)
    return p.assign(c_hat_usd=p["c_hat"].to_numpy(dtype="float64") * rate * USD_SCALE)


def iter_preds(preds_dir, scheme: str | None = None):
    for f in sorted(preds_dir.glob(f"{scheme}__*.parquet" if scheme else "*.parquet")):
        yield pd.read_parquet(f)


# --- evaluation of one condition ------------------------------------------------------------------------------

def evaluate_condition(preds_dir, schemes, rules, pairs, rhos, k_min, weighting, unit, n_boot, p_cols,
                       drop_runs: frozenset = frozenset()):
    """Returns (metrics, gains, auroc): calibrated savings/recall, matched-recall and AUSC, gains, AUROC."""
    met, gains, auroc, per_agent_auroc = [], [], [], []
    cost_col = {"tok": "c_tok", "usd": "c_usd", "usd_nocache": "c_usd_nocache"}[unit]
    for s in schemes:
        outs, tests = [], []
        for p in iter_preds(preds_dir, s):
            if drop_runs:
                p = p[~p["run_id"].isin(drop_runs)]
            if unit != "tok" and "c_hat" in p:
                p = to_usd(p, unit)
            o = evaluate_fold(p, rules, rhos, k_min, weighting)
            o.insert(0, "fold_id", p["fold_id"].iloc[0])
            outs.append(o)
            t = p[(p["role"] == "test") & p["usable_for_success_head"].astype(bool)]
            for c in p_cols:
                for q in QS:
                    auroc.append({"scheme": s, "fold_id": t["fold_id"].iloc[0], "col": c, "q": q,
                                  "auroc": auroc_at_q(t, c, q)})
            keep = ["fold_id", "run_id", "step", "agent_id", "instance_id", "C_tok", "c_tok", "T", "label"] + p_cols + \
                [c for c in ("c_hat", "c_hat_usd", "p_stack", "c_usd", "c_usd_nocache") if c in t]
            tests.append(t[list(dict.fromkeys(keep))])
        if not outs:
            continue
        out = pd.concat(outs, ignore_index=True)
        t = pd.concat(tests, ignore_index=True).sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)
        for (c, rho), g in out.groupby(["config", "rho"]):
            d = summarize(g)
            pa = {a: summarize(x)["recall"] for a, x in g.groupby("agent_id")}
            amin = min(pa, key=pa.get)
            met.append({"scheme": s, "config": c, "rho": rho, "metric": "calib", "savings": d[f"savings_{unit}"],
                        "recall": d["recall"], "recall_min_agent": pa[amin], "recall_min_agent_id": amin,
                        "n_runs": d["n_runs"]})
        for rho, g in out.groupby("rho"):
            bs = paired_bootstrap(g, pairs, n_boot=n_boot, unit=unit)
            for r in bs.itertuples():
                tgt = gains if r.name in {f"{a}-{b}" for a, b in pairs} else met
                row = {"scheme": s, "rho": rho, "value": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high}
                if tgt is gains:
                    gains.append({**row, "pair": r.name, "metric": "calib"})
                else:
                    met.append({"scheme": s, "config": r.name, "rho": rho, "metric": "calib_boot", "savings": r.value,
                                "ci_low": r.ci_low, "ci_high": r.ci_high})
        calib_rules = [r for r in rules if get_rule(r).calibrated]
        dr, dg, _ = diagnostics(t, calib_rules, rhos, pairs, k_min, n_boot, get_rule, cost_col)
        for r in dr.itertuples():
            met.append({"scheme": s, "config": r.config, "rho": r.rho, "metric": r.metric, "savings": r.value,
                        "ci_low": r.ci_low, "ci_high": r.ci_high, "recall": getattr(r, "recall", np.nan),
                        "recall_min_agent": getattr(r, "recall_min_agent", np.nan)})
        gains += dg.assign(scheme=s).to_dict("records")
        for c in p_cols:
            for a, ga in t.groupby("agent_id"):
                for q in QS:
                    per_agent_auroc.append({"scheme": s, "agent_id": a, "col": c, "q": q,
                                            "auroc": auroc_at_q(ga, c, q)})
    return pd.DataFrame(met), pd.DataFrame(gains), pd.DataFrame(auroc), pd.DataFrame(per_agent_auroc)


def save_eval(d, res):
    for name, df in zip(("metrics", "gains", "auroc", "auroc_agent"), res):
        df.to_csv(d / f"eval_{name}.csv", index=False)


# --- conditions -----------------------------------------------------------------------------------------------

def pipeline_cfg(cfg, cond: str) -> dict:
    """Config of the model stage (merge_config form) for A conditions or S."""
    base = {"experiment": f"x3_validity/{cond}", "k_min": cfg["k_min"], "rhos": cfg["rhos"],
            "weighting": cfg["weighting"], "stack_oof_splits": cfg["stack_oof_splits"], "text": cfg["text"],
            "save_models": False}
    if cond in cfg["model_conditions"]:
        base.update(feature_groups=cfg["model_conditions"][cond]["feature_groups"],
                    heads={"success": True, "stack": True, "cost": "H3", "extra_cost": [], "baselines": []})
    else:
        base.update(heads={"success": False, "stack": False, "cost": "", "extra_cost": [],
                           "baselines": cfg["shortcut_condition"]["baselines"]})
    return merge_config(base)


def run_condition(cfg, cond, root, folds, resume) -> None:
    """Model stage (A, S) and evaluation of one condition."""
    d = root / cond
    if cond.startswith("R"):
        d.mkdir(exist_ok=True)
        c = cfg["rule_conditions"][cond]
        unit = c.get("unit", "tok")
        rules = ["a", "b", "c", "d"] if unit == "tok" else ["a", "b", "c:c_hat_usd", "d:c_hat_usd"]
        pairs = [(rules[3], "b"), (rules[2], "a")]
        drop = frozenset(data.load_leak_candidates()["run_id"]) if c.get("drop_leak_candidates") else frozenset()
        x1 = RESULTS / cfg["x1_run"] / "preds"
        res = evaluate_condition(x1, cfg["schemes"], rules, pairs, cfg["rhos"], c.get("k_min", cfg["k_min"]),
                                 c.get("weighting", cfg["weighting"]), unit, cfg["n_boot"], ["p", "p_stack"], drop)
    else:
        pc = pipeline_cfg(cfg, cond)
        run_dir, resumed = prepare_run_dir(f"x3_validity/{root.name}", cond, {**pc, "folds": folds,
                                                                             "lgbm": cfg["lgbm"]}, resume)
        print(f"{'resuming' if resumed else 'starting'} {cond} ({len(folds)} folds)", flush=True)
        run_model_stage(pc, folds, run_dir, cond, resume=resume)
        if cond == cfg["shortcut_condition"]["name"]:
            cols = [f"p_{b}" for b in cfg["shortcut_condition"]["baselines"]]
            rules, pairs = [f"a:{c}" for c in cols], []
        else:
            cols, rules, pairs = ["p", "p_stack"], ["a", "b", "c", "d"], [("d", "b"), ("c", "a")]
        res = evaluate_condition(run_dir / "preds", cfg["schemes"], rules, pairs, cfg["rhos"], cfg["k_min"],
                                 cfg["weighting"], "tok", cfg["n_boot"], cols)
    save_eval(d, res)
    print(f"[eval] {cond} done", flush=True)


def main_condition(cfg, root) -> None:
    """X1 itself, evaluated with the same code (reference row)."""
    d = root / "X1"
    d.mkdir(exist_ok=True)
    save_eval(d, evaluate_condition(RESULTS / cfg["x1_run"] / "preds", cfg["schemes"], ["a", "b", "c", "d"],
                                    [("d", "b"), ("c", "a")], cfg["rhos"], cfg["k_min"], cfg["weighting"], "tok",
                                    cfg["n_boot"], ["p", "p_stack"]))


# --- summary --------------------------------------------------------------------------------------------------

LABEL = {"X1": "X1 utama (`beh_`+`cost_`)", "A1": "A1 `beh_` saja", "A2": "A2 `cost_` saja", "A3": "A3 + `txt_`",
         "A4": "A4 + `task_`", "R1": "R1 k_min = 5", "R2": "R2 kalibrasi pooled", "R3": "R3 USD (caching)",
         "R4": "R4 USD (tanpa caching)", "R5": "R5 tanpa 61 kandidat leakage", "S1": "S1 task identity",
         "S2": "S2 panjang + biaya kumulatif", "S3": "S3 model identity"}
S_COL = {"S1": "p_task_identity", "S2": "p_len_cost", "S3": "p_model_identity"}


def pp(x):
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f}"


def write_summary(cfg, root) -> str:
    order = ["X1", "A1", "A2", "A3", "A4", "R1", "R2", "R3", "R4", "R5", "S1", "S2", "S3"]
    ev = {}
    for c in order:
        d = root / (cfg["shortcut_condition"]["name"] if c in S_COL else c)
        if (d / "eval_metrics.csv").exists():
            ev[c] = {n: (pd.read_csv(d / f"eval_{n}.csv") if (d / f"eval_{n}.csv").stat().st_size > 3 else pd.DataFrame())
                     for n in ("metrics", "gains", "auroc", "auroc_agent")}
    L = [f"# X3: validitas dan robustness — `{root.name}`", "",
         "Kondisi R memakai prediksi X1 (`" + cfg["x1_run"] + "`) tanpa melatih ulang; A dan S melatih ulang (EK18, "
         "ablasi dikonfirmasi user). Savings = % biaya satuan kondisi (token; USD di R3/R4). Baris X1 dihitung dengan kode "
         "yang sama sebagai pembanding. (i) = Savings@0,90 kalibrasi; (ii) = matched-recall 0,90 (diagnostik, ambang "
         "dipilih di test); AUROC@q = rata-rata per fold. Recall dilaporkan pooled dan minimum per agent (EK17).", "",
         "R3/R4: ĉ (token) dikonversi ke USD dengan harga tercampur run itu sendiri sampai step k (c_usd_k / c_tok_k, "
         "dari harga resmi; kausal, tidak memakai statistik agent lain). Parameter (a) dan (b) tidak bergantung pada "
         "satuan (skornya p); yang berubah hanya savings. τ (c, d) dikalibrasi ulang di USD.", "",
         "A1–A4 dilatih dengan stacking p' pada ĉ. Kolom (c) − (a) adalah pembanding tanpa stacking: di sana p' = p, jadi "
         "(b) ≡ (a) dan (d) ≡ (c). H3 memakai c_tok sebagai basis target relatif di semua kondisi, juga A1. S1–S3: hanya "
         "(a) pada probabilitas baseline; (b), (d), d − b tidak terdefinisi. S3: tidak berlaku di P1 dan P2 (keputusan user "
         "2026-12-01): agent uji tidak pernah ada di train pada kedua skema. Angka S3 tetap di `S/eval_*.csv`.", ""]
    for s in cfg["schemes"]:
        L += [f"## {s}: Tabel 3 (ρ* = 0,90)", "",
              "| Kondisi | (a) Sav / recall | (b) Sav / recall | (d) Sav / recall | (d) recall agent min | "
              "d − b (i) [CI] | d − b (ii) [CI] | c − a (ii) [CI] | AUROC p@25/50/75 | AUROC p'@50 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c, e in ev.items():
            m, g, a = e["metrics"], e["gains"], e["auroc"]
            if c == "S3":  # decisions.md "X3, S3": not applicable in P1 and P2
                L.append(f"| {LABEL[c]} | tidak berlaku | – | – | – | – | – | – | – | – |")
                continue
            if c in S_COL:
                col = S_COL[c]
                x = m[(m.scheme == s) & (m.config == f"a:{col}") & (m.metric == "calib") & np.isclose(m.rho, 0.90)].iloc[0]
                au = a[(a.scheme == s) & (a.col == col)].groupby("q").auroc.mean()
                L.append(f"| {LABEL[c]} | {pp(x.savings)} / {x.recall:.3f} (min {x.recall_min_agent:.3f} "
                         f"{x.recall_min_agent_id}) | – | – | – | – | – | – | " + "/".join(f"{au[q]:.3f}" for q in QS) +
                         " | – |")
                continue
            usd = c in ("R3", "R4")
            names = ["a", "b", "c:c_hat_usd" if usd else "c", "d:c_hat_usd" if usd else "d"]

            def cell(n):
                x = m[(m.scheme == s) & (m.config == n) & (m.metric == "calib") & np.isclose(m.rho, 0.90)].iloc[0]
                return f"{pp(x.savings)} / {x.recall:.3f}", x

            def gn(a_, b_, kind):
                x = g[(g.scheme == s) & (g.pair == f"{a_}-{b_}") & (g.metric == kind) & np.isclose(g.rho, 0.90)]
                return "–" if x.empty else f"{pp(x.value.iloc[0])} [{pp(x.ci_low.iloc[0])}, {pp(x.ci_high.iloc[0])}]"
            (ca, _), (cb, _), (cd, xd) = cell(names[0]), cell(names[1]), cell(names[3])
            au, ap = a[(a.scheme == s) & (a.col == "p")].groupby("q").auroc.mean(), \
                a[(a.scheme == s) & (a.col == "p_stack")].groupby("q").auroc.mean()
            L.append(f"| {LABEL[c]} | {ca} | {cb} | {cd} | {xd.recall_min_agent:.3f} ({xd.recall_min_agent_id}) | "
                     f"{gn(names[3], 'b', 'calib')} | {gn(names[3], 'b', 'matched')} | {gn(names[2], 'a', 'matched')} | "
                     + "/".join(f"{au[q]:.3f}" for q in QS) + f" | {ap[0.5]:.3f} |")
        L.append("")
    text = "\n".join(L) + "\n"
    (root / "tables.md").write_text(text, encoding="utf8")
    return text


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x3_validity.yaml"))
    ap.add_argument("--run-name", default=default_run_name("x3"))
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    root = RESULTS / "x3_validity" / args.run_name
    if not args.summary_only:
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "config.yaml").exists():
            (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf8")
        manifest = base_manifest()
        folds = args.folds or [f for s in cfg["schemes"] for f in data.fold_ids(s)]
        todo = args.only or (list(cfg["rule_conditions"]) + [cfg["shortcut_condition"]["name"]]
                             + list(cfg["model_conditions"]))
        if not (root / "X1" / "eval_metrics.csv").exists() and not args.folds:
            main_condition(cfg, root)
        for cond in todo:
            t0 = time.perf_counter()
            run_condition(cfg, cond, root, folds, args.resume)
            print(f"[{cond}] {time.perf_counter() - t0:.0f} s", flush=True)
        manifest.update(folds=folds, conditions=todo, finished_at=now_iso())
        write_manifest_json(root, manifest)
    print(write_summary(cfg, root))


if __name__ == "__main__":
    main()
