"""X4 (task 07, EK19): which runs do the stop rules stop? Objective measures from the logs, no manual annotation.

Reads the X1 run (outcomes.parquet: calibrated stop step per rule/rho/test run; preds; saved fold models) and
steps.parquet. Nothing is refitted. The folder annotation/ and run x4_deviation/2026-12-01_x4a are not used.

Outputs in results/x4_deviation/<run_name>/: run_measures.parquet, cross_cells.csv, stats_tests.csv, contrib_top.csv,
contrib_share.csv, succ_stopped_agent.csv, tables.md, examples.md, config.yaml, manifest.json.

Usage: python experiments/x4_stopped.py --run-name <name> [--skip-contrib]
"""
from __future__ import annotations

import argparse
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from caramel import SEED, data
from caramel.deviation import load_rules
from caramel.features import collapse_rare_categories
from caramel.io import base_manifest, make_run_dir, now_iso, write_config, write_manifest_json
from caramel.paths import CONFIGS, MODELS, RESULTS
from caramel.pipeline import EVAL_COLUMNS, FoldData, fold_safe, main_features, merge_config
from caramel.stopped import CATS, PREFIX_MEASURES, STEP_COLS, holm, rank_biserial, run_measures, stop_measures

X1 = "x1_main/2026-11-24_x1"
RULES = ["b", "d", "cost_only", "budget_token"]
RULE_LABEL = {"b": "(b) threshold p'", "d": "(d) p'/ĉ < τ", "cost_only": "cost-only H3", "budget_token": "budget token"}
GROUPS = {"fail_stopped": "gagal, dihentikan", "fail_kept": "gagal, tidak dihentikan",
          "succ_stopped": "sukses, ikut dihentikan"}
CELLS = ["both", "only_d", "only_b", "neither"]
FULL = ["T", "U_mtok", "rep_frac_full", "max_err_streak_full", "steps_since_edit_full", "n_edits_full", "ran_test_full",
        "last_test_pass_full", "n_format_errors_full", "err_frac_full", "exit_limits", "exit_infra"] + \
    [f"flag_{c}" for c in CATS]
STOP = ["stop_step", "stop_frac", "cut_mtok", "cut_frac"] + [f"{m}_pre" for m in PREFIX_MEASURES] + \
    [f"flag_{c}_pre" for c in CATS]
BINARY = {"ran_test_full", "last_test_pass_full", "exit_limits", "exit_infra", "ran_test_pre", "last_test_pass_pre"} | \
    {f"flag_{c}" for c in CATS} | {f"flag_{c}_pre" for c in CATS}
N_CONTRIB = 10


# --- measures -------------------------------------------------------------------------------------------------

def build_measures(out: pd.DataFrame, steps: pd.DataFrame, runs: pd.DataFrame, rules: dict) -> pd.DataFrame:
    full = run_measures(steps, rules).set_index("run_id")
    for c in CATS:
        full[f"flag_{c}"] = full[f"onset_{c}"].notna().astype(float)
    r = runs.set_index("run_id")
    full["exit_status"] = r["exit_status"].reindex(full.index)
    full["exit_limits"] = (full["exit_status"] == "LimitsExceeded").astype(float)
    full["exit_infra"] = r["infra_error"].reindex(full.index).astype(bool).astype(float)
    o = out.copy()
    o["U_mtok"] = o["U_tok"] / 1e6
    o["cut_mtok"] = (o["U_tok"] - o["cost_tok"]) / 1e6
    o["cut_frac"] = (o["U_tok"] - o["cost_tok"]) / o["U_tok"]
    o["stop_frac"] = o["stop_step"] / o["T"]
    o["group"] = np.select([(o.label == 0) & o.stopped, (o.label == 0) & ~o.stopped, (o.label == 1) & o.stopped],
                           ["fail_stopped", "fail_kept", "succ_stopped"], "succ_kept")
    o = o.join(full, on="run_id")
    # prefix measures once per distinct (run_id, stop step)
    keys = o.loc[o["stopped"], ["run_id", "stop_step"]].drop_duplicates()
    pre = []
    g = {rid: x for rid, x in steps.groupby("run_id", sort=False)}
    for k, sub in keys.groupby("stop_step"):
        x = pd.concat([g[r] for r in sub["run_id"]], ignore_index=True)
        pre.append(stop_measures(x, pd.Series(k, index=sub["run_id"].to_numpy())).assign(stop_step=k))
    pre = pd.concat(pre, ignore_index=True)
    o = o.merge(pre, on=["run_id", "stop_step"], how="left")
    for c in CATS:
        o[f"flag_{c}_pre"] = np.where(o["stopped"], (o[f"onset_{c}"] <= o["stop_step"]).astype(float), np.nan)
    return o


def describe(x: pd.Series, m: str) -> str:
    x = x.dropna()
    if not len(x):
        return "–"
    if m in BINARY:
        return f"{x.mean():.2f}"
    q = np.percentile(x, [25, 50, 75])
    f = "{:.2f}" if m in ("rep_frac_full", "rep_frac_pre", "err_frac_full", "err_frac_pre", "stop_frac", "cut_frac",
                          "U_mtok", "cut_mtok") else "{:.0f}"
    return f"{f.format(q[1])} [{f.format(q[0])}, {f.format(q[2])}]"


# --- cross cells and tests -----------------------------------------------------------------------------------

def cross(o: pd.DataFrame) -> pd.DataFrame:
    """Failed runs, (d) vs (b), per scheme/rho: cell + measures at the stop of the rule that defines the cell."""
    out = []
    for (s, rho), g in o[o.label == 0].groupby(["scheme", "rho"]):
        b = g[g.config == "b"].set_index("run_id")
        d = g[g.config == "d"].set_index("run_id")
        cell = np.select([b.stopped & d.stopped.reindex(b.index), ~b.stopped & d.stopped.reindex(b.index),
                          b.stopped & ~d.stopped.reindex(b.index)], ["both", "only_d", "only_b"], "neither")
        cell = pd.Series(cell, index=b.index)
        src = pd.concat([d[cell.reindex(d.index).isin(["both", "only_d", "neither"])],
                         b[cell.reindex(b.index) == "only_b"]])
        src = src.assign(cell=cell.reindex(src.index), cut_mtok_b=b["cut_mtok"].reindex(src.index),
                         cut_mtok_d=d["cut_mtok"].reindex(src.index), stop_rule=np.where(
                             cell.reindex(src.index) == "only_b", "b", "d"))
        out.append(src.reset_index())
    return pd.concat(out, ignore_index=True)


def tests(cc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, rho), g in cc.groupby(["scheme", "rho"]):
        x, y = g[g.cell == "only_d"], g[g.cell == "only_b"]
        for m in FULL + STOP:
            p, r = rank_biserial(x[m], y[m])
            rows.append({"scheme": s, "rho": rho, "measure": m, "n_only_d": int(x[m].notna().sum()),
                         "n_only_b": int(y[m].notna().sum()), "median_only_d": x[m].median(),
                         "median_only_b": y[m].median(), "mean_only_d": x[m].mean(), "mean_only_b": y[m].mean(),
                         "p": p, "rank_biserial": r})
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby(["scheme", "rho"])["p"].transform(lambda p: pd.Series(holm(p.to_numpy()), index=p.index))
    return t


# --- pred_contrib ---------------------------------------------------------------------------------------------

def contrib(cc: pd.DataFrame, x1_preds, x1_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """pred_contrib of p' (success_stack) and ĉ (cost_H3) at the stop step, P2 rho 0.90 cells both/only_d/only_b."""
    cfg = merge_config(x1_cfg)
    sel = cc[(cc.scheme == "P2") & np.isclose(cc.rho, 0.90) & cc.cell.isin(["both", "only_d", "only_b"])]
    fd = FoldData()
    rows, check = [], []
    for fid, g in sel.groupby("fold_id"):
        frame = fd.frame(fid)
        is_train = (frame["role"] == "train").to_numpy()
        train = frame[is_train].reset_index(drop=True)
        pred = frame[~is_train].drop(columns=[c for c in EVAL_COLUMNS if c != "c_tok"]).reset_index(drop=True)
        both = pd.concat([train[["beh_last_error_type"]], pred[["beh_last_error_type"]]], ignore_index=True)
        col = collapse_rare_categories(both, np.r_[np.ones(len(train), bool), np.zeros(len(pred), bool)])
        pred["beh_last_error_type"] = col[len(train):]
        feats = main_features(train, cfg)
        del train, frame
        pp = pd.read_parquet(x1_preds / f"{fold_safe(fid)}.parquet", columns=["run_id", "step", "p_stack", "c_hat"])
        key = g[["run_id", "stop_step", "cell", "stop_rule"]].rename(columns={"stop_step": "step"})
        x = key.merge(pred, on=["run_id", "step"], how="left", validate="1:1").merge(pp, on=["run_id", "step"],
                                                                                    how="left", validate="1:1")
        mdir = MODELS / "x1_main" / X1.split("/")[1] / fold_safe(fid)
        stk = lgb.Booster(model_file=str(mdir / "success_stack.txt"))
        cst = lgb.Booster(model_file=str(mdir / "cost_H3.txt"))
        X = x[feats].assign(stack_c_hat=np.log1p(x["c_hat"].to_numpy()))
        assert stk.feature_name() == list(X.columns), fid
        p_re = stk.predict(X)
        check.append(np.abs(p_re - x["p_stack"].to_numpy()).max())
        for name, bst, XX in (("p_stack", stk, X), ("c_hat_H3", cst, x[feats])):
            assert bst.feature_name() == list(XX.columns), (fid, name)
            c = bst.predict(XX, pred_contrib=True)
            cdf = pd.DataFrame(c[:, :-1], columns=XX.columns)
            cdf["bias"] = c[:, -1]
            cdf = cdf.assign(model=name, cell=x["cell"].to_numpy(), stop_rule=x["stop_rule"].to_numpy(),
                             run_id=x["run_id"].to_numpy(), fold_id=fid, p_stack=x["p_stack"].to_numpy(),
                             c_hat=x["c_hat"].to_numpy())
            rows.append(cdf)
    allc = pd.concat(rows, ignore_index=True)
    return allc, {"max_abs_diff_p_stack_reproduced": float(np.max(check)), "n_folds": int(sel.fold_id.nunique())}


def contrib_tables(allc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = {"model", "cell", "stop_rule", "run_id", "fold_id", "p_stack", "c_hat", "bias"}
    top, share = [], []
    for (m, cell), g in allc.groupby(["model", "cell"]):
        f = [c for c in g.columns if c not in meta and g[c].notna().any()]
        a = g[f].abs().mean()
        s = g[f].mean()
        tot = a.sum()
        t = pd.DataFrame({"feature": a.index, "mean_abs": a.values, "mean": s.values, "share": (a / tot).values})
        t = t.sort_values("mean_abs", ascending=False).head(N_CONTRIB).assign(model=m, cell=cell, n=len(g),
                                                                               rank=range(1, N_CONTRIB + 1))
        top.append(t)
        grp = pd.Series({c: ("stack_c_hat" if c == "stack_c_hat" else c.split("_", 1)[0] + "_") for c in f})
        sh = (a.groupby(grp).sum() / tot).to_dict()
        share.append({"model": m, "cell": cell, "n": len(g), **{f"share_{k}": v for k, v in sh.items()},
                      "median_p_stack": g["p_stack"].median(), "median_c_hat_mtok": g["c_hat"].median() / 1e6})
    return pd.concat(top, ignore_index=True), pd.DataFrame(share)


# --- examples -------------------------------------------------------------------------------------------------

def examples(cc: pd.DataFrame, x1_preds, theta: dict) -> str:
    rng = np.random.default_rng(SEED)
    sel = cc[(cc.scheme == "P2") & np.isclose(cc.rho, 0.90)]
    L = ["# X4: contoh run (P2, ρ* = 0,90)", "",
         "Dipilih acak dengan seed EK3 (20261102) dari sel masing-masing, bukan dipilih manual. Tabel memuat step "
         "sampai step berhenti; run panjang diringkas menjadi 5 step pertama dan 15 step terakhir. `action_text` "
         "dipotong 100 karakter. Kolom (b) stop: 1 − p' ≥ θ_b; kolom (d) stop: p'/ĉ < τ_d (ambang kalibrasi fold, "
         "berlaku mulai k_min = 3).", ""]
    for cell in ("only_d", "only_b"):
        ids = np.sort(sel.loc[sel.cell == cell, "run_id"].to_numpy())
        rid = rng.choice(ids)
        r = sel[sel.run_id == rid].iloc[0]
        p = pd.read_parquet(x1_preds / f"{fold_safe(r.fold_id)}.parquet",
                            columns=["run_id", "step", "p_stack", "c_hat", "c_tok"])
        p = p[(p.run_id == rid) & (p.step <= r.stop_step)]
        txt = data.load_step_text(r.agent_id, ("action_text",), run_ids=[rid])
        st = data.load_steps(["action_category", "obs_status"], trim_after_submit=True)
        st = st[st.run_id == rid]
        x = p.merge(st, on=["run_id", "step"]).merge(txt, on=["run_id", "step"], how="left")
        tb, td = theta[(r.fold_id, "b")], theta[(r.fold_id, "d")]
        x["b_stop"] = ((1 - x.p_stack) >= tb) & (x.step >= 3)
        x["d_stop"] = ((x.p_stack / x.c_hat.clip(lower=1.0)) < td) & (x.step >= 3)
        if len(x) > 20:
            x = pd.concat([x.head(5), x.tail(15)])
        L += [f"## {'Hanya (d)' if cell == 'only_d' else 'Hanya (b)'}: `{rid}`", "",
              f"agent `{r.agent_id}`, T = {int(r['T'])} step, {r.U_mtok:.2f} Mtok, exit `{r.exit_status}`, berhenti "
              f"di step {int(r.stop_step)} ({r.stop_frac:.2f} T), token dipotong {r.cut_mtok:.2f} Mtok "
              f"({r.cut_frac:.2f}). Flag heuristik pada run lengkap: "
              + ", ".join(f"{c} {'ya' if r[f'flag_{c}'] else 'tidak'}" for c in CATS) + ".", "",
              "| step | kategori | action_text | obs_status | c_tok (k) | p' | ĉ (k) | (b) stop | (d) stop |",
              "|---|---|---|---|---|---|---|---|---|"]
        prev = None
        for s in x.itertuples():
            if prev is not None and s.step != prev + 1:
                L.append("| … | | | | | | | | |")
            prev = s.step
            a = ("" if not isinstance(s.action_text, str) else s.action_text[:100]).replace("|", "\\|") \
                .replace("\n", " ⏎ ")
            L.append(f"| {s.step} | {s.action_category} | {a} | {s.obs_status} | {s.c_tok / 1e3:.0f}k | "
                     f"{s.p_stack:.3f} | {s.c_hat / 1e3:.0f}k | {'ya' if s.b_stop else ''} | "
                     f"{'ya' if s.d_stop else ''} |")
        L.append("")
    return "\n".join(L)


# --- tables ---------------------------------------------------------------------------------------------------

LBL = {"T": "T (step)", "U_mtok": "total token (M)", "rep_frac_full": "fraksi perintah berulang",
       "max_err_streak_full": "error streak terpanjang", "steps_since_edit_full": "step sejak edit terakhir",
       "n_edits_full": "jumlah edit", "ran_test_full": "pernah test", "last_test_pass_full": "test terakhir pass",
       "n_format_errors_full": "FormatError", "err_frac_full": "fraksi step error", "exit_limits": "LimitsExceeded",
       "exit_infra": "infra", "flag_loop": "flag loop", "flag_error_streak": "flag error streak",
       "flag_no_progress": "flag no-progress", "stop_step": "step berhenti k", "stop_frac": "k / T",
       "cut_mtok": "token dipotong (M)", "cut_frac": "fraksi token dipotong",
       **{f"{m}_pre": f"{m} (prefix)" for m in PREFIX_MEASURES}, **{f"flag_{c}_pre": f"flag {c} ≤ k" for c in CATS}}


def tables_md(o: pd.DataFrame, cc: pd.DataFrame, t: pd.DataFrame, share, top, succ_agent) -> str:
    L = ["# X4: tabel", "",
         "Median [IQR]; kolom biner (pernah test, test terakhir pass, LimitsExceeded, infra, flag) = proporsi. Besaran "
         "`_full` dihitung pada run lengkap, `(prefix)` sampai step berhenti. Flag loop / error streak / no-progress "
         "adalah heuristik tanpa validasi precision (EK19). Ambang: kalibrasi X1 (cara (i), deployable).", ""]
    for s, rho in [("P2", 0.90), ("P2", 0.95), ("P1", 0.90), ("P1", 0.95)]:
        g = o[(o.scheme == s) & np.isclose(o.rho, rho)]
        tag = "utama" if (s, rho) == ("P2", 0.90) else "lampiran"
        for part, ms in (("run lengkap", FULL), ("titik berhenti", STOP)):
            L += [f"## Tabel 4a ({tag}): {s}, ρ* = {rho:.2f}, besaran {part}", "",
                  "| Aturan | Kelompok | n | " + " | ".join(LBL[m] for m in ms) + " |",
                  "|---|---|---|" + "---|" * len(ms)]
            for r in RULES:
                for grp, gl in GROUPS.items():
                    x = g[(g.config == r) & (g.group == grp)]
                    if part == "titik berhenti" and grp == "fail_kept":
                        continue
                    L.append(f"| {RULE_LABEL[r]} | {gl} | {len(x)} | " + " | ".join(describe(x[m], m) for m in ms)
                             + " |")
            L.append("")
        c = cc[(cc.scheme == s) & np.isclose(cc.rho, rho)]
        tot = c.U_mtok.sum()
        L += [f"## Tabel 4b ({tag}): {s}, ρ* = {rho:.2f}, run gagal, (d) vs (b)", "",
              f"Token run gagal total {tot:.0f} M. Besaran titik berhenti memakai step berhenti aturan yang "
              "mendefinisikan sel ((b) untuk \"hanya (b)\", (d) untuk sel lain).", "",
              "| Sel | n | token dipotong (d), M (% token gagal) | token dipotong (b), M (% token gagal) | "
              + " | ".join(LBL[m] for m in ["T", "U_mtok", "exit_limits", "rep_frac_full", "max_err_streak_full",
                                            "steps_since_edit_full", "ran_test_full", "stop_frac", "cut_frac",
                                            "rep_frac_pre", "steps_since_edit_pre"]) + " |",
              "|---|---|---|---|" + "---|" * 11]
        for cell in CELLS:
            x = c[c.cell == cell]
            L.append(f"| {cell} | {len(x)} | {x.cut_mtok_d.sum():.0f} ({100 * x.cut_mtok_d.sum() / tot:.1f}%) | "
                     f"{x.cut_mtok_b.sum():.0f} ({100 * x.cut_mtok_b.sum() / tot:.1f}%) | "
                     + " | ".join(describe(x[m], m) if not (cell == "neither" and m in STOP) else "–"
                                  for m in ["T", "U_mtok", "exit_limits", "rep_frac_full", "max_err_streak_full",
                                            "steps_since_edit_full", "ran_test_full", "stop_frac", "cut_frac",
                                            "rep_frac_pre", "steps_since_edit_pre"]) + " |")
        tt = t[(t.scheme == s) & np.isclose(t.rho, rho)]
        L += ["", f"### Uji Mann–Whitney hanya (d) vs hanya (b): {s}, ρ* = {rho:.2f}", "",
              "Semua besaran dilaporkan. Holm di dalam satu tabel. r = rank-biserial, positif berarti \"hanya (d)\" "
              "cenderung lebih besar. Besaran biner: mean = proporsi.", "",
              "| Besaran | n (d / b) | median (d / b) | mean (d / b) | r | p | p Holm |", "|---|---|---|---|---|---|---|"]
        for r in tt.itertuples():
            L.append(f"| {LBL[r.measure]} | {r.n_only_d} / {r.n_only_b} | {r.median_only_d:.3g} / {r.median_only_b:.3g}"
                     f" | {r.mean_only_d:.3g} / {r.mean_only_b:.3g} | {r.rank_biserial:+.2f} | {r.p:.2g} | "
                     f"{r.p_holm:.2g} |")
        L.append("")
    if share is not None:
        L += ["## pred_contrib pada step berhenti (P2, ρ* = 0,90)", "",
              "Rata-rata |kontribusi| (skala log-odds untuk p', skala log target relatif untuk ĉ H3), dihitung pada "
              "step berhenti aturan yang mendefinisikan sel. Pangsa = jumlah |kontribusi| per grup fitur dibagi total "
              "(tanpa bias).", "",
              "| Model | Sel | n | pangsa `cost_` | pangsa `beh_` | pangsa `stack_c_hat` | median p' | median ĉ (M) |",
              "|---|---|---|---|---|---|---|---|"]
        for r in share.itertuples():
            L.append(f"| {r.model} | {r.cell} | {r.n} | {getattr(r, 'share_cost_', 0):.2f} | "
                     f"{getattr(r, 'share_beh_', 0):.2f} | {getattr(r, 'share_stack_c_hat', 0):.2f} | "
                     f"{r.median_p_stack:.3f} | {r.median_c_hat_mtok:.2f} |")
        L += ["", "### 10 fitur teratas", ""]
        for (m, cell), g in top.groupby(["model", "cell"]):
            L.append(f"- **{m}, {cell}** (n = {g.n.iloc[0]}): " + "; ".join(
                f"`{r.feature}` {r.mean_abs:.3f} ({r.mean:+.3f})" for r in g.itertuples()))
        L.append("")
    L += ["## Run sukses yang ikut dihentikan, per agent (P2, ρ* = 0,90)", "",
          "| Agent | sukses | dihentikan (b) | dihentikan (d) | hanya (d) | median k/T (d) | median token dipotong (d), M |",
          "|---|---|---|---|---|---|---|"]
    for r in succ_agent.itertuples():
        L.append(f"| {r.agent_id} | {r.n_succ} | {r.stop_b} | {r.stop_d} | {r.only_d} | {r.stop_frac_d:.2f} | "
                 f"{r.cut_mtok_d:.2f} |")
    return "\n".join(L) + "\n"


def succ_by_agent(o: pd.DataFrame) -> pd.DataFrame:
    g = o[(o.scheme == "P2") & np.isclose(o.rho, 0.90) & (o.label == 1)]
    b = g[g.config == "b"].set_index("run_id")
    d = g[g.config == "d"].set_index("run_id")
    # stop_frac is NaN for runs (d) did not stop; cut only over runs (d) stopped
    x = d[["agent_id"]].assign(sb=b.stopped.reindex(d.index), sd=d.stopped, fr=d.stop_frac,
                               cut=d.cut_mtok.where(d.stopped))
    x["od"] = x.sd & ~x.sb
    return x.groupby("agent_id").agg(n_succ=("sd", "size"), stop_b=("sb", "sum"), stop_d=("sd", "sum"),
                                     only_d=("od", "sum"), stop_frac_d=("fr", "median"),
                                     cut_mtok_d=("cut", "median")).reset_index()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--skip-contrib", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    x1 = RESULTS / X1
    x1_cfg = yaml.safe_load((x1 / "config.yaml").read_text(encoding="utf8"))
    rules = load_rules(CONFIGS / "deviation_rules.yaml")
    cfg = {"experiment": "x4_deviation", "design": "EK19, objective measures, no annotation", "x1_run": X1,
           "rules": RULES, "rhos": [0.90, 0.95], "schemes": ["P2", "P1"], "seed": SEED, "deviation_rules": rules,
           "contrib": {"scheme": "P2", "rho": 0.90, "models": ["success_stack", "cost_H3"], "top": N_CONTRIB},
           "tests": "Mann-Whitney two-sided, Holm per scheme x rho, rank-biserial"}
    d = make_run_dir("x4_deviation", args.run_name)
    (d / "preds").rmdir()
    write_config(d, cfg)
    manifest = base_manifest()

    out = pd.read_parquet(x1 / "outcomes.parquet")
    out = out[out.config.isin(RULES)].reset_index(drop=True)
    theta = out.groupby(["fold_id", "config"])["theta"].first()
    runs = data.load_runs(["run_id", "exit_status", "infra_error"])
    steps = data.load_steps(STEP_COLS, trim_after_submit=True)
    steps = steps[steps.run_id.isin(set(out.run_id))].reset_index(drop=True)
    o = build_measures(out, steps, runs, rules)
    o.to_parquet(d / "run_measures.parquet", index=False)
    print(f"[measures] {len(o)} rows, {time.perf_counter() - t0:.0f} s", flush=True)

    cc = cross(o)
    cc.to_csv(d / "cross_cells.csv", index=False)
    t = tests(cc)
    t.to_csv(d / "stats_tests.csv", index=False)
    sa = succ_by_agent(o)
    sa.to_csv(d / "succ_stopped_agent.csv", index=False)

    share = top = None
    if not args.skip_contrib:
        allc, info = contrib(cc, x1 / "preds", x1_cfg)
        manifest["contrib_check"] = info
        print(f"[contrib] {info}, {time.perf_counter() - t0:.0f} s", flush=True)
        top, share = contrib_tables(allc)
        top.to_csv(d / "contrib_top.csv", index=False)
        share.to_csv(d / "contrib_share.csv", index=False)
    (d / "tables.md").write_text(tables_md(o, cc, t, share, top, sa), encoding="utf8")
    (d / "examples.md").write_text(examples(cc, x1 / "preds", theta.to_dict()), encoding="utf8")
    manifest.update(finished_at=now_iso(), seconds=round(time.perf_counter() - t0))
    write_manifest_json(d, manifest)
    print(f"done {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
