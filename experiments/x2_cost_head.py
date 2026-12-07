"""X2 (task 04): quality of the Remaining-Cost Heads and their effect on stop decisions.

Model stage, per fold (P1: 12, P2: 60):
  - every head in the config is fitted on the fold's usable `train` rows and predicts `calib` + `test` rows;
  - P2 only (EK13): the fold's train runs are split 80/20 by instance_id; every head is refitted on the 80% and
    predicts the 20% (validation). Text (task_) and the rare-category collapse are refitted on the 80% too.
  - p / p_stack for rule (d) are read from the gate run with the same beh_ + cost_ features (not refitted).
Rule stage: cost-only rules in three scales per head + (d) per head + oracle cost-only in the same scales + budget
caps, calibrated on calib, evaluated on test (pipeline.run_rule_stage). Validation: cost-only rules calibrated and
evaluated on the validation rows of each P2 fold; the head for X1 is picked there (EK13 revised).

Usage:
  python experiments/x2_cost_head.py [--config configs/x2_cost_head.yaml] [--folds ...] [--run-name <name>] [--resume]
  python experiments/x2_cost_head.py --summary-only --run-name <name>
"""
from __future__ import annotations

import argparse
import sys
import gc
import math
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from caramel import SEED, data  # noqa: E402
from caramel.features import collapse_rare_categories  # noqa: E402
from caramel.heads import CostHead, internal_split, load_lgbm_params  # noqa: E402
from caramel.io import (  # noqa: E402
    atomic_write_parquet, base_manifest, default_run_name, now_iso, prepare_run_dir, preds_complete,
    preds_path, read_manifest_json, write_manifest_json,
)
from caramel.paths import CONFIGS, RESULTS  # noqa: E402
from caramel.pipeline import EVAL_COLUMNS, FoldData, evaluate_fold, main_features, run_rule_stage  # noqa: E402
from caramel.text import TextFeaturizer  # noqa: E402
from caramel.evaluation import summarize  # noqa: E402

SCALE_LABEL = {"co": "absolut ĉ ≥ θ", "cr": "relatif ĉ/c_k ≥ θ", "cn": "ternormalisasi ĉ/tok_in₁ ≥ θ"}


# --- config helpers -------------------------------------------------------------------------------------------

def load_cfg(path) -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf8"))
    cfg["lgbm"] = load_lgbm_params()
    return cfg


def head_names(cfg) -> list[str]:
    return [h["name"] for h in cfg["heads"]]


def rule_list(cfg) -> list[str]:
    rules = [f"{s}:c_hat_{h}" for h in head_names(cfg) for s in cfg["scales"]]
    rules += [f"{cfg['value_rule']}:c_hat_{h}" for h in head_names(cfg)]
    rules += [f"{s}:C_tok" for s in cfg["scales"]] + list(cfg["baselines"])
    return rules


def pair_list(cfg) -> list[list[str]]:
    pairs = []
    for h in head_names(cfg):
        for s in cfg["scales"]:
            pairs += [[f"{s}:c_hat_{h}", f"{s}:C_tok"], [f"{s}:c_hat_{h}", "budget_token"]]
        pairs.append([f"{cfg['value_rule']}:c_hat_{h}", "budget_token"])
    for h in head_names(cfg):
        if h.endswith("_task"):
            base = h[: -len("_task")]
            pairs += [[f"{s}:c_hat_{h}", f"{s}:c_hat_{base}"] for s in cfg["scales"]]
    return pairs


def stage_cfg(cfg) -> dict:
    """Config for pipeline.run_rule_stage (rules, pairs, no p-diagnostics)."""
    return {"k_min": cfg["k_min"], "rhos": cfg["rhos"], "weighting": cfg["weighting"], "rules": rule_list(cfg),
            "pairs": pair_list(cfg), "n_boot": cfg["n_boot"], "diagnostics": False}


# --- model stage ----------------------------------------------------------------------------------------------

def tok_in1_table(verify=True) -> pd.DataFrame:
    """tokens_in of each run's first step (legal: step 1 <= k for every k)."""
    s = data.load_steps(["tokens_in"], trim_after_submit=True, verify=verify)
    s = s.sort_values(["run_id", "step"]).drop_duplicates("run_id")
    return s[["run_id"]].assign(tok_in1=s["tokens_in"].astype("float64").to_numpy())


def fit_heads(train: pd.DataFrame, pred: pd.DataFrame, cfg: dict, verify=True) -> tuple[pd.DataFrame, dict]:
    """Fit every configured head on usable rows of `train`, predict `pred` (eval columns already stripped).
    Preprocessing (task_ text, rare error-type collapse) is fitted on `train` only."""
    train, pred = train.reset_index(drop=True), pred.reset_index(drop=True)
    info, t0 = {}, time.perf_counter()
    if any("task_" in h["groups"] for h in cfg["heads"]):
        tf = TextFeaturizer(verify=verify, groups=("task_",), **cfg["text"]).fit(train)
        train = pd.concat([train, tf.transform(train).drop(columns=["run_id", "step"])], axis=1)
        pred = pd.concat([pred, tf.transform(pred).drop(columns=["run_id", "step"])], axis=1)
    info["text_s"] = round(time.perf_counter() - t0, 1)
    both = pd.concat([train[["beh_last_error_type"]], pred[["beh_last_error_type"]]], ignore_index=True)
    col = collapse_rare_categories(both, np.r_[np.ones(len(train), bool), np.zeros(len(pred), bool)])
    train["beh_last_error_type"] = col[: len(train)]
    pred["beh_last_error_type"] = col[len(train):]

    tr = train[train["usable_for_cost_head"].astype(bool)].reset_index(drop=True)
    out = pd.DataFrame(index=pred.index)
    for h in cfg["heads"]:
        t1 = time.perf_counter()
        feats = main_features(tr, {"feature_groups": h["groups"], "drop_features": []}) if h["groups"] else []
        head = CostHead(h["variant"], feats, cfg["lgbm"]).fit(tr)
        val, qs = head.predict(pred, quantiles=True)
        out[f"c_hat_{h['name']}"] = val
        for q, x in (qs or {}).items():
            out[f"c_hat_{h['name']}_q{int(round(q * 100))}"] = x
        info[f"{h['name']}_s"] = round(time.perf_counter() - t1, 1)
        info[f"{h['name']}_n_features"] = len(feats)
        it = getattr(getattr(head, "booster_", None), "best_iteration", None)
        if it is not None:
            info[f"{h['name']}_best_iter"] = int(it)
    return out, info


def val_path(run_dir, fid):
    return run_dir / "preds_val" / f"{fid.replace(':', '__')}.parquet"


def fold_done(run_dir, fid, cfg) -> bool:
    ok = preds_complete(run_dir, fid)
    if fid.split(":")[0] in cfg["internal_val"]["schemes"]:
        p = val_path(run_dir, fid)
        ok = ok and p.exists()
    return ok


def run_fold(fid, fd: FoldData, tin: pd.DataFrame, cfg: dict, run_dir, verify=True) -> dict:
    frame = fd.frame(fid).merge(tin, on="run_id", how="left")
    is_train = (frame["role"] == "train").to_numpy()
    train = frame[is_train].reset_index(drop=True)
    strip = [c for c in EVAL_COLUMNS if c != "c_tok"]
    pred_in = frame[~is_train].drop(columns=strip).reset_index(drop=True)
    info: dict = {}

    c_hat, info["main"] = fit_heads(train, pred_in, cfg, verify)
    keep = ["run_id", "step", "role", "agent_id", "instance_id", "tok_in1", "c_tok", "beh_flag_loop",
            "beh_flag_error_streak", "beh_flag_no_progress"]
    out = pd.concat([pred_in[keep], c_hat], axis=1)
    ev = frame.loc[~is_train, ["run_id", "step"] + strip]
    out = out.merge(ev, on=["run_id", "step"], how="left")
    gate = pd.read_parquet(preds_path(RESULTS / cfg["gate_run"], fid), columns=["run_id", "step", "p", "p_stack",
                                                                                 "c_hat"])
    out = out.merge(gate.rename(columns={"c_hat": "c_hat_gate"}), on=["run_id", "step"], how="left")
    if out[["p", "p_stack"]].isna().any().any():
        raise RuntimeError(f"{fid}: gate predictions missing for some calib/test rows")
    if "c_hat_H2" in out:  # sanity: H2 here must reproduce the gate's H2 (same features, seed, params)
        info["h2_vs_gate_max_rel_diff"] = float((out["c_hat_H2"] / out["c_hat_gate"] - 1).abs().max())
    out = out.drop(columns="c_hat_gate")
    out.insert(0, "fold_id", fid)
    atomic_write_parquet(out, preds_path(run_dir, fid))

    if fid.split(":")[0] in cfg["internal_val"]["schemes"]:
        vmask = internal_split(train["instance_id"], cfg["internal_val"]["frac"], SEED)
        fit_part = train[~vmask].reset_index(drop=True)
        val_in = train[vmask].drop(columns=strip).reset_index(drop=True)
        vc, info["val"] = fit_heads(fit_part, val_in, cfg, verify)
        vo = pd.concat([val_in[["run_id", "step", "agent_id", "instance_id", "tok_in1", "c_tok"]], vc], axis=1)
        vo = vo.merge(train.loc[vmask, ["run_id", "step"] + strip], on=["run_id", "step"], how="left")
        vo.insert(0, "fold_id", fid)
        info["val_n_runs"] = int(vo["run_id"].nunique())
        info["val_n_instances"] = int(vo["instance_id"].nunique())
        info["val_overlap_instances_fit"] = int(len(set(vo["instance_id"]) & set(fit_part["instance_id"])))
        val_path(run_dir, fid).parent.mkdir(exist_ok=True)
        atomic_write_parquet(vo, val_path(run_dir, fid))
    return info


def run_model_stage(cfg, folds, run_dir, resume, verify=True):
    old = read_manifest_json(run_dir) if resume else None
    man = base_manifest(folds)
    if old:
        if old.get("data_manifest_sha256") != man["data_manifest_sha256"]:
            raise RuntimeError("data checksum changed since this run started; stop and report")
        man["started_at"] = old["started_at"]
        man["resumed_at"] = old.get("resumed_at", []) + [now_iso()]
        man["fold_seconds"], man["fold_info"] = old.get("fold_seconds", {}), old.get("fold_info", {})
    else:
        man["fold_info"] = {}
    man["gate_run"] = cfg["gate_run"]
    todo = [f for f in folds if not (resume and fold_done(run_dir, f, cfg))]
    print(f"[model] {len(folds) - len(todo)} folds done, {len(todo)} to run", flush=True)
    write_manifest_json(run_dir, man)
    if todo:
        fd, tin, proc = FoldData(verify=verify), tok_in1_table(verify), psutil.Process()
        for fid in todo:
            t0 = time.perf_counter()
            info = run_fold(fid, fd, tin, cfg, run_dir, verify)
            info["seconds"] = round(time.perf_counter() - t0, 1)
            info["rss_gb"] = round(proc.memory_info().rss / 2 ** 30, 2)
            man["fold_info"][fid], man["fold_seconds"][fid] = info, info["seconds"]
            write_manifest_json(run_dir, man)
            done = sum(fold_done(run_dir, f, cfg) for f in folds)
            print(f"[model] {fid}: {info['seconds']} s, rss {info['rss_gb']} GB, {done}/{len(folds)}", flush=True)
            gc.collect()
    man["finished_at"] = now_iso()
    write_manifest_json(run_dir, man)


# --- quality --------------------------------------------------------------------------------------------------

def _q_rows(t: pd.DataFrame, q: float) -> pd.DataFrame:
    k = np.ceil(q * t["T"].to_numpy()).astype(int)
    return t[t["step"].to_numpy() == np.maximum(k, 1)]


def quality(run_dir, cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Test rows, usable_for_cost_head: MAE, bias, Spearman, MAE/MAE(B1); per trajectory fraction; per agent;
    H4 80% interval coverage. Also bias curve on a q grid (figure)."""
    heads = head_names(cfg)
    cols = ["fold_id", "run_id", "step", "role", "agent_id", "T", "C_tok", "usable_for_cost_head"] + \
        [f"c_hat_{h}" for h in heads] + [c for c in ("c_hat_H4_q10", "c_hat_H4_q90")]
    parts = []
    for f in sorted((run_dir / "preds").glob("*.parquet")):
        p = pd.read_parquet(f, columns=cols)
        parts.append(p[(p.role == "test") & p.usable_for_cost_head.astype(bool)])
    t = pd.concat(parts, ignore_index=True)
    t["scheme"] = t["fold_id"].str.split(":").str[0]
    rows, agent_rows, curve = [], [], []
    for scheme, g in t.groupby("scheme"):
        C = g["C_tok"].to_numpy(dtype="float64")
        mae_b1 = float(np.abs(g["c_hat_B1"] - C).mean()) if "c_hat_B1" in g else np.nan
        for h in heads:
            x = g[f"c_hat_{h}"].to_numpy(dtype="float64")
            r = {"scheme": scheme, "head": h, "slice": "all", "n_rows": len(g), "mae_tok": float(np.abs(x - C).mean()),
                 "bias_tok": float((x - C).mean()), "spearman": float(spearmanr(x, C).statistic)}
            r["mae_rel_B1"] = r["mae_tok"] / mae_b1
            rows.append(r)
            for q in (0.25, 0.5, 0.75):
                gq = _q_rows(g, q)
                xq, Cq = gq[f"c_hat_{h}"].to_numpy(), gq["C_tok"].to_numpy(dtype="float64")
                rows.append({"scheme": scheme, "head": h, "slice": f"q{q}", "n_rows": len(gq),
                             "mae_tok": float(np.abs(xq - Cq).mean()), "bias_tok": float((xq - Cq).mean()),
                             "spearman": float(spearmanr(xq, Cq).statistic)})
            for agent, ga in g.groupby("agent_id"):
                xa, Ca = ga[f"c_hat_{h}"].to_numpy(), ga["C_tok"].to_numpy(dtype="float64")
                agent_rows.append({"scheme": scheme, "head": h, "agent_id": agent, "n_rows": len(ga),
                                   "mae_tok": float(np.abs(xa - Ca).mean()), "bias_tok": float((xa - Ca).mean())})
            for q in np.round(np.arange(0.05, 1.0, 0.05), 2):
                gq = _q_rows(g, q)
                curve.append({"scheme": scheme, "head": h, "q": q,
                              "bias_tok": float((gq[f"c_hat_{h}"] - gq["C_tok"]).mean())})
        if "c_hat_H4_q10" in g:
            inside = (g["C_tok"] >= g["c_hat_H4_q10"]) & (g["C_tok"] <= g["c_hat_H4_q90"])
            rows.append({"scheme": scheme, "head": "H4", "slice": "coverage80", "n_rows": len(g),
                         "coverage": float(inside.mean())})
            for agent, ia in inside.groupby(g["agent_id"]):
                agent_rows.append({"scheme": scheme, "head": "H4", "agent_id": agent, "n_rows": len(ia),
                                   "coverage80": float(ia.mean())})
    q, qa, qc = pd.DataFrame(rows), pd.DataFrame(agent_rows), pd.DataFrame(curve)
    q.to_csv(run_dir / "quality.csv", index=False)
    qa.to_csv(run_dir / "quality_per_agent.csv", index=False)
    qc.to_csv(run_dir / "bias_curve.csv", index=False)
    return q, qa, qc


# --- internal validation (EK13) -------------------------------------------------------------------------------

def validation(run_dir, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per P2 fold: cost-only rules calibrated and evaluated on the validation rows (EK13 revised).
    Savings = mean over folds of the fold's pooled savings; recall pooled / per agent over all folds' outcomes."""
    heads = head_names(cfg)
    rules = [f"{s}:c_hat_{h}" for h in heads for s in cfg["scales"]]
    outs, maes = [], []
    for f in sorted((run_dir / "preds_val").glob("*.parquet")):
        v = pd.read_parquet(f)
        both = pd.concat([v.assign(role="calib"), v.assign(role="test")], ignore_index=True)
        o = evaluate_fold(both, rules, cfg["rhos"], cfg["k_min"], cfg["weighting"])
        o.insert(0, "fold_id", v["fold_id"].iloc[0])
        outs.append(o)
        u = v[v["usable_for_cost_head"].astype(bool)]
        maes.append({"fold_id": v["fold_id"].iloc[0], **{h: float((u[f"c_hat_{h}"] - u["C_tok"]).abs().mean())
                                                         for h in heads}})
    out = pd.concat(outs, ignore_index=True)
    out.to_parquet(run_dir / "val_outcomes.parquet", index=False)
    mae = pd.DataFrame(maes).set_index("fold_id").mean()
    rows = []
    for (cfg_name, rho), g in out.groupby(["config", "rho"]):
        per_fold = g.groupby("fold_id").apply(lambda x: summarize(x)["savings_tok"], include_groups=False)
        pa = {a: summarize(ga)["recall"] for a, ga in g.groupby("agent_id")}
        amin = min(pa, key=pa.get)
        s = summarize(g)
        scale, col = cfg_name.split(":", 1)
        h = col[len("c_hat_"):]
        rows.append({"head": h, "scale": scale, "rho": rho, "savings_tok_foldmean": float(per_fold.mean()),
                     "savings_tok_foldsd": float(per_fold.std()), "savings_tok_pooled": s["savings_tok"],
                     "recall": s["recall"], "recall_min_agent": pa[amin], "recall_min_agent_id": amin,
                     "val_mae_tok": float(mae[h])})
    sel = pd.DataFrame(rows).sort_values(["scale", "rho", "head"])
    sel.to_csv(run_dir / "val_selection.csv", index=False)
    return sel, mae


def pick_head(sel: pd.DataFrame, cfg) -> dict:
    c = cfg["select"]
    g = sel[(sel.scale == c["scale"]) & np.isclose(sel.rho, c["rho"])].copy()
    ok = g[g.recall_min_agent >= c["min_agent_recall"]]
    if ok.empty:
        return {"head": None, "reason": f"tidak ada head dengan recall agent minimum ≥ {c['min_agent_recall']}"}
    best = ok.savings_tok_foldmean.max()
    tied = ok[100 * (best - ok.savings_tok_foldmean) <= c["tie_pp"]]
    win = tied.sort_values("val_mae_tok").iloc[0]
    return {"head": win["head"], "tied": sorted(tied["head"]), "n_eligible": len(ok), "row": win.to_dict()}


# --- figures --------------------------------------------------------------------------------------------------

def figures(run_dir, cfg, q, m, qc):
    heads = head_names(cfg)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    qa = q[(q.scheme == "P2") & (q.slice == "all")].set_index("head")
    for rule, mk in (("co", "o"), (cfg["value_rule"], "s")):
        xs, ys = [], []
        for h in heads:
            r = m[(m.scheme == "P2") & (m.config == f"{rule}:c_hat_{h}") & np.isclose(m.rho, 0.90) &
                  (m.metric == "savings_tok")]
            if len(r):
                xs.append(qa.loc[h, "mae_tok"] / 1e6)
                ys.append(100 * r.value.iloc[0])
                ax.annotate(h, (xs[-1], ys[-1]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        ax.scatter(xs, ys, marker=mk, label="cost-only (abs.)" if rule == "co" else f"rule ({rule})")
    ax.set_xlabel("MAE of ĉ on test rows (million tokens)")
    ax.set_ylabel("Savings@0.90 (% tokens)")
    ax.set_title("P2: cost-head error vs. savings")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_mae_vs_savings_P2.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, s in zip(axes, ("P1", "P2")):
        for h in heads:
            c = qc[(qc.scheme == s) & (qc["head"] == h)]
            ax.plot(c.q, c.bias_tok / 1e6, label=h, lw=1.2)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f"{s}: bias of ĉ along the trajectory")
        ax.set_xlabel("trajectory fraction q (k = ceil(q·T))")
        ax.set_ylabel("mean(ĉ − C) (million tokens)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_bias_curve.png", dpi=150)
    plt.close(fig)


# --- summary --------------------------------------------------------------------------------------------------

def pp(x):
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f}"


def write_summary(run_dir, cfg) -> str:
    m = pd.read_csv(run_dir / "metrics.csv")
    pa = pd.read_csv(run_dir / "per_agent.csv")
    q, qa, qc = quality(run_dir, cfg)
    sel, val_mae = validation(run_dir, cfg)
    pick = pick_head(sel, cfg)
    figures(run_dir, cfg, q, m, qc)
    heads, scales, vr = head_names(cfg), cfg["scales"], cfg["value_rule"]
    man = read_manifest_json(run_dir)

    def get(s, c, r, k):
        x = m[(m.scheme == s) & (m.config == c) & (m.metric == k) & np.isclose(m.rho, r)]
        return x.iloc[0] if len(x) else None

    def minag(s, c, r):
        g = pa[(pa.scheme == s) & (pa.config == c) & np.isclose(pa.rho, r)]
        if g.empty:
            return None, "–"
        i = g.recall.idxmin()
        return g.recall[i], g.agent_id[i]

    def cell(s, c, r):
        sv, bt, rc = get(s, c, r, "savings_tok"), get(s, c, r, "savings_tok_boot"), get(s, c, r, "recall")
        if sv is None:
            return "– | – | –"
        mv, ma = minag(s, c, r)
        return f"{pp(sv.value)} [{pp(bt.ci_low)}, {pp(bt.ci_high)}] | {rc.value:.3f} | {mv:.3f} ({ma})"

    def gain(s, a, b, r):
        g = get(s, f"{a}-{b}", r, "gain_savings_tok")
        return (None, "–") if g is None else (g.value, f"{pp(g.value)} [{pp(g.ci_low)}, {pp(g.ci_high)}]")

    def qrow(s, h):
        x = q[(q.scheme == s) & (q["head"] == h) & (q.slice == "all")]
        return x.iloc[0] if len(x) else None

    fs = list(man["fold_seconds"].values())
    L = [f"# X2: Remaining-Cost Head — `{run_dir.name}`", "",
         "Head biaya H1 (Tweedie), H2 (log1p + smearing), H3 (target relatif), H4 (quantile, ĉ = median), "
         "B1 (rata-rata per k), B2 (α·c_k), B3 (regresi linear pada `cost_`), semua dengan `beh_` + `cost_` "
         "(EK7 direvisi), ditambah H2_task dan H3_task (`beh_` + `cost_` + `task_`, SVD teks task di-fit per fold "
         f"pada train). p dan p_stack untuk (d) dipakai ulang dari `{cfg['gate_run']}` (fitur sama; p_stack di-stack "
         "pada ĉ H2, jadi (d) dengan head lain memakai p_stack yang sama dan hanya mengganti ĉ). Kalibrasi stratified "
         f"per agent, k_min = {cfg['k_min']}. Savings = % token, CI bootstrap berpasangan per `instance_id` "
         f"({cfg['n_boot']}×). Recall = fraksi run uji sukses (usable) yang tidak dihentikan; recall agent minimum "
         "wajib (EK17). MAE/bias ĉ: baris test `usable_for_cost_head`, skala token, rata-rata per baris (step).", "",
         "Aturan cost-only: absolut ĉ_k ≥ θ; relatif ĉ_k / c_k ≥ θ; ternormalisasi ĉ_k / tok_in₁ ≥ θ (tok_in₁ = "
         "`tokens_in` step 1 run itu). Oracle O-cost-only: aturan yang sama dengan C_k (sisa biaya sebenarnya) "
         "menggantikan ĉ_k.", ""]
    if "h2_vs_gate_max_rel_diff" in next(iter(man["fold_info"].values()), {}):
        d = max(v.get("h2_vs_gate_max_rel_diff", np.nan) for v in man["fold_info"].values())
        L += [f"Cek reproduksi: ĉ H2 di run ini vs ĉ H2 gate, selisih relatif maksimum {d:.2e} di semua fold.", ""]
    L += [f"Waktu model stage: {sum(fs) / 3600:.2f} jam total, median {np.median(fs):.0f} s per fold.", ""]

    for s in cfg["schemes"]:
        L += [f"## {s}: Savings, recall, kualitas ĉ", "",
              "| Head | Aturan | Sav@0,90 [CI] | Recall pooled | Recall agent min | Sav@0,95 [CI] | Recall pooled | "
              "Recall agent min | MAE ĉ (tok) | Bias ĉ (tok) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for h in heads:
            qr = qrow(s, h)
            mae = f"{qr.mae_tok:,.0f} | {qr.bias_tok:,.0f}" if qr is not None else "– | –"
            for rname, lab in [(f"{sc}:c_hat_{h}", f"cost-only {SCALE_LABEL[sc]}") for sc in scales] + \
                    [(f"{vr}:c_hat_{h}", f"({vr}) p_stack/ĉ < τ")]:
                L.append(f"| {h} | {lab} | {cell(s, rname, 0.90)} | {cell(s, rname, 0.95)} | {mae} |")
        for sc in scales:
            L.append(f"| oracle | O-cost-only {SCALE_LABEL[sc]} | {cell(s, f'{sc}:C_tok', 0.90)} | "
                     f"{cell(s, f'{sc}:C_tok', 0.95)} | – | – |")
        for b in cfg["baselines"]:
            L.append(f"| baseline | {b} | {cell(s, b, 0.90)} | {cell(s, b, 0.95)} | – | – |")
        L.append("")

    L += ["## Kualitas prediksi ĉ (test, usable_for_cost_head)", "",
          "| Skema | Head | MAE (tok) | Bias (tok) | Spearman ρ | MAE / MAE(B1) | MAE q0,25 | MAE q0,50 | MAE q0,75 | "
          "Bias q0,25 | Bias q0,50 | Bias q0,75 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in cfg["schemes"]:
        for h in heads:
            a = qrow(s, h)
            sl = {r.slice: r for r in q[(q.scheme == s) & (q["head"] == h)].itertuples()}
            L.append(f"| {s} | {h} | {a.mae_tok:,.0f} | {a.bias_tok:,.0f} | {a.spearman:.3f} | {a.mae_rel_B1:.3f} | "
                     + " | ".join(f"{sl[f'q{x}'].mae_tok:,.0f}" for x in (0.25, 0.5, 0.75)) + " | "
                     + " | ".join(f"{sl[f'q{x}'].bias_tok:,.0f}" for x in (0.25, 0.5, 0.75)) + " |")
    cov = q[q.slice == "coverage80"]
    if len(cov):
        L += ["", "Coverage interval 80% H4 (q0,1–q0,9), target 0,80: " + ", ".join(
            f"{r.scheme} {r.coverage:.3f}" for r in cov.itertuples()) + ". Per agent (min–max): " + ", ".join(
            f"{s} {g.coverage80.min():.3f}–{g.coverage80.max():.3f}"
            for s, g in qa[qa.coverage80.notna()].groupby("scheme")) + " (`quality_per_agent.csv`)."]
    L += ["", "MAE dan bias per agent: `quality_per_agent.csv`. Kurva bias per fraksi trajektori: `fig_bias_curve.png`, "
          "`bias_curve.csv`. MAE vs Savings@0,90 P2: `fig_mae_vs_savings_P2.png`.", ""]

    # validation / EK13
    c = cfg["select"]
    v = sel[(sel.scale == c["scale"]) & np.isclose(sel.rho, c["rho"])].sort_values("savings_tok_foldmean",
                                                                                    ascending=False)
    L += ["## Pemilihan head untuk X1 (EK13 direvisi): validasi internal P2", "",
          f"Per fold P2, 20% `instance_id` dari run `train` disisihkan; head dilatih ulang pada 80% sisanya (teks task "
          f"dan kategori langka juga di-fit ulang di 80%). Aturan cost-only dikalibrasi dan dievaluasi pada baris "
          f"validasi yang sama (sesuai task 04), sehingga recall pooled ≈ ρ* menurut konstruksi; yang membedakan "
          f"head adalah savings dan recall agent minimum. Savings = rata-rata savings per fold (60 fold); recall "
          f"dari gabungan outcome semua fold (run yang sama bisa muncul di beberapa fold). Syarat: recall agent "
          f"minimum ≥ {c['min_agent_recall']}; seri = selisih ≤ {c['tie_pp']} pp, diputus dengan MAE validasi.", "",
          f"| Head | Savings@{c['rho']:.2f} rata-rata fold (SD) | Recall pooled | Recall agent min | MAE validasi (tok) "
          "| Memenuhi syarat |", "|---|---|---|---|---|---|"]
    for r in v.itertuples():
        L.append(f"| {r.head} | {pp(r.savings_tok_foldmean)} ({pp(r.savings_tok_foldsd)}) | {r.recall:.3f} | "
                 f"{r.recall_min_agent:.3f} ({r.recall_min_agent_id}) | {r.val_mae_tok:,.0f} | "
                 f"{'ya' if r.recall_min_agent >= c['min_agent_recall'] else 'tidak'} |")
    if pick["head"]:
        L += ["", f"**Pilihan mekanis EK13:** {pick['head']} (memenuhi syarat: {pick['n_eligible']} head; seri dengan: "
              f"{', '.join(pick['tied'])}). Dicatat di `decisions.md` bagian Usulan revisi; konfirmasi oleh user."]
    else:
        L += ["", f"**Pilihan mekanis EK13:** tidak ada pilihan, {pick['reason']}. Perlu keputusan user."]
    L += ["", "Skala lain di validasi (ρ* = 0,90): `val_selection.csv`.", ""]

    # answers
    L += ["## Jawaban", ""]
    # (i)
    rows = []
    for h in heads:
        for sc in scales:
            gv, gs = gain("P2", f"{sc}:c_hat_{h}", f"{sc}:C_tok", 0.90)
            sv = get("P2", f"{sc}:c_hat_{h}", 0.90, "savings_tok")
            o_abs = get("P2", "co:C_tok", 0.90, "savings_tok")
            if gv is not None:
                rows.append((gv, h, sc, gs, sv.value - o_abs.value))
    rows.sort(key=lambda x: -x[0])
    L += ["**(i) Terdekat ke O-cost-only (P2, ρ* = 0,90).** Selisih savings head − oracle skala yang sama (pp, CI), "
          "dan selisih ke O-cost-only absolut (pp, tanpa CI), lima teratas:", "",
          "| Head | Skala | − oracle skala sama [CI] | − O-cost-only absolut |", "|---|---|---|---|"]
    for gv, h, sc, gs, dabs in rows[:5]:
        L.append(f"| {h} | {SCALE_LABEL[sc]} | {gs} | {pp(dabs)} |")
    if rows:
        gv, h, sc, gs, dabs = rows[0]
        L += ["", f"Terdekat: {h} dengan skala {SCALE_LABEL[sc]}, {gs} pp dari oracle skala yang sama."]
    L.append("")
    # (ii)
    bt = {r: get("P2", "budget_token", r, "savings_tok") for r in cfg["rhos"]}
    L += [f"**(ii) Mengalahkan budget token di P2 dengan recall agent minimum ≥ {c['min_agent_recall']}.** Budget "
          "token: " + ", ".join(f"ρ*={r:.2f} {pp(bt[r].value)}% (recall agent min {minag('P2', 'budget_token', r)[0]:.3f})"
                               for r in cfg["rhos"]) + ".", ""]
    for r in cfg["rhos"]:
        hits = []
        for h in heads:
            for rn in [f"{sc}:c_hat_{h}" for sc in scales] + [f"{vr}:c_hat_{h}"]:
                sv = get("P2", rn, r, "savings_tok")
                mv, ma = minag("P2", rn, r)
                if sv is None or mv is None:
                    continue
                if sv.value > bt[r].value and mv >= c["min_agent_recall"]:
                    hits.append(f"{rn} ({pp(sv.value)}%, Δ {gain('P2', rn, 'budget_token', r)[1]} pp, recall agent "
                                f"min {mv:.3f} {ma})")
        L.append(f"- ρ* = {r:.2f}: " + ("; ".join(hits) if hits else "tidak ada aturan berbasis head yang memenuhi "
                                                                       "kedua syarat."))
    L.append("")
    # (iii)
    L += ["**(iii) Apakah `task_` membantu cost head.**", "",
          "| Pasangan | Skema | MAE tanpa → dengan task_ (tok) | MAE validasi P2 tanpa → dengan | "
          "Δ Savings@0,90 cost-only absolut (dengan − tanpa) [CI] | Δ relatif | Δ ternormalisasi |",
          "|---|---|---|---|---|---|---|"]
    for h in heads:
        if not h.endswith("_task"):
            continue
        b = h[: -len("_task")]
        for s in cfg["schemes"]:
            qa_, qb_ = qrow(s, b), qrow(s, h)
            vm = f"{val_mae[b]:,.0f} → {val_mae[h]:,.0f}" if s == "P2" else "–"
            L.append(f"| {h} vs {b} | {s} | {qa_.mae_tok:,.0f} → {qb_.mae_tok:,.0f} | {vm} | "
                     + " | ".join(gain(s, f"{sc}:c_hat_{h}", f"{sc}:c_hat_{b}", 0.90)[1] for sc in scales) + " |")
    L += ["", "Di P1 task uji terlihat di train (agent lain), di P2 tidak. Bandingkan arah perubahan MAE dan savings "
          "di kedua skema dan di validasi P2.", ""]
    text = "\n".join(L) + "\n"
    (run_dir / "summary.md").write_text(text, encoding="utf8")
    return text


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x2_cost_head.yaml"))
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--run-name", default=default_run_name("x2"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    run_dir = RESULTS / cfg["experiment"] / args.run_name
    if not args.summary_only:
        folds = args.folds or [f for s in cfg["schemes"] for f in data.fold_ids(s)]
        run_dir, resumed = prepare_run_dir(cfg["experiment"], args.run_name, {**cfg, "folds": folds}, args.resume)
        print(f"{'resuming' if resumed else 'starting'} {run_dir} ({len(folds)} folds)", flush=True)
        run_model_stage(cfg, folds, run_dir, args.resume)
        t0 = time.perf_counter()
        run_rule_stage(run_dir, stage_cfg(cfg))
        print(f"[rules] {time.perf_counter() - t0:.0f} s", flush=True)
    print(write_summary(run_dir, cfg))


if __name__ == "__main__":
    main()
