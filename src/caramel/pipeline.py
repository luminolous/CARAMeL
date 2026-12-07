"""Two-stage runner (evaluation-protocol.md, "Pemisahan tahap model dan tahap aturan").

1. run_model_stage: per fold, fit text features + heads on `train` rows, predict `calib` and `test` rows, write
   preds/<fold>.parquet (and models). Inputs for calib/test rows never include label / C_tok / eval columns:
   `fit_predict_fold` strips them before any head sees those rows and re-attaches them to the predictions.
2. run_rule_stage: read the prediction files, calibrate every rule on calib, evaluate on test, write
   outcomes.parquet, metrics.csv, per_agent.csv.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from . import data
from .baselines import LEARNED_BASELINES, add_id_features
from .calibration import calibrate
from .evaluation import (
    auroc_all_steps, auroc_at_q, ausc, matched_recall, paired_bootstrap, summarize, sweep,
)
from .features import MAIN_GROUPS, collapse_rare_categories, feature_columns, is_forbidden, load_base
from .heads import CostHead, StackedSuccessHead, SuccessHead, load_lgbm_params, oof_cost_predictions
from .io import (
    base_manifest, now_iso, preds_complete, read_manifest_json, write_manifest_json, write_metrics, write_preds,
)
from .paths import MODELS
from .rules import FLAG_COLUMNS, get_rule, run_outcomes, stop_steps
from .text import TextFeaturizer

EVAL_COLUMNS = ["C_tok", "c_tok", "c_usd", "c_usd_nocache", "label", "usable_for_success_head",
                "usable_for_cost_head", "T"]
KEYS = ["run_id", "step", "agent_id", "instance_id"]

DEFAULT_CONFIG = {
    "experiment": "dev",
    "k_min": 3,
    "rhos": [0.90, 0.95],
    "weighting": "stratified",
    # EK7 revised 2026-11-23 (DIKONFIRMASI): main models use beh_ + cost_ only; txt_/task_ are X3 ablations
    "feature_groups": ["beh_", "cost_"],
    "drop_features": [],
    "heads": {"success": True, "stack": True, "cost": "H2", "extra_cost": [], "baselines": []},
    "stack_oof_splits": 5,
    "text": {"n_features": 2 ** 18, "n_components": 32, "max_fit_rows": 50_000},
    "rules": ["a", "b", "c", "d", "ocost", "ooutcome", "budget_step", "budget_token", "rule_based"],
    "pairs": [["d", "b"], ["b", "a"], ["c", "a"], ["ocost", "b"]],
    "n_boot": 1000,
    "save_models": True,
    "diagnostics": True,
}


def merge_config(cfg: dict | None) -> dict:
    out = json.loads(json.dumps(DEFAULT_CONFIG))
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def fold_safe(fold_id: str) -> str:
    return fold_id.replace(":", "__")


def scheme_of(fold_id: str) -> str:
    return fold_id.split(":", 1)[0]


# --- data assembly --------------------------------------------------------------------------------------------

class FoldData:
    """Fold-independent tables loaded once: base features, run attributes, eval columns."""

    def __init__(self, verify: bool = True):
        self.base = load_base()
        self.runs = data.load_runs(["agent_id", "model_family", "label", "usable_for_success_head",
                                    "usable_for_cost_head"], verify=verify)
        ev = data.load_steps(["C_tok", "c_tok", "c_usd", "c_usd_nocache"], trim_after_submit=True, verify=verify)
        ev["T"] = ev.groupby("run_id")["step"].transform("size").astype("int64")
        self.eval = ev
        self.agents = sorted(self.runs["agent_id"].unique())
        self.families = sorted(self.runs["model_family"].unique())
        self.verify = verify

    def frame(self, fold_id: str, roles=("train", "calib", "test")) -> pd.DataFrame:
        sp = data.load_splits(fold_id=fold_id, verify=self.verify)
        sp = sp[sp["role"].isin(roles)][["run_id", "role"]]
        f = self.base.merge(sp, on="run_id", how="inner")
        f = f.merge(self.eval.drop(columns=["c_tok"]), on=["run_id", "step"], how="left")
        # raw c_tok (cumulative, legal) is needed by H3/B2 and the budget rule; keep it next to the features
        f = f.merge(self.eval[["run_id", "step", "c_tok"]], on=["run_id", "step"], how="left")
        f = f.merge(self.runs.drop(columns=["agent_id"]), on="run_id", how="left")
        f["label"] = f["label"].astype("float64")  # NaN for unlabelled runs
        return f.sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)


# --- model stage ----------------------------------------------------------------------------------------------

def main_features(frame: pd.DataFrame, cfg: dict) -> list[str]:
    cols = [c for c in feature_columns(frame, tuple(cfg["feature_groups"])) if c not in set(cfg["drop_features"])]
    bad = [c for c in cols if is_forbidden(c)]
    if bad:
        raise RuntimeError(f"forbidden feature columns: {bad}")
    return cols


def fit_predict_fold(frame: pd.DataFrame, cfg: dict, agents: list[str], families: list[str],
                     model_dir: Path | None = None, verify: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit all configured heads on train rows; return predictions for calib + test rows and fold info."""
    cfg = merge_config(cfg)
    params = load_lgbm_params()
    timing = {}
    t0 = time.perf_counter()

    is_train = (frame["role"] == "train").to_numpy()
    train = frame[is_train].reset_index(drop=True)
    # prediction rows: eval columns stripped before any model code sees them
    pred = frame[~is_train].drop(columns=[c for c in EVAL_COLUMNS if c != "c_tok"]).reset_index(drop=True)

    # text features (fit on train rows only)
    groups = tuple(cfg["feature_groups"])
    if any(g in groups for g in ("txt_", "task_")):
        tf = TextFeaturizer(verify=verify, groups=tuple(g for g in groups if g in ("txt_", "task_")),
                            **cfg["text"]).fit(train)
        train = pd.concat([train, tf.transform(train).drop(columns=["run_id", "step"])], axis=1)
        pred = pd.concat([pred, tf.transform(pred).drop(columns=["run_id", "step"])], axis=1)
    timing["text_s"] = round(time.perf_counter() - t0, 1)

    # fold-dependent categorical: rare error types (train frequency)
    both = pd.concat([train[["beh_last_error_type"]], pred[["beh_last_error_type"]]], ignore_index=True)
    col = collapse_rare_categories(both, np.r_[np.ones(len(train), bool), np.zeros(len(pred), bool)])
    train["beh_last_error_type"] = col[: len(train)]
    pred["beh_last_error_type"] = col[len(train):]

    feats = main_features(train, cfg)
    s_mask = train["usable_for_success_head"].astype(bool).to_numpy()
    c_mask = train["usable_for_cost_head"].astype(bool).to_numpy()
    out = pred[["run_id", "step", "role", "agent_id", "instance_id"]].copy()
    info: dict = {"n_features": len(feats), "n_train_rows": int(len(train)), "n_train_rows_success": int(s_mask.sum()),
                  "n_pred_rows": int(len(pred))}

    t1 = time.perf_counter()
    if cfg["heads"]["success"]:
        sh = SuccessHead(feats, params).fit(train[s_mask])
        out["p"] = sh.predict(pred)
        info["success_best_iter"] = sh.booster_.best_iteration
        if model_dir:
            sh.save(model_dir, "success")
    timing["success_s"] = round(time.perf_counter() - t1, 1)

    t1 = time.perf_counter()
    cost_variant = cfg["heads"]["cost"]
    ch = None
    if cost_variant:
        ch = CostHead(cost_variant, feats, params).fit(train[c_mask])
        out["c_hat"] = ch.predict(pred)
        info["cost_best_iter"] = getattr(getattr(ch, "booster_", None), "best_iteration", None)
        if model_dir:
            ch.save(model_dir, f"cost_{cost_variant}")
    for v in cfg["heads"]["extra_cost"]:
        h = CostHead(v, feats if v != "B3" else [c for c in feats if c.startswith("cost_")], params).fit(train[c_mask])
        val, qs = h.predict(pred, quantiles=True)
        out[f"c_hat_{v}"] = val
        if qs:
            for q, x in qs.items():
                out[f"c_hat_{v}_q{int(q * 100)}"] = x
        if model_dir:
            h.save(model_dir, f"cost_{v}")
    timing["cost_s"] = round(time.perf_counter() - t1, 1)

    t1 = time.perf_counter()
    if cfg["heads"]["stack"] and ch is not None:
        tr_c = train[c_mask].reset_index(drop=True)
        oof = oof_cost_predictions(tr_c, lambda: CostHead(cost_variant, feats, params), cfg["stack_oof_splits"])
        oof_s = pd.Series(oof, index=pd.MultiIndex.from_frame(tr_c[["run_id", "step"]]))
        tr_s = train[s_mask & c_mask].reset_index(drop=True)
        oof_for_s = oof_s.loc[pd.MultiIndex.from_frame(tr_s[["run_id", "step"]])].to_numpy()
        stk = StackedSuccessHead(feats, params).fit(tr_s, oof_for_s)
        out["p_stack"] = stk.predict(pred, out["c_hat"].to_numpy())
        info["stack_best_iter"] = stk.booster_.best_iteration
        if model_dir:
            stk.save(model_dir, "success_stack")
    timing["stack_s"] = round(time.perf_counter() - t1, 1)

    t1 = time.perf_counter()
    if cfg["heads"]["baselines"]:
        both = pd.concat([train.assign(_tr=True), pred.assign(_tr=False)], ignore_index=True)
        both, id_info = add_id_features(both, both["_tr"].to_numpy(), agents, families)
        info["id_features"] = id_info
        tr_b, pr_b = both[both["_tr"]].reset_index(drop=True), both[~both["_tr"]].reset_index(drop=True)
        tr_b = tr_b[tr_b["usable_for_success_head"].astype(bool)]
        for name in cfg["heads"]["baselines"]:
            bh = SuccessHead(LEARNED_BASELINES[name], params).fit(tr_b)
            out[f"p_{name}"] = bh.predict(pr_b)
            if model_dir:
                bh.save(model_dir, f"baseline_{name}")
    timing["baselines_s"] = round(time.perf_counter() - t1, 1)

    # flags for the rule-based baseline (legal features, carried for the rule stage)
    for c in FLAG_COLUMNS:
        out[c] = pred[c].to_numpy()
    timing["total_s"] = round(time.perf_counter() - t0, 1)
    info["timing"] = timing

    # attach evaluation columns (only after all predictions are made)
    ev = frame.loc[~is_train, ["run_id", "step"] + [c for c in EVAL_COLUMNS if c != "c_tok"]]
    out = out.merge(ev, on=["run_id", "step"], how="left")
    out["c_tok"] = pred["c_tok"].to_numpy()
    return out, info


def run_model_stage(cfg: dict, folds: list[str], run_dir: Path, run_name: str, fd: FoldData | None = None,
                    verify: bool = True, resume: bool = False) -> dict:
    """Fit + predict every fold. manifest.json is rewritten after each fold, preds are written atomically.

    resume=True: folds whose preds file is complete are skipped (their info kept from the existing manifest);
    a fold interrupted mid-way is recomputed from scratch (deterministic: fixed seed, same config).
    The data checksum must equal the one recorded when the run started.
    """
    cfg = merge_config(cfg)
    old = read_manifest_json(run_dir) if resume else None
    manifest = base_manifest(folds)
    if old:
        if old.get("data_manifest_sha256") != manifest["data_manifest_sha256"]:
            raise RuntimeError("data checksum changed since this run started; stop and report")
        manifest["started_at"] = old.get("started_at", manifest["started_at"])
        manifest["resumed_at"] = old.get("resumed_at", []) + [now_iso()]
        manifest["fold_seconds"] = old.get("fold_seconds", {})
        manifest["fold_info"] = old.get("fold_info", {})
        if old.get("packages") != manifest["packages"]:
            manifest["packages_previous"] = old.get("packages")
    else:
        manifest["fold_info"] = {}
    todo = [f for f in folds if not (resume and preds_complete(run_dir, f))]
    skipped = [f for f in folds if f not in todo]
    if skipped:
        print(f"[model] resume: {len(skipped)} folds already done, {len(todo)} to run", flush=True)
        for f in skipped:  # fold done but its info lost (interrupted before manifest write)
            manifest["fold_info"].setdefault(f, {"note": "preds found on resume; fold info not recorded"})
    write_manifest_json(run_dir, manifest)
    if not todo:
        manifest["finished_at"] = manifest.get("finished_at") or now_iso()
        write_manifest_json(run_dir, manifest)
        return manifest

    fd = fd or FoldData(verify=verify)
    proc = psutil.Process()
    for fid in todo:
        t0 = time.perf_counter()
        frame = fd.frame(fid)
        mdir = MODELS / cfg["experiment"] / run_name / fold_safe(fid) if cfg["save_models"] else None
        preds, info = fit_predict_fold(frame, cfg, fd.agents, fd.families, mdir, verify)
        preds.insert(0, "fold_id", fid)
        write_preds(run_dir, fid, preds)
        info["seconds"] = round(time.perf_counter() - t0, 1)
        info["rss_gb"] = round(proc.memory_info().rss / 2 ** 30, 2)
        info["finished_at"] = now_iso()
        test_runs = frame.loc[frame["role"] == "test"].drop_duplicates("run_id")
        info["n_test_runs_with_steps"] = int(len(test_runs))
        info["n_test_runs_unusable"] = int((~test_runs["usable_for_success_head"].astype(bool)).sum())
        manifest["fold_info"][fid] = info
        manifest["fold_seconds"][fid] = info["seconds"]
        write_manifest_json(run_dir, manifest)  # checkpoint after every fold
        done = sum(preds_complete(run_dir, f) for f in folds)
        print(f"[model] {fid}: {info['seconds']} s, rss {info['rss_gb']} GB, {done}/{len(folds)} folds done, "
              f"timing {info['timing']}", flush=True)
        del frame, preds
        gc.collect()
    manifest["finished_at"] = now_iso()
    write_manifest_json(run_dir, manifest)
    return manifest


# --- rule stage -----------------------------------------------------------------------------------------------

def _available(rule_name: str, cols) -> bool:
    need = {"a": ["p"], "b": ["p_stack"], "c": ["p", "c_hat"], "d": ["p_stack", "c_hat"], "ocost": ["p"],
            "ooutcome": [], "budget_step": [], "budget_token": [], "rule_based": list(FLAG_COLUMNS),
            "cost_only": ["c_hat"], "ocost_only": [], "ratio": ["p", "c_hat"], "ocost_ratio": ["p"]}
    if rule_name.startswith("a:"):
        return rule_name[2:] in cols
    if rule_name.startswith(("co:", "cr:", "cn:")):
        den = {"co": [], "cr": ["c_tok"], "cn": ["tok_in1"]}[rule_name[:2]]
        return all(c in cols for c in [rule_name[3:]] + den)
    if rule_name.startswith(("c:", "d:")):
        return rule_name[2:] in cols and ("p" if rule_name[0] == "c" else "p_stack") in cols
    return all(c in cols for c in need[rule_name])


def evaluate_fold(preds: pd.DataFrame, rules: list[str], rhos: list[float], k_min: int,
                  weighting: str = "stratified") -> pd.DataFrame:
    """Calibrate on calib rows, apply to usable test rows. One outcome row per (rule, rho, test run)."""
    calib = preds[preds["role"] == "calib"]
    test = preds[(preds["role"] == "test") & preds["usable_for_success_head"].astype(bool)]
    labels = test.groupby("run_id", sort=False)[["label", "agent_id", "instance_id"]].first()
    rows = []
    for name in rules:
        if not _available(name, preds.columns):
            continue
        rule = get_rule(name)
        s = rule.score(test) if rule.name != "ooutcome" else None
        for rho in rhos:
            theta = calibrate(calib, rule, rho, k_min, weighting) if rule.calibrated else np.nan
            st = stop_steps(test, rule, theta, k_min, score=s)
            o = run_outcomes(test, st).join(labels)
            o["config"], o["rho"], o["theta"] = name, rho, theta
            rows.append(o.reset_index())
    return pd.concat(rows, ignore_index=True)


def _long(scheme, config, rho, d: dict) -> list[dict]:
    out = []
    for m in ("recall", "savings_tok", "savings_step", "savings_usd", "savings_usd_nocache", "failure_precision",
              "coverage_fail", "coverage_all", "n_runs", "n_success"):
        if m in d:
            lo = d.get("recall_ci_low") if m == "recall" else np.nan
            hi = d.get("recall_ci_high") if m == "recall" else np.nan
            out.append({"scheme": scheme, "config": config, "rho": rho, "metric": m, "value": d[m],
                        "ci_low": lo, "ci_high": hi})
    return out


def run_rule_stage(run_dir: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = merge_config(cfg)
    files = sorted((run_dir / "preds").glob("*.parquet"))  # *.parquet.tmp (interrupted writes) not matched
    expected = (read_manifest_json(run_dir) or {}).get("folds") or []
    if expected and len(files) != len(expected):
        raise RuntimeError(f"{len(files)} prediction files for {len(expected)} folds; finish the model stage "
                           f"(--resume) before the rule stage")
    outcomes, preds_test = [], []
    for f in files:
        p = pd.read_parquet(f)
        o = evaluate_fold(p, cfg["rules"], cfg["rhos"], cfg["k_min"], cfg["weighting"])
        o.insert(0, "fold_id", p["fold_id"].iloc[0])
        outcomes.append(o)
        preds_test.append(p[(p["role"] == "test") & p["usable_for_success_head"].astype(bool)])
    out = pd.concat(outcomes, ignore_index=True)
    out["scheme"] = out["fold_id"].map(scheme_of)
    out.to_parquet(run_dir / "outcomes.parquet", index=False)
    test_all = pd.concat(preds_test, ignore_index=True)
    test_all["scheme"] = test_all["fold_id"].map(scheme_of)

    metrics, per_agent = [], []
    for (scheme, cfg_name, rho), g in out.groupby(["scheme", "config", "rho"], sort=True):
        metrics += _long(scheme, cfg_name, rho, summarize(g))
        pa = []
        for agent, ga in g.groupby("agent_id"):
            d = summarize(ga)
            pa.append(d)
            per_agent.append({"scheme": scheme, "config": cfg_name, "rho": rho, "agent_id": agent, **d})
        pa = pd.DataFrame(pa)
        # EK17: minimum per-agent recall next to every savings figure
        metrics.append({"scheme": scheme, "config": cfg_name, "rho": rho, "metric": "recall_min_agent",
                        "value": float(pa["recall"].min()), "ci_low": np.nan, "ci_high": np.nan})
        for m in ("savings_tok", "recall"):
            metrics.append({"scheme": scheme, "config": cfg_name, "rho": rho, "metric": f"{m}_macro",
                            "value": float(pa[m].mean()), "ci_low": np.nan, "ci_high": np.nan})
    # paired bootstrap (EK14): savings per config and pair differences
    pairs = [tuple(x) for x in cfg["pairs"]]
    for (scheme, rho), g in out.groupby(["scheme", "rho"], sort=True):
        bs = paired_bootstrap(g, pairs, n_boot=cfg["n_boot"])
        for _, r in bs.iterrows():
            is_pair = "-" in r["name"] and r["name"] not in g["config"].unique()
            metrics.append({"scheme": scheme, "config": r["name"], "rho": rho,
                            "metric": "gain_savings_tok" if is_pair else "savings_tok_boot",
                            "value": r["value"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
    if cfg["diagnostics"]:
        for scheme, t in test_all.groupby("scheme"):
            t = t.sort_values(["fold_id", "run_id", "step"], kind="stable")
            for col in ("p", "p_stack"):
                if col not in t:
                    continue
                for q in (0.25, 0.5, 0.75):
                    metrics.append({"scheme": scheme, "config": col, "rho": np.nan, "metric": f"auroc@{q}",
                                    "value": auroc_at_q(t, col, q), "ci_low": np.nan, "ci_high": np.nan})
                metrics.append({"scheme": scheme, "config": col, "rho": np.nan, "metric": "auroc_all_steps",
                                "value": auroc_all_steps(t, col), "ci_low": np.nan, "ci_high": np.nan})
            if "c_hat" in t:
                err = (t["c_hat"] - t["C_tok"]).abs()
                w = 1.0 / t["run_id"].map(t["run_id"].value_counts())
                metrics.append({"scheme": scheme, "config": "c_hat", "rho": np.nan, "metric": "mae_tok",
                                "value": float(err.mean()), "ci_low": np.nan, "ci_high": np.nan})
                metrics.append({"scheme": scheme, "config": "c_hat", "rho": np.nan, "metric": "mae_tok_runweighted",
                                "value": float(np.average(err, weights=w)), "ci_low": np.nan, "ci_high": np.nan})
                metrics.append({"scheme": scheme, "config": "c_hat", "rho": np.nan, "metric": "bias_tok",
                                "value": float((t["c_hat"] - t["C_tok"]).mean()), "ci_low": np.nan, "ci_high": np.nan})
            # run ids repeat across P1 folds? no: each run is test in exactly one fold per scheme
            for name in cfg["rules"]:
                rule = get_rule(name)
                if not rule.calibrated or not _available(name, t.columns):
                    continue
                metrics.append({"scheme": scheme, "config": name, "rho": np.nan, "metric": "ausc",
                                "value": ausc(sweep(t, rule, cfg["k_min"])), "ci_low": np.nan, "ci_high": np.nan})
                for rho in cfg["rhos"]:
                    mr = matched_recall(t, rule, rho, cfg["k_min"])
                    metrics.append({"scheme": scheme, "config": name, "rho": rho, "metric": "matched_recall_savings_tok",
                                    "value": mr["savings_tok"], "ci_low": np.nan, "ci_high": np.nan})
    metrics = pd.DataFrame(metrics)
    per_agent = pd.DataFrame(per_agent)
    write_metrics(run_dir, metrics, per_agent)
    return metrics, per_agent
