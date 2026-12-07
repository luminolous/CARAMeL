"""X1 (task 05): main results. Rules (a)-(d), cost-only H3, oracles and budget caps under three evaluations:
(i) Savings@rho* with calibrated parameters, (ii) matched-recall savings (diagnostic), (iii) AUSC (diagnostic).

Usage:
  python experiments/x1_main.py [--config configs/x1_main.yaml] [--folds ...] [--run-name <name>] [--resume]
  python experiments/x1_main.py --summary-only --run-name <name>      (rule stage outputs must exist)
"""
from __future__ import annotations

import argparse
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from caramel import data  # noqa: E402
from caramel.curves import diagnostics  # noqa: E402
from caramel.evaluation import auroc_at_q  # noqa: E402
from caramel.heads import load_lgbm_params  # noqa: E402
from caramel.io import default_run_name, prepare_run_dir, read_manifest_json  # noqa: E402
from caramel.paths import CONFIGS, RESULTS  # noqa: E402
from caramel.pipeline import merge_config, run_model_stage, run_rule_stage  # noqa: E402
from caramel.rules import get_rule  # noqa: E402

LABEL = {"a": "(a) threshold p", "b": "(b) threshold p'", "c": "(c) p/ĉ < τ", "d": "(d) p'/ĉ < τ",
         "cost_only": "cost-only H3 (ĉ ≥ θ)", "ocost": "O-cost (p/C < τ)", "ocost_only": "O-cost-only (C ≥ θ)",
         "ooutcome": "O-outcome", "budget_token": "budget token", "budget_step": "budget step",
         "rule_based": "rule-based"}
PAIR = {"d-b": "d − b", "d-cost_only": "d − cost-only", "c-a": "c − a", "b-a": "b − a",
        "d-budget_token": "d − budget token", "ocost-ocost_only": "O-cost − O-cost-only", "ocost-b": "O-cost − b",
        "ocost-d": "O-cost − d"}
PLOT = {"a": ("(a) threshold p", "#56B4E9", "-"), "b": ("(b) threshold p'", "#0072B2", "-"),
        "c": ("(c) value rule p", "#E69F00", "-"), "d": ("(d) value rule p'", "#D55E00", "-"),
        "ocost": ("O-cost (oracle)", "#000000", "--"), "budget_token": ("Token budget", "#009E73", ":")}


def load_cfg(path) -> dict:
    cfg = merge_config(yaml.safe_load(open(path, encoding="utf8")))
    cfg["lgbm"] = load_lgbm_params()
    return cfg


def diag_rules(cfg) -> list[str]:
    return [r for r in cfg["rules"] if get_rule(r).calibrated]


def diagnostics_stage(run_dir, cfg) -> None:
    cols = ["fold_id", "run_id", "step", "role", "agent_id", "instance_id", "p", "p_stack", "c_hat", "C_tok", "c_tok",
            "T", "label", "usable_for_success_head"]
    rows, pairs, curves, auroc = [], [], [], []
    for scheme in cfg["schemes"]:
        parts = []
        for f in sorted((run_dir / "preds").glob(f"{scheme}__*.parquet")):
            p = pd.read_parquet(f, columns=cols)
            t = p[(p.role == "test") & p.usable_for_success_head.astype(bool)].drop(columns="role")
            parts.append(t)
            auroc += [{"scheme": scheme, "fold_id": t.fold_id.iloc[0], "col": c, "q": q, "auroc": auroc_at_q(t, c, q)}
                      for c in ("p", "p_stack") for q in (0.25, 0.5, 0.75)]
        if not parts:
            continue
        t = pd.concat(parts, ignore_index=True)
        assert t.groupby("run_id")["fold_id"].nunique().max() == 1  # a run is test in one fold per scheme
        t = t.sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)
        r, p, c = diagnostics(t, diag_rules(cfg), cfg["rhos"], [tuple(x) for x in cfg["pairs"]], cfg["k_min"],
                              cfg["n_boot"], get_rule)
        for d, acc in ((r, rows), (p, pairs), (c, curves)):
            acc.append(d.assign(scheme=scheme))
    pd.concat(rows).to_csv(run_dir / "diag_rules.csv", index=False)
    pd.concat(pairs).to_csv(run_dir / "diag_gains.csv", index=False)
    pd.concat(curves).to_parquet(run_dir / "curves.parquet", index=False)
    pd.DataFrame(auroc).to_csv(run_dir / "diag_fold_auroc.csv", index=False)


def figure(run_dir, cfg, scheme: str, m: pd.DataFrame, curves: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for rule, (lab, col, ls) in PLOT.items():
        c = curves[(curves.scheme == scheme) & (curves.config == rule) & (curves.recall >= 0.70)]
        ax.plot(c.recall, 100 * c.savings_tok, color=col, ls=ls, lw=1.6, label=lab)
        for rho, mk in zip(cfg["rhos"], ("o", "s")):
            g = m[(m.scheme == scheme) & (m.config == rule) & np.isclose(m.rho, rho)].set_index("metric").value
            if "recall" in g:
                ax.plot(g["recall"], 100 * g["savings_tok"], mk, color=col, ms=6, mec="white", mew=0.8)
    ax.axvline(0.90, color="grey", lw=0.5)
    ax.axvline(0.95, color="grey", lw=0.5)
    ax.set_xlim(0.70, 1.005)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Success recall on test runs (pooled)")
    ax.set_ylabel("Tokens saved (%)")
    ax.set_title(f"{scheme}: tokens saved vs. recall (markers: calibrated, circle 0.90, square 0.95)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / f"fig1_{scheme}.png", dpi=160)
    plt.close(fig)


def pp(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f}"


def iv(r) -> str:
    return f"{pp(r.value)} [{pp(r.ci_low)}, {pp(r.ci_high)}]"


def sign(r) -> str:
    return "positif" if r.ci_low > 0 else "negatif" if r.ci_high < 0 else "tak berbeda dari 0"


def write_summary(run_dir, cfg) -> str:
    m = pd.read_csv(run_dir / "metrics.csv")
    pa = pd.read_csv(run_dir / "per_agent.csv")
    dr, dg = pd.read_csv(run_dir / "diag_rules.csv"), pd.read_csv(run_dir / "diag_gains.csv")
    curves = pd.read_parquet(run_dir / "curves.parquet")
    au = pd.read_csv(run_dir / "diag_fold_auroc.csv")
    man = read_manifest_json(run_dir)
    schemes = [s for s in cfg["schemes"] if s in set(m.scheme)]
    for s in schemes:
        figure(run_dir, cfg, s, m, curves)

    def met(s, c, r, k):
        x = m[(m.scheme == s) & (m.config == c) & (m.metric == k) & np.isclose(m.rho, r)]
        return x.iloc[0] if len(x) else None

    def minag(s, c, r):
        g = pa[(pa.scheme == s) & (pa.config == c) & np.isclose(pa.rho, r)]
        i = g.recall.idxmin()
        return f"{g.recall[i]:.3f} ({g.agent_id[i]})"

    def drow(s, c, kind, r=None):
        x = dr[(dr.scheme == s) & (dr.config == c) & (dr.metric == kind)]
        if r is not None:
            x = x[np.isclose(x.rho, r)]
        return x.iloc[0] if len(x) else None

    def gain(s, pair, kind, r):
        if kind == "i":
            return met(s, pair, r, "gain_savings_tok")
        x = dg[(dg.scheme == s) & (dg.pair == pair) & (dg.metric == ("matched" if kind == "ii" else "ausc"))]
        if kind == "ii":
            x = x[np.isclose(x.rho, r)]
        return x.iloc[0] if len(x) else None

    cells = [("i", r) for r in cfg["rhos"]] + [("ii", r) for r in cfg["rhos"]] + [("iii", None)]
    cname = {"i": "(i) kalibrasi", "ii": "(ii) matched-recall", "iii": "(iii) AUSC"}
    clabel = [f"{cname[k]}" + (f" {r:.2f}" if r else "") for k, r in cells]

    L = [f"# X1: hasil utama — `{run_dir.name}`", "",
         "Head: SuccessHead p, CostHead H3 (EK13 final, pilihan user), p' = StackedSuccessHead di-stack pada ĉ H3 "
         "(cross-fitting EK11, 5-fold GroupKFold per task di dalam train). Fitur `beh_` + `cost_` (EK7). Semua head "
         f"dilatih di run ini. Kalibrasi {cfg['weighting']} per agent (EK9), k_min = {cfg['k_min']}.", "",
         "Savings = % token. (i) parameter dikalibrasi di calib per fold (deployable); CI: bootstrap berpasangan per "
         f"`instance_id` ({cfg['n_boot']}×), parameter tetap. (ii) dan (iii) **diagnostik**: satu ambang per skema, "
         "dipilih di test (recall pooled ≥ target, paling agresif); CI bootstrap dengan ambang dipilih ulang di tiap "
         "resample, resample sama antar aturan. AUSC: recall 0,80–1,00, dibagi 0,20, dari kurva eksak (semua nilai "
         "kritis run sukses). Recall agent minimum wajib dilaporkan, bukan syarat (EK17). "
         "O-outcome dan rule-based tidak punya parameter, jadi (ii) dan (iii) tidak terdefinisi.", "",
         "Status keputusan yang dipakai: EK7, EK8, EK12, EK13, EK17 DIKONFIRMASI; EK3–EK6, EK9–EK11, EK14, EK16 USULAN "
         "(penyesuaian EK10 disetujui user lewat chat). Head H3 dipilih user setelah membaca angka test P2 dari X2, "
         "jadi angka test H3 bisa optimistis.", ""]
    fi = man["fold_info"]
    for s in schemes:
        n = sum(v["n_test_runs_with_steps"] for f, v in fi.items() if f.startswith(s + ":"))
        u = sum(v["n_test_runs_unusable"] for f, v in fi.items() if f.startswith(s + ":"))
        ev = met(s, "a", cfg["rhos"][0], "n_runs").value
        L.append(f"- {s}: {n:,} run uji, {u:,} dikeluarkan (tidak usable untuk Success Head), {int(ev):,} dievaluasi.")
    fs = list(man["fold_seconds"].values())
    L += [f"- Waktu model stage: {sum(fs) / 60:.0f} menit, median {np.median(fs):.0f} s per fold.", ""]

    for s in schemes:
        L += [f"## {s}: tiga cara evaluasi", "",
              "| Aturan | ρ* | (i) Savings@ρ* [CI] | Recall pooled | Recall agent min | (ii) Matched-recall [CI] | "
              "Recall pooled | Recall agent min | (iii) AUSC [CI] |", "|---|---|---|---|---|---|---|---|---|"]
        for c in cfg["rules"]:
            for r in cfg["rhos"]:
                sv, bt, rc = met(s, c, r, "savings_tok"), met(s, c, r, "savings_tok_boot"), met(s, c, r, "recall")
                d, a = drow(s, c, "matched", r), drow(s, c, "ausc")
                mr = f"{iv(d)} | {d.recall:.3f} | {d.recall_min_agent:.3f} ({d.recall_min_agent_id})" \
                    if d is not None else "– | – | –"
                L.append(f"| {LABEL[c]} | {r:.2f} | {pp(sv.value)} [{pp(bt.ci_low)}, {pp(bt.ci_high)}] | "
                         f"{rc.value:.3f} | {minag(s, c, r)} | {mr} | {iv(a) if a is not None else '–'} |")
        L.append("")

    L += ["## Gain (pp, CI 95% bootstrap berpasangan)", "", "| Skema | Pasangan | " + " | ".join(clabel) + " |",
          "|---|---|" + "---|" * len(cells)]
    for s in schemes:
        for a, b in cfg["pairs"]:
            g = [gain(s, f"{a}-{b}", k, r) for k, r in cells]
            L.append(f"| {s} | {PAIR[f'{a}-{b}']} | " + " | ".join(iv(x) if x is not None else "–" for x in g) + " |")
    L += ["", "Pada (i) kedua aturan bisa berakhir di recall empiris yang berbeda, jadi gain (i) mencampur nilai aturan "
          "dengan selisih recall. (ii) menyamakan recall pooled (≥ target), (iii) merangkum seluruh rentang.", ""]

    L += ["## Tabel 1: metrik pendukung (i)", "",
          "| Skema | Aturan | ρ* | Savings token | Recall [CP 95%] | Recall agent min | Failure precision | Coverage gagal | "
          "Coverage semua | Step saved | USD saved (caching) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in schemes:
        for c in cfg["rules"]:
            for r in cfg["rhos"]:
                g = {k: met(s, c, r, k) for k in ("savings_tok", "recall", "failure_precision", "coverage_fail",
                                                  "coverage_all", "savings_step", "savings_usd")}
                rc = g["recall"]
                val = lambda k: pp(g[k].value) if g[k] is not None else "–"  # noqa: E731
                L.append(f"| {s} | {LABEL[c]} | {r:.2f} | {val('savings_tok')} | {rc.value:.3f} [{rc.ci_low:.3f}, "
                         f"{rc.ci_high:.3f}] | {minag(s, c, r)} | {val('failure_precision')} | {val('coverage_fail')} | "
                         f"{val('coverage_all')} | {val('savings_step')} | {val('savings_usd')} |")
    L.append("")

    L += ["## Per agent, P2, ρ* = 0,90 (kalibrasi)", "",
          "| Agent | (b) savings | (b) recall | (d) savings | (d) recall | Recall < 0,87 |", "|---|---|---|---|---|---|"]
    sub = pa[(pa.scheme == "P2") & np.isclose(pa.rho, 0.90)]
    for agent, g in sub.groupby("agent_id"):
        g = g.set_index("config")
        fl = [c for c in ("b", "d") if g.recall[c] < 0.87]
        L.append(f"| {agent} | {pp(g.savings_tok['b'])} | {g.recall['b']:.3f} | {pp(g.savings_tok['d'])} | "
                 f"{g.recall['d']:.3f} | {', '.join(fl) or '–'} |")
    L += ["", "Macro (rata-rata antar agent): `savings_tok_macro`, `recall_macro` di `metrics.csv` (EK16). Keterbatasan: "
          "recall rendah pada agent tertentu (deepseek-3-2-high) adalah kegagalan transfer kalibrasi ke agent baru (EK17).",
          "", "## AUROC p dan p' (test, rata-rata per fold)", "",
          "| Skema | Kolom | @25% | @50% | @75% |", "|---|---|---|---|---|"]
    for s in schemes:
        for c in ("p", "p_stack"):
            g = au[(au.scheme == s) & (au.col == c)].groupby("q").auroc.mean()
            L.append(f"| {s} | {c} | {g[0.25]:.3f} | {g[0.5]:.3f} | {g[0.75]:.3f} |")
    L += ["", "Figure 1: `fig1_P2.png` (utama), `fig1_P1.png` (lampiran); data di `curves.parquet`.", ""]

    L += ["## RQ1: d − b pada tiga cara", "", "| Skema | Cara | d − b (pp) [CI] | Tanda (CI 95%) |", "|---|---|---|---|"]
    verdict = {}
    for s in schemes:
        verdict[s] = []
        for (k, r), lab in zip(cells, clabel):
            g = gain(s, "d-b", k, r)
            verdict[s].append((k, sign(g)))
            L.append(f"| {s} | {lab} | {iv(g)} | {sign(g)} |")
    L.append("")
    for s in schemes:
        per = {k: sorted({x for kk, x in verdict[s] if kk == k}) for k in ("i", "ii", "iii")}
        uniq = {x for _, x in verdict[s]}
        txt = "; ".join(f"{cname[k]}: {' / '.join(v)}" for k, v in per.items())
        L.append(f"- **{s}: kesimpulan {'SAMA' if len(uniq) == 1 else 'TIDAK SAMA'} di ketiga cara** ({txt}).")
    L.append("")
    text = "\n".join(L) + "\n"
    (run_dir / "summary.md").write_text(text, encoding="utf8")
    return text


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "x1_main.yaml"))
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--run-name", default=default_run_name("x1"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    run_dir = RESULTS / cfg["experiment"] / args.run_name
    if not args.summary_only:
        folds = args.folds or [f for s in cfg["schemes"] for f in data.fold_ids(s)]
        run_dir, resumed = prepare_run_dir(cfg["experiment"], args.run_name, {**cfg, "folds": folds}, args.resume)
        print(f"{'resuming' if resumed else 'starting'} {run_dir} ({len(folds)} folds)", flush=True)
        run_model_stage(cfg, folds, run_dir, args.run_name, resume=args.resume)
        t0 = time.perf_counter()
        run_rule_stage(run_dir, cfg)
        t1 = time.perf_counter()
        diagnostics_stage(run_dir, cfg)
        print(f"[rules] {t1 - t0:.0f} s, [diagnostics] {time.perf_counter() - t1:.0f} s", flush=True)
    write_summary(run_dir, cfg)
    print("done", flush=True)


if __name__ == "__main__":
    main()
