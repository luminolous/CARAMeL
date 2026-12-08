"""Builds notebooks/paper_figures.ipynb (task 08). Run: python notebooks/build_paper_figures.py, then execute the
notebook from a clean kernel: jupyter nbconvert --to notebook --execute --inplace notebooks/paper_figures.ipynb
"""
from pathlib import Path

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("# Tabel dan figure paper (task 08)\n\n"
       "Notebook ini hanya membaca hasil yang sudah tersimpan di `results/<eksperimen>/<run_name>/` (metrics, CSV "
       "diagnostik, dan prediksi kurva). Tidak ada model yang dilatih dan tidak ada data mentah yang dibaca. Semua "
       "tabel dan figure ditulis ke `results/paper/` dengan label bahasa Inggris. Satu warna per aturan, sama di semua "
       "figure.\n\n"
       "Catatan: task 08 menyebut sumber `metrics.csv` saja. Angka (ii) matched-recall dan (iii) AUSC, X3, dan X4 "
       "tidak ada di `metrics.csv`, jadi dibaca dari CSV hasil run yang sama (`diag_*.csv`, `eval_*.csv`, "
       "`stats_tests.csv`, dan seterusnya). Daftar sumber per tabel ada di sel berikut dan di `results/RESULTS.md`."),
    code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R = ROOT / "results"
OUT = R / "paper"
OUT.mkdir(exist_ok=True)
SRC = {
    "X1": R / "x1_main/2026-11-24_x1",
    "X2": R / "x2_cost_head/2026-11-24_x2_nob3",
    "X3": R / "x3_validity/2026-11-24_x3",
    "X3_R6": R / "x3_validity/2026-12-01_x3_r6",
    "X4": R / "x4_deviation/2026-12-01_x4",
}
for k, v in SRC.items():
    assert v.exists(), v
RULE = {"a": "(a) threshold p", "b": "(b) threshold p'", "c": "(c) p / ĉ", "d": "(d) p' / ĉ (CARAMeL)",
        "cost_only": "cost-only ĉ", "ocost": "O-cost (p / C)", "ocost_only": "O-cost-only (C)",
        "ooutcome": "O-outcome", "budget_token": "token budget", "budget_step": "step budget",
        "rule_based": "rule-based flags"}
COLOR = {"a": "#9ecae1", "b": "#3182bd", "c": "#fdae6b", "d": "#e6550d", "cost_only": "#756bb1",
         "ocost": "#31a354", "ocost_only": "#a1d99b", "ooutcome": "#000000", "budget_token": "#969696",
         "budget_step": "#d9d9d9", "rule_based": "#bcbd22"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def pct(x):
    return "–" if pd.isna(x) else f"{100 * x:.1f}"


def ci(v, lo, hi):
    return "–" if pd.isna(v) else f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (OUT / f"{name}.md").write_text("\\n".join(rows) + "\\n", encoding="utf8")
    return df
"""),
    md("## Table 1: stop rules, three evaluation views (X1)\n\n"
       "(i) calibrated Savings@ρ* (deployable), with pooled recall and minimum per-agent recall; (ii) matched-recall "
       "and (iii) AUSC are diagnostics with the threshold chosen on test (EK20: main RQ1 claim). Savings in % tokens, "
       "95% paired cluster-bootstrap CI over `instance_id`."),
    code("""m = pd.read_csv(SRC["X1"] / "metrics.csv")
dr = pd.read_csv(SRC["X1"] / "diag_rules.csv")
rows = []
for s in ("P2", "P1"):
    for rho in (0.90, 0.95):
        for r in RULE:
            g = m[(m.scheme == s) & (m.config == r) & np.isclose(m.rho, rho)].set_index("metric")
            if g.empty:
                continue
            boot = g.loc["savings_tok_boot"] if "savings_tok_boot" in g.index else None
            amin = pd.read_csv(SRC["X1"] / "per_agent.csv").query("scheme == @s and config == @r and rho == @rho")
            a_id = amin.loc[amin.recall.idxmin(), "agent_id"] if len(amin) else ""
            dm = dr[(dr.scheme == s) & (dr.config == r) & (dr.metric == "matched") & np.isclose(dr.rho, rho)]
            da = dr[(dr.scheme == s) & (dr.config == r) & (dr.metric == "ausc")]
            rows.append({
                "scheme": s, "rho": rho, "rule": RULE[r],
                "(i) savings": ci(boot.value, boot.ci_low, boot.ci_high) if boot is not None else pct(g.loc["savings_tok", "value"]),
                "(i) recall": f"{g.loc['recall', 'value']:.3f}",
                "(i) min agent recall": f"{g.loc['recall_min_agent', 'value']:.3f} ({a_id})",
                "(ii) matched-recall": ci(*dm[["value", "ci_low", "ci_high"]].iloc[0]) if len(dm) else "–",
                "(ii) min agent recall": f"{dm.recall_min_agent.iloc[0]:.3f} ({dm.recall_min_agent_id.iloc[0]})" if len(dm) else "–",
                "(iii) AUSC": ci(*da[["value", "ci_low", "ci_high"]].iloc[0]) if len(da) else "–",
            })
t1 = save(pd.DataFrame(rows), "table1_rules")
t1[(t1.scheme == "P2") & (t1.rho == 0.90)]"""),
    md("### Table 1b: paired gains (pp)"),
    code("""dg = pd.read_csv(SRC["X1"] / "diag_gains.csv")
rows = []
for s in ("P2", "P1"):
    for pair in ("d-b", "d-cost_only", "c-a", "b-a", "d-budget_token", "ocost-ocost_only", "ocost-d"):
        row = {"scheme": s, "pair": pair}
        for rho in (0.90, 0.95):
            g = m[(m.scheme == s) & (m.config == pair) & (m.metric == "gain_savings_tok") & np.isclose(m.rho, rho)]
            row[f"(i) {rho:.2f}"] = ci(*g[["value", "ci_low", "ci_high"]].iloc[0]) if len(g) else "–"
            x = dg[(dg.scheme == s) & (dg.pair == pair) & (dg.metric == "matched") & np.isclose(dg.rho, rho)]
            row[f"(ii) {rho:.2f}"] = ci(*x[["value", "ci_low", "ci_high"]].iloc[0]) if len(x) else "–"
        x = dg[(dg.scheme == s) & (dg.pair == pair) & (dg.metric == "ausc")]
        row["(iii) AUSC"] = ci(*x[["value", "ci_low", "ci_high"]].iloc[0]) if len(x) else "–"
        rows.append(row)
t1b = save(pd.DataFrame(rows), "table1b_gains")
t1b"""),
    md("## Figure 1: token savings vs success recall (X1)\n\nExact curves on test runs (threshold swept on test; "
       "diagnostic). Dashed line: recall 0.90. P2 = main, P1 = appendix."),
    code("""cv = pd.read_parquet(SRC["X1"] / "curves.parquet")
for s in ("P2", "P1"):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for r in ("ocost", "ocost_only", "d", "c", "cost_only", "b", "a", "budget_token", "budget_step"):
        g = cv[(cv.scheme == s) & (cv.config == r)].sort_values("recall")
        ax.plot(g.recall, 100 * g.savings_tok, color=COLOR[r], lw=2.0 if r in ("b", "d") else 1.2,
                ls="--" if r.startswith("ocost") else "-", label=RULE[r])
    oo = m[(m.scheme == s) & (m.config == "ooutcome") & (m.metric == "savings_tok")].value.iloc[0]
    ax.scatter([1.0], [100 * oo], color=COLOR["ooutcome"], marker="*", s=60, zorder=5, label=RULE["ooutcome"])
    ax.axvline(0.90, color="grey", lw=0.7, ls=":")
    ax.set_xlim(0.80, 1.001)
    ax.set_ylim(0, 60)
    ax.set_xlabel("success recall")
    ax.set_ylabel("tokens saved (%)")
    ax.set_title(f"{'Unseen agent and task (P2)' if s == 'P2' else 'Unseen agent, seen tasks (P1)'}")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / f"figure1_{s}.png", dpi=200)
    plt.close(fig)
sorted(p.name for p in OUT.glob("figure1_*"))"""),
    md("## Table 2 and Figure 2: remaining-cost heads (X2, without B3)"),
    code("""m2 = pd.read_csv(SRC["X2"] / "metrics.csv")
q2 = pd.read_csv(SRC["X2"] / "quality.csv").query("slice == 'all'")
HEADS = ["H1", "H2", "H3", "H4", "B1", "B2", "H2_task", "H3_task"]
rows = []
for s in ("P2", "P1"):
    for h in HEADS:
        q = q2[(q2.scheme == s) & (q2["head"] == h)].iloc[0]
        row = {"scheme": s, "head": h, "MAE (M tok)": f"{q.mae_tok / 1e6:.3f}", "bias (M tok)": f"{q.bias_tok / 1e6:+.3f}",
               "Spearman": f"{q.spearman:.3f}"}
        for cfg, lab in ((f"co:c_hat_{h}", "cost-only"), (f"d:c_hat_{h}", "(d)")):
            g = m2[(m2.scheme == s) & (m2.config == cfg) & np.isclose(m2.rho, 0.90)].set_index("metric")
            b = g.loc["savings_tok_boot"]
            row[f"{lab} Sav@0.90"] = ci(b.value, b.ci_low, b.ci_high)
            row[f"{lab} recall / min"] = f"{g.loc['recall', 'value']:.3f} / {g.loc['recall_min_agent', 'value']:.3f}"
        rows.append(row)
t2 = save(pd.DataFrame(rows), "table2_cost_heads")
fig, ax = plt.subplots(figsize=(4.6, 3.4))
p2 = t2[t2.scheme == "P2"]
for _, r in p2.iterrows():
    x = float(r["MAE (M tok)"])
    for lab, mk in (("(d)", "o"), ("cost-only", "s")):
        y = float(r[f"{lab} Sav@0.90"].split()[0])
        ax.scatter(x, y, marker=mk, color=COLOR["d"] if lab == "(d)" else COLOR["cost_only"], s=28)
    off = {"H1": (-14, 3), "H2": (2, -10), "H4": (5, -4), "H3_task": (4, 3)}.get(r["head"], (3, 3))
    ax.annotate(r["head"], (x, float(r["(d) Sav@0.90"].split()[0])), fontsize=7, xytext=off, textcoords="offset points")
ax.scatter([], [], marker="o", color=COLOR["d"], label=RULE["d"])
ax.scatter([], [], marker="s", color=COLOR["cost_only"], label="cost-only ĉ ≥ θ")
ax.set_xlabel("MAE of ĉ (M tokens), P2 test")
ax.set_ylabel("Savings@0.90 (%), calibrated")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "figure2_mae_vs_savings_P2.png", dpi=200)
plt.close(fig)
t2[t2.scheme == "P2"]"""),
    md("## Table 3: validity and robustness (X3, ρ* = 0.90)\n\n"
       "R1–R5 reuse X1 predictions; A1–A4 and S retrain; R6 recalibrates on n labelled runs of the test agent. "
       "USD rows (R3, R4): (d) misses the recall target (EK21, limitation). S3 not applicable (agent unseen in P1 and "
       "P2)."),
    code("""COND = {"X1": "main (beh_ + cost_)", "A1": "A1 beh_ only", "A2": "A2 cost_ only", "A3": "A3 + txt_",
        "A4": "A4 + task_", "R1": "R1 k_min = 5", "R2": "R2 pooled calibration", "R3": "R3 USD (cache)",
        "R4": "R4 USD (no cache)", "R5": "R5 w/o leak candidates"}
rows = []
for s in ("P2", "P1"):
    for c, lab in COND.items():
        d = SRC["X3"] / c
        em, eg, ea = (pd.read_csv(d / f"eval_{n}.csv") for n in ("metrics", "gains", "auroc"))
        dn = "d:c_hat_usd" if c in ("R3", "R4") else "d"
        def cal(n):
            x = em[(em.scheme == s) & (em.config == n) & (em.metric == "calib") & np.isclose(em.rho, 0.90)].iloc[0]
            return x
        xb, xd = cal("b"), cal(dn)
        def gain(kind):
            x = eg[(eg.scheme == s) & (eg.pair == f"{dn}-b") & (eg.metric == kind) & (np.isclose(eg.rho, 0.90) if kind != "ausc" else True)]
            return ci(*x[["value", "ci_low", "ci_high"]].iloc[0]) if len(x) else "–"
        au = ea[(ea.scheme == s) & (ea.col == "p") & np.isclose(ea.q, 0.5)].auroc.mean()
        rows.append({"scheme": s, "condition": lab, "(b) Sav / recall": f"{pct(xb.savings)} / {xb.recall:.3f}",
                     "(d) Sav / recall": f"{pct(xd.savings)} / {xd.recall:.3f}",
                     "(d) min agent recall": f"{xd.recall_min_agent:.3f} ({xd.recall_min_agent_id})",
                     "d − b (i)": gain("calib"), "d − b (ii)": gain("matched"), "d − b (iii)": gain("ausc"),
                     "AUROC p@50%": f"{au:.3f}"})
    sm = pd.read_csv(SRC["X3"] / "S" / "eval_metrics.csv")
    sa = pd.read_csv(SRC["X3"] / "S" / "eval_auroc.csv")
    for col, lab in (("p_task_identity", "S1 task identity"), ("p_len_cost", "S2 length + cost"), (None, "S3 model identity")):
        if col is None:
            rows.append({"scheme": s, "condition": lab, "(b) Sav / recall": "n/a"})
            continue
        x = sm[(sm.scheme == s) & (sm.config == f"a:{col}") & (sm.metric == "calib") & np.isclose(sm.rho, 0.90)].iloc[0]
        mt = sm[(sm.scheme == s) & (sm.config == f"a:{col}") & (sm.metric == "matched") & np.isclose(sm.rho, 0.90)]
        au = sa[(sa.scheme == s) & (sa.col == col) & np.isclose(sa.q, 0.5)].auroc.mean()
        rows.append({"scheme": s, "condition": lab + " (rule a)", "(b) Sav / recall": f"{pct(x.savings)} / {x.recall:.3f}",
                     "(d) min agent recall": f"{x.recall_min_agent:.3f} ({x.recall_min_agent_id})",
                     "d − b (ii)": f"(a) matched {pct(mt.savings.iloc[0])}", "AUROC p@50%": f"{au:.3f}"})
t3 = save(pd.DataFrame(rows).fillna("–"), "table3_validity")
t3[t3.scheme == "P2"]"""),
    md("### Table 3b: recalibration on labelled runs of the test agent (R6, ρ* = 0.90, (i))"),
    code("""rows = []
for s in ("P2", "P1"):
    for n in (0, 10, 25):
        d = SRC["X3_R6"] / f"R6_{n}"
        em, eg = pd.read_csv(d / "eval_metrics.csv"), pd.read_csv(d / "eval_gains.csv")
        row = {"scheme": s, "calibration": "other agents (X1)" if n == 0 else f"{n} runs of test agent"}
        for r in ("b", "d", "cost_only"):
            x = em[(em.scheme == s) & (em.config == r) & (em.metric == "calib") & np.isclose(em.rho, 0.90)].iloc[0]
            row[f"{RULE[r]}"] = f"{pct(x.savings)} / {x.recall:.3f} / {x.recall_min_agent:.3f} ({x.recall_min_agent_id})"
        g = eg[(eg.scheme == s) & (eg.pair == "d-b") & (eg.metric == "calib") & np.isclose(eg.rho, 0.90)]
        row["d − b (i)"] = ci(*g[["value", "ci_low", "ci_high"]].iloc[0])
        rows.append(row)
t3b = save(pd.DataFrame(rows), "table3b_recalibration")
t3b"""),
    md("## Table 4: which runs are stopped (X4, P2, ρ* = 0.90)\n\nObjective measures from the logs (EK19); "
       "deviation flags are heuristics without measured precision."),
    code("""o = pd.read_parquet(SRC["X4"] / "run_measures.parquet")
g = o[(o.scheme == "P2") & np.isclose(o.rho, 0.90)]
GROUP = {"fail_stopped": "failed, stopped", "fail_kept": "failed, not stopped", "succ_stopped": "successful, stopped"}
def med(x, f="{:.2f}"):
    x = x.dropna()
    return "–" if not len(x) else (f + " [" + f + ", " + f + "]").format(*np.percentile(x, [50, 25, 75]))
rows = []
for r in ("b", "d", "cost_only", "budget_token"):
    for grp, lab in GROUP.items():
        x = g[(g.config == r) & (g.group == grp)]
        rows.append({"rule": RULE[r], "group": lab, "n": len(x), "T (steps)": med(x["T"], "{:.0f}"),
                     "tokens (M)": med(x.U_mtok), "stop k / T": med(x.stop_frac), "tokens cut (frac)": med(x.cut_frac),
                     "no edit before stop": "–" if grp == "fail_kept" else f"{(x.n_edits_pre == 0).mean():.2f}",
                     "repeated cmds (full)": med(x.rep_frac_full), "LimitsExceeded": f"{x.exit_limits.mean():.2f}",
                     "flag loop / err / no-prog": f"{x.flag_loop.mean():.2f} / {x.flag_error_streak.mean():.2f} / {x.flag_no_progress.mean():.2f}"})
t4a = save(pd.DataFrame(rows), "table4a_stopped_groups")
cc = pd.read_csv(SRC["X4"] / "cross_cells.csv")
c = cc[(cc.scheme == "P2") & np.isclose(cc.rho, 0.90)]
tot = c.U_mtok.sum()
rows = []
for cell, lab in (("both", "both"), ("only_d", "only (d)"), ("only_b", "only (b)"), ("neither", "neither")):
    x = c[c.cell == cell]
    rows.append({"cell (failed runs)": lab, "n": len(x), "tokens cut by (d), % of failed": f"{100 * x.cut_mtok_d.sum() / tot:.1f}",
                 "tokens cut by (b), % of failed": f"{100 * x.cut_mtok_b.sum() / tot:.1f}", "T (steps)": med(x["T"], "{:.0f}"),
                 "tokens (M)": med(x.U_mtok), "stop k / T": med(x.stop_frac) if cell != "neither" else "–",
                 "edits before stop": med(x.n_edits_pre, "{:.0f}") if cell != "neither" else "–",
                 "ran test before stop": f"{x.ran_test_pre.mean():.2f}" if cell != "neither" else "–"})
t4b = save(pd.DataFrame(rows), "table4b_cross_cells")
st = pd.read_csv(SRC["X4"] / "stats_tests.csv").query("scheme == 'P2' and rho == 0.9")
save(st[["measure", "n_only_d", "n_only_b", "median_only_d", "median_only_b", "rank_biserial", "p", "p_holm"]].round(4),
     "table4c_tests_only_d_vs_only_b")
t4b"""),
    md("## Figure 3: where each rule stops (X4, P2, ρ* = 0.90)\n\n"
       "ECDF of the stop position k / T over stopped runs, calibrated thresholds ((i)). Left: failed runs. "
       "Right: successful runs that the rule also stopped."),
    code("""o3 = pd.read_parquet(SRC["X4"] / "run_measures.parquet",
                     columns=["scheme", "rho", "config", "group", "stop_frac", "n_edits_pre"])
o3 = o3[(o3.scheme == "P2") & np.isclose(o3.rho, 0.90)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, grp, title in zip(axes, ("fail_stopped", "succ_stopped"), ("failed runs, stopped", "successful runs, stopped")):
    for r in ("d", "cost_only", "b", "budget_token"):
        v = np.sort(o3[(o3.config == r) & (o3.group == grp)].stop_frac.to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLOR[r],
                lw=2.0 if r in ("b", "d") else 1.2, label=f"{RULE[r]} (n = {len(v)})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("stop position k / T")
    ax.set_title(title)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
axes[0].set_ylabel("fraction of stopped runs")
fig.tight_layout()
fig.savefig(OUT / "figure3_stop_position_P2.png", dpi=200)
plt.close(fig)
o3[o3.stop_frac.notna()].groupby(["config", "group"]).stop_frac.median().round(2)"""),
    md("## Daftar file keluaran"),
    code("""sorted(p.name for p in OUT.iterdir())"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
Path(__file__).with_name("paper_figures.ipynb").write_text(nbf.writes(nb), encoding="utf8")
print("written")
