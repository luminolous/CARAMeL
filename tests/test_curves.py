"""Exact curves agree with the brute-force rule code for every rule family."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel.curves import ausc_rows, build_curve, diagnostics, matched, recall_by_agent, recall_savings
from caramel.evaluation import matched_recall, paired_bootstrap, savings
from caramel.heads import CostHead
from caramel.rules import get_rule, run_outcomes, stop_steps

RULES = ["a", "d", "cost_only", "ocost", "budget_step", "budget_token"]


def frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        T = int(rng.integers(1, 12))  # includes runs with empty K (T <= k_min)
        c = np.cumsum(rng.integers(10, 100, T)).astype(float)
        parts.append(pd.DataFrame({
            "run_id": f"r{i}", "step": np.arange(1, T + 1), "T": T, "label": float(rng.random() < 0.6),
            "agent_id": f"a{i % 3}", "instance_id": f"t{i % 20}", "c_tok": c, "c_usd": c, "c_usd_nocache": c,
            "C_tok": c[-1] - c, "p": rng.random(T).round(2), "p_stack": rng.random(T).round(2),
            "c_hat": rng.integers(1, 500, T).astype(float)}))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("name", RULES)
def test_curve_matches_bruteforce(name):
    df, k_min = frame(), 3
    rule = get_rule(name)
    c = build_curve(df, rule, k_min)
    rec, sav = recall_savings(c)
    assert np.all(np.diff(rec[0]) >= -1e-12) and np.all(np.diff(sav[0]) <= 1e-12)
    for j in np.linspace(0, len(c.v) - 1, 8).astype(int):
        if np.isneginf(c.v[j]):
            continue
        # stop iff x > v  <=>  ge: s >= nextafter(v); lt: s < -v
        th = np.nextafter(c.v[j], np.inf) if rule.op == "ge" else -c.v[j]
        st = stop_steps(df, rule, th, k_min)
        o = run_outcomes(df, st, cost_cols=("c_tok",)).join(df.groupby("run_id")[["label", "agent_id"]].first())
        y = o.label == 1
        assert rec[0, j] == pytest.approx((y & ~o.stopped).sum() / y.sum())
        assert sav[0, j] == pytest.approx(savings(o))
        bya = (~o[y].stopped).groupby(o[y].agent_id).mean()
        assert recall_by_agent(c, j).to_dict() == pytest.approx(bya.to_dict())


@pytest.mark.parametrize("name", RULES)
@pytest.mark.parametrize("rho", [0.80, 0.90, 0.95])
def test_matched_equals_existing_definition(name, rho):
    df = frame(seed=1)
    c = build_curve(df, get_rule(name), 3)
    idx, s = matched(*recall_savings(c), rho)
    ref = matched_recall(df, get_rule(name), rho, 3)
    assert s[0] == pytest.approx(ref["savings_tok"])
    assert recall_savings(c)[0][0, idx[0]] == pytest.approx(ref["recall"])


def test_ausc_bounds_and_identical_rules():
    df = frame(seed=2)
    r, s = recall_savings(build_curve(df, get_rule("a"), 3))
    a = ausc_rows(r, s)[0]
    assert s[0].min() - 1e-12 <= a <= s[0].max() + 1e-12
    rows, pairs, _ = diagnostics(df, ["a", "d"], [0.9], [("a", "a"), ("d", "a")], 3, 50, get_rule)
    same = pairs[pairs.pair == "a-a"]
    assert np.allclose(same[["value", "ci_low", "ci_high"]], 0)
    assert len(pairs) == 4 and len(rows) == 4


def test_resamples_shared_with_paired_bootstrap():
    """A threshold that never stops gives savings 0 in both; a fixed cost gives the same resampled U."""
    df = frame(seed=3)
    c = build_curve(df, get_rule("a"), 3)
    o = run_outcomes(df, stop_steps(df, get_rule("a"), 0.5, 3)).join(
        df.groupby("run_id")[["instance_id"]].first()).assign(config="a").reset_index()
    bs = paired_bootstrap(o, [], n_boot=30).iloc[0]
    from caramel.curves import ci, resample_counts
    w = resample_counts(len(c.inst), 30)
    cost = o.groupby("instance_id")["cost_tok"].sum().reindex(c.inst).to_numpy()
    lo, hi = ci(1 - (w @ cost) / (w @ c.U))
    assert (lo, hi) == pytest.approx((bs.ci_low, bs.ci_high))


def test_b3_clip():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.random(n)
    tr = pd.DataFrame({"run_id": [f"r{i // 4}" for i in range(n)], "cost_x": x, "C_tok": np.exp(5 * x)})
    h = CostHead("B3", ["cost_x"], {}).fit(tr)
    out = h.predict(pd.DataFrame({"cost_x": [-100.0, 0.5, 100.0]}))
    assert out[2] == tr.C_tok.max() and out[0] == 1.0 and 1 < out[1] < tr.C_tok.max()
