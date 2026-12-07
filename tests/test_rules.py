"""Each stop rule on synthetic runs gives the right stop step; cost accounting follows EK5."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel.rules import critical_values, get_rule, run_outcomes, stop_steps


def synth():
    """Two runs. r1 (fail): 5 steps, r2 (success): 4 steps. Token cost 10 per step for r1, 100 for r2."""
    r1 = pd.DataFrame({
        "run_id": "r1", "step": [1, 2, 3, 4, 5], "T": 5, "label": 0.0,
        "p": [0.9, 0.5, 0.2, 0.1, 0.05], "p_stack": [0.9, 0.9, 0.9, 0.3, 0.1],
        "c_hat": [40, 30, 20, 10, 1], "C_tok": [40, 30, 20, 10, 0], "c_tok": [10, 20, 30, 40, 50],
        "c_usd": [1, 2, 3, 4, 5.0], "c_usd_nocache": [2, 4, 6, 8, 10.0],
        "beh_flag_loop": [0, 0, 0, 1, 1], "beh_flag_error_streak": 0, "beh_flag_no_progress": 0,
    })
    r2 = pd.DataFrame({
        "run_id": "r2", "step": [1, 2, 3, 4], "T": 4, "label": 1.0,
        "p": [0.8, 0.7, 0.6, 0.9], "p_stack": [0.8, 0.8, 0.8, 0.9],
        "c_hat": [300, 200, 100, 1], "C_tok": [300, 200, 100, 0], "c_tok": [100, 200, 300, 400],
        "c_usd": [1, 2, 3, 4.0], "c_usd_nocache": [1, 2, 3, 4.0],
        "beh_flag_loop": 0, "beh_flag_error_streak": [0, 0, 1, 1], "beh_flag_no_progress": 0,
    })
    return pd.concat([r1, r2], ignore_index=True)


def S(df, name, theta, k_min=2):
    return stop_steps(df, get_rule(name), theta, k_min).to_dict()


def test_threshold_a():
    df = synth()
    # 1 - p: r1 = .1,.5,.8,.9,.95 ; K(k_min=2) = {2,3,4}; f = 0.6 -> stop at 3
    s = S(df, "a", 0.6)
    assert s["r1"] == 3 and np.isnan(s["r2"])  # r2: 1-p = .3,.4 at K={2,3} < 0.6
    # step T (5) never counts even if 1-p is highest there
    assert np.isnan(S(df, "a", 0.94)["r1"])


def test_threshold_b_uses_p_stack():
    df = synth()
    assert S(df, "b", 0.6)["r1"] == 4


def test_value_rules():
    df = synth()
    # c: p/ĉ r1 = .9/40, .5/30=.0167, .2/20=.01, .1/10=.01 ; τ = 0.012 -> first k in K with ratio < τ: k=3
    assert S(df, "c", 0.012)["r1"] == 3
    # d with p_stack: .9/30=.03, .9/20=.045, .3/10=.03 -> τ = 0.031 -> k=2
    assert S(df, "d", 0.031)["r1"] == 2
    # r2: p/ĉ at k=2,3 = .0035, .006 -> τ = .005 stops at 2
    assert S(df, "c", 0.005)["r2"] == 2


def test_ocost_values():
    df = synth()
    sc = get_rule("ocost").score(df)
    assert np.isinf(sc[4])  # C = 0 at the last step -> +inf, never stops there
    assert S(df, "ocost", 0.0101, k_min=1)["r1"] == 3


def test_ooutcome():
    df = synth()
    s = S(df, "ooutcome", None, k_min=2)
    assert s["r1"] == 2 and np.isnan(s["r2"])
    # failure with empty K (T <= k_min) never stops
    s = S(df, "ooutcome", None, k_min=5)
    assert np.isnan(s["r1"])


def test_budget_rules():
    df = synth()
    # budget step N = 3 (theta for op ge on step)
    s = S(df, "budget_step", 3)
    assert s["r1"] == 3 and s["r2"] == 3
    # N = 4 is outside K of r2 (T = 4) -> r2 not stopped
    s = S(df, "budget_step", 4)
    assert s["r1"] == 4 and np.isnan(s["r2"])
    # budget token: stop first k with c_tok > B; theta = -B
    s = S(df, "budget_token", -25)
    assert s["r1"] == 3 and s["r2"] == 2


def test_cost_only_rules():
    df = synth()
    # ĉ r1 = 40,30,20,10 ; K(k_min=2) = {2,3,4}; θ = 25 -> first k in K with ĉ >= 25 is k=2
    assert S(df, "cost_only", 25)["r1"] == 2
    assert np.isnan(S(df, "cost_only", 35)["r1"])  # ĉ at k=1 (40) is outside K
    # oracle C: r2 C = 300,200,100 at k=1..3 -> θ = 150 -> k=2
    s = S(df, "ocost_only", 150)
    assert s["r2"] == 2 and np.isnan(s["r1"])


def test_ratio_rules():
    df = synth()
    # ratio = p·c/ĉ ; r1 k=2: .5·20/30 = .333, k=3: .2·30/20 = .3, k=4: .1·40/10 = .4 ; τ = .31 -> k=3
    assert S(df, "ratio", 0.31)["r1"] == 3
    # oracle: r2 k=2: .7·200/200 = .7, k=3: .6·300/100 = 1.8 ; τ = .75 -> k=2
    assert S(df, "ocost_ratio", 0.75)["r2"] == 2
    assert np.isinf(get_rule("ocost_ratio").score(df)[4])  # C = 0 at the last step


def test_scaled_cost_only_rules():
    df = synth().assign(tok_in1=lambda d: np.where(d["run_id"] == "r1", 5.0, 50.0))
    # co: same as cost_only
    assert S(df, "co:c_hat", 25)["r1"] == 2
    # cr: ĉ / c ; r1 k=2..4: 30/20=1.5, 20/30=.67, 10/40=.25 ; θ = 1 -> k=2 ; θ = 2 -> never
    assert S(df, "cr:c_hat", 1.0)["r1"] == 2 and np.isnan(S(df, "cr:c_hat", 2.0)["r1"])
    # cn: ĉ / tok_in1 ; r2 k=2..3: 200/50=4, 100/50=2 ; r1 k=2: 30/5=6 ; θ = 5 -> r1 k=2, r2 never
    s = S(df, "cn:c_hat", 5.0)
    assert s["r1"] == 2 and np.isnan(s["r2"])
    # oracle on C_tok, relative scale: r2 k=2: 200/200 = 1, k=3: 100/300 ; θ = 0.9 -> k=2
    assert S(df, "cr:C_tok", 0.9)["r2"] == 2
    assert get_rule("cn:C_tok").op == "ge"


def test_rule_based():
    df = synth()
    s = S(df, "rule_based", None)
    assert s["r1"] == 4 and s["r2"] == 3


def test_critical_values():
    df = synth()
    cv = critical_values(df, get_rule("a"), k_min=2)
    assert cv["r1"] == pytest.approx(0.9) and cv["r2"] == pytest.approx(0.4)
    cv = critical_values(df, get_rule("c"), k_min=2)
    assert cv["r2"] == pytest.approx(0.7 / 200)
    cv = critical_values(df, get_rule("a"), k_min=4)  # r2: K = {} -> -inf
    assert cv["r2"] == -np.inf
    cv = critical_values(df, get_rule("c"), k_min=4)
    assert cv["r2"] == np.inf


def test_cost_accounting_ek5():
    df = synth()
    st = stop_steps(df, get_rule("a"), 0.6, 2)  # r1 stops at 3, r2 runs to the end
    o = run_outcomes(df, st)
    assert o.loc["r1", "cost_tok"] == 30 and o.loc["r1", "U_tok"] == 50  # includes step 3
    assert o.loc["r2", "cost_tok"] == 400 and o.loc["r2", "U_tok"] == 400
    assert o.loc["r1", "steps_used"] == 3 and o.loc["r2", "steps_used"] == 4
    assert o.loc["r1", "cost_usd"] == 3 and o.loc["r1", "cost_usd_nocache"] == 6
