"""weighted_threshold and calibrate on small hand-made cases (evaluation-protocol.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel.calibration import calibrate, stratified_weights, weighted_threshold
from caramel.rules import get_rule


def test_ge_basic():
    # f_i = 0.1, 0.2, 0.3, 0.4 ; rho = 0.75 -> need 3 runs with f_i < f -> smallest f just above 0.3
    f = weighted_threshold([0.4, 0.1, 0.3, 0.2], np.ones(4), 0.75, "ge")
    assert 0.3 < f < 0.3 + 1e-12
    # with f, run with f_i = 0.4 stops (f <= 0.4), others not
    assert (np.array([0.1, 0.2, 0.3, 0.4]) >= f).sum() == 1


def test_ge_ties_counted_together():
    # two runs tie at 0.2; rho = 0.5 -> covering value 0.2 (both tied runs covered at once)
    f = weighted_threshold([0.1, 0.2, 0.2, 0.9], np.ones(4), 0.5, "ge")
    assert 0.2 < f < 0.2 + 1e-12
    # rho = 0.25 -> 0.1 alone is enough
    f = weighted_threshold([0.1, 0.2, 0.2, 0.9], np.ones(4), 0.25, "ge")
    assert 0.1 < f < 0.1 + 1e-12


def test_ge_empty_K_runs():
    # runs with empty K_i have crit -inf and are never stopped; if they alone reach rho, f is the lowest float
    f = weighted_threshold([-np.inf, -np.inf, 0.5], np.ones(3), 0.6, "ge")
    assert f == np.nextafter(-np.inf, np.inf)
    f = weighted_threshold([-np.inf, 0.3, 0.5], np.ones(3), 0.6, "ge")
    assert 0.3 < f < 0.3 + 1e-12


def test_ge_rho_one_keeps_all():
    f = weighted_threshold([0.1, 0.7, 0.3], np.ones(3), 1.0, "ge")
    assert f > 0.7


def test_lt_basic():
    # τ_i = 1, 2, 3, 4 ; rho = 0.75 -> largest τ with 3 runs having τ_i >= τ -> τ = 2
    t = weighted_threshold([3.0, 1.0, 4.0, 2.0], np.ones(4), 0.75, "lt")
    assert t == 2.0
    assert (np.array([1.0, 2.0, 3.0, 4.0]) < t).sum() == 1  # only τ_i = 1 stops (τ > τ_i)


def test_lt_ties_and_empty():
    t = weighted_threshold([np.inf, 2.0, 2.0, 1.0], np.ones(4), 0.75, "lt")
    assert t == 2.0
    t = weighted_threshold([np.inf, np.inf, 1.0], np.ones(3), 0.6, "lt")
    assert t == np.inf


def test_weights_change_choice():
    # agent A has 3 runs with low f_i, agent B one run with high f_i; stratified weights 1/3 vs 1
    crit = np.array([0.1, 0.1, 0.1, 0.9])
    w = stratified_weights(pd.Series(["A", "A", "A", "B"]))
    np.testing.assert_allclose(w, [1 / 3, 1 / 3, 1 / 3, 1])
    # pooled: 3/4 of weight at 0.1 -> rho 0.75 satisfied at 0.1
    assert weighted_threshold(crit, np.ones(4), 0.75, "ge") < 0.2
    # stratified: weight at 0.1 is 1 of total 2 -> need 0.9
    assert weighted_threshold(crit, w, 0.75, "ge") > 0.9


def _frame(runs):
    rows = []
    for rid, (agent, label, ps) in runs.items():
        T = len(ps)
        for k, p in enumerate(ps, 1):
            rows.append({"run_id": rid, "agent_id": agent, "step": k, "T": T, "p": p, "label": label,
                         "usable_for_success_head": True, "c_hat": 10.0})
    return pd.DataFrame(rows)


def test_calibrate_threshold_rule_kmin():
    # success runs only; k_min = 2, so step 1 and step T are ignored
    df = _frame({
        "r1": ("A", 1, [0.0, 0.9, 0.8, 0.1]),  # K = {2,3}: 1-p = 0.1, 0.2 -> f_1 = 0.2
        "r2": ("A", 1, [0.0, 0.5, 0.6, 0.0]),  # 1-p = 0.5, 0.4 -> f_2 = 0.5
        "r3": ("B", 1, [0.0, 0.0]),            # K empty (T=2) -> -inf
        "r4": ("B", 0, [0.0, 0.0, 0.0, 0.0]),  # failure: ignored
    })
    rule = get_rule("a")
    f = calibrate(df, rule, 0.5, k_min=2, weighting="pooled")  # 3 runs, need 1.5 -> covering value 1 - 0.8
    assert f == np.nextafter(1 - 0.8, np.inf)
    f = calibrate(df, rule, 0.5, k_min=2, weighting="stratified")  # weights .5,.5,1 -> -inf alone covers 1 of 2
    assert f == np.nextafter(-np.inf, np.inf)


def test_calibrate_requires_success_runs():
    df = _frame({"r1": ("A", 0, [0.1, 0.2, 0.3])})
    with pytest.raises(ValueError):
        calibrate(df, get_rule("a"), 0.9, k_min=1)
