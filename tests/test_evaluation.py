"""Savings, recall, Clopper-Pearson, AUSC, bootstrap on small hand-computed examples."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from caramel.evaluation import ausc, auroc_at_q, clopper_pearson, paired_bootstrap, summarize


def outcomes():
    # 4 runs: 2 successes (one stopped), 2 failures (one stopped)
    return pd.DataFrame({
        "run_id": ["s1", "s2", "f1", "f2"],
        "label": [1, 1, 0, 0],
        "stopped": [False, True, True, False],
        "T": [10, 10, 20, 5],
        "steps_used": [10, 4, 5, 5],
        "U_tok": [100.0, 100.0, 200.0, 50.0],
        "cost_tok": [100.0, 40.0, 50.0, 50.0],
    })


def test_summarize_hand_values():
    d = summarize(outcomes())
    assert d["recall"] == 0.5
    assert d["savings_tok"] == pytest.approx(1 - 240 / 450)
    assert d["savings_step"] == pytest.approx(1 - 24 / 45)
    assert d["failure_precision"] == 0.5
    assert d["coverage_fail"] == 0.5 and d["coverage_all"] == 0.5
    lo, hi = clopper_pearson(1, 2)
    assert (d["recall_ci_low"], d["recall_ci_high"]) == (lo, hi)


def test_clopper_pearson_matches_scipy():
    for k, n in [(0, 10), (10, 10), (7, 10), (412, 450)]:
        ci = binomtest(k, n).proportion_ci(method="exact")
        lo, hi = clopper_pearson(k, n)
        assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)


def test_ausc_flat_and_linear():
    flat = pd.DataFrame({"recall": [0.7, 0.8, 0.9, 1.0], "savings_tok": [0.3, 0.3, 0.3, 0.3]})
    assert ausc(flat) == pytest.approx(0.3)
    lin = pd.DataFrame({"recall": [0.8, 1.0], "savings_tok": [0.4, 0.0]})
    assert ausc(lin) == pytest.approx(0.2)


def test_auroc_at_q():
    rows = []
    for rid, label, T, p in [("a", 1, 4, [0.1, 0.9, 0.2, 0.2]), ("b", 0, 4, [0.9, 0.1, 0.9, 0.9])]:
        for k in range(1, T + 1):
            rows.append({"run_id": rid, "label": label, "T": T, "step": k, "p": p[k - 1]})
    df = pd.DataFrame(rows)
    assert auroc_at_q(df, "p", 0.5) == 1.0  # k = 2
    assert auroc_at_q(df, "p", 0.25) == 0.0  # k = 1


def test_paired_bootstrap_point_and_identical_configs():
    o = outcomes().assign(instance_id=["t1", "t1", "t2", "t3"])
    both = pd.concat([o.assign(config="x"), o.assign(config="y", cost_tok=o["U_tok"])], ignore_index=True)
    bs = paired_bootstrap(both, [("x", "y")], n_boot=200).set_index("name")
    assert bs.loc["x", "value"] == pytest.approx(1 - 240 / 450)
    assert bs.loc["y", "value"] == pytest.approx(0.0)
    assert bs.loc["x-y", "value"] == pytest.approx(1 - 240 / 450)
    assert bs.loc["x-y", "ci_low"] <= bs.loc["x-y", "value"] <= bs.loc["x-y", "ci_high"]
    # identical configs -> zero-width difference
    same = pd.concat([o.assign(config="x"), o.assign(config="z")], ignore_index=True)
    bz = paired_bootstrap(same, [("x", "z")], n_boot=100).set_index("name")
    assert bz.loc["x-z", "ci_low"] == bz.loc["x-z", "ci_high"] == 0.0


def test_bootstrap_deterministic():
    o = outcomes().assign(instance_id=["t1", "t2", "t3", "t4"], config="x")
    a = paired_bootstrap(o, [], n_boot=50)
    b = paired_bootstrap(o, [], n_boot=50)
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a[["ci_low", "ci_high"]].to_numpy()).all()
