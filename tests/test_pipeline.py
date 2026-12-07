"""Model stage never reads label / C_tok / eval columns of calib and test rows; rule stage runs end to end."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel import SEED
from caramel.pipeline import FoldData, evaluate_fold, fit_predict_fold

SMALL_CFG = {
    "heads": {"success": True, "stack": True, "cost": "H2", "extra_cost": ["B1", "B2"],
              "baselines": ["task_identity", "len_cost", "model_identity"]},
    "stack_oof_splits": 2,
    "text": {"n_features": 2 ** 12, "n_components": 4, "max_fit_rows": 2000},
}


@pytest.fixture(scope="module")
def fd():
    return FoldData(verify=False)


@pytest.fixture(scope="module")
def small_frame(fd):
    """A subsample of fold P2:gpt-5-mini:t1: 400 train runs, 60 calib runs, all test runs."""
    f = fd.frame("P2:gpt-5-mini:t1")
    rng = np.random.default_rng(SEED)
    keep = []
    for role, n in (("train", 400), ("calib", 60), ("test", 10_000)):
        ids = np.sort(f.loc[f.role == role, "run_id"].unique())
        keep += list(rng.choice(ids, min(n, len(ids)), replace=False))
    return f[f.run_id.isin(keep)].reset_index(drop=True)


@pytest.fixture(scope="module", autouse=True)
def fast_lgbm(monkeypatch_module):
    import caramel.pipeline as pl

    small = dict(pl.load_lgbm_params(), n_estimators=60, early_stopping_rounds=10, num_threads=4)
    monkeypatch_module.setattr(pl, "load_lgbm_params", lambda: small)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_predictions_ignore_eval_columns_of_calib_test(fd, small_frame):
    a, _ = fit_predict_fold(small_frame, SMALL_CFG, fd.agents, fd.families, verify=False)
    scr = small_frame.copy()
    m = (scr.role != "train").to_numpy()
    rng = np.random.default_rng(0)
    scr.loc[m, "label"] = rng.permutation(1 - scr.loc[m, "label"].fillna(0).to_numpy())
    scr.loc[m, "C_tok"] = rng.integers(0, 10 ** 6, m.sum())
    scr.loc[m, "T"] = 1
    scr.loc[m, "usable_for_success_head"] = False
    scr.loc[m, "c_usd"] = -1.0
    b, _ = fit_predict_fold(scr, SMALL_CFG, fd.agents, fd.families, verify=False)
    pred_cols = [c for c in a.columns if c.startswith(("p", "c_hat"))]
    assert {"p", "p_stack", "c_hat", "p_task_identity"} <= set(pred_cols)
    pd.testing.assert_frame_equal(a[pred_cols], b[pred_cols])
    # eval columns re-attached from the frame afterwards
    assert (b.loc[b.role != "train", "c_usd"] == -1.0).all()


def test_rule_stage_on_small_fold(fd, small_frame):
    preds, info = fit_predict_fold(small_frame, SMALL_CFG, fd.agents, fd.families, verify=False)
    assert set(preds.role) == {"calib", "test"}
    assert preds["p"].between(0, 1).all() and (preds["c_hat"] >= 1).all()
    rules = ["a", "b", "c", "d", "ocost", "ooutcome", "budget_step", "budget_token", "rule_based",
             "a:p_len_cost"]
    o = evaluate_fold(preds, rules, [0.9], k_min=3)
    assert set(o.config) == set(rules)
    oo = o[o.config == "ooutcome"]
    assert (oo.loc[oo.label == 1, "stopped"] == False).all()  # noqa: E712
    assert ((o.cost_tok <= o.U_tok + 1e-9)).all()
