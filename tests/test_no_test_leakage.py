"""Task 01 (text part): IDF/SVD fitting touches only `train` rows of the fold; test agents never in train/calib."""
from __future__ import annotations

import numpy as np
import pytest

from caramel import data
from caramel.text import fit_fold

SMALL = dict(n_features=2 ** 14, n_components=8, max_fit_rows=3000)


def test_test_agent_absent_from_fit_roles_all_folds():
    sp = data.load_splits(verify=False)
    fit = sp[sp["role"].isin(["train", "calib"])]
    assert not (fit["agent_id"] == fit["test_agent"]).any()


@pytest.mark.parametrize("fold_id", ["P1:gpt-5-mini", "P2:claude-4-6-opus:t2"])
def test_text_fit_uses_train_rows_only(fold_id):
    tf, rows = fit_fold(fold_id, verify=False, **SMALL)
    train_runs = set(rows.loc[rows.role == "train", "run_id"])
    other_runs = set(rows.loc[rows.role != "train", "run_id"])
    assert tf.fit_run_ids_ <= train_runs
    assert not (tf.fit_run_ids_ & other_runs)
    assert tf.n_fit_rows_ == SMALL["max_fit_rows"]

    train_tasks = set(rows.loc[rows.role == "train", "instance_id"])
    assert tf.fit_instance_ids_ == train_tasks
    test_agent = rows.loc[rows.role == "test", "agent_id"].unique()
    assert len(test_agent) == 1
    assert test_agent[0] not in set(rows.loc[rows.run_id.isin(tf.fit_run_ids_), "agent_id"])
    if fold_id.startswith("P2"):
        test_tasks = set(rows.loc[rows.role == "test", "instance_id"])
        assert not (tf.fit_instance_ids_ & test_tasks)

    # transform works on non-train rows and gives finite values in the original row order
    sub = rows[rows.role == "test"].head(500)
    out = tf.transform(sub)
    assert list(out["run_id"]) == list(sub["run_id"]) and list(out["step"]) == list(sub["step"])
    assert np.isfinite(out.drop(columns=["run_id", "step"]).to_numpy()).all()


def test_text_transform_causal():
    """txt_ at step k is unchanged when steps > k are removed from the input rows."""
    tf, rows = fit_fold("P1:gpt-5-mini", verify=False, **SMALL)
    run = rows[rows.role == "test"]["run_id"].iloc[0]
    g = rows[rows.run_id == run]
    k = int(g["step"].max()) // 2
    full = tf.transform(g).set_index("step").loc[:k]
    cut = tf.transform(g[g.step <= k]).set_index("step")
    np.testing.assert_allclose(full.drop(columns="run_id").to_numpy(), cut.drop(columns="run_id").to_numpy(),
                               rtol=1e-5, atol=1e-6)
