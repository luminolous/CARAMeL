"""Task 01: features at step k depend only on steps 1..k (feature-spec.md, feature_contract.md §1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel import SEED, data
from caramel.features import KEY_COLUMNS, STEP_COLUMNS, build_base_features, feature_columns

N_RUNS = 20


@pytest.fixture(scope="module")
def sample_steps():
    steps = data.load_steps(STEP_COLUMNS, trim_after_submit=True, verify=False)
    rng = np.random.default_rng(SEED)
    runs = rng.choice(np.sort(steps["run_id"].unique()), N_RUNS, replace=False)
    return steps[steps["run_id"].isin(runs)].reset_index(drop=True)


@pytest.fixture(scope="module")
def full_features(sample_steps):
    return build_base_features(sample_steps).set_index(["run_id", "step"])


def _assert_rows_equal(a: pd.DataFrame, b: pd.DataFrame):
    cols = feature_columns(a, ("beh_", "cost_"))
    # categorical category sets depend on which values occur; compare the values themselves
    norm = lambda d: d[cols].apply(lambda s: s.astype(str) if isinstance(s.dtype, pd.CategoricalDtype) else s)  # noqa: E731
    pd.testing.assert_frame_equal(norm(a), norm(b), check_exact=False, rtol=1e-12, atol=1e-12)


def test_truncation_all_k(sample_steps, full_features):
    """For every run and every k: features of the run cut at k == rows <= k of the full run."""
    for run_id, g in sample_steps.groupby("run_id"):
        full = full_features.loc[run_id]
        for k in range(1, g["step"].max() + 1):
            cut = build_base_features(g[g["step"] <= k]).set_index("step")
            _assert_rows_equal(cut, full.loc[:k])


def test_shuffle_future_steps(sample_steps, full_features):
    """Permuting the content of steps > k (and of other runs) leaves features at <= k unchanged."""
    rng = np.random.default_rng(SEED + 1)
    content = [c for c in STEP_COLUMNS if c not in ("agent_id", "instance_id")]
    for run_id, g in sample_steps.groupby("run_id"):
        T = int(g["step"].max())
        for k in sorted({1, 3, T // 2, T - 1} - {0}):
            if k >= T:
                continue
            g2 = g.copy().reset_index(drop=True)
            fut = np.flatnonzero(g2["step"].to_numpy() > k)
            perm = rng.permutation(fut)
            for c in content:
                g2.loc[fut, c] = g2.loc[perm, c].to_numpy()
            # also mutate future values outright
            g2.loc[fut, "tokens_in"] = g2.loc[fut, "tokens_in"] * 7 + 1
            g2.loc[fut, "c_tok"] = g2.loc[fut, "c_tok"] * 3
            got = build_base_features(g2).set_index("step").loc[:k]
            _assert_rows_equal(got, full_features.loc[run_id].loc[:k])


def test_row_count_and_keys(sample_steps, full_features):
    assert len(full_features) == len(sample_steps)
    assert set(KEY_COLUMNS) - {"run_id", "step"} <= set(full_features.columns)


def test_base_parquet_row_count():
    from caramel.paths import FEATURES

    p = FEATURES / "base.parquet"
    if not p.exists():
        pytest.skip("artifacts/features/base.parquet not built")
    import pyarrow.parquet as pq

    steps = data.load_steps(["after_final_submit"], verify=False)
    expected = int((~steps["after_final_submit"].astype(bool)).sum())
    assert pq.ParquetFile(p).metadata.num_rows == expected == 305971
