"""Task 01: main feature groups contain no forbidden column (docs/feature_contract.md, workflow.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caramel import SEED, data
from caramel.features import (
    CATEGORICAL_FEATURES, MAIN_GROUPS, STEP_COLUMNS, build_base_features, collapse_rare_categories,
    feature_columns, is_forbidden,
)
from caramel.paths import FEATURES

FORBIDDEN_EXAMPLES = ["C_tok", "C_usd", "C_usd_nocache", "label", "n_steps", "total_tokens_in", "exit_status",
                      "agent_id", "id_agent", "id_task_resolve_rate", "infra_error", "difficulty"]


def test_forbidden_detector():
    for c in FORBIDDEN_EXAMPLES:
        assert is_forbidden(c), c
    assert not is_forbidden("beh_k") and not is_forbidden("cost_log_c_tok")


def test_step_inputs_exclude_targets():
    """The feature builder reads no target / total / label column from steps.parquet."""
    read = set(STEP_COLUMNS) - {"agent_id", "instance_id"}  # keys only, never features
    assert not any(is_forbidden(c) for c in read)
    assert not ({"C_tok", "C_usd", "C_usd_nocache", "c_usd", "cost_usd_cache", "tokens_cached",
                 "tokens_reasoning", "message_form", "elapsed_ms"} & read)


@pytest.fixture(scope="module")
def small_steps():
    steps = data.load_steps(STEP_COLUMNS + ["C_tok", "C_usd"], trim_after_submit=True, verify=False)
    runs = np.random.default_rng(SEED).choice(np.sort(steps["run_id"].unique()), 30, replace=False)
    return steps[steps["run_id"].isin(runs)].reset_index(drop=True)


def test_features_independent_of_targets(small_steps):
    """Scrambling C_tok / C_usd / label in the input changes no feature, and they do not appear in the output."""
    a = build_base_features(small_steps)
    s2 = small_steps.copy()
    rng = np.random.default_rng(1)
    s2["C_tok"] = rng.permutation(s2["C_tok"].to_numpy())
    s2["C_usd"] = rng.random(len(s2))
    s2["label"] = rng.integers(0, 2, len(s2))
    b = build_base_features(s2)
    cols = feature_columns(a, MAIN_GROUPS)
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not {"C_tok", "C_usd", "label"} & set(b.columns)


def test_main_groups_clean_on_base_parquet():
    p = FEATURES / "base.parquet"
    if not p.exists():
        pytest.skip("artifacts/features/base.parquet not built")
    import pyarrow.parquet as pq

    cols = pq.read_schema(p).names
    main = [c for c in cols if c.startswith(MAIN_GROUPS)]
    assert main, "no feature columns"
    assert not [c for c in main if is_forbidden(c)]
    assert not [c for c in cols if c.startswith("id_")]
    assert set(CATEGORICAL_FEATURES) <= set(main)


def test_text_columns_are_main_groups():
    from caramel.text import TextFeaturizer

    t = TextFeaturizer()
    for c in t.txt_cols + t.task_cols:
        assert c.startswith(MAIN_GROUPS) and not is_forbidden(c)


def test_collapse_rare_uses_train_only():
    df = pd.DataFrame({"beh_last_error_type": ["a"] * 990 + ["b"] * 10 + ["c"] * 500})
    train = np.r_[np.ones(1000, bool), np.zeros(500, bool)]
    out = collapse_rare_categories(df, train, min_frac=0.02)
    assert list(out.categories) == ["a", "rare"]  # b < 2% of train; c never in train
    assert set(out[1000:]) == {"rare"}
