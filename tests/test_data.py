"""Task 00: data integrity, main pool, splits."""
from __future__ import annotations

import pandas as pd
import pytest

from caramel import data, deviation, paths
from caramel.manifest import read_manifest, verify_files

EXPECTED_PREFIX = {
    "data/processed/runs.parquet": "8ff61d41bbadbbfb",
    "data/processed/steps.parquet": "6839874ef9d6425d",
    "data/processed/splits.parquet": "75f3e83d0e5e58bc",
    "data/processed/tasks.parquet": "a841c0e9c4603ad2",
    "data/processed/prices.csv": "75ac496c087b3541",
}


def test_manifest_matches_recorded_prefixes():
    m = read_manifest()
    for rel, pref in EXPECTED_PREFIX.items():
        assert m[rel].startswith(pref), rel


def test_checksums_match_files():
    verify_files()  # all files, plus no files outside the manifest


@pytest.fixture(scope="module")
def runs():
    return data.load_runs(["agent_id", "instance_id", "usable_for_success_head", "usable_for_cost_head", "label"])


@pytest.fixture(scope="module")
def splits():
    return data.load_splits(verify=False)


def test_main_pool_counts(runs):
    assert len(runs) == 6000
    assert runs["agent_id"].nunique() == 12
    assert runs["instance_id"].nunique() == 500
    assert int(runs["usable_for_success_head"].sum()) == 5983
    assert int(runs["usable_for_cost_head"].sum()) == 6000


def test_split_roles_complete(splits):
    counts = splits.groupby(["scheme", "role"]).size().to_dict()
    assert counts == {
        ("P1", "train"): 56100, ("P1", "calib"): 9900, ("P1", "test"): 5100, ("P1", "recal_pool"): 900,
        ("P2", "train"): 224400, ("P2", "calib"): 39600, ("P2", "test"): 6000, ("P2", "recal_pool"): 3600,
        ("P2", "unused"): 86400,
    }
    # every fold covers every main run exactly once
    per_fold = splits.groupby("fold_id")["run_id"].agg(["size", "nunique"])
    assert (per_fold["size"] == 6000).all() and (per_fold["nunique"] == 6000).all()
    assert set(splits["run_id"]) == data.main_run_ids()


def test_fold_counts(splits):
    assert splits.loc[splits.scheme == "P1", "fold_id"].nunique() == 12
    assert splits.loc[splits.scheme == "P2", "fold_id"].nunique() == 60


def test_test_agent_never_in_train_or_calib(splits):
    fit = splits[splits["role"].isin(["train", "calib"])]
    assert not (fit["agent_id"] == fit["test_agent"]).any()
    test = splits[splits["role"] == "test"]
    assert (test["agent_id"] == test["test_agent"]).all()


def test_p2_test_tasks_disjoint_from_train_calib(splits):
    p2 = splits[splits.scheme == "P2"]
    for fid, g in p2.groupby("fold_id"):
        test_tasks = set(g.loc[g.role == "test", "instance_id"])
        fit_tasks = set(g.loc[g.role.isin(["train", "calib"]), "instance_id"])
        assert not (test_tasks & fit_tasks), fid


def test_leak_candidates_in_main_pool():
    leak = data.load_leak_candidates()
    assert len(leak) == 61
    assert set(leak["run_id"]) <= data.main_run_ids()


def test_loader_main_only_filters_steps():
    s = data.load_steps(["after_final_submit"], verify=False)
    assert set(s["run_id"].unique()) <= data.main_run_ids()
    assert len(s) == 305972
    assert int(s["after_final_submit"].sum()) == 1


def test_deviation_rules_path_is_repo_root():
    assert deviation.ROOT == paths.ROOT
    rules = deviation.load_rules()
    assert {"loop", "error_streak", "no_progress"} <= set(rules)


def test_step_text_has_main_agents():
    agents = data.main_agents()
    assert len(agents) == 12
    for a in agents:
        assert (paths.STEP_TEXT / f"agent_id={a}" / "part.parquet").exists()
