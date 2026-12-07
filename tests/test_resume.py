"""Resume after interruption: finished folds are skipped, half-written files ignored, config must match,
and a recomputed fold gives identical predictions (fixed seed)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import caramel.io as cio
import caramel.pipeline as pl
from caramel.io import atomic_write_parquet, preds_complete, preds_path, prepare_run_dir


@pytest.fixture()
def results_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(cio.paths, "RESULTS", tmp_path)
    return tmp_path


def test_prepare_run_dir_refuses_and_resumes(results_tmp):
    d, resumed = prepare_run_dir("x", "r1", {"a": 1, "folds": ["F1"]})
    assert not resumed and (d / "config.yaml").exists()
    with pytest.raises(FileExistsError):
        prepare_run_dir("x", "r1", {"a": 1, "folds": ["F1"]})
    d2, resumed = prepare_run_dir("x", "r1", {"a": 1, "folds": ["F1"]}, resume=True)
    assert resumed and d2 == d
    with pytest.raises(RuntimeError, match="config differs"):
        prepare_run_dir("x", "r1", {"a": 2, "folds": ["F1"]}, resume=True)


def test_half_written_file_is_not_complete(results_tmp):
    d, _ = prepare_run_dir("x", "r2", {})
    p = preds_path(d, "P1:a")
    p.write_bytes(b"PAR1 garbage")  # truncated parquet under the final name
    assert not preds_complete(d, "P1:a")
    atomic_write_parquet(pd.DataFrame({"v": [1, 2]}), p)
    assert preds_complete(d, "P1:a") and not p.with_name(p.name + ".tmp").exists()


def test_resume_skips_done_folds(results_tmp, monkeypatch):
    calls = []

    class FakeFD:
        agents, families = ["a"], ["f"]

        def frame(self, fid):
            return pd.DataFrame({"run_id": ["r"], "step": [1], "role": ["test"], "usable_for_success_head": [True]})

    def fake_fit(frame, cfg, agents, families, mdir, verify):
        calls.append(frame)
        return pd.DataFrame({"run_id": ["r"], "step": [1], "p": [0.5]}), {"timing": {}}

    monkeypatch.setattr(pl, "fit_predict_fold", fake_fit)
    cfg = {"save_models": False}
    d, _ = prepare_run_dir("x", "r3", cfg)
    folds = ["P1:a", "P1:b", "P1:c"]

    # first run "interrupted" after fold 1: simulate by running only fold a
    pl.run_model_stage(cfg, folds[:1], d, "r3", fd=FakeFD(), verify=False)
    assert len(calls) == 1
    # stray tmp from an interrupted write of fold b must be ignored
    preds_path(d, "P1:b").with_name("P1__b.parquet.tmp").write_bytes(b"partial")
    calls.clear()
    m = pl.run_model_stage(cfg, folds, d, "r3", fd=FakeFD(), verify=False, resume=True)
    assert len(calls) == 2  # only b and c recomputed
    assert all(preds_complete(d, f) for f in folds)
    assert len(m["resumed_at"]) == 1 and set(m["fold_info"]) == set(folds)
    saved = json.loads((d / "manifest.json").read_text(encoding="utf8"))
    assert saved["finished_at"] and saved["folds"] == folds

    # everything done: resume again runs nothing
    calls.clear()
    pl.run_model_stage(cfg, folds, d, "r3", fd=FakeFD(), verify=False, resume=True)
    assert calls == []


def test_rule_stage_refuses_incomplete_model_stage(results_tmp):
    d, _ = prepare_run_dir("x", "r4", {})
    (d / "manifest.json").write_text(json.dumps({"folds": ["P1:a", "P1:b"]}), encoding="utf8")
    atomic_write_parquet(pd.DataFrame({"v": [1]}), preds_path(d, "P1:a"))
    with pytest.raises(RuntimeError, match="finish the model stage"):
        pl.run_rule_stage(d, {})


def test_recomputed_fold_is_identical():
    """Determinism behind resume: the same fold fitted twice gives the same predictions."""
    from tests.test_pipeline import SMALL_CFG  # noqa: F401  (reuse small config)
    import numpy as np

    from caramel import SEED

    fd = pl.FoldData(verify=False)
    f = fd.frame("P1:gpt-5-mini")
    rng = np.random.default_rng(SEED)
    keep = []
    for role, n in (("train", 300), ("calib", 40), ("test", 30)):
        ids = np.sort(f.loc[f.role == role, "run_id"].unique())
        keep += list(rng.choice(ids, n, replace=False))
    small = f[f.run_id.isin(keep)].reset_index(drop=True)
    cfg = {**SMALL_CFG, "heads": {**SMALL_CFG["heads"], "extra_cost": [], "baselines": []}}
    a, _ = pl.fit_predict_fold(small, cfg, fd.agents, fd.families, verify=False)
    b, _ = pl.fit_predict_fold(small, cfg, fd.agents, fd.families, verify=False)
    pd.testing.assert_frame_equal(a, b)
