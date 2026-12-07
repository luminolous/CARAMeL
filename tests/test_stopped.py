import numpy as np
import pandas as pd

from caramel.stopped import holm, longest_streak, prefix_measures, rank_biserial, repeated, stop_measures


def test_repeated_ignores_none():
    assert repeated(["a", None, "a", "b", None, "b", "a"]).tolist() == [False, False, True, False, False, True, True]


def test_longest_streak():
    assert longest_streak([1, 1, 0, 1, 1, 1, 0]) == 3
    assert longest_streak([]) == 0


def test_prefix_measures():
    m = prefix_measures(["x", "x", None, "y"], ["ok", "error", "error", "ok"], [False, True, False, False],
                        ["view", "edit", "test", "test"], [None, None, "fail", "pass"], [0, 2, 0, 1])
    assert m["rep_frac"] == 0.25
    assert m["max_err_streak"] == 2
    assert m["steps_since_edit"] == 2 and m["n_edits"] == 1
    assert m["ran_test"] == 1 and m["last_test_pass"] == 1
    assert m["n_format_errors"] == 3 and m["err_frac"] == 0.5


def test_no_edit_no_test():
    m = prefix_measures(["a"], ["ok"], [False], ["view"], [None], [0])
    assert m["steps_since_edit"] == 1 and m["ran_test"] == 0 and np.isnan(m["last_test_pass"])


def test_stop_measures_uses_prefix_only():
    s = pd.DataFrame({"run_id": "r", "step": [1, 2, 3], "args_hash": ["a", "a", "a"], "obs_status": "ok",
                      "is_write": False, "action_category": "view", "test_result": None, "n_format_errors_before": 0})
    out = stop_measures(s, pd.Series({"r": 2}))
    assert out["rep_frac_pre"].iloc[0] == 0.5


def test_rank_biserial_sign_and_holm():
    p, r = rank_biserial([5, 6, 7], [1, 2, 3])
    assert r == 1.0 and p < 0.2
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.isnan(holm([np.nan, 0.01])[0])
