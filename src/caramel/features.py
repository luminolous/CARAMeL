"""Fold-independent prefix features `beh_` and `cost_` (.agents/conventions/feature-spec.md, docs/feature_contract.md).

One row per (run, step k) after dropping `after_final_submit` steps. Every feature at step k reads only steps 1..k of
the same run: all operations are per-run cumulative sums, expanding/rolling windows that end at k, or forward fills.
Nothing uses a per-run total, a reverse operation, or another run.

Default interpretations (agreed with the user on 2026-11-15, not in the spec):
- "error" event / error streak / error rate = `obs_status` in {error, timeout} (equals the set of steps with a
  non-null `error_type`). `empty` is not an error.
- `test_result` has pass / fail / error: `beh_n_test_fail` counts only `fail`; `error` gets its own
  `beh_n_test_error`. "tests" for `beh_test_fail_trend` are steps with a non-null `test_result`.
- `beh_last_error_type` is stored raw here (null -> "none"); merging categories with < 0.5% train frequency into
  `rare` depends on the fold, so it is applied per fold with `collapse_rare_categories`.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import data
from .deviation import detect_run, load_rules
from .paths import FEATURES

KEY_COLUMNS = ["run_id", "agent_id", "instance_id", "step"]

ACTION_CATEGORIES = ["submit", "edit", "test", "run", "git", "search", "view", "malformed", "other"]
OBS_STATUSES = ["ok", "error", "empty", "timeout"]
TEST_RESULTS = ["none", "pass", "fail", "error"]
ERROR_EVENT_STATUSES = ("error", "timeout")
CATEGORICAL_FEATURES = ["beh_last_cat", "beh_last_obs_status", "beh_last_error_type", "beh_last_test_result"]

STEP_COLUMNS = [
    "agent_id", "instance_id", "n_actions", "action_category", "args_hash", "is_write", "obs_status",
    "obs_returncode", "n_format_errors_before", "error_type", "test_result", "obs_len", "action_len",
    "thought_len", "tokens_in", "tokens_out", "c_tok", "ctx_growth_tok",
]

# Columns that must never appear in a main-model feature matrix (docs/feature_contract.md, workflow.md).
FORBIDDEN_EXACT = {
    "C_tok", "C_usd", "C_usd_nocache", "label", "label_source", "label_missing", "n_steps", "exit_status",
    "is_complete", "api_calls_gap", "n_format_errors", "n_trailing_format_errors", "infra_error", "agent_id",
    "model_id", "model_family", "difficulty", "after_final_submit", "usable_for_success_head",
    "usable_for_cost_head",
}
FORBIDDEN_PREFIXES = ("total_", "C_usd", "id_")
# Groups allowed in non-baseline models (txt_/task_ only as ablations since EK7 revision 2026-11-23;
# the default for main models is in pipeline.DEFAULT_CONFIG["feature_groups"]).
MAIN_GROUPS = ("beh_", "cost_", "txt_", "task_")


def feature_columns(df: pd.DataFrame, groups=MAIN_GROUPS) -> list[str]:
    """Feature columns of the requested groups (by name prefix), in frame order."""
    return [c for c in df.columns if c.startswith(tuple(groups))]


def is_forbidden(col: str) -> bool:
    return col in FORBIDDEN_EXACT or col.startswith(FORBIDDEN_PREFIXES)


def _streak(flag: pd.Series, run: pd.Series) -> pd.Series:
    """Length of the run of consecutive True values ending at each row, reset at run boundaries."""
    f = flag.astype(bool)
    block = (~f).astype(np.int64).groupby(run, sort=False).cumsum()
    return f.astype(np.int64).groupby([run, block], sort=False).cumsum()


def _first_last(event: pd.Series, step: pd.Series, run: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Step of the first and of the latest event up to k (NaN before any event)."""
    ev_step = step.where(event.astype(bool)).astype("float64")
    last = ev_step.groupby(run, sort=False).ffill()
    first = ev_step.groupby(run, sort=False).cummin().groupby(run, sort=False).ffill()
    return first, last


def _rolling(s: pd.Series, run: pd.Series, window: int, how: str) -> pd.Series:
    r = s.groupby(run, sort=False).rolling(window, min_periods=1)
    out = r.sum() if how == "sum" else r.mean()
    return out.reset_index(level=0, drop=True).sort_index()


def _deviation_flags(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    out = {k: np.zeros(len(df), bool) for k in ("loop", "error_streak", "no_progress")}
    starts = np.flatnonzero(np.r_[True, df["run_id"].to_numpy()[1:] != df["run_id"].to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(df)]
    ah = df["args_hash"].astype(object).where(df["args_hash"].notna(), None).to_numpy()
    st = df["obs_status"].to_numpy()
    wr = df["is_write"].astype(bool).to_numpy()
    for a, b in zip(starts, ends):
        flags = detect_run(ah[a:b], st[a:b], wr[a:b], rules)
        for k, v in flags.items():
            out[k][a:b] = v
    return pd.DataFrame({f"beh_flag_{k}": v.astype(np.int8) for k, v in out.items()}, index=df.index)


def build_base_features(steps: pd.DataFrame, rules: dict | None = None) -> pd.DataFrame:
    """beh_ and cost_ features for the given steps (already trimmed of after_final_submit).

    `steps` needs KEY_COLUMNS + STEP_COLUMNS. Rows are sorted by (run_id, step) internally.
    """
    rules = rules or load_rules()
    df = steps.sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)
    run = df["run_id"]
    g = lambda s: s.groupby(run, sort=False)  # noqa: E731
    step = df["step"].astype("int64")
    pos = g(step).cumcount() + 1  # number of steps seen (== step when contiguous)

    f: dict[str, pd.Series] = {}
    f["beh_k"] = step

    cat = df["action_category"].astype(str)
    counts = {}
    for c in ACTION_CATEGORIES:
        counts[c] = g((cat == c).astype(np.int64)).cumsum()
        f[f"beh_n_{c}"] = counts[c]
        f[f"beh_frac_{c}"] = counts[c] / pos
    write = df["is_write"].astype(bool)
    f["beh_n_write"] = g(write.astype(np.int64)).cumsum()
    f["beh_n_actions_sum"] = g(df["n_actions"].astype("float64")).cumsum()
    for col in ("obs_len", "action_len", "thought_len"):
        v = df[col].astype("float64")
        f[f"beh_{col}_mean"] = g(v.fillna(0)).cumsum() / g(v.notna().astype(np.int64)).cumsum().replace(0, np.nan)
    f["beh_n_format_errors"] = g(df["n_format_errors_before"].astype("float64").fillna(0)).cumsum()

    # last step
    status = df["obs_status"].astype(str)
    f["beh_last_cat"] = pd.Categorical(cat, categories=ACTION_CATEGORIES)
    f["beh_last_obs_status"] = pd.Categorical(status, categories=OBS_STATUSES)
    f["beh_last_error_type"] = df["error_type"].astype(object).where(df["error_type"].notna(), "none").astype(str)
    tr = df["test_result"].astype(object).where(df["test_result"].notna(), "none").astype(str)
    f["beh_last_test_result"] = pd.Categorical(tr, categories=TEST_RESULTS)
    rc = df["obs_returncode"].astype("float64")
    f["beh_last_rc_nonzero"] = (rc != 0).astype("float64").where(rc.notna())
    f["beh_last_obs_len"] = df["obs_len"].astype("float64")
    f["beh_last_n_actions"] = df["n_actions"].astype("float64")

    # event timing
    error = status.isin(ERROR_EVENT_STATUSES)
    events = {
        "edit": cat == "edit",
        "test": cat == "test",
        "error": error,
        "test_pass": tr == "pass",
        "write": write,
    }
    for name, ev in events.items():
        first, last = _first_last(ev, step, run)
        f[f"beh_first_{name}"] = first
        f[f"beh_since_{name}"] = step - last

    # working pattern
    flags = _deviation_flags(df, rules)
    for c in flags.columns:
        f[c] = flags[c]
    f["beh_streak_error"] = _streak(error, run)
    f["beh_streak_no_write"] = _streak(~write, run)
    has_hash = df["args_hash"].notna()
    seen_before = df.duplicated(["run_id", "args_hash"], keep="first") & has_hash
    f["beh_repeat_last10"] = _rolling(seen_before.astype("float64"), run, 10, "sum")
    first_hash = has_hash & ~seen_before
    f["beh_unique_cmd_ratio"] = g(first_hash.astype(np.int64)).cumsum() / g(
        has_hash.astype(np.int64)).cumsum().replace(0, np.nan)
    f["beh_ratio_read_edit"] = (counts["view"] + counts["search"]) / (counts["edit"] + 1)
    f["beh_ratio_edit_test"] = counts["edit"] / (counts["test"] + 1)

    # error and test status
    f["beh_n_error"] = g(error.astype(np.int64)).cumsum()
    f["beh_error_rate_last5"] = _rolling(error.astype("float64"), run, 5, "mean")
    et = df["error_type"]
    new_type = et.notna() & ~df.duplicated(["run_id", "error_type"], keep="first")
    f["beh_n_error_types"] = g(new_type.astype(np.int64)).cumsum()
    f["beh_n_test_pass"] = g((tr == "pass").astype(np.int64)).cumsum()
    f["beh_n_test_fail"] = g((tr == "fail").astype(np.int64)).cumsum()
    f["beh_n_test_error"] = g((tr == "error").astype(np.int64)).cumsum()
    f["beh_test_fail_trend"] = _test_fail_trend(tr, run)

    # cost (EK6: log1p of raw values and within-run ratios only)
    tin = df["tokens_in"].astype("float64")
    tout = df["tokens_out"].astype("float64")
    ctok = df["c_tok"].astype("float64")
    tin1 = g(tin).transform("first")  # step 1 of the run: always <= k
    f["cost_log_c_tok"] = np.log1p(ctok)
    f["cost_log_tokens_in"] = np.log1p(tin)
    f["cost_log_tokens_out"] = np.log1p(tout)
    cg = df["ctx_growth_tok"].astype("float64")
    f["cost_ctx_growth_mean3"] = cg.groupby(run, sort=False).rolling(3, min_periods=1).mean().reset_index(
        level=0, drop=True).sort_index()
    f["cost_ctx_rel"] = tin / tin1.replace(0, np.nan)
    f["cost_c_rel"] = ctok / (step * tin1).replace(0, np.nan)
    f["cost_out_share"] = g(tout).cumsum() / ctok.replace(0, np.nan)

    out = pd.concat([df[KEY_COLUMNS].reset_index(drop=True), pd.DataFrame(f)], axis=1)
    out["beh_last_error_type"] = out["beh_last_error_type"].astype("category")
    return out


def _test_fail_trend(tr: pd.Series, run: pd.Series) -> pd.Series:
    """fails among the last 5 tests minus fails among the 5 tests before them, as of step k (0 before any test)."""
    is_test = tr != "none"
    t = (tr[is_test] == "fail").astype("float64")
    trun = run[is_test]
    last5 = t.groupby(trun, sort=False).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
    prev5 = last5.groupby(trun, sort=False).shift(5).fillna(0)
    # prev5 above = sum over tests (i-9..i-5) because rolling(5) at i-5 covers those
    trend = (last5 - prev5).reindex(tr.index)
    return trend.groupby(run, sort=False).ffill().fillna(0)


def collapse_rare_categories(df: pd.DataFrame, train_mask, col: str = "beh_last_error_type",
                             min_frac: float = 0.005, rare: str = "rare") -> pd.Series:
    """Merge categories with frequency < min_frac among train rows into `rare` (fit on train rows only)."""
    s = df[col].astype(str)
    freq = s[np.asarray(train_mask, bool)].value_counts(normalize=True)
    keep = sorted(freq[freq >= min_frac].index)
    out = s.where(s.isin(keep), rare)
    return pd.Categorical(out, categories=keep + ([rare] if rare not in keep else []))


def build_and_save(path=FEATURES / "base.parquet", verify: bool = True) -> dict:
    """Build beh_/cost_ for all main-pool steps (after_final_submit dropped) and save to artifacts/features."""
    t0 = time.perf_counter()
    steps = data.load_steps(STEP_COLUMNS, trim_after_submit=True, verify=verify)
    t_load = time.perf_counter() - t0
    feats = build_base_features(steps)
    t_build = time.perf_counter() - t0 - t_load
    if len(feats) != len(steps):
        raise RuntimeError(f"row count {len(feats)} != steps {len(steps)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(path, index=False)
    return {
        "rows": len(feats),
        "runs": int(feats["run_id"].nunique()),
        "n_beh": len(feature_columns(feats, ("beh_",))),
        "n_cost": len(feature_columns(feats, ("cost_",))),
        "load_seconds": round(t_load, 1),
        "build_seconds": round(t_build, 1),
    }


def load_base(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(FEATURES / "base.parquet", columns=columns)


if __name__ == "__main__":
    print(build_and_save())
