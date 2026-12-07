"""Loaders for data/processed (read-only). Each loader loads only requested columns, keeps the main pool by default,
and verifies the file checksum against data/MANIFEST.sha256 once per process (disable with verify=False).
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
import pyarrow.parquet as pq

from . import MAIN_POOL, paths
from .manifest import verify_files

_VERIFIED: set[str] = set()


def _check(rel: str, verify: bool) -> None:
    if verify and rel not in _VERIFIED:
        verify_files([rel])
        _VERIFIED.add(rel)


def _rel(p) -> str:
    return p.relative_to(paths.ROOT).as_posix()


def _with(columns: list[str] | None, required: list[str]) -> list[str] | None:
    if columns is None:
        return None
    return list(dict.fromkeys(list(required) + list(columns)))


@lru_cache(maxsize=1)
def main_run_ids() -> frozenset[str]:
    r = pd.read_parquet(paths.PROCESSED / "runs.parquet", columns=["run_id", "pool"])
    return frozenset(r.loc[r["pool"] == MAIN_POOL, "run_id"])


@lru_cache(maxsize=1)
def main_agents() -> tuple[str, ...]:
    r = pd.read_parquet(paths.PROCESSED / "runs.parquet", columns=["agent_id", "pool"])
    return tuple(sorted(r.loc[r["pool"] == MAIN_POOL, "agent_id"].unique()))


def load_runs(columns: list[str] | None = None, main_only: bool = True, verify: bool = True) -> pd.DataFrame:
    p = paths.PROCESSED / "runs.parquet"
    _check(_rel(p), verify)
    cols = _with(columns, ["run_id", "pool"]) if main_only else columns
    df = pd.read_parquet(p, columns=cols)
    if main_only:
        df = df[df["pool"] == MAIN_POOL]
        if columns is not None and "pool" not in columns:
            df = df.drop(columns="pool")
    return df.reset_index(drop=True)


def load_steps(columns: list[str] | None = None, main_only: bool = True, trim_after_submit: bool = False,
               verify: bool = True) -> pd.DataFrame:
    """steps.parquet sorted by (run_id, step). trim_after_submit drops `after_final_submit` steps (K-contract §5)."""
    p = paths.PROCESSED / "steps.parquet"
    _check(_rel(p), verify)
    req = ["run_id", "step"] + (["after_final_submit"] if trim_after_submit else [])
    cols = _with(columns, req)
    filters = None
    if main_only:
        filters = [("run_id", "in", sorted(main_run_ids()))]
    df = pd.read_parquet(p, columns=cols, filters=filters)
    if trim_after_submit:
        df = df[~df["after_final_submit"].astype(bool)]
        if columns is not None and "after_final_submit" not in columns:
            df = df.drop(columns="after_final_submit")
    return df.sort_values(["run_id", "step"], kind="stable").reset_index(drop=True)


def load_step_text(agent_id: str, columns: tuple[str, ...] = ("action_text", "obs_tail"),
                   run_ids=None, verify: bool = True) -> pd.DataFrame:
    """step_text for one agent, only the requested text columns plus keys (memory: never load all agents at once)."""
    p = paths.STEP_TEXT / f"agent_id={agent_id}" / "part.parquet"
    _check(_rel(p), verify)
    cols = ["run_id", "step"] + [c for c in columns if c not in ("run_id", "step")]
    filters = [("run_id", "in", sorted(set(run_ids)))] if run_ids is not None else None
    return pd.read_parquet(p, columns=cols, filters=filters)


def step_text_columns(agent_id: str) -> list[str]:
    return pq.read_schema(paths.STEP_TEXT / f"agent_id={agent_id}" / "part.parquet").names


def load_tasks(columns: list[str] | None = None, verify: bool = True) -> pd.DataFrame:
    p = paths.PROCESSED / "tasks.parquet"
    _check(_rel(p), verify)
    return pd.read_parquet(p, columns=_with(columns, ["instance_id"]))


def load_splits(scheme: str | None = None, fold_id: str | None = None, verify: bool = True) -> pd.DataFrame:
    p = paths.PROCESSED / "splits.parquet"
    _check(_rel(p), verify)
    filters = []
    if scheme is not None:
        filters.append(("scheme", "==", scheme))
    if fold_id is not None:
        filters.append(("fold_id", "==", fold_id))
    return pd.read_parquet(p, filters=filters or None).reset_index(drop=True)


def fold_ids(scheme: str, verify: bool = True) -> list[str]:
    return sorted(load_splits(scheme, verify=verify)["fold_id"].unique())


def load_prices(verify: bool = True) -> pd.DataFrame:
    p = paths.PROCESSED / "prices.csv"
    _check(_rel(p), verify)
    return pd.read_csv(p)


def load_leak_candidates(verify: bool = True) -> pd.DataFrame:
    p = paths.REFERENCE / "history_leak_candidates.csv"
    _check(_rel(p), verify)
    return pd.read_csv(p)
