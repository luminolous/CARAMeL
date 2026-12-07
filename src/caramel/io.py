"""Write experiment results to results/<exp>/<run_name>/ (never overwrite): config, manifest, preds, metrics."""
from __future__ import annotations

import datetime as dt
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from . import SEED, paths
from .manifest import manifest_digest

KEY_PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "pyyaml")


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def default_run_name(label: str) -> str:
    return f"{dt.date.today().isoformat()}_{label}"


def package_versions() -> dict[str, str]:
    out = {}
    for name in KEY_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def make_run_dir(experiment: str, run_name: str) -> Path:
    """Create results/<experiment>/<run_name>/; refuse to reuse an existing run_name."""
    d = paths.RESULTS / experiment / run_name
    if d.exists():
        raise FileExistsError(f"{d} already exists; results are never overwritten, choose a new run_name "
                              f"(or pass --resume to continue an interrupted run)")
    (d / "preds").mkdir(parents=True)
    return d


def _normalize(config: dict) -> dict:
    """Config as it reads back from config.yaml (yaml round trip), for comparison."""
    return yaml.safe_load(yaml.safe_dump(config, sort_keys=True, allow_unicode=True))


def prepare_run_dir(experiment: str, run_name: str, config: dict, resume: bool = False) -> tuple[Path, bool]:
    """New run: create the dir and write config.yaml. resume=True on an existing dir: continue it only if its
    config.yaml equals `config` exactly (otherwise raise; never mix configs in one run_name).
    Returns (run_dir, resumed)."""
    d = paths.RESULTS / experiment / run_name
    if resume and d.exists():
        cfg_path = d / "config.yaml"
        if not cfg_path.exists():
            raise RuntimeError(f"{d} has no config.yaml; cannot resume safely")
        old = yaml.safe_load(cfg_path.read_text(encoding="utf8"))
        if _normalize(old) != _normalize(config):
            diff = sorted(k for k in set(old) | set(config) if _normalize(old).get(k) != _normalize(config).get(k))
            raise RuntimeError(f"config differs from {cfg_path} in keys {diff}; use a new run_name")
        (d / "preds").mkdir(exist_ok=True)
        return d, True
    d = make_run_dir(experiment, run_name)
    write_config(d, config)
    return d, False


def write_config(run_dir: Path, config: dict) -> None:
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf8")


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to <path>.tmp then rename, so an interrupted write never leaves a half file under the final name."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def read_manifest_json(run_dir: Path) -> dict | None:
    p = run_dir / "manifest.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def base_manifest(folds: list[str] | None = None, seed: int = SEED) -> dict:
    return {
        "started_at": now_iso(),
        "finished_at": None,
        "seed": seed,
        "data_manifest_sha256": manifest_digest(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "folds": folds or [],
        "fold_seconds": {},
    }


def write_manifest_json(run_dir: Path, manifest: dict) -> None:
    atomic_write_text(run_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))


def preds_path(run_dir: Path, fold_id: str) -> Path:
    return run_dir / "preds" / f"{fold_id.replace(':', '__')}.parquet"


def write_preds(run_dir: Path, fold_id: str, preds: pd.DataFrame) -> Path:
    p = preds_path(run_dir, fold_id)
    atomic_write_parquet(preds, p)
    return p


def preds_complete(run_dir: Path, fold_id: str) -> bool:
    """True if the fold's prediction file exists and its parquet footer reads (a finished, atomic write)."""
    import pyarrow.parquet as pq

    p = preds_path(run_dir, fold_id)
    if not p.exists():
        return False
    try:
        pq.ParquetFile(p).metadata
        return True
    except Exception:
        return False


METRIC_COLUMNS = ["scheme", "config", "rho", "metric", "value", "ci_low", "ci_high"]


def write_metrics(run_dir: Path, metrics: pd.DataFrame, per_agent: pd.DataFrame | None = None) -> None:
    missing = set(METRIC_COLUMNS) - set(metrics.columns)
    if missing:
        raise ValueError(f"metrics missing columns {sorted(missing)}")
    metrics[METRIC_COLUMNS].to_csv(run_dir / "metrics.csv", index=False)
    if per_agent is not None:
        per_agent.to_csv(run_dir / "per_agent.csv", index=False)
