"""Success Head, Remaining-Cost Heads (H1-H4, B1-B3) and the stacked Success Head (EK4, EK10, EK11).

Every head is fitted only on the rows passed to `fit` (the fold's `train` rows). Early stopping uses an internal
validation split of those rows by `instance_id` (EK10). Sample weight = 1 / T_run (EK4), T_run = number of rows of
the run in the frame (steps after `after_final_submit` removal), used only as weight.
Targets: `label` (Success Head), `C_tok` (cost heads); H3 also reads the cumulative `c_tok` of the same step,
which is a legal feature (feature_contract §1).
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from . import SEED
from .paths import CONFIGS

COST_VARIANTS = ("H1", "H2", "H3", "H4", "B1", "B2", "B3")


def load_lgbm_params(path: Path = CONFIGS / "lgbm.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def run_weights(run_ids: pd.Series) -> np.ndarray:
    """1 / T_run per row (T_run = rows of that run in the frame)."""
    return (1.0 / run_ids.map(run_ids.value_counts())).to_numpy(dtype="float64")


def internal_split(instance_ids: pd.Series, frac: float, seed: int = SEED) -> np.ndarray:
    """Boolean mask of validation rows: a random `frac` of the distinct instance_ids."""
    uniq = np.sort(instance_ids.unique())
    n_val = max(1, int(round(frac * len(uniq))))
    val_ids = np.random.default_rng(seed).choice(uniq, n_val, replace=False)
    return instance_ids.isin(val_ids).to_numpy()


class _LGBM:
    """Thin wrapper around lgb.train with the fixed EK10 parameters and early stopping."""

    def __init__(self, features: list[str], params: dict | None = None, seed: int = SEED):
        self.features = list(features)
        self.params = dict(params or load_lgbm_params())
        self.seed = seed

    def _lgb_params(self, objective: str, **extra) -> dict:
        p = self.params
        out = {
            "objective": objective,
            "num_leaves": p["num_leaves"],
            "learning_rate": p["learning_rate"],
            "min_child_samples": p["min_child_samples"],
            "feature_fraction": p["feature_fraction"],
            "bagging_fraction": p["bagging_fraction"],
            "bagging_freq": p["bagging_freq"],
            "seed": self.seed,
            "bagging_seed": self.seed,
            "feature_fraction_seed": self.seed,
            "data_random_seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": p.get("num_threads", 0),
            "verbose": -1,
        }
        out.update(extra)
        return out

    def _train(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray, groups: pd.Series, objective: str,
               **extra) -> lgb.Booster:
        val = internal_split(groups, self.params["val_frac"], self.seed)
        dtr = lgb.Dataset(X[~val], y[~val], weight=w[~val], free_raw_data=True)
        dva = lgb.Dataset(X[val], y[val], weight=w[val], reference=dtr, free_raw_data=True)
        booster = lgb.train(
            self._lgb_params(objective, **extra), dtr, num_boost_round=self.params["n_estimators"],
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(self.params["early_stopping_rounds"], verbose=False)],
        )
        self.fit_mask_ = ~val
        return booster

    def _predict(self, booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
        return booster.predict(X[self.features], num_iteration=booster.best_iteration)


class SuccessHead(_LGBM):
    """P(success | prefix) with LightGBM binary objective. Applies `success_overrides` from configs/lgbm.yaml
    (task 02 EK10 adjustment) unless `use_overrides=False`."""

    def __init__(self, features: list[str], params: dict | None = None, seed: int = SEED,
                 use_overrides: bool = True):
        super().__init__(features, params, seed)
        if use_overrides:
            self.params.update(self.params.get("success_overrides") or {})

    def fit(self, df: pd.DataFrame) -> "SuccessHead":
        y = df["label"].astype(int).to_numpy()
        self.booster_ = self._train(df[self.features], y, run_weights(df["run_id"]), df["instance_id"], "binary")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._predict(self.booster_, df)

    def save(self, d: Path, name: str) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.booster_.save_model(str(d / f"{name}.txt"), num_iteration=self.booster_.best_iteration)


class CostHead(_LGBM):
    """Remaining-cost head ĉ_k for C_tok. Variants:
    H1 Tweedie on C_tok; H2 log1p(C_tok) + Duan smearing; H3 log1p(C_tok) - log1p(c_tok) + smearing;
    H4 quantile regression on log1p(C_tok) for q = 0.1/0.5/0.9 (ĉ = median);
    B1 weighted mean C_tok per k (k capped at train P99); B2 α · c_tok, α = median C/c on train;
    B3 linear regression on the `cost_` features, target log1p(C_tok) + smearing (NaN filled with train median),
       predictions clipped to [0, max C_tok of the fit rows] (EK13b).
    """

    QUANTILES = (0.1, 0.5, 0.9)

    def __init__(self, variant: str, features: list[str], params: dict | None = None, seed: int = SEED):
        if variant not in COST_VARIANTS:
            raise ValueError(variant)
        super().__init__(features, params, seed)
        self.variant = variant
        self.state_: dict = {}

    def fit(self, df: pd.DataFrame) -> "CostHead":
        C = df["C_tok"].to_numpy(dtype="float64")
        w = run_weights(df["run_id"])
        v = self.variant
        if v == "H1":
            self.booster_ = self._train(df[self.features], C, w, df["instance_id"], "tweedie",
                                        tweedie_variance_power=self.params["tweedie_variance_power"])
        elif v in ("H2", "H3"):
            y = np.log1p(C) - (np.log1p(df["c_tok"].to_numpy(dtype="float64")) if v == "H3" else 0.0)
            self.booster_ = self._train(df[self.features], y, w, df["instance_id"], "regression")
            m = self.fit_mask_
            resid = y[m] - self._predict(self.booster_, df[m])
            self.state_["smear"] = float(np.average(np.exp(resid), weights=w[m]))
        elif v == "H4":
            y = np.log1p(C)
            self.boosters_ = {q: self._train(df[self.features], y, w, df["instance_id"], "quantile", alpha=q)
                              for q in self.QUANTILES}
        elif v == "B1":
            k = df["step"].to_numpy()
            cap = int(np.percentile(k, 99))
            kc = np.minimum(k, cap)
            tab = pd.DataFrame({"k": kc, "C": C, "w": w}).groupby("k").apply(
                lambda g: np.average(g["C"], weights=g["w"]), include_groups=False)
            self.state_.update(cap=cap, table={int(i): float(x) for i, x in tab.items()})
        elif v == "B2":
            c = df["c_tok"].to_numpy(dtype="float64")
            self.state_["alpha"] = float(np.median(C / c))
        elif v == "B3":
            X = df[self.features].astype("float64")
            med = X.median()
            y = np.log1p(C)
            lr = LinearRegression().fit(X.fillna(med), y, sample_weight=w)
            resid = y - lr.predict(X.fillna(med))
            self.state_.update(median=med.to_dict(), coef=lr.coef_.tolist(), intercept=float(lr.intercept_),
                               smear=float(np.average(np.exp(resid), weights=w)), c_max=float(C.max()))
        return self

    def predict(self, df: pd.DataFrame, quantiles: bool = False):
        v = self.variant
        if v == "H1":
            out = self._predict(self.booster_, df)
        elif v == "H2":
            out = np.exp(self._predict(self.booster_, df)) * self.state_["smear"] - 1
        elif v == "H3":
            base = np.log1p(df["c_tok"].to_numpy(dtype="float64"))
            out = np.exp(self._predict(self.booster_, df) + base) * self.state_["smear"] - 1
        elif v == "H4":
            qs = {q: np.expm1(self._predict(b, df)) for q, b in self.boosters_.items()}
            out = qs[0.5]
            if quantiles:
                return np.clip(out, 1, None), {q: np.clip(x, 1, None) for q, x in qs.items()}
        elif v == "B1":
            k = np.minimum(df["step"].to_numpy(), self.state_["cap"])
            tab = self.state_["table"]
            keys = np.array(sorted(tab))
            vals = np.array([tab[i] for i in keys])
            # k values absent from train fall back to the nearest smaller train k
            idx = np.clip(np.searchsorted(keys, k, side="right") - 1, 0, len(keys) - 1)
            out = vals[idx]
        elif v == "B2":
            out = self.state_["alpha"] * df["c_tok"].to_numpy(dtype="float64")
        elif v == "B3":
            X = df[self.features].astype("float64").fillna(pd.Series(self.state_["median"]))
            out = np.exp(X.to_numpy() @ np.array(self.state_["coef"]) + self.state_["intercept"]) \
                * self.state_["smear"] - 1
            # EK13b: clip to [0, max train C_tok] (few outlier rows can blow up the smearing factor, see x2 log)
            out = np.clip(out, 0, self.state_["c_max"])
        out = np.clip(np.asarray(out, dtype="float64"), 1, None)  # ĉ clipped to >= 1 token (protocol)
        return (out, None) if quantiles else out

    def save(self, d: Path, name: str) -> None:
        d.mkdir(parents=True, exist_ok=True)
        if hasattr(self, "booster_"):
            self.booster_.save_model(str(d / f"{name}.txt"), num_iteration=self.booster_.best_iteration)
        for q, b in getattr(self, "boosters_", {}).items():
            b.save_model(str(d / f"{name}_q{q}.txt"), num_iteration=b.best_iteration)
        (d / f"{name}_state.json").write_text(json.dumps({"variant": self.variant, **self.state_}), encoding="utf8")


def oof_cost_predictions(df: pd.DataFrame, make_head, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold ĉ for train rows (EK11): GroupKFold by instance_id inside train."""
    out = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(df, groups=df["instance_id"]):
        h = make_head().fit(df.iloc[tr])
        out[te] = h.predict(df.iloc[te])
    return out


class StackedSuccessHead(SuccessHead):
    """Success Head with extra feature `stack_c_hat` = log1p(ĉ_k) (EK11).

    Train rows use out-of-fold ĉ (5-fold GroupKFold per instance_id within train); calib/test rows use ĉ from the
    cost head fitted on all train rows. The caller passes those ĉ values; this class only adds the column.
    """

    STACK_COL = "stack_c_hat"

    def __init__(self, features: list[str], params: dict | None = None, seed: int = SEED):
        super().__init__(list(features) + [self.STACK_COL], params, seed)

    def fit(self, df: pd.DataFrame, c_hat_oof: np.ndarray) -> "StackedSuccessHead":
        return super().fit(df.assign(**{self.STACK_COL: np.log1p(c_hat_oof)}))

    def predict(self, df: pd.DataFrame, c_hat: np.ndarray) -> np.ndarray:
        return super().predict(df.assign(**{self.STACK_COL: np.log1p(c_hat)}))
