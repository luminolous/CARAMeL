"""Text features `txt_` (trajectory step k) and `task_` (problem statement), fitted per fold on `train` rows only (EK7).

Pipeline per group: HashingVectorizer (2^18, unigram + bigram, alternate_sign=False) -> TF-IDF (IDF fitted) ->
TruncatedSVD (32). The hashing step is stateless; IDF and SVD are the only fitted parts and see only:
- txt_: at most 50,000 random step rows of `train` runs (seed EK3);
- task_: the distinct tasks (`instance_id`) of `train` runs, text = `problem_statement` only (EK7; `hints_text` not used).
Fitted ids are kept in `fit_run_ids_` / `fit_instance_ids_` so tests can check that nothing else was touched.
The text of step k is only that step's own `action_text` + `obs_tail`, so txt_ at k is causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from . import SEED, data

STEP_TEXT_COLUMNS = ("action_text", "obs_tail")


def _step_doc(df: pd.DataFrame) -> pd.Series:
    a = df["action_text"].fillna("").astype(str)
    o = df["obs_tail"].fillna("").astype(str)
    return a + "\n" + o


class _HashTfidfSvd:
    def __init__(self, n_features: int, n_components: int, seed: int):
        self.vec = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False, norm=None,
                                     dtype=np.float32)
        self.tfidf = TfidfTransformer()
        self.svd = TruncatedSVD(n_components=n_components, random_state=seed)

    def fit(self, docs) -> "_HashTfidfSvd":
        x = self.tfidf.fit_transform(self.vec.transform(docs))
        self.svd.fit(x)
        return self

    def transform(self, docs) -> np.ndarray:
        return self.svd.transform(self.tfidf.transform(self.vec.transform(docs))).astype(np.float32)


class TextFeaturizer:
    """fit(train_rows) then transform(rows). Rows need run_id, step, agent_id, instance_id."""

    def __init__(self, n_features: int = 2 ** 18, n_components: int = 32, max_fit_rows: int = 50_000,
                 seed: int = SEED, verify: bool = True, groups: tuple[str, ...] = ("txt_", "task_")):
        self.groups = tuple(groups)  # ("task_",) skips the step-text group (X2: cost head + task_)
        self.n_features = n_features
        self.n_components = n_components
        self.max_fit_rows = max_fit_rows
        self.seed = seed
        self.verify = verify
        self.txt_cols = [f"txt_svd_{i}" for i in range(n_components)]
        self.task_cols = [f"task_svd_{i}" for i in range(n_components)]

    # -- loading -------------------------------------------------------------------------------------------------
    def _load_docs(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Step documents for the given (run_id, step) rows, read per agent, only the needed columns."""
        parts = []
        for agent, g in rows.groupby("agent_id", sort=True):
            t = data.load_step_text(agent, STEP_TEXT_COLUMNS, run_ids=g["run_id"].unique(), verify=self.verify)
            t = g[["run_id", "step"]].merge(t, on=["run_id", "step"], how="left")
            parts.append(pd.DataFrame({"run_id": t["run_id"], "step": t["step"], "doc": _step_doc(t)}))
        return pd.concat(parts, ignore_index=True)

    def _task_docs(self, instance_ids) -> pd.Series:
        tasks = data.load_tasks(["problem_statement"], verify=self.verify).set_index("instance_id")
        return tasks.loc[list(instance_ids), "problem_statement"].fillna("").astype(str)

    # -- fit / transform -----------------------------------------------------------------------------------------
    def fit(self, train_rows: pd.DataFrame) -> "TextFeaturizer":
        if "txt_" in self.groups:
            rows = train_rows[["run_id", "step", "agent_id", "instance_id"]]
            if len(rows) > self.max_fit_rows:
                rows = rows.sample(n=self.max_fit_rows, random_state=self.seed)
            docs = self._load_docs(rows)
            self.fit_run_ids_ = frozenset(docs["run_id"])
            self.n_fit_rows_ = len(docs)
            self.txt_ = _HashTfidfSvd(self.n_features, self.n_components, self.seed).fit(docs["doc"])

        task_ids = sorted(train_rows["instance_id"].unique())
        self.fit_instance_ids_ = frozenset(task_ids)
        self.task_ = _HashTfidfSvd(self.n_features, self.n_components, self.seed).fit(self._task_docs(task_ids))
        return self

    def transform(self, rows: pd.DataFrame, chunk: int = 50_000) -> pd.DataFrame:
        """txt_ and task_ features for rows (keys run_id, step kept, same order as `rows`)."""
        keys = rows[["run_id", "step", "agent_id", "instance_id"]].reset_index(drop=True)
        parts = [keys[["run_id", "step"]]]
        if "txt_" in self.groups:
            parts.append(self._transform_txt(keys, chunk))
        task_ids = sorted(keys["instance_id"].unique())
        tv = pd.DataFrame(self.task_.transform(self._task_docs(task_ids)), columns=self.task_cols)
        tv.insert(0, "instance_id", task_ids)
        parts.append(keys[["instance_id"]].merge(tv, on="instance_id", how="left").drop(columns="instance_id"))
        return pd.concat(parts, axis=1)

    def _transform_txt(self, keys: pd.DataFrame, chunk: int) -> pd.DataFrame:
        out = np.empty((len(keys), self.n_components), np.float32)
        pos = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys[["run_id", "step"]]))
        for agent, g in keys.groupby("agent_id", sort=True):
            docs = self._load_docs(g)
            idx = pos.loc[pd.MultiIndex.from_frame(docs[["run_id", "step"]])].to_numpy()
            for a in range(0, len(docs), chunk):
                out[idx[a:a + chunk]] = self.txt_.transform(docs["doc"].iloc[a:a + chunk])
        return pd.DataFrame(out, columns=self.txt_cols)


def fold_rows(fold_id: str, roles=("train", "calib", "test"), verify: bool = True) -> pd.DataFrame:
    """Step rows (run_id, step, agent_id, instance_id, role) of one fold, after_final_submit dropped."""
    sp = data.load_splits(fold_id=fold_id, verify=verify)
    sp = sp[sp["role"].isin(roles)][["run_id", "role"]]
    steps = data.load_steps(["agent_id", "instance_id"], trim_after_submit=True, verify=verify)
    return steps.merge(sp, on="run_id", how="inner")


def fit_fold(fold_id: str, verify: bool = True, **kw) -> tuple[TextFeaturizer, pd.DataFrame]:
    """Fit a TextFeaturizer on the fold's `train` rows only. Returns (featurizer, fold rows)."""
    rows = fold_rows(fold_id, verify=verify)
    tf = TextFeaturizer(verify=verify, **kw).fit(rows[rows["role"] == "train"])
    return tf, rows
