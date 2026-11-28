"""Thin wrappers around XGBoost and the fastai tabular learner with one shared interface.

Both take pandas frames and return predictions as numpy arrays (probabilities for
classification, raw target units for regression).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import xgboost as xgb


def fit_xgb(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: Sequence[str],
    target: str,
    task: str,
    cat_cols: Sequence[str] = (),
    params: dict | None = None,
    log_target: bool = False,
):
    """Train XGBoost with early stopping on `valid`. Returns (predict_fn, model)."""
    assert task in {"classification", "regression"}

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        x = df[list(features)].copy()
        for c in cat_cols:
            x[c] = pd.Categorical(x[c], categories=sorted(train[c].dropna().unique()))
        return x

    y_tr, y_va = train[target].to_numpy(), valid[target].to_numpy()
    if log_target:
        y_tr, y_va = np.log1p(y_tr), np.log1p(y_va)
    base = dict(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=50,
        n_jobs=-1,
        random_state=0,
    )
    base.update(params or {})
    cls = xgb.XGBClassifier if task == "classification" else xgb.XGBRegressor
    model = cls(**base)
    model.fit(prep(train), y_tr, eval_set=[(prep(valid), y_va)], verbose=False)

    def predict(df: pd.DataFrame) -> np.ndarray:
        x = prep(df)
        if task == "classification":
            return model.predict_proba(x)[:, 1]
        out = model.predict(x)
        return np.expm1(out) if log_target else out

    return predict, model


def fit_fastai(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    cat_cols: Sequence[str],
    cont_cols: Sequence[str],
    target: str,
    task: str,
    epochs: int = 8,
    lr: float = 3e-3,
    layers: Sequence[int] = (200, 100),
    log_target: bool = False,
    seed: int = 0,
):
    """Train a fastai TabularLearner (embeddings + MLP). Returns (predict_fn, learner)."""
    from fastai.tabular.all import (
        Categorify,
        CategoryBlock,
        FillMissing,
        Normalize,
        RegressionBlock,
        TabularPandas,
        accuracy,
        rmse,
        set_seed,
        tabular_learner,
    )

    assert task in {"classification", "regression"}
    import torch

    # torch + XGBoost's OpenMP runtime can deadlock in softmax on macOS with many threads.
    torch.set_num_threads(1)
    set_seed(seed, reproducible=True)
    cols = [*cat_cols, *cont_cols, target]
    both = pd.concat([train[cols], valid[cols]], ignore_index=True)
    if task == "regression" and log_target:
        both[target] = np.log1p(both[target]).astype("float32")
    splits = (list(range(len(train))), list(range(len(train), len(both))))
    to = TabularPandas(
        both,
        procs=[Categorify, FillMissing, Normalize],
        cat_names=list(cat_cols),
        cont_names=list(cont_cols),
        y_names=target,
        y_block=CategoryBlock() if task == "classification" else RegressionBlock(),
        splits=splits,
    )
    dls = to.dataloaders(bs=512, num_workers=0)
    learn = tabular_learner(
        dls, layers=list(layers), metrics=accuracy if task == "classification" else rmse
    )
    learn.fit_one_cycle(epochs, lr)

    def predict(df: pd.DataFrame) -> np.ndarray:
        dl = learn.dls.test_dl(df[[*cat_cols, *cont_cols]].copy(), num_workers=0)
        preds, _ = learn.get_preds(dl=dl)
        preds = preds.numpy()
        if task == "classification":
            return preds[:, 1]
        preds = preds.ravel()
        return np.expm1(preds) if log_target else preds

    return predict, learn
