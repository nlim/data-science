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
    wd: float | None = None,
    ps: float | Sequence[float] | None = None,
    embed_p: float = 0.0,
    emb_mult: float = 1.0,
    find_lr: bool = False,
    keep_best: bool = False,
    bs: int = 512,
):
    """Train a fastai TabularLearner (embeddings + MLP). Returns (predict_fn, learner).

    Tuning knobs: `wd` weight decay, `ps` dropout per layer, `embed_p` embedding dropout,
    `emb_mult` scales every embedding size, `find_lr` picks the rate with lr_find (valley),
    `keep_best` reloads the epoch with the lowest validation loss.
    """
    from fastai.tabular.all import (
        Categorify,
        CategoryBlock,
        FillMissing,
        Normalize,
        RegressionBlock,
        SaveModelCallback,
        TabularPandas,
        accuracy,
        get_emb_sz,
        rmse,
        set_seed,
        tabular_config,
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
    y_lo, y_hi = float(both[target].iloc[: len(train)].min()), float(both[target].iloc[: len(train)].max())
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
    dls = to.dataloaders(bs=bs, num_workers=0)
    extra, conf = {}, {}
    if ps is not None:
        conf["ps"] = ps if isinstance(ps, float | int) else list(ps)
    if embed_p:
        conf["embed_p"] = embed_p
    if conf:
        extra["config"] = tabular_config(**conf)
    if emb_mult != 1.0:
        extra["emb_szs"] = {c: max(2, round(sz * emb_mult))
                            for c, (_, sz) in zip(to.cat_names, get_emb_sz(to), strict=True)}
    learn = tabular_learner(
        dls, layers=list(layers), metrics=accuracy if task == "classification" else rmse, **extra
    )
    if find_lr:
        lr = min(float(learn.lr_find(show_plot=False).valley), 1e-2)
    cbs = []
    if keep_best:
        import tempfile
        from pathlib import Path

        learn.path = Path(tempfile.mkdtemp())
        cbs.append(SaveModelCallback(monitor="valid_loss", fname="best", with_opt=False))
    learn.fit_one_cycle(epochs, lr, wd=wd, cbs=cbs)

    def predict(df: pd.DataFrame) -> np.ndarray:
        dl = learn.dls.test_dl(df[[*cat_cols, *cont_cols]].copy(), num_workers=0)
        preds, _ = learn.get_preds(dl=dl)
        preds = preds.numpy()
        if task == "classification":
            return preds[:, 1]
        preds = preds.ravel()
        if log_target:  # keep expm1 from exploding on the occasional wild prediction
            preds = np.clip(preds, y_lo, y_hi)
            return np.expm1(preds)
        return preds

    return predict, learn
