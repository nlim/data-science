"""Regression: median house value per California block group.

Teaches: log-transforming a skewed target, feature engineering, tree vs neural tabular models.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from ..data import load_housing
from ..evaluation import regression_metrics, save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report
from .cli import parse

TARGET = "median_house_value"
CAT = ["ocean_proximity"]
BASE_CONT = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
             "population", "households", "median_income"]
ENGINEERED = ["rooms_per_household", "bedrooms_per_room", "people_per_household"]
CONT = BASE_CONT + ENGINEERED


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["people_per_household"] = df["population"] / df["households"]
    return df


def split(df: pd.DataFrame, seed: int = 0):
    train, rest = train_test_split(df, test_size=0.3, random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def ridge_baseline(train):
    import numpy as np

    cols = BASE_CONT + ["ocean_proximity"]
    enc = lambda d: pd.get_dummies(d[cols], columns=CAT, dtype=float)  # noqa: E731
    x = enc(train)
    med = x.median()
    mu, sd = x.fillna(med).mean(), x.fillna(med).std().replace(0, 1)
    prep = lambda d: (enc(d).reindex(columns=x.columns, fill_value=0.0).fillna(med) - mu) / sd  # noqa: E731
    model = Ridge(alpha=1.0).fit(prep(train), np.log1p(train[TARGET]))
    return lambda d: np.expm1(model.predict(prep(d)))


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = add_features(load_housing() if df is None else df)
    df["ocean_proximity"] = df["ocean_proximity"].astype(str)
    if quick:
        df = df.sample(5000, random_state=0)
    train, valid, test = split(df)

    models = {"ridge_baseline": ridge_baseline(train)}
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "regression", CAT,
                                     params={"n_estimators": 200} if quick else None,
                                     log_target=True)
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "regression",
                                   epochs=2 if quick else 12, log_target=True)
        models["fastai_tabular"] = fa_predict

    results = {n: regression_metrics(test[TARGET], p(test)) for n, p in models.items()}
    out = results_dir("housing")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (housing)")
    sections = [
        ("Setup", f"Rows: {len(df):,}. Random 70/15/15 split. The target is skewed and capped, so "
                  "models train on log(1 + value) and predictions are converted back to dollars. "
                  "RMSE/MAE are in dollars."),
        ("Test results", metrics_table(results)),
        ("Feature importance", "![importance](xgb_importance.png)"),
        ("Caveat", "Rows are geographic neighbours, so a random split leaks spatial information "
                   "between train and test. A geographic split would give a more honest estimate."),
    ]
    write_report("housing", "House value regression (California housing)", sections, {"test": results})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
