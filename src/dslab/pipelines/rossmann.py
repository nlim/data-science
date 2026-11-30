"""Store sales forecasting: Rossmann Store Sales (Kaggle competition, 1,115 stores, 2013-2015).

Teaches: time-based validation, calendar features (the fastai add_datepart recipe), RMSPE and why
it differs from RMSE, store embeddings, error by store type, and confounding in promo effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import load_rossmann
from ..evaluation import regression_metrics, save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report
from .cli import parse

TARGET = "Sales"
CAT = ["Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday", "StoreType", "Assortment",
       "Promo2", "Year", "Month", "Week"]
CONT = ["CompetitionDistance", "competition_open_months", "promo2_open_weeks", "Day", "Dayofyear"]
HORIZON = pd.Timedelta(weeks=6)  # same as the Kaggle test horizon


def rmspe(y_true, pred) -> float:
    """Root mean squared percentage error; zero-sales rows are excluded as in the competition."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(pred, dtype=float)
    m = y > 0
    return float(np.sqrt(np.mean(((y[m] - p[m]) / y[m]) ** 2)))


def prepare(train: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    """Merge store metadata, keep open days with sales, and add calendar features."""
    df = train.merge(store, on="Store", how="left")
    df = df[(df["Open"] == 1) & (df[TARGET] > 0)].copy()
    d = df["Date"]
    df["Year"], df["Month"], df["Day"] = d.dt.year, d.dt.month, d.dt.day
    df["Week"] = d.dt.isocalendar().week.astype(int)
    df["Dayofyear"] = d.dt.dayofyear
    df["StateHoliday"] = df["StateHoliday"].astype(str)
    df["competition_open_months"] = (
        (df["Year"] - df["CompetitionOpenSinceYear"]) * 12 + (df["Month"] - df["CompetitionOpenSinceMonth"])
    ).clip(lower=0).fillna(0)
    df["promo2_open_weeks"] = (
        (df["Year"] - df["Promo2SinceYear"]) * 52 + (df["Week"] - df["Promo2SinceWeek"])
    ).clip(lower=0).fillna(0)
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())
    for c in ("StoreType", "Assortment"):
        df[c] = df[c].astype(str)
    return df.sort_values("Date").reset_index(drop=True)


def time_split(df: pd.DataFrame):
    """Last 6 weeks = test, the 6 weeks before = validation, everything earlier = train."""
    end = df["Date"].max()
    test_start = end - HORIZON + pd.Timedelta(days=1)
    valid_start = test_start - HORIZON
    return (df[df["Date"] < valid_start].reset_index(drop=True),
            df[(df["Date"] >= valid_start) & (df["Date"] < test_start)].reset_index(drop=True),
            df[df["Date"] >= test_start].reset_index(drop=True))


def seasonal_naive(train: pd.DataFrame):
    """Mean sales of the same store, weekday and promo flag over the last 8 weeks of training."""
    recent = train[train["Date"] >= train["Date"].max() - pd.Timedelta(weeks=8)]
    table = recent.groupby(["Store", "DayOfWeek", "Promo"])[TARGET].mean()
    store_mean = recent.groupby("Store")[TARGET].mean()
    overall = float(recent[TARGET].mean())

    def predict(d: pd.DataFrame):
        keys = zip(d["Store"], d["DayOfWeek"], d["Promo"], strict=True)
        return np.array([table.get(k, store_mean.get(k[0], overall)) for k in keys])

    return predict


def promo_effect(df: pd.DataFrame) -> float:
    """Within-store average log-sales uplift on promo days vs non-promo days (same weekday mix)."""
    g = df.assign(log_sales=np.log(df[TARGET])).groupby(["Store", "DayOfWeek", "Promo"])["log_sales"].mean()
    wide = g.unstack("Promo").dropna()
    return float(np.exp((wide[1] - wide[0]).mean()) - 1)


def run(quick: bool = False, skip_fastai: bool = False, data=None) -> dict:
    raw_train, store = load_rossmann() if data is None else data
    df = prepare(raw_train, store)
    if quick:
        keep = np.sort(df["Store"].unique())[:150]
        df = df[df["Store"].isin(keep)].reset_index(drop=True)
    train, valid, test = time_split(df)

    models = {"seasonal_naive": seasonal_naive(train)}
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "regression", CAT,
                                     params={"n_estimators": 200} if quick else {"n_estimators": 3000},
                                     log_target=True)
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "regression",
                                   epochs=2 if quick else 8, layers=(1000, 500), log_target=True)
        models["fastai_tabular"] = fa_predict

    results = {}
    for n, p in models.items():
        pred = p(test)
        results[n] = {"rmspe": rmspe(test[TARGET], pred), **regression_metrics(test[TARGET], pred)}

    out = results_dir("rossmann")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (Rossmann)")
    by_type = (test.assign(p=models["xgboost"](test)).groupby("StoreType")
               .apply(lambda g: rmspe(g[TARGET], g["p"]), include_groups=False))
    uplift = promo_effect(train)
    sections = [
        ("Setup", f"{len(df):,} open store-days. Train: {train['Date'].min().date()}..{train['Date'].max().date()}; "
                  f"validation: {valid['Date'].min().date()}..{valid['Date'].max().date()}; test: "
                  f"{test['Date'].min().date()}..{test['Date'].max().date()} (6 weeks each, strictly later). "
                  "Closed days and zero-sales rows are dropped. Models train on log(sales)."),
        ("Test results", metrics_table(results)),
        ("Why RMSPE", "RMSPE divides each error by the actual sales, so a miss on a low-sales day costs "
                      "far more than the same miss on a busy day. A model can have a good RMSE and a "
                      "poor RMSPE if it is only accurate for large stores."),
        ("RMSPE by store type (XGBoost)", "\n".join(f"- type {k}: {v:.3f}" for k, v in by_type.items())),
        ("Promotion effect (observational)", f"Within the same store and weekday, promo days sell about "
         f"{uplift:+.0%} more than non-promo days. This is a correlation: if stores or the company chose "
         "promo days when demand was already high, the effect is overstated. Treat it as an upper-bound "
         "hypothesis, not a causal estimate."),
        ("Feature importance", "![importance](xgb_importance.png)"),
    ]
    write_report("rossmann", "Store sales forecasting (Rossmann)", sections,
                 {"test": results, "promo_uplift": uplift})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
