"""Forecasting hourly bike-rental demand (UCI Capital Bikeshare), a stand-in for shipment volume.

Teaches: time-based splits, seasonal-naive baselines, leakage (casual + registered == cnt),
and why trees cannot extrapolate a growth trend.
"""

from __future__ import annotations

import pandas as pd

from ..data import load_bikes
from ..evaluation import regression_metrics, save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report
from .cli import parse

TARGET = "cnt"
CAT = ["season", "hr", "mnth", "weekday", "weathersit"]
CONT = ["yr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed"]
# casual and registered sum to cnt, so they are excluded (they are not known in advance).
VALID_START, TEST_START = pd.Timestamp("2012-07-01"), pd.Timestamp("2012-10-01")


def time_split(df: pd.DataFrame):
    ts = df["timestamp"]
    return (df[ts < VALID_START].reset_index(drop=True),
            df[(ts >= VALID_START) & (ts < TEST_START)].reset_index(drop=True),
            df[ts >= TEST_START].reset_index(drop=True))


def seasonal_naive(train: pd.DataFrame):
    """Predict the training mean for the same (workingday, hour). The bar every model must clear."""
    table = train.groupby(["workingday", "hr"])[TARGET].mean()
    fallback = float(train[TARGET].mean())
    return lambda d: [table.get((w, h), fallback) for w, h in zip(d["workingday"], d["hr"], strict=True)]


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = load_bikes() if df is None else df
    train, valid, test = time_split(df)
    if quick:
        train = train.tail(4000).reset_index(drop=True)

    models = {"seasonal_naive": seasonal_naive(train)}
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "regression",
                                     params={"n_estimators": 200} if quick else None,
                                     log_target=True)
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "regression",
                                   epochs=2 if quick else 15, log_target=True)
        models["fastai_tabular"] = fa_predict

    results = {n: regression_metrics(test[TARGET], p(test)) for n, p in models.items()}

    out = results_dir("bikes")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (bikes)")
    by_hour = (test.assign(pred=models["xgboost"](test), abs_err=lambda d: (d[TARGET] - d["pred"]).abs())
               .groupby("hr")["abs_err"].mean().round(1))
    peak = by_hour.sort_values(ascending=False).head(5)
    sections = [
        ("Setup", f"Train: before {VALID_START.date()} ({len(train):,} rows). Validation: "
                  f"{VALID_START.date()}..{TEST_START.date()} ({len(valid):,}). Test: "
                  f"{TEST_START.date()} onward ({len(test):,}). The test set is strictly in the "
                  "future of the training data, as it would be in production."),
        ("Test results", metrics_table(results)),
        ("Error by hour (XGBoost)", "Largest mean absolute errors: "
         + ", ".join(f"hour {h}: {v}" for h, v in peak.items())
         + ". Errors concentrate at commute peaks, where volume (and the cost of a miss) is highest."),
        ("Feature importance", "![importance](xgb_importance.png)"),
        ("Limitations", "Weather inputs are actuals, not forecasts, so real-world error would be "
                        "higher. Demand grew year over year; tree models cannot extrapolate beyond "
                        "the range seen in training, so they need periodic retraining."),
    ]
    write_report("bikes", "Hourly demand forecasting (bike sharing)", sections, {"test": results})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
