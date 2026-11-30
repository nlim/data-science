"""M5 Forecasting - Accuracy (Walmart): 28-day-ahead daily unit sales on a sampled set of series.

The full dataset has 30,490 item-store series; this pipeline samples N series (default 600,
stratified by store) so it runs in minutes. Teaches: direct multi-horizon features (lags >= 28),
RMSSE scaling, hierarchy, intermittent demand, and why a naive baseline is hard to beat.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..data import load_m5
from ..evaluation import save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report

HORIZON = 28
TARGET = "sales"
CAT = ["item_id", "store_id", "dept_id", "cat_id", "dow", "month", "event_name_1", "snap"]
CONT = ["sell_price", "lag_28", "lag_35", "lag_42", "lag_364", "roll7_28", "roll28_28", "roll28_std_28",
        "price_ratio"]


def sample_series(sales: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Sample series, spread evenly over stores."""
    per_store = max(1, n // sales["store_id"].nunique())
    parts = [g.sample(min(per_store, len(g)), random_state=seed) for _, g in sales.groupby("store_id")]
    return pd.concat(parts, ignore_index=True)


def to_long(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, days: int) -> pd.DataFrame:
    """Wide d_1..d_N frame -> long frame limited to the last `days` days, with calendar and price."""
    dcols = [c for c in sales.columns if c.startswith("d_")]
    last = dcols[-days:]
    ids = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    wide = sales[ids + dcols].copy()
    long = wide.melt(id_vars=ids, value_vars=dcols, var_name="d", value_name=TARGET)
    long["day_num"] = long["d"].str[2:].astype(int)
    long = long.merge(calendar[["d", "date", "wm_yr_wk", "wday", "month", "event_name_1", "snap_CA",
                                "snap_TX", "snap_WI"]], on="d", how="left")
    snap = np.select([long["state_id"] == "CA", long["state_id"] == "TX"],
                     [long["snap_CA"], long["snap_TX"]], default=long["snap_WI"])
    long["snap"] = snap.astype(int)
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    long = long.sort_values(["id", "day_num"]).reset_index(drop=True)
    g = long.groupby("id")[TARGET]
    # every feature is shifted by at least HORIZON days, so it is known when forecasting 28 days ahead
    for lag in (28, 35, 42, 364):
        long[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    long["roll7_28"] = shifted.groupby(long["id"]).transform(lambda s: s.rolling(7, min_periods=1).mean())
    long["roll28_28"] = shifted.groupby(long["id"]).transform(lambda s: s.rolling(28, min_periods=1).mean())
    long["roll28_std_28"] = shifted.groupby(long["id"]).transform(lambda s: s.rolling(28, min_periods=2).std())
    long["price_ratio"] = long["sell_price"] / long.groupby("id")["sell_price"].transform("mean")
    long["dow"] = long["wday"].astype(str)
    long["month"] = long["month"].astype(str)
    long["event_name_1"] = long["event_name_1"].fillna("none")
    long["sell_price"] = long["sell_price"].fillna(0.0)
    long["price_ratio"] = long["price_ratio"].fillna(1.0)
    long = long[long["day_num"] >= int(last[0][2:])].reset_index(drop=True)
    return long


def rmsse(history: pd.DataFrame, test: pd.DataFrame, pred: np.ndarray) -> float:
    """Mean per-series RMSSE: forecast MSE scaled by the series' own one-step naive MSE in history."""
    t = test.assign(p=np.asarray(pred, dtype=float))
    num = t.groupby("id").apply(lambda g: np.mean((g[TARGET] - g["p"]) ** 2), include_groups=False)
    h = history.sort_values(["id", "day_num"])
    h = h.assign(diff2=(h[TARGET] - h.groupby("id")[TARGET].shift(1)) ** 2)
    den = h.groupby("id")["diff2"].mean().replace(0, np.nan)
    return float(np.sqrt(num / den).dropna().mean())


def metrics(history, test, pred) -> dict:
    y = test[TARGET].to_numpy(dtype=float)
    return {"rmsse": rmsse(history, test, pred), "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "mae": float(np.mean(np.abs(y - pred)))}


def split(long: pd.DataFrame):
    last = long["day_num"].max()
    t0, v0 = last - HORIZON + 1, last - 2 * HORIZON + 1
    return (long[long["day_num"] < v0].reset_index(drop=True),
            long[(long["day_num"] >= v0) & (long["day_num"] < t0)].reset_index(drop=True),
            long[long["day_num"] >= t0].reset_index(drop=True))


def run(quick: bool = False, skip_fastai: bool = False, data=None, n_series: int = 600) -> dict:
    d = load_m5() if data is None else data
    n = 60 if quick else n_series
    sales = sample_series(d["sales"], n)
    days = 400 if quick else 1000
    long = to_long(sales, d["calendar"], d["prices"], days)
    long = long.dropna(subset=["lag_28"]).reset_index(drop=True)
    train, valid, test = split(long)
    train = train[train["lag_364"].notna()].reset_index(drop=True) if not quick else train

    # naive baselines use only history up to the forecast origin
    models = {
        "naive_same_dow_4wk": lambda df: df["roll28_28"].to_numpy(),
        "lag_28_naive": lambda df: df["lag_28"].to_numpy(),
    }
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "regression", CAT,
                                     params={"n_estimators": 200} if quick else {"n_estimators": 1500,
                                                                                 "objective": "reg:tweedie"},
                                     log_target=False)
    models["xgboost"] = lambda df: np.clip(xgb_predict(df), 0, None)
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "regression",
                                   epochs=2 if quick else 6, layers=(500, 250))
        models["fastai_tabular"] = lambda df: np.clip(fa_predict(df), 0, None)

    history = pd.concat([train, valid], ignore_index=True)
    results = {k: metrics(history, test, np.asarray(p(test), dtype=float)) for k, p in models.items()}

    out = results_dir("m5")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (M5 sample)")
    zero_share = float((long[TARGET] == 0).mean())
    sections = [
        ("Setup", f"{long['id'].nunique()} sampled item-store series (of 30,490), last {days} days. "
                  f"Train before day {valid['day_num'].min()}, validation days {valid['day_num'].min()}"
                  f"-{valid['day_num'].max()}, test = final {HORIZON} days "
                  f"({test['day_num'].min()}-{test['day_num'].max()}). All lag/rolling features are "
                  f"shifted at least {HORIZON} days so they are available when forecasting 28 days ahead."),
        ("Test results", metrics_table(results)),
        ("Intermittent demand", f"{zero_share:.0%} of series-days have zero sales, so errors are dominated "
                                "by when demand occurs, and RMSSE (scaled by each series' own volatility) "
                                "is used instead of raw RMSE. RMSSE < 1 beats a one-step naive forecast "
                                "made at the end of history."),
        ("Caveats", "This samples series and uses RMSSE averaged over series; the official WRMSSE weights "
                    "series by revenue across 12 hierarchy levels, so numbers are not comparable to the "
                    "leaderboard."),
        ("Feature importance", "![importance](xgb_importance.png)"),
    ]
    write_report("m5", "Walmart demand forecasting (M5, sampled)", sections, {"test": results})
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip-fastai", action="store_true")
    p.add_argument("--n-series", type=int, default=600)
    a = p.parse_args(argv)
    print(metrics_table(run(a.quick, a.skip_fastai, n_series=a.n_series)))


if __name__ == "__main__":
    main()
