"""Late-delivery classification on DataCo Smart Supply Chain (Kaggle). Needs a Kaggle token.

Teaches: leakage audit (what is known at order time?), time-based splits, error analysis by
shipping mode, and the business story hidden in the data.
"""

from __future__ import annotations

import pandas as pd

from ..data import load_dataco
from ..evaluation import best_f1_threshold, classification_metrics
from ..models import fit_fastai, fit_xgb
from ..report import metrics_table, write_report
from .cli import parse

TARGET = "Late_delivery_risk"
DATE_COL = "order date (DateOrders)"
# Only exists after the order ships/completes, so it must NOT be a feature.
LEAKY = ["Days for shipping (real)", "Delivery Status", "Order Status"]
CAT = ["Shipping Mode", "Market", "Order Region", "Customer Segment", "Category Name",
       "Department Name", "order_dow", "order_month"]
CONT = ["Days for shipment (scheduled)", "Order Item Quantity", "Order Item Discount Rate",
        "Order Item Product Price", "order_hour"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df[DATE_COL], format="%m/%d/%Y %H:%M")
    df["order_ts"], df["order_dow"] = ts, ts.dt.dayofweek.astype(str)
    df["order_month"], df["order_hour"] = ts.dt.month.astype(str), ts.dt.hour
    return df.sort_values("order_ts").reset_index(drop=True)


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = prepare(load_dataco() if df is None else df)
    if quick:
        df = df.tail(20000).reset_index(drop=True)
    n = len(df)
    train, valid, test = (df.iloc[: int(n * 0.7)].reset_index(drop=True),
                          df.iloc[int(n * 0.7): int(n * 0.85)].reset_index(drop=True),
                          df.iloc[int(n * 0.85):].reset_index(drop=True))

    by_mode = train.groupby("Shipping Mode")[TARGET].mean()
    models = {"shipping_mode_rate": lambda d: d["Shipping Mode"].map(by_mode).fillna(train[TARGET].mean())}
    xgb_predict, _ = fit_xgb(train, valid, CAT + CONT, TARGET, "classification", CAT,
                             params={"n_estimators": 200} if quick else None)
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "classification",
                                   epochs=2 if quick else 5)
        models["fastai_tabular"] = fa_predict

    results = {}
    for name, predict in models.items():
        thr = best_f1_threshold(valid[TARGET], predict(valid))
        results[name] = classification_metrics(test[TARGET], predict(test), thr)

    late_by_mode = df.groupby("Shipping Mode")[TARGET].mean().sort_values(ascending=False)
    sections = [
        ("Leakage audit", "Excluded columns known only after the order completes: "
                          + ", ".join(f"`{c}`" for c in LEAKY) + "."),
        ("Setup", f"{n:,} order lines, split chronologically 70/15/15."),
        ("Test results", metrics_table(results)),
        ("Late rate by shipping mode", "\n".join(f"- {m}: {r:.1%}" for m, r in late_by_mode.items())),
        ("Interpretation", "If one shipping mode is late far more often than any region, the issue "
                           "is likely the delivery promise (scheduled days), not regional execution."),
    ]
    write_report("dataco", "Late delivery prediction (DataCo)", sections, {"test": results})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
