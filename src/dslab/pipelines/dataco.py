"""Late-delivery classification on DataCo Smart Supply Chain (Kaggle). Needs a Kaggle token.

Teaches: leakage audit (what is known at order time?), time-based splits, error analysis by
shipping mode, and the business story hidden in the data.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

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


def audit(df: pd.DataFrame) -> dict:
    """Facts to check before modelling: promise vs reality, label validity, grouping by order."""
    mode = df.groupby("Shipping Mode").agg(
        late_rate=(TARGET, "mean"), lines=(TARGET, "size"),
        promised_days=("Days for shipment (scheduled)", "mean"),
        actual_days=("Days for shipping (real)", "mean"),
    ).sort_values("late_rate", ascending=False)
    region = df.groupby("Order Region")[TARGET].mean()
    label_ok = ((df["Days for shipping (real)"] > df["Days for shipment (scheduled)"]).astype(int)
                == df[TARGET]).mean()
    return {
        "by_mode": mode,
        "region_spread_pts": float((region.max() - region.min()) * 100),
        "mode_spread_pts": float((mode["late_rate"].max() - mode["late_rate"].min()) * 100),
        "label_matches_real_gt_scheduled": float(label_ok),
        "lines": len(df),
        "orders": int(df["Order Id"].nunique()) if "Order Id" in df else None,
    }


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = prepare(load_dataco() if df is None else df)
    facts = audit(df)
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

    results, within_mode = {}, {}
    for name, predict in models.items():
        thr = best_f1_threshold(valid[TARGET], predict(valid))
        proba = pd.Series(predict(test), index=test.index)
        results[name] = classification_metrics(test[TARGET], proba, thr)
        within_mode[name] = {
            m: float(roc_auc_score(g[TARGET], proba[g.index]))
            for m, g in test.groupby("Shipping Mode") if g[TARGET].nunique() == 2
        }
    mode_auc = pd.DataFrame(within_mode)
    sd = df[df["Shipping Mode"] == "Same Day"]
    cutoff = {"before_noon": float(sd.loc[sd["order_hour"] < 12, TARGET].mean()),
              "after_noon": float(sd.loc[sd["order_hour"] >= 12, TARGET].mean())} if len(sd) else {}

    by_mode = facts["by_mode"]
    mode_table = "| shipping mode | lines | promised days | actual days | late rate |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {m} | {int(r.lines):,} | {r.promised_days:.1f} | {r.actual_days:.1f} | {r.late_rate:.1%} |"
        for m, r in by_mode.iterrows())
    orders = f"{facts['orders']:,} unique orders" if facts["orders"] else "unknown order count"
    sections = [
        ("Leakage audit", "Excluded columns known only after the order completes: "
                          + ", ".join(f"`{c}`" for c in LEAKY) + "."),
        ("Data audit", f"{facts['lines']:,} order lines from {orders}. Spread of late rate: "
                       f"{facts['region_spread_pts']:.1f} points across regions vs "
                       f"{facts['mode_spread_pts']:.1f} points across shipping modes. "
                       f"`Late_delivery_risk` equals (actual days > scheduled days) for "
                       f"{facts['label_matches_real_gt_scheduled']:.1%} of lines.\n\n" + mode_table),
        ("Setup", f"{n:,} order lines, split chronologically 70/15/15 (lines of one order share a "
                  "timestamp, so an order is never split except at one boundary)."),
        ("Test results", metrics_table(results)),
        ("ROC-AUC within each shipping mode",
         "Skill beyond the mode itself (the baseline is constant within a mode, so it scores 0.5):\n\n"
         + mode_auc.round(3).to_markdown()),
        ("Same Day cutoff", "Same Day late rate for orders placed before 12:00: "
                            f"{cutoff.get('before_noon', float('nan')):.1%}; at or after 12:00: "
                            f"{cutoff.get('after_noon', float('nan')):.1%}. The models' only real skill "
                            "beyond shipping mode is rediscovering this cutoff through `order_hour`."),
        ("Interpretation", "Scheduled days are fixed per shipping mode, so the model mostly learns "
                           "which modes break their promise (First Class promises 1 day but takes ~2). "
                           "That is a business-policy problem, not something a better model fixes."),
    ]
    write_report("dataco", "Late delivery prediction (DataCo)", sections, {"test": results, "same_day_cutoff": cutoff, "audit": {k: v for k, v in facts.items() if k != "by_mode"}})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
