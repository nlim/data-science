"""Binary classification: does a person earn >50K? (UCI Adult)

Teaches: stratified splits, class imbalance, PR-AUC vs ROC-AUC, threshold choice on validation.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ..data import load_income
from ..evaluation import best_f1_threshold, classification_metrics, save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report
from .cli import parse

CAT = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex",
       "native-country"]
CONT = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
TARGET = "target"
# fnlwgt is a census sampling weight, not a property of the person, so it is excluded.


def split(df: pd.DataFrame, seed: int = 0):
    train, rest = train_test_split(df, test_size=0.3, stratify=df[TARGET], random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def baseline(train, valid):
    """Logistic regression on one-hot features: the simple model to beat."""
    cols = CAT + CONT

    def enc(df):
        return pd.get_dummies(df[cols], columns=CAT, dtype=float)

    x_tr = enc(train)
    mu, sd = x_tr[CONT].mean(), x_tr[CONT].std().replace(0, 1)

    def prep(df):
        x = enc(df).reindex(columns=x_tr.columns, fill_value=0.0)
        x[CONT] = (x[CONT] - mu) / sd
        return x

    model = LogisticRegression(max_iter=1000).fit(prep(train), train[TARGET])
    return lambda df: model.predict_proba(prep(df))[:, 1]


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = load_income() if df is None else df
    if quick:
        df = df.sample(6000, random_state=0)
    train, valid, test = split(df)
    results, rows = {}, {}

    models = {"logistic_regression": baseline(train, valid)}
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "classification", CAT,
                                     params={"n_estimators": 200} if quick else None)
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "classification",
                                   epochs=2 if quick else 6)
        models["fastai_tabular"] = fa_predict

    for name, predict in models.items():
        thr = best_f1_threshold(valid[TARGET], predict(valid))
        results[name] = classification_metrics(test[TARGET], predict(test), thr)
        rows[name] = results[name]

    out = results_dir("income")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (income)")
    sections = [
        ("Setup", f"Rows: {len(df):,}. Positive rate (>50K): {df[TARGET].mean():.1%}. "
                  "Stratified 70/15/15 train/valid/test split. The F1-optimal threshold is chosen "
                  "on validation and applied unchanged to test."),
        ("Test results", metrics_table(rows)),
        ("Feature importance", "![importance](xgb_importance.png)"),
        ("How to read this", "ROC-AUC can look flattering when classes are imbalanced; PR-AUC and F1 "
                            "are stricter. Brier score measures probability calibration (lower is better)."),
    ]
    write_report("income", "Income classification (UCI Adult)", sections, {"test": results})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
