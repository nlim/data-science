"""Customer churn (IBM Telco sample, Kaggle): interpretable logistic regression vs boosting.

Teaches: explaining coefficients as odds ratios, the accuracy/interpretability trade-off,
class imbalance, calibration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ..data import load_telco
from ..evaluation import best_f1_threshold, classification_metrics, save_importance_plot
from ..models import fit_fastai, fit_xgb
from ..paths import results_dir
from ..report import metrics_table, write_report
from .cli import parse

TARGET = "target"
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
       "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
CONT = ["tenure", "MonthlyCharges", "TotalCharges"]
# customerID is an identifier, not a feature.


def split(df: pd.DataFrame, seed: int = 0):
    train, rest = train_test_split(df, test_size=0.3, stratify=df[TARGET], random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


class LogitModel:
    """Standardised logistic regression whose coefficients convert to odds ratios."""

    def __init__(self, train: pd.DataFrame):
        x = pd.get_dummies(train[CAT + CONT], columns=CAT, dtype=float, drop_first=True)
        self.columns = x.columns
        self.fill = x.median()
        x = x.fillna(self.fill)
        self.mu, self.sd = x[CONT].mean(), x[CONT].std().replace(0, 1)
        self.model = LogisticRegression(max_iter=2000).fit(self._scale(x), train[TARGET])

    def _scale(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        x[CONT] = (x[CONT] - self.mu) / self.sd
        return x

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        x = pd.get_dummies(df[CAT + CONT], columns=CAT, dtype=float, drop_first=True)
        return self._scale(x.reindex(columns=self.columns, fill_value=0.0).fillna(self.fill))

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._prep(df))[:, 1]

    def odds_ratios(self) -> pd.Series:
        """Odds ratio per +1 for dummies, per +1 standard deviation for continuous columns."""
        return pd.Series(np.exp(self.model.coef_[0]), index=self.columns).sort_values()


def run(quick: bool = False, skip_fastai: bool = False, df: pd.DataFrame | None = None) -> dict:
    df = load_telco() if df is None else df
    train, valid, test = split(df)
    logit = LogitModel(train)
    models = {"logistic_regression": logit}
    xgb_predict, xgb_model = fit_xgb(train, valid, CAT + CONT, TARGET, "classification", CAT,
                                     params={"n_estimators": 200, "max_depth": 3} if quick
                                     else {"max_depth": 3, "learning_rate": 0.03})
    models["xgboost"] = xgb_predict
    if not skip_fastai:
        fa_predict, _ = fit_fastai(train, valid, CAT, CONT, TARGET, "classification",
                                   epochs=2 if quick else 15, layers=(100, 50))
        models["fastai_tabular"] = fa_predict

    results = {}
    for name, predict in models.items():
        thr = best_f1_threshold(valid[TARGET], predict(valid))
        results[name] = classification_metrics(test[TARGET], predict(test), thr)

    out = results_dir("telco")
    save_importance_plot(list(xgb_model.feature_names_in_), list(xgb_model.feature_importances_),
                         out / "xgb_importance.png", "XGBoost feature importance (churn)")
    orr = logit.odds_ratios()
    fmt = lambda s: "\n".join(f"| `{k}` | {v:.2f} |" for k, v in s.items())  # noqa: E731
    head = "| feature | odds ratio |\n|---|---|\n"
    sections = [
        ("Setup", f"{len(df):,} customers, churn rate {df[TARGET].mean():.1%}. Stratified 70/15/15 split."),
        ("Test results", metrics_table(results)),
        ("Logistic regression: what raises churn odds", head + fmt(orr.tail(6).iloc[::-1])),
        ("Logistic regression: what lowers churn odds", head + fmt(orr.head(6))),
        ("How to read odds ratios", "An odds ratio of 2 means the odds of churn double, holding other "
                                   "features fixed. Continuous columns are per +1 standard deviation."),
        ("Feature importance", "![importance](xgb_importance.png)"),
    ]
    write_report("telco", "Customer churn (Telco)", sections, {"test": results,
                 "odds_ratios": {k: float(v) for k, v in orr.items()}})
    return results


def main(argv=None):
    a = parse(__doc__, argv)
    print(metrics_table(run(a.quick, a.skip_fastai)))


if __name__ == "__main__":
    main()
