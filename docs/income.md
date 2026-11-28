# Project: income classification

**Question:** does a person earn more than $50K? **Data:** UCI Adult, 48,842 rows, 24% positive.
**Code:** `src/dslab/pipelines/income.py`, notebook `notebooks/01_income_classification.ipynb`,
CLI `train-income`. [Generated results](results/income/REPORT.md).

## Approach
- Stratified 70/15/15 split so every set keeps the 24% positive rate.
- Baseline: logistic regression on one-hot + standardised features.
- XGBoost with native categoricals and early stopping; fastai tabular with embeddings.
- The F1-optimal probability threshold is picked on validation, then frozen for test.

## Results (test)
| model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| logistic regression | 0.907 | 0.767 | 0.690 | 0.102 |
| XGBoost | 0.928 | 0.827 | 0.726 | 0.088 |
| fastai tabular | 0.914 | 0.782 | 0.705 | 0.098 |

## What to learn from it
- ROC-AUC differences look small (0.91 vs 0.93) while PR-AUC shows the real gap; prefer PR-AUC when positives are rare.
- XGBoost is also best calibrated (lowest Brier), which matters if scores feed decisions.
- `fnlwgt` is excluded: it is a sampling weight, not a feature of the person.
- Fairness caveat: `sex` and `race` are inputs here for teaching; in a real decision system you
  would assess disparate impact before using them.
