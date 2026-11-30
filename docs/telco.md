# Project: customer churn (Telco)

**Question:** which customers will churn? **Data:** IBM sample Telco churn from Kaggle
([blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)),
7,043 customers, 26.5% churn. Fictional company: practise method, not real-world conclusions.
**Code:** `src/dslab/pipelines/telco.py`, notebook `notebooks/05_telco_churn.ipynb`, CLI `train-telco`.
[Generated results](results/telco/REPORT.md).

## Results (test)
| model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| logistic regression | 0.838 | 0.651 | 0.624 | 0.140 |
| XGBoost | 0.842 | 0.663 | 0.609 | 0.137 |
| fastai tabular | 0.839 | 0.661 | 0.604 | 0.140 |

## Interpreting the logistic regression (odds ratios)
| raises churn odds | OR | lowers churn odds | OR |
|---|---|---|---|
| fibre-optic internet | 1.52 | two-year contract | 0.30 |
| electronic-check payment | 1.40 | one-year contract | 0.49 |
| paperless billing | 1.46 | online security | 0.60 |
| senior citizen | 1.29 | tech support | 0.63 |

An odds ratio of 0.30 means the odds of churn are 70% lower than the baseline category, holding
other features fixed. Continuous features (tenure, charges) are per +1 standard deviation.

## What to learn from it
- All three models land within 0.005 ROC-AUC. Boosting's accuracy gain does not justify losing the
  explainable logistic model on a table this small.
- `TotalCharges` is almost `tenure x MonthlyCharges`, so its odds ratio (1.77) and tenure's (0.27) are
  coupled by multicollinearity. Read them together, not alone.
- Associations are not interventions: customers on month-to-month contracts churn more, but that does
  not prove that forcing a contract would reduce churn.
- Choose the decision threshold from the cost of a retention offer versus the value of a saved
  customer, not from F1.
