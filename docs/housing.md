# Project: house value regression

**Question:** predict median house value per California block group. **Data:** 20,640 rows.
**Code:** `src/dslab/pipelines/housing.py`, notebook `notebooks/02_housing_regression.ipynb`,
CLI `train-housing`. [Generated results](results/housing/REPORT.md).

## Approach
- Target is skewed and capped near $500k, so models train on `log1p(value)`; errors are reported in dollars.
- Engineered features: rooms, bedrooms and people per household.
- Baseline ridge regression, XGBoost, fastai tabular (embedding for `ocean_proximity`).

## Results (test)
| model | RMSE ($) | MAE ($) | R² |
|---|---|---|---|
| ridge baseline | 91,402 | 50,871 | 0.374 |
| XGBoost | 44,667 | 28,315 | 0.851 |
| fastai tabular | 63,288 | 41,257 | 0.700 |

## What to learn from it
- Trees capture the location-by-income interactions a linear model cannot; boosting halves RMSE.
- The MLP trails XGBoost here: tabular neural nets need more tuning and benefit less when few categorical columns exist.
- The weak ridge R² is partly the scale mismatch (fit in log space, scored in dollars), a good reminder that the evaluation scale matters.
- Random splits leak spatial neighbours between train and test. Try splitting by longitude (see the notebook exercise).
