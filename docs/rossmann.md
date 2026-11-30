# Project: store-sales forecasting (Rossmann)

**Question:** forecast daily sales for 1,115 German drugstores. **Data:** Kaggle
[rossmann-store-sales](https://www.kaggle.com/competitions/rossmann-store-sales) (accept the rules first).
**Code:** `src/dslab/pipelines/rossmann.py`, notebook `notebooks/06_rossmann_forecasting.ipynb`, CLI `train-rossmann`.
[Generated results](results/rossmann/REPORT.md).

## Setup
- 844,338 open store-days; closed days and zero-sales rows dropped; models train on log(sales).
- Strict time split: train to 2015-05-08, validation 6 weeks, test the final 6 weeks (2015-06-20..07-31).
- fastai recipe: calendar features (`add_datepart`-style), `TabularPandas`, categorical embeddings (e.g. store id).

## Results (test)
| model | RMSPE | RMSE | R2 |
|---|---|---|---|
| seasonal naive | 0.156 | 1110 | 0.868 |
| XGBoost | **0.122** | 897 | 0.914 |
| fastai tabular | 0.172 | 1099 | 0.871 |

RMSPE by store type (XGBoost) is 0.11-0.13, so error is fairly even across types.

## What to learn from it
- **RMSPE punishes misses on low-sales days**, so it differs from RMSE ranking in subtle ways; always report the metric the business cares about.
- Out-of-the-box, the fastai tabular model did **worse than the seasonal naive baseline on RMSPE** (0.172 vs 0.156). It was not tuned (epochs, embedding sizes, learning rate), so treat this as an untuned result, not a verdict on the method. XGBoost with calendar and store features wins clearly.
- **Promo effect:** within the same store and weekday, promo days sell about 39% more. This is observational: if promotions were scheduled when demand was already high, it is overstated (confounding), so treat it as an upper-bound hypothesis.
