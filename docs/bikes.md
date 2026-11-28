# Project: demand forecasting (bike sharing)

**Question:** forecast hourly rentals, a stand-in for shipment volume. **Data:** UCI Capital
Bikeshare, 17,379 hours across 2011-2012. **Code:** `src/dslab/pipelines/bikes.py`, notebook
`notebooks/03_bikes_forecasting.ipynb`, CLI `train-bikes`. [Generated results](results/bikes/REPORT.md).

## Approach
- Chronological split: train before 2012-07, validate Jul-Sep 2012, test Oct-Dec 2012.
- `casual` and `registered` are dropped (they sum to the target).
- Baseline: seasonal naive (training mean for the same working-day flag and hour).
- XGBoost and fastai on calendar and weather features.

## Results (test, rentals per hour)
| model | RMSE | MAE | R² |
|---|---|---|---|
| seasonal naive | 129.2 | 88.5 | 0.589 |
| XGBoost | 77.4 | 50.2 | 0.853 |
| fastai tabular | 70.4 | 43.0 | 0.878 |

## What to learn from it
- Even the seasonal baseline explains ~59% of variance; models must be judged against it.
- The error is largest at the 16:00-18:00 and 08:00 commute peaks: where staffing decisions matter most.
- Weather inputs are actuals; with real forecasts error would rise.
- Demand grew across years, and trees cannot extrapolate growth. Retrain regularly or model the trend explicitly.
- fastai edged XGBoost here, likely thanks to hour/month embeddings. Results from one seed are not a ranking; repeat with several seeds before concluding.
