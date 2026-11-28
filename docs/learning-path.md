# Learning path: software engineer to data scientist

Condensed from a research session on preparing for a data-scientist role (e.g. at FedEx). The
guidance below is a planning aid, not a verified hiring requirement.

## Positioning
Experienced engineer who can develop, evaluate and deliver data-driven solutions. Engineering
strength should show in the implementation; data-science skill in assumptions, evaluation and
interpretation.

## Skills, in order
1. **Statistics:** distributions, sampling, confidence intervals, hypothesis tests, regression
   assumptions, experiments vs confounding, basic linear algebra.
2. **Python and SQL for analysis:** joins, window functions, pandas/NumPy, plotting, scikit-learn pipelines.
3. **Modelling:** regression, classification, trees and boosting, validation, leakage, imbalance,
   metrics tied to the business decision, forecasting basics.

## Phased plan (about 4-6 months part-time)
| Weeks | Focus | Evidence |
|---|---|---|
| 1-4 | Statistics refresh, SQL, pandas | Short EDA with limitations |
| 5-8 | Regression, classification, evaluation | Baselines vs models, defensible validation |
| 9-12 | First end-to-end project | Repo, tests, memo |
| 13-16 | Forecasting project, interviews | Second project, verbal walkthrough |

## Where this repo fits
| Skill | Project |
|---|---|
| Regression, EDA | [Housing](housing.md) |
| Imbalanced classification, thresholds | [Income](income.md) |
| Time-based evaluation, forecasting | [Bikes](bikes.md) |
| Leakage audit, business framing (late deliveries) | [DataCo](dataco.md) |

Other datasets suggested: Delivery Time and Food Delivery Times (small regression), E-Commerce
Order Delivery Prediction (synthetic, ~23% late), and Hugging Face time-series datasets for
baseline vs pretrained forecasters (check each licence).

## Interview practice prompts
- How would you investigate an increase in late deliveries?
- How do you choose between two models?
- What data would be unavailable when the prediction is made?
- How do you evaluate with rare positives?
- How would you show an intervention caused an improvement?
- The model is good overall but poor at one location: what now?
- How do you explain an uncertain result to an operations manager?

## Questions to ask an employer
What did the team ship in six months? New development vs maintenance split? On-call load? Which
technologies are really in production? How many models are deployed and who maintains them?
