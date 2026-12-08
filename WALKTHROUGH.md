# Walkthrough

A short written tour of the five points the brief asks the walkthrough to cover. Every number comes from `outputs/`; the figures and tables are in [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf).

## 1. Key findings from exploring the data

- **This is a forecast.** The labelled data runs from Jan 1 to Oct 31, 2025, and the 12,000 loads to predict fall in Nov and Dec. Validation therefore has to be out of time.
- **quote_signal has three regimes** (report table 1).
  - Exact, within about 1%: Jan, Feb, Mar, Jun and Sep.
  - Heavy noise, biased low: Apr, May, Jul and Oct. Reefer runs about -25%, Flatbed about -16%, with about 28% spread.
  - Moderate noise: Aug. Reefer -12%, Flatbed -8%, with 21% spread.
- **November and December look like August.** Measured from the validation inputs alone: Flatbed quotes run -6.8% and -8.6% against Dry Van, Reefer -11.3% and -11.9%, with about 20% spread. August is therefore the month that matters most when testing.
- **market_index does not hold up over time.** It tracks rates from Jan to Aug, then falls in Sep and Oct while rates stay high. Adding it raised the out-of-time error from 1.8% to 4.1%, so it is not used.
- **Smaller effects.**
  - Weekday matters: Thursday is +0.8% and Sunday -0.9%, so day of week is a feature.
  - 1,461 validation loads are on lanes never seen in training. Their lane premium falls back to the equipment and distance-band average; city-level premiums still apply.

## 2. Data-quality issues and how I handled them

| Issue | Size | Fix |
|---|---|---|
| Negative weights | 292 train, 145 validation | Absolute value: the magnitudes match normal loads, so these are sign errors |
| Missing weights | 300 train, 165 validation | Equipment median, plus a `weight_missing` flag |
| Corrupted rates | 677 training rows (1.4%): 3 to 5x too high, or about 70% too low | An out-of-fold Huber LightGBM predicts each rate without seeing it. Labels below 0.5x or above 2x that prediction are dropped from training |
| Missing market_index | 374 train, 249 validation | Not needed: the feature is excluded (section 1) |

There are no duplicate rows. Results are reported on all test loads and on clean test loads, so the effect of the corrupted labels stays visible.

## 3. Why this model

- **Target: log(rate per mile).** Rates range from about $57 to $25,000. Per mile removes most of the distance effect, and the log turns multiplicative effects (equipment, weight, market level) into additive ones. Errors then count as percentages, so short and long hauls weigh the same.
- **LightGBM.** The data is tabular, with high-cardinality city categories and interactions such as lane x equipment. Gradient-boosted trees handle all of that well and train quickly.
- **Two stages, because the quote is sometimes exact and sometimes noise.**
  - Stage 1 never sees the quote. It uses distance, equipment, weight, cities, coordinates, weekday and smoothed lane averages. It works in every regime and also draws the December chart.
  - Stage 2 decides how far to trust the quote. For each day and equipment type, the spread of (log quote minus stage 1) shows how noisy the quotes are. That spread becomes a precision weight:

    `quote_trust = sigma1^2 / max(spread^2, sigma1^2)`

    Here sigma1 is stage 1's own error, about 3.6%. The weight is about 1 when quotes are exact and about 0.02 when they are noisy. The base prediction is stage 1 + quote_trust x (quote - stage 1), and a second LightGBM learns what the base still gets wrong.
- **Guard.** If a day's quote spread is more than 0.03 away from every training day, the regime is unfamiliar, and the prediction is blended 50/50 with stage 1. It fires on 0 validation loads, because August is in the training data.
- **What changed along the way.** My first stage 2 learned the trust decision with trees. Before August it had only seen exact days and very noisy days, so it failed on August in the backtest (4.66%). The smooth precision weight and the guard replaced it.

## 4. Training and validation approach

- **No random split.** Loads on the same day share market conditions, so a random split leaks information between train and test. It would also hide the regime changes above.
- **Holdout:** train on Jan to Aug, test on Sep to Oct.

  | Model | MAE, all loads | MAE, clean loads | MAPE, clean loads |
  |---|---|---|---|
  | Lane-median baseline | $152.5 | $96.8 | 4.17% |
  | quote_signal x distance | $246.0 | $192.4 | 9.87% |
  | Stage 1 (quote-free) | $98.4 | $42.4 | 1.82% |
  | **Final two-stage model** | **$79.3** | **$23.1** | **0.96%** |

- **Rolling backtest.** Each month is predicted by a model trained only on earlier months. MAPE on clean loads: Jul 1.16%, Aug 2.39%, Sep 0.76%, Oct 1.09%.
- **August regime check**, the closest match to Nov and Dec. Train on everything except half of August, test on that half, then swap the halves. Scores are 1.61% and 1.46%, against 1.67% and 1.76% for stage 1.
- **No leakage inside training.** Everything built from the label is computed out of fold (5 folds): lane averages, the stage-1 predictions that stage 2 learns from, and the outlier model. The number of trees comes from early stopping on the latest month, plus 10%.
- **Final model.** It is trained on all of Jan to Oct, then predicts the 12,000 validation loads.

## 5. The most important code

- [`src/freight_model.py`](src/freight_model.py)
  - [`Cleaner`](src/freight_model.py#L50-L92): weight fixes, a city coordinate lookup, fixed categories, and the log rate-per-mile target.
  - [`LaneEncoder` and `oof_lane_features`](src/freight_model.py#L96-L134): smoothed lane premiums, `(sum + 8 x prior) / (count + 8)`, computed out of fold for training rows.
  - [`add_quote_features`](src/freight_model.py#L164-L185): the quote spread, `quote_trust` and the precision-weighted base.
  - [`FreightRateModel.fit`](src/freight_model.py#L193-L225): four steps. Flag bad labels, build lane features, train stage 1, train stage 2.
  - [`predict`](src/freight_model.py#L245-L252): base plus stage 2, with the guard.
  - [`predict_chart`](src/freight_model.py#L270-L277): the December chart, which is stage 1 scaled by each day's Dry Van quote level (7-day rolling median).
- [`train.py`](train.py)
  - [`evaluate`](train.py#L43-L76): baselines and metrics.
  - [`main`](train.py#L88-L146): the Sep-Oct holdout split, the optional backtest, and the final fit. It also writes `validation_predictions.csv` and fills `data/december_chart_inputs.csv`.
- `eda.py` builds the exploration figures and the regime table, `august_check.py` runs the August check, and `make_report.py` builds the PDF.
