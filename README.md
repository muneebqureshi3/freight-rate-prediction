# Freight Rate Prediction

Predicts the posted rate of truck loads for the Spotter Machine Learning Engineer assessment.

**Result.** On an out-of-time holdout (train Jan to Aug 2025, test Sep to Oct 2025), the final model is off by **$23.1 per load (0.96%)** on clean test loads. For comparison, quote_signal x distance is off by $192.4 (9.87%) and a lane-median baseline by $96.8 (4.17%). The full write-up is in [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf). A short walkthrough of the findings, data-quality fixes, model choice, validation and key code is in [`WALKTHROUGH.md`](WALKTHROUGH.md).

| Model (holdout Sep to Oct) | MAE, all loads | MAE, clean loads | MAPE, clean loads |
|---|---|---|---|
| Baseline A: lane x equipment median rate per mile | $152.5 | $96.8 | 4.17% |
| Baseline B: quote_signal x distance | $246.0 | $192.4 | 9.87% |
| Stage 1: quote-free LightGBM | $98.4 | $42.4 | 1.82% |
| **Final: two-stage model** | **$79.3** | **$23.1** | **0.96%** |

"Clean" excludes the 144 test loads whose label is below 0.5x or above 2x the quote-free prediction. These look like data-entry errors that no model can predict.

Rolling backtest, MAPE on clean loads (each month predicted by a model trained only on earlier months): July 1.16%, August 2.39%, September 0.76%, October 1.09%. In August, a quote regime unseen at that point, the guard (below) blends with stage 1. Because November and December quotes match August's, there is also an August regime check: train on all data except half of August and test on that half. It scores 1.61% and 1.46%, against 1.67% and 1.76% for the quote-free model.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# put Spotter's four CSV files in data/ (names in data/README.md) and Spotter's score.py in this folder

python eda.py                      # exploration figures, data-quality counts, quote regimes by month
python train.py                    # holdout validation, final model, submission files (about 2 minutes)
python train.py --backtest         # optional: adds a Jul/Aug/Sep/Oct rolling backtest (about 12 minutes)
python august_check.py             # optional: the August regime check (about 4 minutes)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python make_report.py              # report/Freight_Rate_Report.pdf
```

`train.py` writes `validation_predictions.csv` (12,000 rows, `load_id,predicted_rate`), fills `data/december_chart_inputs.csv` (a copy is saved as `december_predictions.csv`), and saves every metric to `outputs/metrics.json`.

## What I found

1. **The task is a forecast.** Training data runs from Jan 1 to Oct 31, 2025, and the loads to predict fall in Nov to Dec, so validation is out of time.
2. **quote_signal has three regimes.** It is exact (within about 1%) in Jan, Feb, Mar, Jun and Sep; heavily noisy and biased low for Reefer (about -25%) and Flatbed (about -16%) in Apr, May, Jul and Oct; and moderately noisy in Aug (-12% and -8%).
3. **November and December match August.** Measured from the inputs alone (`outputs/quote_regimes_by_month.csv`), so August is the month that matters most for validation.
4. **market_index does not hold up over time.** It follows rates for the first half of the year, then falls in Sep to Oct while rates stay high. A model that uses it more than doubles its out-of-time error (4.1% against 1.8%), so it is excluded.
5. **Data quality.** 292 negative weights (sign errors: absolute value), 300 missing weights (equipment median plus a flag), and about 1.4% corrupted rates (3 to 5x too high or about 70% too low), which are removed from training with an out-of-fold Huber model. No duplicates. 1,461 validation loads are on lanes never seen in training.

## Model

- **Target:** log(rate per mile).
- **Stage 1, quote-free LightGBM:** distance, equipment, weight, pickup and delivery city, coordinates, weekday, and smoothed out-of-fold lane premiums. It is the fallback when quotes are noisy and draws the December chart.
- **Stage 2, final.** For each day and equipment type, the spread of (log quote minus stage 1) measures how reliable quotes are. That spread becomes a precision weight, `quote_trust = sigma1^2 / max(spread^2, sigma1^2)`: about 1 when quotes are exact, about 0.02 when they are noisy. Base = stage 1 + quote_trust x (quote - stage 1), and a second LightGBM learns what the base still gets wrong.
- **Guard:** when a day's quote spread is unlike every training day, the prediction is blended 50/50 with stage 1. It fires on 0 validation loads, because August's regime is in the training data.
- **December chart:** the stage-1 prediction for the fixed load, scaled by a daily market level read from that day's Dry Van quotes in `validation.csv` (7-day rolling median).

My first stage-2 design learned the trust decision from only two kinds of days (exact and heavily noisy) and failed on August in the backtest (4.66%). The precision weight and the guard replaced it; `outputs/first_version_backtest.json` keeps its numbers.

## Repository

```
src/freight_model.py   cleaning, lane features, two-stage model, guard
train.py               validation, rolling backtest, final training, submission files
august_check.py        regime check on half of August
eda.py                 exploration figures, data-quality counts, quote regimes by month
make_report.py         PDF report
score.py               Spotter's scorer, not redistributed here: copy it in to re-run
outputs/               metrics.json, data_quality.json, quote regimes, August check, December chart components
report/                Freight_Rate_Report.pdf and figures
scorer_results/        candidate_december.png from score.py
```
