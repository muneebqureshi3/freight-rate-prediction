"""Out-of-time validation, final training and submission files.

Usage (from the repository root):
    python train.py              # Sep-Oct holdout validation, final model, submission files
    python train.py --backtest   # also a month-by-month rolling backtest (Jul, Aug, Sep, Oct)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.freight_model import OUTLIER_HIGH, OUTLIER_LOW, FreightRateModel, load

DATA = Path("data")
OUT = Path("outputs")
STAGE1 = "Stage 1: quote-free LightGBM"
FINAL = "Final: two-stage model"


def metrics(rate, pred) -> dict:
    rate, pred = np.asarray(rate, float), np.asarray(pred, float)
    err = pred - rate
    return {"n": int(len(rate)), "mae": round(float(np.abs(err).mean()), 2),
            "mape_pct": round(float(np.mean(np.abs(err) / rate) * 100), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2)}


def lane_median_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile of the same lane and equipment (equipment median for unseen lanes) x distance."""
    rpm = train["posted_rate"] / train["distance"]
    lane = rpm.groupby([train["pickup"], train["delivery"], train["equipment"]]).median()
    equip = rpm.groupby(train["equipment"]).median()
    vals = lane.reindex(pd.MultiIndex.from_arrays([test["pickup"], test["delivery"], test["equipment"]])).to_numpy()
    fallback = test["equipment"].map(equip).to_numpy()
    return np.where(np.isnan(vals), fallback, vals) * test["distance"].to_numpy()


def evaluate(train: pd.DataFrame, test: pd.DataFrame, extra_inputs: list) -> dict:
    """Fit on an earlier window, score on a later one. Returns metrics for baselines and both stages."""
    started = time.time()
    test_inputs = test.drop(columns="posted_rate")
    model = FreightRateModel().fit(train, other_inputs=[test_inputs, *extra_inputs])
    preds = {
        "Baseline A: lane x equipment median rate/mile": lane_median_baseline(train, test),
        "Baseline B: quote_signal x distance": (test["quote_signal"] * test["distance"]).to_numpy(),
        STAGE1: model.predict_quote_free(test_inputs),
        FINAL: model.predict(test_inputs),
    }
    rate = test["posted_rate"].to_numpy()
    # Diagnostic only: test labels outside 0.5x-2x of the quote-free prediction look like data-entry errors.
    ratio = rate / preds[STAGE1]
    clean = (ratio >= OUTLIER_LOW) & (ratio <= OUTLIER_HIGH)
    months = test["date"].dt.month.to_numpy()
    result = {"train_window": f"{train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d}",
              "test_window": f"{test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}",
              "test_rows": int(len(test)), "label_errors_in_test": int((~clean).sum()),
              "novel_regime_rows": model.last_novel_rows, "model_info": model.info, "models": {}}
    for name, p in preds.items():
        entry = {"all_rows": metrics(rate, p), "clean_rows": metrics(rate[clean], p[clean])}
        for m in sorted(set(months)):
            sel = clean & (months == m)
            entry[f"clean_month_{m:02d}"] = metrics(rate[sel], p[sel])
        result["models"][name] = entry
    # Check of the December chart method on Dry Van loads: quote-free vs quote-free x daily quote level.
    level = model.daily_level(test_inputs)
    scaled = preds[STAGE1] * np.exp(test["date"].map(level).fillna(0.0).to_numpy())
    dry = clean & (test["equipment"].to_numpy() == "Dry Van")
    result["chart_method_check_dry_van"] = {"quote_free": metrics(rate[dry], preds[STAGE1][dry]),
                                            "quote_free_x_daily_level": metrics(rate[dry], scaled[dry])}
    result["seconds"] = round(time.time() - started)
    return result


def print_table(title: str, res: dict) -> None:
    print(f"\n{title}  (train {res['train_window']}, test {res['test_window']}, "
          f"{res['test_rows']} loads, {res['label_errors_in_test']} label errors, "
          f"{res['novel_regime_rows']} loads on unseen-regime days)")
    print(f"  {'model':48s} {'MAE all':>9s} {'MAE clean':>10s} {'MAPE clean':>11s}")
    for name, e in res["models"].items():
        print(f"  {name:48s} {e['all_rows']['mae']:9.1f} {e['clean_rows']['mae']:10.1f} {e['clean_rows']['mape_pct']:10.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", action="store_true", help="also run a monthly rolling backtest")
    parser.add_argument("--skip-validation", action="store_true", help="only train the final model")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    train = load(DATA / "train_test.csv")
    valid = load(DATA / "validation.csv")
    report = {}

    if not args.skip_validation:
        cut = pd.Timestamp("2025-09-01")
        report["holdout_sep_oct"] = evaluate(train[train["date"] < cut], train[train["date"] >= cut], [valid])
        print_table("Out-of-time holdout", report["holdout_sep_oct"])
    if args.backtest:
        report["rolling_backtest"] = {}
        for month in (7, 8, 9, 10):
            start, end = pd.Timestamp(2025, month, 1), pd.Timestamp(2025, month, 1) + pd.offsets.MonthBegin(1)
            res = evaluate(train[train["date"] < start], train[(train["date"] >= start) & (train["date"] < end)], [valid])
            report["rolling_backtest"][f"2025-{month:02d}"] = res
            print_table(f"Backtest month {month}", res)

    # Final model on all labelled data (Jan-Oct 2025).
    model = FreightRateModel().fit(train, other_inputs=[valid])
    report["final_model"] = model.info

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.Series(model.predict(valid), index=valid["load_id"])
    report["validation_novel_regime_rows"] = model.last_novel_rows
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    if template["predicted_rate"].isna().any() or len(template) != 12000:
        raise SystemExit("prediction file is incomplete")
    template.to_csv("validation_predictions.csv", index=False)

    noise = model.quote_noise_by_day(valid)
    noise.to_csv(OUT / "quote_noise_by_day_validation.csv")
    report["validation_quote_spread_by_month"] = {
        f"{m:02d}": round(float(v), 4) for m, v in noise["quote_spread_iqr"].groupby(noise.index.month).median().items()}

    december = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    quote_free = model.predict_quote_free(december)
    final = model.predict_chart(december, reference_inputs=valid)
    out = december.copy()
    out["predicted_rate"] = np.round(final, 2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    out.to_csv("december_predictions.csv", index=False)
    pd.DataFrame({"date": out["date"], "quote_free": np.round(quote_free, 2), "with_daily_level": out["predicted_rate"]}) \
        .to_csv(OUT / "december_chart_components.csv", index=False)

    with open(OUT / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFinal model: {model.info}")
    print(f"Quote spread (IQR) by validation month: {report['validation_quote_spread_by_month']}  "
          "(about 0.03 = exact quotes, 0.2-0.3 = noisy quotes)")
    print(f"Validation loads on days with an unseen quote regime (guard used): {report['validation_novel_regime_rows']}")
    print(f"December chart range: ${out['predicted_rate'].min():.2f} - ${out['predicted_rate'].max():.2f}")
    print("Wrote validation_predictions.csv, data/december_chart_inputs.csv and outputs/metrics.json")


if __name__ == "__main__":
    main()
