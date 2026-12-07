"""Regime check for the November-December predictions.

Validation quotes match August's pattern (same equipment bias and noise level), and August is the only
such month in the training data. This trains on everything except half of August and tests on that
half, both ways round. It is a regime check, not an out-of-time test.

Usage: python august_check.py   (writes outputs/august_regime_check.json)
"""
from __future__ import annotations

import json

import numpy as np

from src.freight_model import OUTLIER_HIGH, OUTLIER_LOW, FreightRateModel, load
from train import DATA, OUT, metrics


def main() -> None:
    train, valid = load(DATA / "train_test.csv"), load(DATA / "validation.csv")
    halves = {"test Aug 1-15": ("2025-08-01", "2025-08-16"), "test Aug 16-31": ("2025-08-16", "2025-09-01")}
    result = {}
    for name, (start, end) in halves.items():
        mask = (train["date"] >= start) & (train["date"] < end)
        test = train[mask]
        inputs = test.drop(columns="posted_rate")
        model = FreightRateModel().fit(train[~mask], other_inputs=[inputs, valid])
        final, stage1 = model.predict(inputs), model.predict_quote_free(inputs)
        rate = test["posted_rate"].to_numpy()
        clean = (rate / stage1 >= OUTLIER_LOW) & (rate / stage1 <= OUTLIER_HIGH)
        quote = (test["quote_signal"] * test["distance"]).to_numpy()
        result[name] = {"novel_regime_rows": model.last_novel_rows,
                        "quote_x_distance": metrics(rate[clean], quote[clean]),
                        "stage1": metrics(rate[clean], stage1[clean]),
                        "final": metrics(rate[clean], final[clean])}
        print(name, {k: (v["mape_pct"] if isinstance(v, dict) else v) for k, v in result[name].items()}, flush=True)
    with open(OUT / "august_regime_check.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
