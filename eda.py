"""Exploration figures and data-quality counts used in the report.

Usage: python eda.py   (writes report/figures/*.png and outputs/data_quality.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA, FIG, OUT = Path("data"), Path("report/figures"), Path("outputs")
TEAL, ORANGE, GREY, RED = "#064A56", "#D9822B", "#9DAFB3", "#C0392B"
EXACT_MONTHS, NOISY_MONTHS = [1, 2, 3, 6, 9], [4, 5, 7, 8, 10]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left"})


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tr = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    va = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["month"] = tr["date"].dt.month
    lane_med = tr.groupby(["pickup", "delivery", "equipment"])["rpm"].transform("median")
    tr["vs_lane"] = tr["rpm"] / lane_med
    suspect = (tr["vs_lane"] < 0.5) | (tr["vs_lane"] > 2)
    ok = tr[~suspect].copy()
    ok["ratio"] = ok["rpm"] / ok["quote_signal"]
    ok["lane_adj"] = np.log(ok["rpm"]) - np.log(ok.groupby(["pickup", "delivery", "equipment"])["rpm"].transform("mean"))

    # 1) quote accuracy by month
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160)
    data = [ok.loc[ok["month"] == m, "ratio"].clip(0.6, 1.8) for m in range(1, 11)]
    box = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops={"color": "black"})
    for m, patch in zip(range(1, 11), box["boxes"]):
        patch.set_facecolor(TEAL if m in EXACT_MONTHS else ORANGE)
        patch.set_alpha(0.85)
    ax.axhline(1, color=GREY, lw=1, ls="--")
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    ax.set_ylabel("actual rate / quote_signal")
    ax.set_title("quote_signal is exact in 5 months (teal), noisy and biased low in 5 (orange; August milder)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_quote_accuracy.png")
    plt.close(fig)

    # 2) market index vs lane-adjusted rate level
    monthly = ok.groupby("month").agg(rate=("lane_adj", "mean"), market=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    ax.plot(monthly.index, monthly["rate"] * 100, color=TEAL, marker="o", lw=2.4, label="rate level vs lane average (%)")
    ax.set_ylabel("rate level (%)", color=TEAL)
    ax2 = ax.twinx()
    ax2.plot(monthly.index, monthly["market"], color=ORANGE, marker="s", lw=2, ls="--", label="market_index")
    ax2.set_ylabel("market_index", color=ORANGE)
    ax2.spines["right"].set_visible(True)
    ax.set_xticks(range(1, 11), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    ax.set_title("market_index falls in Sep-Oct while rates stay high: the link does not hold over time")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_market_vs_rate.png")
    plt.close(fig)

    # 3) label errors
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160)
    ax.scatter(tr.loc[~suspect, "distance"], tr.loc[~suspect, "rpm"], s=2, color=TEAL, alpha=0.15, label="normal loads")
    ax.scatter(tr.loc[suspect, "distance"], tr.loc[suspect, "rpm"], s=7, color=RED, alpha=0.8,
               label=f"suspect labels ({suspect.sum()}, {suspect.mean() * 100:.1f}%)")
    ax.set_yscale("log")
    ax.set_xlabel("distance (miles)")
    ax.set_ylabel("rate per mile ($, log scale)")
    ax.set_title("About 1.3% of rates are 3-5x too high or about 70% too low for their lane")
    ax.legend(frameon=False, loc="upper right", markerscale=3)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_label_errors.png")
    plt.close(fig)

    # 4) weekday effect
    wd = ok.groupby(ok["date"].dt.day_of_week)["lane_adj"].mean() * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=160)
    ax.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd.values, color=[TEAL if v >= 0 else GREY for v in wd.values])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("rate vs lane average (%)")
    ax.set_title("Mid-week loads pay about 1.7% more than Sunday loads")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_weekday.png")
    plt.close(fig)

    # Quote regime by month, from inputs only: quote vs the lane x equipment median rate per mile (Jan-Oct labels).
    ref = ok.groupby(["pickup", "delivery", "equipment"])["rpm"].median().apply(np.log)
    allx = pd.concat([tr.drop(columns=["posted_rate", "rpm", "month", "vs_lane"]), va], ignore_index=True)
    allx["ref"] = ref.reindex(pd.MultiIndex.from_frame(allx[["pickup", "delivery", "equipment"]])).to_numpy()
    allx = allx[allx["ref"].notna()]
    allx["gap"] = np.log(allx["quote_signal"]) - allx["ref"]
    regimes = allx.groupby([allx["date"].dt.month, "equipment"])["gap"].agg(
        median="median", spread=lambda s: s.quantile(0.75) - s.quantile(0.25)).unstack("equipment")
    regimes.index.name = "month"
    table = pd.DataFrame({
        "flatbed_bias_vs_dry_van_pct": (regimes[("median", "Flatbed")] - regimes[("median", "Dry Van")]) * 100,
        "reefer_bias_vs_dry_van_pct": (regimes[("median", "Reefer")] - regimes[("median", "Dry Van")]) * 100,
        "quote_spread_pct": regimes["spread"].mean(axis=1) * 100}).round(1)
    table.to_csv(OUT / "quote_regimes_by_month.csv")

    seen = set(zip(tr["pickup"], tr["delivery"]))
    quality = {
        "quote_regimes_by_month": {int(m): row.to_dict() for m, row in table.iterrows()},
        "train_rows": int(len(tr)), "validation_rows": int(len(va)),
        "train_dates": f"{tr['date'].min():%Y-%m-%d} to {tr['date'].max():%Y-%m-%d}",
        "validation_dates": f"{va['date'].min():%Y-%m-%d} to {va['date'].max():%Y-%m-%d}",
        "negative_weight_train": int((tr["weight"] < 0).sum()), "negative_weight_validation": int((va["weight"] < 0).sum()),
        "missing_weight_train": int(tr["weight"].isna().sum()), "missing_weight_validation": int(va["weight"].isna().sum()),
        "missing_market_index_train": int(tr["market_index"].isna().sum()),
        "missing_market_index_validation": int(va["market_index"].isna().sum()),
        "duplicate_loads": int(tr.drop(columns=["load_id"]).duplicated().sum()),
        "suspect_labels_vs_lane_median": int(suspect.sum()),
        "rate_per_mile_p1_p50_p99": [round(float(x), 2) for x in tr["rpm"].quantile([0.01, 0.5, 0.99])],
        "rate_per_mile_min_max": [round(float(tr["rpm"].min()), 2), round(float(tr["rpm"].max()), 2)],
        "cities": int(tr["pickup"].nunique()), "lanes": int(tr.groupby(["pickup", "delivery"]).ngroups),
        "validation_loads_on_unseen_lanes": int(sum((p, d) not in seen for p, d in zip(va["pickup"], va["delivery"]))),
        "quote_within_5pct_share_exact_months": round(float((ok.loc[ok["month"].isin(EXACT_MONTHS), "ratio"].sub(1).abs() < 0.05).mean()), 3),
        "quote_within_5pct_share_noisy_months": round(float((ok.loc[ok["month"].isin(NOISY_MONTHS), "ratio"].sub(1).abs() < 0.05).mean()), 3),
        "weekday_effect_pct": {k: round(float(v), 2) for k, v in zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd.values)},
    }
    with open(OUT / "data_quality.json", "w") as f:
        json.dump(quality, f, indent=2)
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()
