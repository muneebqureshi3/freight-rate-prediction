"""Build the PDF report from the files in outputs/ and the figures.

Usage: python make_report.py   (after eda.py, train.py --backtest, august_check.py and score.py)
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TEAL = colors.HexColor("#064A56")
LIGHT = colors.HexColor("#EEF3F4")
OUT, FIG = Path("outputs"), Path("report/figures")
WIDTH = letter[0] - 1.5 * inch
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

styles = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=styles["Title"], fontSize=19, leading=23, textColor=TEAL, alignment=TA_LEFT, spaceAfter=2)
SUB = ParagraphStyle("s", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#455A60"), spaceAfter=10)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12.5, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", parent=styles["Normal"], fontSize=9.6, leading=13.2, spaceAfter=5)
BULLET = ParagraphStyle("bl", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CELL = ParagraphStyle("c", parent=styles["Normal"], fontSize=8.4, leading=10.4)
CAP = ParagraphStyle("cap", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#455A60"), spaceAfter=8)


def load_json(name, default=None):
    path = OUT / name
    return json.load(open(path)) if path.exists() else default


def table(rows, widths, bold_last=False):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D5D8")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
             ("BACKGROUND", (0, 0), (-1, 0), LIGHT)]
    if bold_last:
        style.append(("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#F7FAFA")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width=WIDTH, caption=None):
    img = Image(str(path))
    img.drawHeight = width * img.imageHeight / img.imageWidth
    img.drawWidth = width
    return KeepTogether([img] + ([Paragraph(caption, CAP)] if caption else []))


def bullets(items):
    return [Paragraph(i, BULLET, bulletText="•") for i in items]


def pct(x):
    return f"{x:.2f}%"


def main() -> None:
    m, q = load_json("metrics.json"), load_json("data_quality.json")
    aug, first = load_json("august_regime_check.json", {}), load_json("first_version_backtest.json", {})
    h = m["holdout_sep_oct"]
    models = h["models"]
    final, quote, lane = models["Final: two-stage model"], models["Baseline B: quote_signal x distance"], \
        models["Baseline A: lane x equipment median rate/mile"]
    fm, spread, chart = m["final_model"], m["validation_quote_spread_by_month"], h["chart_method_check_dry_van"]
    regimes = q["quote_regimes_by_month"]
    bt = m.get("rolling_backtest", {})

    story = [Paragraph("Freight Rate Prediction: Approach and Validation", TITLE),
             Paragraph("Muneeb Ur Rehman &nbsp;|&nbsp; Machine Learning Engineer assessment, Spotter &nbsp;|&nbsp; December 2026", SUB),
             Paragraph('Code: <link href="https://github.com/muneebqureshi3/freight-rate-prediction" color="blue">github.com/muneebqureshi3/freight-rate-prediction</link>', SUB)]

    # ---------------------------------------------------------------- summary
    story.append(Paragraph("Summary", H2))
    story.append(Paragraph(
        f"The labelled data covers {q['train_dates']} and the 12,000 loads to predict fall in {q['validation_dates']}, so "
        "this is a forecast and I validated it out of time: train on January to August, test on September and October. "
        f"The final model is a two-stage LightGBM. On the {final['clean_rows']['n']:,} clean test loads it is off by "
        f"<b>${final['clean_rows']['mae']:.1f} per load ({pct(final['clean_rows']['mape_pct'])})</b>, against "
        f"${quote['clean_rows']['mae']:.0f} for quote_signal x distance and ${lane['clean_rows']['mae']:.0f} for a lane-median "
        f"baseline. Including the {h['label_errors_in_test']} test loads whose labels look corrupted, the MAE is "
        f"${final['all_rows']['mae']:.1f}.", BODY))
    story += bullets([
        "<b>quote_signal has three regimes.</b> It is exact (within about 1%) in January, February, March, June and "
        "September; heavily noisy and biased low for Reefer and Flatbed in April, May, July and October; and moderately "
        "noisy in August.",
        f"<b>November and December quotes match August.</b> Measured from the inputs alone: Flatbed quotes "
        f"{regimes['11']['flatbed_bias_vs_dry_van_pct']:.1f}% and {regimes['12']['flatbed_bias_vs_dry_van_pct']:.1f}% "
        f"against Dry Van (August {regimes['8']['flatbed_bias_vs_dry_van_pct']:.1f}%), Reefer "
        f"{regimes['11']['reefer_bias_vs_dry_van_pct']:.1f}% and {regimes['12']['reefer_bias_vs_dry_van_pct']:.1f}% "
        f"(August {regimes['8']['reefer_bias_vs_dry_van_pct']:.1f}%). August is therefore the month that matters most for validation.",
        "<b>market_index does not hold up over time.</b> It tracks rates in the first half of the year, then falls in "
        "September and October while rates stay high. Adding it raised the out-of-time error, so it is not used.",
        "<b>The backtest changed the design.</b> My first stage 2 failed on August, a regime it had never seen "
        f"({first.get('2025-08', {}).get('first_version_final_mape_pct', 'n/a')}% against "
        f"{first.get('2025-08', {}).get('stage1_mape_pct', 'n/a')}% for the quote-free model). I replaced its learned trust "
        "thresholds with an explicit precision weight and added a guard for unseen regimes.",
    ])

    # ---------------------------------------------------------------- data quality
    story.append(Paragraph("Key findings and data-quality issues", H2))
    rows = [["Month", "Flatbed quote vs Dry Van", "Reefer quote vs Dry Van", "Quote spread", "Regime"]]
    labels = {1: "exact", 2: "exact", 3: "exact", 4: "heavy noise", 5: "heavy noise", 6: "exact", 7: "heavy noise",
              8: "moderate noise", 9: "exact", 10: "heavy noise", 11: "moderate (like Aug)", 12: "moderate (like Aug)"}
    for k in sorted(regimes, key=int):
        r = regimes[k]
        rows.append([MONTHS[int(k) - 1] + (" (validation)" if int(k) > 10 else ""), f"{r['flatbed_bias_vs_dry_van_pct']:+.1f}%",
                     f"{r['reefer_bias_vs_dry_van_pct']:+.1f}%", f"{r['quote_spread_pct']:.1f}%", labels[int(k)]])
    story.append(table(rows, [1.25 * inch, 1.45 * inch, 1.45 * inch, 1.0 * inch, WIDTH - 5.15 * inch]))
    story.append(Paragraph("Table 1. Quotes compared with each lane's median rate per mile (inputs only, so validation months "
                           "can be measured too). Spread is the interquartile range of log(quote / lane median).", CAP))
    story.append(table([
        ["Issue", "Size", "Fix"],
        ["Negative weights", f"{q['negative_weight_train']} train, {q['negative_weight_validation']} validation",
         "Absolute value. Magnitudes match normal loads, so these are sign errors."],
        ["Missing weights", f"{q['missing_weight_train']} train, {q['missing_weight_validation']} validation",
         "Equipment median, plus a weight_missing flag."],
        ["Corrupted rates", f"rate per mile from ${q['rate_per_mile_min_max'][0]} to ${q['rate_per_mile_min_max'][1]}; "
         f"{fm['outliers_removed']} rows ({fm['outlier_share'] * 100:.1f}%) removed",
         "An out-of-fold Huber LightGBM predicts each rate without seeing it; rates below 0.5x or above 2x that "
         "expectation are removed from training (figure 3)."],
        ["Noisy, biased quote_signal", "6 of 10 training months, both validation months",
         "Kept: the model measures quote reliability per day and equipment (see Model)."],
        ["Missing market_index", f"{q['missing_market_index_train']} train, {q['missing_market_index_validation']} validation",
         "Not needed: market_index is excluded after validation."],
        ["Lanes unseen in training", f"{q['validation_loads_on_unseen_lanes']:,} validation loads",
         "Lane premiums shrink toward equipment and distance averages; city and coordinates still apply."],
        ["Duplicates", f"{q['duplicate_loads']}", "None found."],
    ], [1.45 * inch, 1.75 * inch, WIDTH - 3.2 * inch]))
    story.append(Spacer(1, 6))
    story.append(figure(FIG / "fig1_quote_accuracy.png", caption="Figure 1. Actual rate divided by quote_signal, by month (label errors excluded)."))
    story.append(figure(FIG / "fig2_market_vs_rate.png", caption="Figure 2. Lane-adjusted rate level against market_index by month."))
    story.append(figure(FIG / "fig3_label_errors.png", WIDTH * 0.92,
                        caption="Figure 3. Rate per mile against distance. Red: rates below 0.5x or above 2x their lane median."))

    # ---------------------------------------------------------------- validation
    story.append(Paragraph("Validation approach and data split", H2))
    story += bullets([
        "<b>Out-of-time split, not a random one.</b> The loads to predict come after the training data, and quote "
        "quality changes month by month, so a random split would put days from the same month in both training and test "
        "and overstate accuracy. The main test trains on January to August and tests on September and October: the same "
        "two-month horizon as the real task, with one exact and one noisy month.",
        "<b>Rolling backtest.</b> The full pipeline is refitted with an expanding window and tested on each of July, "
        "August, September and October.",
        "<b>August regime check.</b> Because November and December match August, I also trained on everything except "
        "half of August and tested on that half, both ways round. This checks the model on the validation regime once "
        "it has seen it, as the final model has.",
        "<b>No leakage.</b> Lane features and stage-1 predictions for training rows are computed out of fold (5 folds), "
        "so no row sees its own price. Quote-reliability features use only inputs, which also exist for validation loads. "
        "Early stopping uses the latest month inside each training window, never the test months.",
        "<b>Metrics.</b> MAE, MAPE and RMSE, on all test loads and on clean ones. Clean excludes test labels below 0.5x or "
        "above 2x the quote-free prediction, because no model can predict a corrupted label.",
    ])

    # ---------------------------------------------------------------- model
    story.append(Paragraph("Model", H2))
    story.append(Paragraph(
        "The target is log(rate per mile). Rates span $57 to $25,533, and the drivers act as multipliers, so logs keep "
        "long and short hauls on one scale. I chose LightGBM because the data is tabular, mixes categories with numbers, "
        "and has interactions a linear model would miss.", BODY))
    story += bullets([
        f"<b>Stage 1, quote-free ({fm['trees']['stage1']} trees):</b> distance, equipment, weight, pickup and delivery city, "
        "coordinates, weekday, and smoothed lane premiums (a lane's average rate per mile, shrunk toward its equipment and "
        "distance-band average, because a lane has only about 12 loads). It is the fallback when quotes are noisy, and it "
        "draws the December chart.",
        f"<b>Stage 2, final ({fm['trees']['stage2']} trees).</b> For each day and equipment type, the spread of "
        "(quote minus stage-1 estimate) shows how reliable quotes are. That spread is turned into a precision weight, "
        f"quote_trust = sigma1<super>2</super> / max(spread<super>2</super>, sigma1<super>2</super>), where sigma1 = {fm['sigma1']:.3f} "
        "is stage 1's typical error. The weight is about 1 when quotes are exact and about 0.02 when they are noisy. "
        "Base = stage 1 + quote_trust x (quote - stage 1), and a second LightGBM corrects what the base still gets "
        "wrong, such as equipment bias.",
        "<b>Guard for unseen regimes.</b> If a day's quote spread is more than 0.03 away from every training day, the "
        f"prediction is blended 50/50 with stage 1. It fires on {m.get('validation_novel_regime_rows', 0):,} of the "
        "12,000 validation loads, because August's regime is in the training data.",
        "<b>Rejected options:</b> market_index (raised the error), month features (November and December do not occur "
        "in training, so trees would treat them like October), and the first stage-2 design, which learned trust "
        "thresholds from only two kinds of days and failed on August.",
    ])

    # ---------------------------------------------------------------- results
    story.append(Paragraph("Results", H2))
    rows = [["Model (holdout: train Jan-Aug, test Sep-Oct)", "MAE all", "MAE clean", "MAPE clean", "Sep MAPE", "Oct MAPE"]]
    for name, e in models.items():
        rows.append([name, f"${e['all_rows']['mae']:.1f}", f"${e['clean_rows']['mae']:.1f}", pct(e['clean_rows']['mape_pct']),
                     pct(e['clean_month_09']['mape_pct']), pct(e['clean_month_10']['mape_pct'])])
    story.append(table(rows, [2.75 * inch] + [(WIDTH - 2.75 * inch) / 5] * 5, bold_last=True))
    story.append(Paragraph(f"Test loads: {h['test_rows']:,}; label errors: {h['label_errors_in_test']}. September has exact "
                           "quotes and October heavily noisy ones.", CAP))
    if bt:
        rows = [["Backtest month", "Regime", "Quote x distance", "Stage 1", "First design", "Final MAPE", "Final MAE"]]
        reg = {"07": "heavy", "08": "moderate (unseen)", "09": "exact", "10": "heavy"}
        for month, res in bt.items():
            key, mod = f"clean_month_{month[-2:]}", res["models"]
            rows.append([month, reg.get(month[-2:], ""), pct(mod["Baseline B: quote_signal x distance"][key]["mape_pct"]),
                         pct(mod["Stage 1: quote-free LightGBM"][key]["mape_pct"]),
                         f"{first.get(month, {}).get('first_version_final_mape_pct', '')}%",
                         pct(mod["Final: two-stage model"][key]["mape_pct"]), f"${mod['Final: two-stage model'][key]['mae']:.1f}"])
        story.append(table(rows, [1.0 * inch, 1.15 * inch] + [(WIDTH - 2.15 * inch) / 5] * 5))
        story.append(Paragraph("Rolling backtest on clean loads: each month is predicted by a model trained only on earlier "
                               "months. In August the guard blends with stage 1 because that regime had not been seen yet.", CAP))
    if aug:
        rows = [["August regime check", "Quote x distance", "Stage 1", "Final", "Final MAE"]]
        for name, r in aug.items():
            rows.append([name, pct(r["quote_x_distance"]["mape_pct"]), pct(r["stage1"]["mape_pct"]),
                         pct(r["final"]["mape_pct"]), f"${r['final']['mae']:.1f}"])
        story.append(table(rows, [1.6 * inch] + [(WIDTH - 1.6 * inch) / 4] * 4))
        story.append(Paragraph("Trained on all data except the tested half of August (clean loads). This is the closest test "
                               "of the November-December regime.", CAP))

    # ---------------------------------------------------------------- december
    story.append(Paragraph("December prediction chart", H2))
    story.append(Paragraph(
        "The chart load (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) has no quote, so it uses stage 1, scaled "
        "by a daily market level: the median gap between Dry Van quotes and stage 1 on each December day in "
        "validation.csv, smoothed with a 7-day rolling median. Dry Van quotes are close to unbiased in every regime "
        f"(table 1). On the holdout this scaling changed Dry Van error from {pct(chart['quote_free']['mape_pct'])} to "
        f"{pct(chart['quote_free_x_daily_level']['mape_pct'])}. The chart shows a weekly cycle (Thursdays highest, "
        "Sundays lowest, matching a weekday effect of about 1.7% in the data) and small market moves around the lane's "
        "training median of about $808.", BODY))
    story.append(figure(Path("scorer_results/candidate_december.png"), WIDTH * 0.95, caption="Figure 4. Produced by the provided score.py."))

    story.append(Paragraph("Limitations and next steps", H2))
    story += bullets([
        "November and December are outside the training months, so holiday effects (Thanksgiving, Christmas) cannot be "
        "learned. The level comes from that day's quotes.",
        "Only one training month (August) has the validation quote regime. The August check is encouraging, but more "
        "such months would make stage 2 more reliable.",
        "If the hidden labels contain corrupted rates like the training data, they will dominate RMSE whatever the model.",
        "With more time: ask the data owner why quote quality changes by month, add prediction intervals with quantile "
        "models, and monitor the quote-spread detector and the guard in production.",
    ])

    doc = SimpleDocTemplate("report/Freight_Rate_Report.pdf", pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.65 * inch, bottomMargin=0.65 * inch, title="Freight Rate Prediction", author="Muneeb Ur Rehman")
    doc.build(story)
    print("Wrote report/Freight_Rate_Report.pdf")


if __name__ == "__main__":
    main()
