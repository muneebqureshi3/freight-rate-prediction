"""Freight rate prediction: data cleaning, lane features and a two-stage LightGBM model.

Stage 1, the quote-free model, predicts log(rate per mile) from the lane, distance, equipment,
weight and weekday. It never sees quote_signal or market_index. It draws the December chart
(which has no quote) and is the reference point for stage 2.

Stage 2, the final model. quote_signal is almost exact in some months (within about 1%) and noisy
and equipment-biased in others. For every day and equipment type we measure how spread out the
quotes are around the stage-1 reference and turn that into a precision weight, quote_trust:
near 1 when quotes are exact, near 0 when they are noisy. The base prediction is
stage 1 + quote_trust x (quote - stage 1), and a second LightGBM learns the remaining correction.
A guard blends with stage 1 when a day's quote noise level is unlike anything seen in training.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

SEED = 7
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
DIST_BANDS = [0, 150, 300, 600, 1200, 4000]
# A label below half or above double the robust expectation is treated as a data-entry error.
OUTLIER_LOW, OUTLIER_HIGH = 0.5, 2.0
MIN_GROUP = 8          # fewest quotes needed to measure a day's quote noise
NOVEL_GAP = 0.03       # a day's quote spread this far from every training day counts as an unseen regime
LGB_PARAMS = dict(num_leaves=63, min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, deterministic=True,
                  force_col_wise=True)

BASE_FEATURES = ["distance", "log_dist", "equipment", "weight", "weight_missing", "pickup", "delivery",
                 "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dow"]
LANE_FEATURES = ["te_lane_eq", "te_lane", "te_pick", "te_drop", "te_prior"]
QUOTE_FEATURES = ["quote_signal", "exp1", "gap", "quote_trust", "eq_gap_med", "eq_gap_iqr", "day_gap_iqr",
                  "dv_gap_med"]
STAGE1_FEATURES = BASE_FEATURES + LANE_FEATURES
STAGE2_FEATURES = STAGE1_FEATURES + QUOTE_FEATURES


def load(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def _iqr(s: pd.Series) -> float:
    return s.quantile(0.75) - s.quantile(0.25)


# --------------------------------------------------------------------------- cleaning
class Cleaner:
    """Fixes the data-quality issues found in exploration.

    - weight: about 0.6% of rows are negative. Their magnitudes match normal loads, so they are
      sign errors and we take the absolute value. Missing weights get the equipment median plus
      a weight_missing flag.
    - city coordinates are looked up per city, so rows without coordinates (the December chart) work.
    - pickup, delivery and equipment become fixed categories, identical for training and prediction.
    Lookup values are learned on training data only.
    """

    def fit(self, train: pd.DataFrame, other_inputs=()) -> "Cleaner":
        self.weight_median = train["weight"].abs().groupby(train["equipment"]).median().to_dict()
        coords = {}
        for frame in (train, *other_inputs):
            for end in ("pickup", "delivery"):
                cols = frame[[end, f"{end}_lat", f"{end}_lon"]].drop_duplicates(end)
                for city, lat, lon in cols.itertuples(index=False):
                    coords.setdefault(city, (lat, lon))
        self.coords = coords
        self.cities = sorted(coords)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        for end in ("pickup", "delivery"):
            if f"{end}_lat" not in d:
                d[f"{end}_lat"] = d[end].map(lambda c: self.coords.get(c, (np.nan, np.nan))[0])
                d[f"{end}_lon"] = d[end].map(lambda c: self.coords.get(c, (np.nan, np.nan))[1])
        d["weight_missing"] = d["weight"].isna().astype(int)
        d["weight"] = d["weight"].abs().fillna(d["equipment"].map(self.weight_median))
        d["dow"] = d["date"].dt.day_of_week
        d["log_dist"] = np.log(d["distance"])
        d["equip_s"] = d["equipment"].astype(str)
        d["pick_s"] = d["pickup"].astype(str)
        d["drop_s"] = d["delivery"].astype(str)
        d["band"] = pd.cut(d["distance"], DIST_BANDS).astype(str)
        d["pickup"] = pd.Categorical(d["pick_s"], categories=self.cities)
        d["delivery"] = pd.Categorical(d["drop_s"], categories=self.cities)
        d["equipment"] = pd.Categorical(d["equip_s"], categories=EQUIPMENT)
        if "posted_rate" in d:
            d["y"] = np.log(d["posted_rate"] / d["distance"])  # target: log rate per mile
        return d


# --------------------------------------------------------------------------- lane memory
class LaneEncoder:
    """Smoothed average log rate-per-mile of a lane, as a premium over the equipment x distance-band average.

    With about 12 loads per lane, raw lane averages are noisy, so each one is shrunk toward the
    prior: (sum + k * prior) / (count + k). Lanes never seen in training get a premium of 0.
    """

    KEYS = {"te_lane_eq": ["pick_s", "drop_s", "equip_s"], "te_lane": ["pick_s", "drop_s"],
            "te_pick": ["pick_s", "equip_s"], "te_drop": ["drop_s", "equip_s"]}

    def __init__(self, k: float = 8):
        self.k = k

    def fit(self, d: pd.DataFrame) -> "LaneEncoder":
        self.global_mean = d["y"].mean()
        self.prior = d.groupby(["equip_s", "band"])["y"].mean()
        self.tables = {name: d.groupby(keys)["y"].agg(["sum", "count"]) for name, keys in self.KEYS.items()}
        return self

    def transform(self, d: pd.DataFrame) -> pd.DataFrame:
        prior = self.prior.reindex(pd.MultiIndex.from_arrays([d["equip_s"], d["band"]]))
        prior = prior.fillna(self.global_mean).to_numpy()
        out = pd.DataFrame(index=d.index)
        for name, keys in self.KEYS.items():
            table = self.tables[name]
            idx = pd.MultiIndex.from_frame(d[keys])
            total = table["sum"].reindex(idx).fillna(0).to_numpy()
            count = table["count"].reindex(idx).fillna(0).to_numpy()
            out[name] = (total + self.k * prior) / (count + self.k) - prior
        out["te_prior"] = prior
        return out[LANE_FEATURES]


def oof_lane_features(d: pd.DataFrame, k: float) -> np.ndarray:
    """Lane features for training rows, computed out-of-fold so a row never sees its own price."""
    out = np.zeros((len(d), len(LANE_FEATURES)))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(d):
        out[b] = LaneEncoder(k).fit(d.iloc[a]).transform(d.iloc[b]).to_numpy()
    return out


# --------------------------------------------------------------------------- LightGBM helpers
def train_lgb(X, y, lr, objective="regression", rounds=None, X_val=None, y_val=None, **extra):
    params = dict(LGB_PARAMS, objective=objective, learning_rate=lr, **extra)
    if rounds is None:
        return lgb.train(params, lgb.Dataset(X, y), 10000, valid_sets=[lgb.Dataset(X_val, y_val)],
                         callbacks=[lgb.early_stopping(200, verbose=False)])
    return lgb.train(params, lgb.Dataset(X, y), rounds)


def pick_rounds(d, features, target, lr, objective="regression", **extra) -> int:
    """Number of trees: early stopping on the most recent month of the training window, +10% for the refit."""
    month = d["date"].dt.to_period("M")
    val = month == month.max()
    booster = train_lgb(d.loc[~val, features], d.loc[~val, target], lr, objective,
                        X_val=d.loc[val, features], y_val=d.loc[val, target], **extra)
    return max(50, int(booster.best_iteration * 1.1))


def oof_predict(d, features, target, lr, rounds, objective="regression", **extra) -> np.ndarray:
    out = np.zeros(len(d))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(d):
        booster = train_lgb(d.iloc[a][features], d.iloc[a][target], lr, objective, rounds, **extra)
        out[b] = booster.predict(d.iloc[b][features])
    return out


# --------------------------------------------------------------------------- quote features
def add_quote_features(d: pd.DataFrame, sigma1: float) -> pd.DataFrame:
    """Quote features and the precision-weighted base. Needs d['exp1'] (stage-1 log rate per mile).

    gap = log(quote) - stage-1 expectation. Within one day and equipment type, the spread of the gap
    comes from two sources: stage-1 error (sigma1) and quote noise. When the spread is no larger
    than sigma1, the quotes are exact and fully trusted. The noisier they are, the less weight they get:
    quote_trust = sigma1^2 / max(spread^2, sigma1^2).
    """
    d = d.copy()
    d["log_qs"] = np.log(d["quote_signal"].where(d["quote_signal"] > 0))
    d["gap"] = d["log_qs"] - d["exp1"]
    by_eq = d.groupby(["date", "equip_s"])["gap"]
    by_day = d.groupby("date")["gap"]
    d["eq_gap_med"] = by_eq.transform("median")
    d["eq_gap_iqr"] = by_eq.transform(_iqr).where(by_eq.transform("count") >= MIN_GROUP)
    d["day_gap_iqr"] = by_day.transform(_iqr).where(by_day.transform("count") >= MIN_GROUP)
    d["dv_gap_med"] = d["date"].map(d[d["equip_s"] == "Dry Van"].groupby("date")["gap"].median())
    spread = d["eq_gap_iqr"].fillna(d["day_gap_iqr"]) / 1.349  # IQR -> standard deviation
    trust = sigma1 ** 2 / np.maximum(spread ** 2, sigma1 ** 2)
    d["quote_trust"] = trust.where(spread.notna() & d["gap"].notna(), 0.0).clip(0, 1)
    d["base"] = d["exp1"] + d["quote_trust"] * d["gap"].fillna(0)
    return d


# --------------------------------------------------------------------------- the model
class FreightRateModel:
    def __init__(self, lane_smoothing: float = 8, lr_stage1: float = 0.03, lr_stage2: float = 0.05):
        self.k, self.lr1, self.lr2 = lane_smoothing, lr_stage1, lr_stage2

    def fit(self, train: pd.DataFrame, other_inputs=()) -> "FreightRateModel":
        self.cleaner = Cleaner().fit(train, other_inputs)
        d = self.cleaner.transform(train)

        # 1) Flag label errors with a robust (Huber) quote-free model, out-of-fold.
        r0 = pick_rounds(d, BASE_FEATURES, "y", 0.05, "huber", alpha=0.1)
        expected = oof_predict(d, BASE_FEATURES, "y", 0.05, r0, "huber", alpha=0.1)
        ratio = np.exp(d["y"] - expected)
        outlier = (ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)
        d = d.loc[~outlier].reset_index(drop=True)

        # 2) Lane memory: fitted on clean rows; training rows get out-of-fold values.
        self.lanes = LaneEncoder(self.k).fit(d)
        d[LANE_FEATURES] = oof_lane_features(d, self.k)

        # 3) Stage 1, the quote-free model. Out-of-fold predictions feed stage 2 without leakage.
        r1 = pick_rounds(d, STAGE1_FEATURES, "y", self.lr1)
        self.stage1 = train_lgb(d[STAGE1_FEATURES], d["y"], self.lr1, rounds=r1)
        d["exp1"] = oof_predict(d, STAGE1_FEATURES, "y", self.lr1, r1)
        resid = d["y"] - d["exp1"]
        self.sigma1 = float(1.4826 * np.median(np.abs(resid - resid.median())))  # robust stage-1 error

        # 4) Stage 2: precision-weighted base, then LightGBM on what the base still gets wrong.
        d = add_quote_features(d, self.sigma1)
        d["r2"] = d["y"] - d["base"]
        r2 = pick_rounds(d, STAGE2_FEATURES, "r2", self.lr2)
        self.stage2 = train_lgb(d[STAGE2_FEATURES], d["r2"], self.lr2, rounds=r2)
        self.train_day_spread = np.sort(d["day_gap_iqr"].dropna().unique())

        self.info = dict(train_rows=len(train), outliers_removed=int(outlier.sum()),
                         outlier_share=round(float(outlier.mean()), 4), sigma1=round(self.sigma1, 4),
                         trees=dict(outlier_model=r0, stage1=r1, stage2=r2))
        return self

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = self.cleaner.transform(df)
        d[LANE_FEATURES] = self.lanes.transform(d).to_numpy()
        d["exp1"] = self.stage1.predict(d[STAGE1_FEATURES])
        return d

    def _with_quotes(self, df: pd.DataFrame) -> pd.DataFrame:
        d = add_quote_features(self._prepare(df), self.sigma1)
        spread = d["day_gap_iqr"].to_numpy()
        pos = np.clip(np.searchsorted(self.train_day_spread, spread), 1, len(self.train_day_spread) - 1)
        nearest = np.minimum(np.abs(spread - self.train_day_spread[pos - 1]), np.abs(spread - self.train_day_spread[pos]))
        d["novel_regime"] = np.nan_to_num(nearest, nan=0.0) > NOVEL_GAP
        return d

    def predict_quote_free(self, df: pd.DataFrame) -> np.ndarray:
        d = self._prepare(df)
        return (np.exp(d["exp1"]) * d["distance"]).to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Final predictions for loads with a quote_signal."""
        d = self._with_quotes(df)
        log_rpm = d["base"] + self.stage2.predict(d[STAGE2_FEATURES])
        # Guard: on days whose quote noise level was never seen in training, blend 50/50 with stage 1.
        log_rpm = np.where(d["novel_regime"], 0.5 * log_rpm + 0.5 * d["exp1"], log_rpm)
        self.last_novel_rows = int(d["novel_regime"].sum())
        return (np.exp(log_rpm) * d["distance"]).to_numpy()

    def quote_noise_by_day(self, df: pd.DataFrame) -> pd.DataFrame:
        """Diagnostic per day: quote spread around stage 1, average trust, and whether the regime is new."""
        d = self._with_quotes(df)
        return d.groupby("date").agg(loads=("gap", "size"), quote_spread_iqr=("day_gap_iqr", "first"),
                                     mean_quote_trust=("quote_trust", "mean"), novel_regime=("novel_regime", "first"))

    def daily_level(self, inputs: pd.DataFrame, equipment: str = "Dry Van", window: int = 7) -> pd.Series:
        """Daily market level read from quotes, relative to the stage-1 expectation.

        Uses one equipment type (Dry Van quotes are close to unbiased in every month) and a centred
        rolling median, so a single noisy day cannot swing the level.
        """
        d = self._with_quotes(inputs)
        level = d[d["equip_s"] == equipment].groupby("date")["gap"].median().sort_index()
        return level.rolling(window, center=True, min_periods=1).median()

    def predict_chart(self, chart: pd.DataFrame, reference_inputs: pd.DataFrame | None = None) -> np.ndarray:
        """December chart: stage-1 rate for the fixed load, scaled by the daily market level if available."""
        base = self.predict_quote_free(chart)
        if reference_inputs is None:
            return base
        level = self.daily_level(reference_inputs, equipment=str(chart["equipment"].iloc[0]))
        shift = chart["date"].map(level).fillna(0.0).to_numpy()
        return base * np.exp(shift)
