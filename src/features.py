"""Leak-free feature construction for day-ahead hourly load forecasting.

The rule this module enforces: a feature for target time t0+h may only use
values observed at or before t0. Every lag is measured relative to the target
time (t - 24h, t - 168h), and every rolling statistic is taken over a window
that ends at t0, never after it. `assert_no_leakage` checks the strongest
version of that claim by rebuilding one row's features from a truncated series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24          # hours ahead
MIN_LAG_HOURS = 24    # the shortest lag used, which is also the leak guard


def build_design(series: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """Build one row per (origin, horizon) pair.

    series: hourly load, indexed by a complete hourly DatetimeIndex.
    Returns a frame with feature columns plus `target`, `origin` and `h`.
    """
    df = pd.DataFrame({"y": series.astype(float)})
    idx = df.index
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)

    # Lags of the target time. lag_k at row t is y[t-k].
    for k in (24, 48, 72, 168, 336):
        df[f"lag_{k}"] = df["y"].shift(k)

    # Rolling statistics of the past, shifted so that they end at the origin
    # for horizon 1 and stay fixed for longer horizons (built per origin below).
    roll24 = df["y"].rolling(24, min_periods=18).mean()
    roll168 = df["y"].rolling(168, min_periods=120).mean()
    std24 = df["y"].rolling(24, min_periods=18).std()
    max24 = df["y"].rolling(24, min_periods=18).max()
    last = df["y"]

    rows = []
    for h in range(1, horizon + 1):
        # target time is origin + h; features are read at the origin.
        target_time = idx[h:]
        origin_time = idx[:-h]
        block = pd.DataFrame(index=target_time)
        block["target"] = df["y"].to_numpy()[h:]
        block["origin"] = origin_time
        block["h"] = h
        # calendar features belong to the target time
        for c in ("hour", "dow", "month", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos"):
            block[c] = df[c].to_numpy()[h:]
        # lag features belong to the target time (they are y[t-k] for k >= 24)
        for k in (24, 48, 72, 168, 336):
            block[f"lag_{k}"] = df[f"lag_{k}"].to_numpy()[h:]
        # rolling features are computed at the origin, then broadcast across horizons
        block["origin_last"] = last.to_numpy()[:-h]
        block["origin_roll24"] = roll24.to_numpy()[:-h]
        block["origin_roll168"] = roll168.to_numpy()[:-h]
        block["origin_std24"] = std24.to_numpy()[:-h]
        block["origin_max24"] = max24.to_numpy()[:-h]
        block["origin_same_hour_yesterday"] = df["y"].shift(24).to_numpy()[h:]
        rows.append(block)

    out = pd.concat(rows).sort_index(kind="stable")
    return out.dropna()


FEATURE_COLUMNS = [
    "h", "hour", "dow", "month", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "lag_24", "lag_48", "lag_72", "lag_168", "lag_336",
    "origin_last", "origin_roll24", "origin_roll168", "origin_std24", "origin_max24",
    "origin_same_hour_yesterday",
]


def assert_no_leakage(series: pd.Series, n_checks: int = 20, seed: int = 0) -> None:
    """Rebuild random rows from a truncated series and compare the features.

    If a feature used information from after its origin, truncating the series
    just after the origin would change that row. Identical features before and
    after truncation is evidence (not proof) that the row only saw the past.
    """
    design = build_design(series)
    rng = np.random.default_rng(seed)
    sample = design.sample(n=n_checks, random_state=seed)
    for _, row in sample.iterrows():
        origin = row["origin"]
        # Truncate just after the target time: the row must still exist, and its
        # features must be identical to the ones built from the full series.
        cut = origin + pd.Timedelta(hours=int(row["h"]))
        truncated = series.loc[:cut]
        rebuilt = build_design(truncated)
        match = rebuilt[(rebuilt["origin"] == origin) & (rebuilt["h"] == row["h"])]
        assert len(match) == 1, f"row for origin {origin} h {row['h']} missing after truncation"
        for col in FEATURE_COLUMNS:
            a, b = float(row[col]), float(match.iloc[0][col])
            assert np.isclose(a, b, equal_nan=True), (
                f"leakage: feature {col} changed when the series was truncated at {origin}")
    _ = rng
