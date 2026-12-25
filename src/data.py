"""Load the UCI household electric power data and turn it into an hourly series.

Source: Individual household electric power consumption, UCI Machine Learning
Repository, dataset id 235. One house in Sceaux (France), minute resolution,
16/12/2006 to 26/11/2010. 2,075,259 rows, 9 columns, '?' for missing.

The raw file is minute-level and has gaps (sensor dropouts of a few minutes up
to a few hours). The modelling unit here is the mean kilowatt draw per hour,
because the target application is day-ahead planning, not second-level control.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = {
    "Global_active_power": "kw",
    "Global_reactive_power": "kvar",
    "Voltage": "volt",
    "Global_intensity": "amp",
    "Sub_metering_1": "sub1_wh",
    "Sub_metering_2": "sub2_wh",
    "Sub_metering_3": "sub3_wh",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the semicolon-separated text file with '?' as missing."""
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("timestamp").sort_index()
    for raw, short in RAW_COLUMNS.items():
        df = df.rename(columns={raw: short})
    return df


def to_hourly(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate minute data to hourly means and report the gaps.

    The sub-metering columns are watt-hours per minute, so summing them over the
    hour gives Wh; multiplying by 1000/60 converts to the same kW scale as the
    main meter. This is the standard correction for this dataset and it is the
    reason the submetering total does not equal the main meter exactly (the
    remainder is unmetered load).
    """
    audit = {
        "minute_rows": int(len(df)),
        "minute_missing_kw": int(df["kw"].isna().sum()),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
    }
    hourly = pd.DataFrame({
        "kw": df["kw"].resample("1h").mean(),
        "kvar": df["kvar"].resample("1h").mean(),
        "volt": df["volt"].resample("1h").mean(),
        "amp": df["amp"].resample("1h").mean(),
        "sub1_kw": df["sub1_wh"].resample("1h").sum() * 1000 / 60 / 1000,
        "sub2_kw": df["sub2_wh"].resample("1h").sum() * 1000 / 60 / 1000,
        "sub3_kw": df["sub3_wh"].resample("1h").sum() * 1000 / 60 / 1000,
        "n_minutes": df["kw"].resample("1h").count(),
    })
    # An hour built from very few minutes is not a reliable mean.
    hourly.loc[hourly["n_minutes"] < 30, "kw"] = np.nan
    audit["hourly_rows"] = int(len(hourly))
    audit["hourly_missing_kw"] = int(hourly["kw"].isna().sum())
    audit["hourly_missing_share"] = float(hourly["kw"].isna().mean())

    # Fill short gaps by linear interpolation in time; long gaps stay NaN and are
    # excluded from evaluation rather than invented.
    hourly["kw_filled"] = hourly["kw"].interpolate(method="time", limit=6)
    audit["still_missing_after_fill"] = int(hourly["kw_filled"].isna().sum())
    return hourly, audit


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features known at forecast time (no look-ahead)."""
    idx = df.index
    df = df.copy()
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    # A smooth within-day position, so a linear model can follow the daily shape.
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    return df
