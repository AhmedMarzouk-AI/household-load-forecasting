"""Tests for the lag construction and the leak guard.

The point of these tests is that a leak is invisible in review but obvious in a
test: if lag_24 is off by one, or a rolling window reaches past the origin, the
numbers in the README are wrong and nothing else would tell you.
"""

import numpy as np
import pandas as pd

from src.features import assert_no_leakage, build_design


def synthetic_series(n=600):
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(0)
    values = 1.0 + 0.5 * np.sin(np.arange(n) * 2 * np.pi / 24) + 0.05 * rng.standard_normal(n)
    return pd.Series(values, index=idx)


def test_lag_is_measured_from_target_time():
    s = synthetic_series()
    design = build_design(s, horizon=24)
    row = design.iloc[500]
    target_time = design.index[500]
    origin = row["origin"]
    h = int(row["h"])
    assert origin + pd.Timedelta(hours=h) == target_time
    # lag_24 at the target time must be the value 24 hours before it.
    assert np.isclose(row["lag_24"], s.loc[target_time - pd.Timedelta(hours=24)])
    assert np.isclose(row["lag_168"], s.loc[target_time - pd.Timedelta(hours=168)])


def test_rolling_features_are_computed_at_the_origin():
    s = synthetic_series()
    design = build_design(s, horizon=24)
    row = design.iloc[500]
    origin = row["origin"]
    expected = s.loc[origin - pd.Timedelta(hours=23):origin].mean()
    assert np.isclose(row["origin_roll24"], expected)


def test_no_leakage_check_passes():
    s = synthetic_series(2000)
    assert_no_leakage(s.iloc[:800], n_checks=5)


def test_design_has_one_row_per_origin_and_horizon():
    s = synthetic_series()
    design = build_design(s, horizon=24)
    counts = design.groupby("origin").size()
    # No origin can have more than one row per horizon. Early origins are short
    # because the 336-hour lag does not exist yet, and the final origins are
    # short because the target would run past the end of the series.
    assert counts.max() == 24
    assert (counts == 24).mean() > 0.5
