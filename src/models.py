"""Forecasters: two naive baselines, a linear model and gradient boosting.

All four produce a 24-hour-ahead path from one origin, and all four are given
exactly the same information: the series up to the origin, plus the calendar of
the target day. The baselines are not strawmen. On a strongly seasonal series
like household load, seasonal naive is hard to beat and it is the number a
forecaster has to justify beating.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS


class SeasonalNaive:
    """y_hat(t0 + h) = y(t0 + h - 24): the same hour yesterday."""

    name = "seasonal_naive_24h"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SeasonalNaive":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_24"].to_numpy()


class WeeklyNaive:
    """y_hat(t0 + h) = y(t0 + h - 168): the same hour on the same weekday last week."""

    name = "seasonal_naive_168h"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "WeeklyNaive":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_168"].to_numpy()


class DailyProfile:
    """Mean load for this (hour of day, weekday) over the training window."""

    name = "daily_profile"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DailyProfile":
        self.table = (pd.DataFrame({"hour": X["hour"], "dow": X["dow"], "y": y})
                      .groupby(["hour", "dow"])["y"].mean())
        self.fallback = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([X["hour"], X["dow"]])
        return self.table.reindex(keys).fillna(self.fallback).to_numpy()


class RidgeForecaster:
    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RidgeForecaster":
        self.model.fit(X[FEATURE_COLUMNS], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[FEATURE_COLUMNS])


class GBMForecaster:
    name = "hgb"

    def __init__(self, max_iter: int = 250, learning_rate: float = 0.05, max_leaf_nodes: int = 31):
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "GBMForecaster":
        self.model.fit(X[FEATURE_COLUMNS], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[FEATURE_COLUMNS])


def all_models() -> list:
    return [SeasonalNaive(), WeeklyNaive(), DailyProfile(), RidgeForecaster(), GBMForecaster()]
