"""Error metrics for the 24-hour-ahead forecast.

MASE is the headline metric because it is scale-free and it has a fixed
reference: a value below 1.0 means the forecast beats the seasonal naive on the
training data, which is the standard from Hyndman & Koehler (2006).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, season: int = 24) -> float:
    """Mean absolute error scaled by the in-sample seasonal naive error."""
    scale = float(np.mean(np.abs(y_train[season:] - y_train[:-season])))
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> dict:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred),
            "mase": mase(y_true, y_pred, y_train)}


def per_horizon(frame: pd.DataFrame, pred_col: str = "y_pred", truth_col: str = "target",
                y_train: np.ndarray | None = None) -> list[dict]:
    """Error broken out by horizon, which is where a day-ahead forecast is honest."""
    rows = []
    for h, grp in frame.groupby("h"):
        row = {"h": int(h), "n": int(len(grp)), "mae": mae(grp[truth_col].to_numpy(),
                                                          grp[pred_col].to_numpy()),
               "rmse": rmse(grp[truth_col].to_numpy(), grp[pred_col].to_numpy())}
        if y_train is not None:
            row["mase"] = mase(grp[truth_col].to_numpy(), grp[pred_col].to_numpy(), y_train)
        rows.append(row)
    return rows


def per_hour_of_day(frame: pd.DataFrame, pred_col: str = "y_pred") -> list[dict]:
    rows = []
    for hour, grp in frame.groupby("hour"):
        rows.append({"hour": int(hour), "n": int(len(grp)),
                     "mae": mae(grp["target"].to_numpy(), grp[pred_col].to_numpy())})
    return rows
