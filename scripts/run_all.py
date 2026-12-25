"""End-to-end run for the household load forecasting project.

Protocol
--------
1. Aggregate the minute-level data to hourly means.
2. Split by time: train on everything before the test window, evaluate on the
   last `--test-days` days. A gap of 336 hours (the longest lag) is removed
   between train and test so no test-period value can reach a training row.
3. Build one origin per day in the test window. Each origin produces a 24-hour
   path, using only data up to that origin.
4. Score every model on the same origins with MAE, RMSE and MASE.

Output: results/metrics.json plus a CSV of per-horizon errors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, to_hourly  # noqa: E402
from src.evaluate import evaluate, per_horizon, per_hour_of_day  # noqa: E402
from src.features import assert_no_leakage, build_design  # noqa: E402
from src.models import all_models  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/household_power_consumption.txt")
    ap.add_argument("--test-days", type=int, default=120)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--skip-leak-check", action="store_true")
    args = ap.parse_args()

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    raw = load_raw(ROOT / args.data)
    hourly, audit = to_hourly(raw)
    print(f"minute rows {audit['minute_rows']:,} -> hourly rows {audit['hourly_rows']:,} "
          f"({audit['hourly_missing_share']:.2%} hours missing before filling)")

    # The series used for modelling: filled short gaps, then a complete hourly index.
    series = hourly["kw_filled"].astype(float)
    series = series.asfreq("1h")
    series = series[series.index >= series.first_valid_index()]
    series = series[series.index <= series.last_valid_index()]
    print(f"series {series.index.min()} .. {series.index.max()} ({len(series):,} hours)")

    if not args.skip_leak_check:
        t0 = time.time()
        assert_no_leakage(series.iloc[:2000], n_checks=10)
        print(f"leakage check passed in {time.time() - t0:.1f}s")

    design = build_design(series, horizon=args.horizon)
    print(f"design {design.shape}, features {len(design.columns)}")

    # Time split with a gap of the longest lag.
    last_origin = series.index.max() - pd.Timedelta(hours=args.horizon)
    test_start = last_origin - pd.Timedelta(days=args.test_days)
    gap_start = test_start - pd.Timedelta(hours=336)
    train = design[design.index < gap_start]
    test = design[(design.index >= test_start)]
    # One origin per day, at 00:00 local time, so each origin is a fresh day-ahead forecast.
    test = test[test["origin"].dt.hour == 0]
    print(f"train rows {len(train):,} (to {train.index.max()}), "
          f"test rows {len(test):,} from {test.index.min()} "
          f"({test['origin'].nunique()} origins)")

    y_train = train["target"].to_numpy()
    y_test = test["target"].to_numpy()
    results = {
        "data_audit": audit,
        "split": {"train_end": str(train.index.max()), "test_start": str(test.index.min()),
                  "test_end": str(test.index.max()), "origins": int(test["origin"].nunique()),
                  "gap_hours": 336, "horizon": args.horizon,
                  "train_rows": int(len(train)), "test_rows": int(len(test))},
        "models": {},
    }

    preds = {}
    for model in all_models():
        t0 = time.time()
        model.fit(train, y_train)
        p = model.predict(test)
        preds[model.name] = p
        fit_s = time.time() - t0
        m = evaluate(y_test, p, y_train)
        frame = test.copy()
        frame["y_pred"] = p
        results["models"][model.name] = {
            **m, "fit_seconds": round(fit_s, 1),
            "per_horizon": per_horizon(frame, y_train=y_train),
            "per_hour_of_day": per_hour_of_day(frame),
        }
        print(f"{model.name:22s} MAE {m['mae']:.4f} kW  RMSE {m['rmse']:.4f}  "
              f"MASE {m['mase']:.4f}  ({fit_s:.1f}s)")

    # Skill against the seasonal naive, weighted by the number of rows per horizon.
    def total_abs_error(model_rows: dict) -> float:
        return sum(r["mae"] * r["n"] for r in model_rows["per_horizon"])

    base_err = total_abs_error(results["models"]["seasonal_naive_24h"])
    for name, rows in results["models"].items():
        rows["skill_vs_seasonal_naive"] = float(1.0 - total_abs_error(rows) / base_err)

    # Save predictions for the plot and for anyone who wants to recompute.
    out = test[["target", "h", "hour", "origin"]].copy()
    for name, p in preds.items():
        out[name] = p
    out.to_csv(ROOT / "results" / "predictions.csv", index_label="timestamp")

    with open(ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {ROOT / args.out}")

    print("\nper-horizon MAE (kW)")
    header = "h    " + "".join(f"{n[:12]:>14s}" for n in preds)
    print(header)
    for i in range(args.horizon):
        line = f"{i + 1:<4d}"
        for name in preds:
            line += f"{results['models'][name]['per_horizon'][i]['mae']:>14.3f}"
        print(line)


if __name__ == "__main__":
    main()
