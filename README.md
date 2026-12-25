# Day-ahead hourly load forecasting on a real house

Forecasting the next 24 hours of electricity demand for a single house, from
four years of minute-level meter data, with the seasonal naive baseline treated
as the opponent rather than a formality.

**Headline:** gradient boosting gets **MAE 0.421 kW** and **MASE 0.947** over 98
day-ahead origins, against **0.492 kW / MASE 1.107** for the same-hour-yesterday
baseline. That is a **14.4% reduction in absolute error**. The honest part: at
horizon 24 the learned model is *worse* than the naive baseline, and I report
that in the table rather than hiding it.

| Model | MAE (kW) | RMSE (kW) | MASE | Skill vs seasonal naive |
|---|---|---|---|---|
| Seasonal naive, same hour yesterday | 0.4915 | 0.7740 | 1.107 | 0.0% (reference) |
| Seasonal naive, same hour last week | 0.5686 | 0.8429 | 1.281 | -15.7% |
| Daily profile (mean by hour x weekday) | 0.5317 | 0.7111 | 1.197 | -8.2% |
| Ridge on lag + calendar features | 0.4492 | 0.6251 | 1.012 | +8.6% |
| Gradient boosting (HGB) | **0.4206** | **0.6015** | **0.947** | **+14.4%** |

MASE below 1.0 means the forecast beats the seasonal naive on the training
series (Hyndman & Koehler 2006 scaling), which is the only scale-free statement
that survives across houses and countries.

## The problem

A day-ahead load forecast for one household. Not a grid-scale aggregate where
millions of meters average out the noise, but a single building whose draw
depends on when somebody turns on the oven. The intended use is planning
(e.g. deciding when to pre-heat or shift a load), so the forecast is issued once
per day for the following 24 hours and scored on all 24 points.

## The data

UCI Machine Learning Repository, dataset 235, "Individual household electric
power consumption":
<https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>

One house in Sceaux, France, minute resolution, 16/12/2006 to 26/11/2010.
**2,075,259 minute rows** aggregated to **34,589 hourly rows**, of which **1.25%
of hours are missing** (sensor dropouts). Hours built from fewer than 30 minutes
of data are treated as missing rather than averaged from a stub. Gaps of up to 6
hours are filled by time interpolation; anything longer stays missing and is
excluded from evaluation instead of invented.

`scripts/download_data.py` fetches it; the 133 MB text file is not vendored.

## What I did

* **Hourly aggregation** of `Global_active_power` (mean kW per hour).
* **A leak-free design matrix** (`src/features.py`). For a target time `t0+h`,
  every lag is measured from the target (24h, 48h, 72h, 168h, 336h back) and
  every rolling statistic (24h mean, 168h mean, 24h std, 24h max) is taken over
  a window ending at the origin `t0`, never after it. Calendar features belong to
  the target time, which is legitimate because a calendar is known in advance.
* **A test for the claim**, not just the claim: `assert_no_leakage` rebuilds
  sampled rows from a series truncated just after their target time and asserts
  every feature is unchanged. It runs on every execution of the pipeline and
  takes 2.8 s.
* **A time split with a 336-hour gap** between train and test, the length of the
  longest lag, so no test value can reach a training row through a lag.
* **One origin per day** at midnight across the last 120 days: 98 origins,
  2,179 scored points.
* **Four baselines plus two models**, all given the same information.

## Where it fails

* **The advantage disappears at the end of the horizon.** The model beats
  seasonal naive at 22 of the 24 horizons, and loses at horizons 21 and 24. At
  h=24 the naive forecast (MAE 0.281) is better than the model (0.290). The
  model's edge is concentrated in the near hours, where the most recent
  observations are informative; a day out, yesterday's same hour is as good a
  guess as anything the model has learned.
* **Error grows with horizon.** MAE rises from 0.205 kW at h=1 to 0.290 kW at
  h=24, a 41% increase, and that is the honest shape of a day-ahead forecast.
* **Evening peak hours are the worst.** MAE by hour of day peaks at 19:00-21:00
  (0.619, 0.633, 0.636 kW), where household behaviour is least predictable. The
  model is best in the quiet early-morning hours.
* **MASE 0.947 is a modest win.** A 5% improvement over the seasonal naive
  reference is real and reproducible, but it is not a transformation, and anyone
  claiming otherwise has not measured it on a single household.
* **One house, one country, no weather.** No temperature, no holidays, no
  occupancy. Weather is the single biggest missing input for load forecasting and
  this dataset has none.
* **The sub-metering columns are unused.** `sub1_kw`, `sub2_kw`, `sub3_kw` are
  computed in `src/data.py` and could explain *why* load changes (water heater vs
  lighting), but they are only available at prediction time for the past, so they
  add features without adding foresight. I left them out rather than add
  correlated noise.

## Decisions, and how I would defend them

* **Why MASE and not MAPE.** MAPE divides by the target, and this series has
  hours near zero (0.05 kW at 4am), which makes MAPE explode and rewards the
  wrong model. MASE scales by the naive error instead and has a fixed meaning.
* **Why seasonal naive is the baseline.** It is the strongest simple model on a
  series with a hard daily cycle, and on this house it beats a weekly naive, a
  daily profile, and the learned model at h=24. A baseline you can lose to is
  the only useful kind.
* **Why a 336-hour gap.** The longest lag is 336 hours. Without the gap, the
  first test origins would use training-period values as lags and the score would
  be inflated by a leak that is invisible in the code.
* **Why a single pooled model with `h` as a feature** instead of 24 models or a
  recursive rollout. Recursive rollouts feed their own predictions back in and
  accumulate error with no way to attribute it; 24 separate models fit 24 sets of
  parameters from the same data. One model with the horizon as a feature shares
  strength across horizons and lets the per-horizon error curve be read straight
  off the results.
* **Why ridge is in the table.** It costs 0.9 s and gets 60% of the boosting
  gain. If a linear model on 20 engineered features is close, the engineering is
  doing the work, not the trees.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_all.py            # ~2 minutes on one CPU core
```

The full run, including the leakage check and all five models, takes about
**2 minutes** on 1 vCPU / 2 GB. Gradient boosting is 23.6 s of that; everything
else is under 2 s each.

Outputs: `results/metrics.json` (all metrics, per-horizon and per-hour error
tables, skill scores) and `results/predictions.csv` (every scored point, with
each model's prediction, so any number here can be recomputed).

## Layout

```
src/data.py       minute -> hourly aggregation, gap handling
src/features.py   leak-free design matrix, and the test that proves it
src/models.py     two naive baselines, a daily profile, ridge, gradient boosting
src/evaluate.py   MAE, RMSE, MASE, per-horizon and per-hour breakdowns
scripts/run_all.py  the whole experiment
```

## Data licence

Public dataset redistributed by UCI; check the UCI page for its terms. No data
is vendored here.
