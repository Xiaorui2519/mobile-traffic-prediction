# Mobile Internet Activity Forecasting

Forecasting the next hour of internet activity in a Milan geographic
grid square using historical activity and hour-of-day information.

The selected linear regression model achieved a test MAE of **5.046**,
a **33.9% reduction** relative to a persistence baseline over 216 held-out
hourly forecasts.

## Forecasting task

At each hour's start, predict the total internet activity over the next
hour using observations available at that time.

For example, at 09:00, predict activity during 09:00–10:00.

This is a sequence of one-hour-ahead forecasts, rather than a forecast
of the entire test period made at once. Model coefficients remain fixed
within each validation or test period.

## Data

Source: [Telecom Italia dataset on Harvard Dataverse](https://doi.org/10.7910/DVN/EGZHFV).

Scope:
- Milan grid square 1.
- 1–30 November 2013.
- Ten-minute records aggregated across country codes, then into hours.
- 4,320 ten-minute intervals and 720 hourly observations.

Activity is expressed in relative units, not GB or user counts.
A grid square represents a geographic area, not an individual base station.

Processing includes duplicate-key checks, timezone conversion to
Europe/Rome, time-grid alignment and missing-value checks.
All-missing groups remain missing; an hourly total requires six valid
ten-minute activity values. No missing activity values were filled with zero.

## Models and validation

Predictors:
- `lag_1`: previous hour's activity.
- `lag_2`: activity two hours earlier.
- `lag_24`: activity 24 hours earlier.
- `hour`: target hour of day.

Compared methods:
- Persistence baseline.
- Daily seasonal baseline.
- Linear regression using historical activity.
- Linear regression with hour indicators.
- Decision tree with maximum depth 3 and at least 8 samples per leaf.

Hour was encoded as 23 indicators for regression, with midnight as
the reference category.

| Fold | Training target dates | Validation target dates |
|---|---|---|
| 1 | 2–7 November | 8–14 November |
| 2 | 2–14 November | 15–21 November |

The first day supplies historical context for lagged predictors.

| Model | Fold 1 MAE | Fold 2 MAE | Combined MAE |
|---|---:|---:|---:|
| Linear regression + hour | 6.160 | 5.247 | 5.704 |
| Decision tree | 7.099 | 6.093 | 6.596 |
| Linear regression | 7.037 | 6.202 | 6.619 |
| Persistence | 7.839 | 7.345 | 7.592 |
| Daily seasonal | 10.061 | 7.797 | 8.929 |

The regression with hour indicators was selected before final testing.

## Held-out test results

The selected model was refitted on target hours from 2–21 November
and evaluated on 22–30 November.

| Method | MAE | Evaluated hours |
|---|---:|---:|
| Linear regression + hour | 5.046 | 216 |
| Persistence | 7.637 | 216 |
| Daily seasonal | 8.223 | 216 |

The model outperformed persistence on all nine test days and the daily
seasonal baseline on seven of nine days.

![Actual and predicted test activity](outputs/final_test/test_forecasts.png)

## Reproduce the results

The scripts were run using Python 3.13.15 on Windows.
Dependencies are recorded in `requirements.txt`.

Create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the 30 Milan daily files for November 2013 from the source above.
Place the uncompressed files in `data/raw/`, using filenames such as:

```text
sms-call-internet-mi-2013-11-01.txt
```

Run from the project root:

```powershell
.\.venv\Scripts\python.exe preprocess.py
.\.venv\Scripts\python.exe backtest.py
.\.venv\Scripts\python.exe evaluate.py
```

Backtest and test metrics and predictions are written to
`outputs/reproduced/`. The exploratory notebook contains plots and
additional error analysis.

The backtesting and final evaluation scripts reproduced the notebook
metrics in a fresh virtual environment installed from requirements.txt
on the same Windows machine, using the processed hourly CSV.

## Project files

| File | Purpose |
|---|---|
| `preprocess.py` | Extract regional records and aggregate activity |
| `modeling.py` | Generate historical predictors and create the selected pipeline |
| `backtest.py` | Compare five methods using two temporal validation folds |
| `evaluate.py` | Refit the selected model and reproduce final test metrics |
| `01_experiment_record.ipynb` | Exploration, experiment notes and error analysis |
| `requirements.txt` | Recorded environment dependencies |

## Limitations

- Results cover one grid square and one month.
- The final test contains only nine days.
- Some sharp peaks and turning points remain difficult to predict.
- Forecasts assume timely availability of preceding-hour observations.
- Aggregate completeness does not prove completeness of every underlying record.
- Predictions do not include uncertainty intervals.
- Lower MAE does not establish suitability for network capacity decisions.
- The model was not revised based on final test errors.