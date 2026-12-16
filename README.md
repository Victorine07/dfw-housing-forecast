# DFW Housing Forecast

Forecasting Dallas-Fort Worth single-family building permits **two quarters ahead, as a range**, under mortgage-rate scenarios, and back-testing the forecasts honestly.

![DFW permits vs. mortgage rates](figures/1_history.png)

## Goal
Homebuilders decide months in advance how many homes to start. Starting too many leaves unsold inventory that costs money every month; starting too few means missed sales. This project builds a small, explainable forecast of local single-family demand that:
- predicts permits **two quarters ahead** from information available today;
- gives a **range** (P10 / median / P90), not just a single number;
- lets a planner plug in a **mortgage-rate scenario** for the target quarter;
- is evaluated **out of sample**, against a simple baseline, with no look-ahead.

## Data
All public, from [FRED](https://fred.stlouisfed.org/) (Federal Reserve Bank of St. Louis), downloaded automatically by the code:

| Series | FRED ID | Frequency | Aggregation to quarters |
|---|---|---|---|
| DFW single-family building permits | `DALL148BP1FH` | monthly | sum (complete quarters only) |
| 30-year fixed mortgage rate (Freddie Mac) | `MORTGAGE30US` | weekly | mean |

Sample: Q1 2000 to Q3 2026 (107 quarters). Incomplete quarters are dropped, so a partial latest quarter doesn't look like a sudden collapse.

## Observations
- **Permits and mortgage rates move in opposite directions.** Rates bottomed in 2021 (about 2.9%) while DFW permits peaked (14,022 in Q2 2021).
- **The 2022 rate shock:** as rates rose from about 3.8% to 6.7%, permits fell from 12,982 (Q2 2022) to 7,088 (Q4 2022), roughly **-45% in two quarters**.
- **A fast rebound:** permits recovered to 11,388 by Q2 2023 even though rates stayed above 6.5%. That's when builders relied heavily on incentives such as mortgage-rate buydowns. Rates matter, but they are not the whole story.
- **Clear seasonality:** Q2 (spring) has the most permits on average (about 9,300) and Q4 the fewest (about 7,300).

## Approach
- **Direct 2-quarter-ahead forecast:** one model predicts permits at *t + 2* from what is known at *t*.
- **Baseline:** seasonal naive (the same quarter one year earlier). Every model has to beat it.
- **Model:** linear quantile regression on log permits, so coefficients read as percentage effects. Features:
  - permits now;
  - permits in the target's quarter last year;
  - mortgage rate now;
  - mortgage rate in the target quarter (the scenario input);
  - target-quarter dummies.

  The model is kept deliberately small, because about 100 quarters of data can't support a complex one.
- **Expanding-window back-test (2012–2026):** at each forecast date, the model is trained only on rows whose outcome was already known at that date. A unit test checks this.

## Results (57 out-of-sample forecasts, 2012–2026)

| | MAE (permits) | MAPE | Beats baseline |
|---|---|---|---|
| Model (median) | 1,197 | 12.9% | 60% of quarters |
| Seasonal-naive baseline | 1,266 | 14.5% | n/a |

![Back-test](figures/2_backtest.png)

- **Point forecast:** a modest but consistent gain over the baseline, from a small, explainable model.
- **Forecast ranges:** fitting P10 and P90 with separate quantile regressions produces **over-confident ranges**. The nominal 80% range contained the actual value only **49%** of the time, and the quantile lines crossed in **39%** of quarters. With this little data, the tails are poorly estimated.

## Roadmap
- Build forecast ranges from the model's own past out-of-sample errors, and re-check coverage.
- Turn the range into a planning decision that weighs the cost of an unsold home against a missed sale (newsvendor rule), under several mortgage-rate scenarios.

## Project structure
```
src/dfw_housing/
  config.py      data sources, horizon, features
  data.py        FRED download + quarterly aggregation
  features.py    target, baseline and features for a direct H-step forecast
  backtest.py    expanding-window back-test (no look-ahead)
  metrics.py     MAE / MAPE vs. baseline, interval coverage, pinball loss
  plots.py       charts saved to figures/
notebooks/01_data_analysis.ipynb   the full analysis, with outputs
scripts/run_backtest.py            run everything from the command line
tests/test_pipeline.py             unit tests on synthetic data (incl. no look-ahead)
```

## Run it
```bash
pip install -r requirements.txt
python scripts/run_backtest.py     # downloads data, prints metrics, saves figures/ and results/backtest.csv
python -m pytest -q                # unit tests
jupyter lab notebooks/01_data_analysis.ipynb
```

## Limitations
- Metro-level permits are a proxy for local housing demand, not any one builder's sales.
- About 100 quarters is a small sample, especially for the tails of the distribution.
- Mortgage-rate scenarios are inputs chosen by the user, not predictions.
