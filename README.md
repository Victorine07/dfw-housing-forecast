# DFW Housing Forecast

From a permits forecast to a starts plan: forecasting Dallas-Fort Worth single-family building permits **two quarters ahead, as a range**, under mortgage-rate scenarios, and turning that range into a **cost-optimal number of home starts**.

![DFW permits vs. mortgage rates](figures/1_history.png)

## Goal
Homebuilders decide months in advance how many homes to start. Starting too many leaves unsold inventory that has to be carried and discounted. Starting too few means missed sales. This project:
1. forecasts DFW single-family permits **two quarters ahead** from information available today;
2. builds an **honest range** around the forecast and checks it out of sample;
3. turns the range into a **starts plan** for Q1 2027 under three mortgage-rate scenarios, using the newsvendor rule, with a sensitivity analysis on incentive costs.

## Data
All public, from [FRED](https://fred.stlouisfed.org/) (Federal Reserve Bank of St. Louis), downloaded automatically:

| Series | FRED ID | Frequency | Aggregation to quarters |
|---|---|---|---|
| DFW single-family building permits | `DALL148BP1FH` | monthly | sum (complete quarters only) |
| 30-year fixed mortgage rate (Freddie Mac) | `MORTGAGE30US` | weekly | mean |

Sample: Q1 2000 to Q3 2026 (107 quarters).

## Key observations
- **Permits and mortgage rates move in opposite directions.** Rates bottomed in 2021 (about 2.9%) while permits peaked (14,022 in Q2 2021).
- **The 2022 rate shock:** as rates rose from 3.8% to 6.7%, permits fell **45% in two quarters** (12,982 in Q2 2022 to 7,088 in Q4 2022).
- **A fast rebound:** permits recovered to 11,388 by Q2 2023 although rates stayed above 6.5%, when builders relied heavily on incentives such as rate buydowns.
- **Strong seasonality:** Q2 (spring) averages about 9,300 permits, Q4 about 7,300.

## Method
- **Forecast:** a direct 2-quarter-ahead **linear quantile regression** on log permits. Features:
  - permits now;
  - permits in the target's quarter last year;
  - mortgage rate now;
  - mortgage rate in the target quarter (the **scenario input**);
  - target-quarter dummies.
- **Baseline:** seasonal naive (the same quarter one year earlier).
- **Back-test:** expanding window, 2012 to 2026 (57 out-of-sample forecasts). At each origin, the model only sees rows whose outcome was already known. Unit tests enforce this.
- **Ranges (nominal 80%):** three methods compared: separate P10/P90 quantile regressions, empirical quantiles of past errors, and split conformal (absolute past errors with a small-sample correction). Each uses only errors already observed at the time.
- **Decision:** the newsvendor rule. Start the quantile `cost of a missed sale / (cost of a missed sale + cost of an unsold home)` of the builder's demand, simulated from the back-test errors.

## Results

**1. The median forecast beats the baseline**

| | MAE (permits) | MAPE | Closer than baseline |
|---|---|---|---|
| Model (median) | 1,197 | 12.9% | 60% of quarters |
| Seasonal-naive baseline | 1,266 | 14.5% | n/a |

What the model learned:
- **mortgage rate:** +1 point in the target-quarter rate means about **-5% permits**;
- **momentum:** permits carry forward almost one-for-one;
- **seasonality:** Q2 is about 39% above Q1, and Q4 about 17% below.

**2. Honest ranges are harder than point forecasts**

| 80% range method | Coverage | Avg. width (permits) |
|---|---|---|
| Separate P10/P90 quantile regressions | 55% | 2,296 |
| Empirical error quantiles | 57% | 3,161 |
| **Conformal** | **64%** | 3,766 |

![Back-test](figures/2_backtest.png)

The conformal range covered **76%** of outcomes before 2020, close to its 80% target, but only **56%** since 2020. The pandemic boom and the 2022 rate shock produced errors larger than anything in the history. Plans built on these ranges should keep a margin.

**3. Q1 2027 starts plan**

Illustrative assumptions for a large DFW builder (set in `src/dfw_housing/config.py`):
- 15% share of DFW permits and a $370K average price;
- an **unsold home** costs 6% of the price ($22,200: 3% carrying cost plus a 3% incentive);
- a **missed sale** costs the 20% gross margin ($74,000).

So the plan sits at the **P77** of demand.

| 30-year rate in Q1 2027 | DFW permits (median) | Median plan | **Recommended starts (P77)** | Expected cost saving vs. median plan |
|---|---|---|---|---|
| 6.50% | 8,589 | 1,260 | **1,401** | $1.94M |
| 7.20% (about current) | 8,300 | 1,218 | **1,354** | $1.88M |
| 7.75% | 8,079 | 1,186 | **1,318** | $1.83M |

![Decision](figures/3_decision.png)

- Planning at the P77 instead of the median lowers the **expected** cost by about $1.9M for the quarter, under the model's error distribution.
- The rate scenarios move the plan by about 40 starts each.
- **The incentive assumption matters about as much as the rate.** If clearing an unsold home takes 1% extra incentive, the plan is about 1,428 starts; at 8%, about 1,299.

## Project structure
```
src/dfw_housing/
  config.py      data sources, horizon, features, decision assumptions
  data.py        FRED download + quarterly aggregation
  features.py    target, baseline and features for the 2-quarter-ahead forecast
  backtest.py    expanding-window back-test (median and P10/P90 quantile regressions)
  metrics.py     MAE / MAPE vs. baseline, range coverage, quantile crossing, pinball loss
  intervals.py   empirical and conformal ranges from past errors (no peeking)
  decision.py    rate scenarios, newsvendor plan, expected cost, incentive sensitivity
  plots.py       charts saved to figures/
notebooks/01_data_analysis.ipynb   the full analysis, with outputs and observations
scripts/run_backtest.py            runs everything and saves figures/ and results/
tests/test_pipeline.py             unit tests on synthetic data (no look-ahead, ranges, decision)
```

## Run it
```bash
pip install -r requirements.txt
python scripts/run_backtest.py     # downloads data, prints results, saves figures/ and results/*.csv
python -m pytest -q                # unit tests
jupyter lab notebooks/01_data_analysis.ipynb
```

## Limitations
- Metro-level permits are a proxy for one builder's demand, and the market share and cost figures are illustrative assumptions. A real plan would use the builder's own sales, incentive and days-on-market data.
- About 100 quarters is a small sample, especially for the tails. The ranges are still under-covered after 2020.
- Mortgage-rate scenarios are inputs chosen by the user, not predictions.
