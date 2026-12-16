# settings used across the project: data files, dates, horizon and model features
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
base = ROOT / "data"          # raw FRED csv files
figures = ROOT / "figures"    # saved plots

# Data (all public, free, from FRED): Federal Reserve Economic Data
# DALL148BP1FH: DFW single-family building permits (monthly)
# HSN1F: U.S. new-home sales (monthly, optional)
# MORTGAGE30US: 30-year fixed mortgage rate, Freddie Mac (weekly)
# MSACSR: months' supply of new homes (monthly, optional)
files = ["DALL148BP1FH.csv", "HSN1F.csv", "MORTGAGE30US.csv", "MSACSR.csv"]
fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

start_date = "2000-01-01"       # removing data before jan 1st 2000
backtest_start = "2012-01-01"   # first origin of the back-test
horizon = 2                     # predicting t+2 (2 quarters ahead)

# features used by the model
cols = ["log_permits_now", "log_permits_yoy", "rate_now", "rate_target", "q2", "q3", "q4"]
target = "log_target"

# Q1 2027 starts decision (illustrative assumptions for a large DFW builder)
origin = "2026-09-30"                  # last complete quarter (Q3 2026); the target is Q1 2027
rate_scenarios = [6.50, 7.20, 7.75]    # 30-year rate in Q1 2027 (7.20% is close to the current rate)
market_share = 0.15                    # builder's share of DFW single-family permits
home_price = 370_000                   # average sale price
carrying_cost = 0.03                   # cost of holding an unsold home for a quarter (% of price)
extra_incentive = 0.03                 # incentive needed to sell it, e.g. a rate buydown (% of price)
gross_margin = 0.20                    # margin lost on a missed sale (% of price)
