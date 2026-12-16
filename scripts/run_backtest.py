# runs the whole pipeline: python scripts/run_backtest.py
# loads the data (downloads it from FRED if needed), runs the back-test, builds the prediction ranges,
# computes the Q1 2027 starts plan, and saves the charts (figures/) and the tables (results/)
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfw_housing import config as c  # noqa: E402
from dfw_housing.backtest import expanding_window_train_backtest  # noqa: E402
from dfw_housing.data import load_quarterly  # noqa: E402
from dfw_housing.decision import (critical_ratio, expected_cost, forecast_scenarios,  # noqa: E402
                                  incentive_sensitivity, plan_starts, scenario_features)
from dfw_housing.features import build_features  # noqa: E402
from dfw_housing.intervals import conformal_interval, coverage, empirical_interval  # noqa: E402
from dfw_housing.metrics import evaluate_backtest, evaluate_range  # noqa: E402
from dfw_housing.plots import plot_backtest, plot_decision, plot_history  # noqa: E402


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    out = c.ROOT / "results"
    out.mkdir(exist_ok=True)

    # 1. data and back-test
    quarterly = load_quarterly()
    features = build_features(quarterly)
    start = features.index.searchsorted(c.backtest_start)
    res = expanding_window_train_backtest(features, c.target, c.cols, start, c.horizon)
    evaluation = evaluate_backtest(res)
    print(f"back-test: {len(res)} quarters, {res.target_quarter.min().date()} -> {res.target_quarter.max().date()}")
    print(evaluation.round(4), "\n")

    # 2. prediction ranges (nominal 80%): three ways, same out-of-sample quarters
    res_emp = empirical_interval(res, horizon=c.horizon)
    res_conf = conformal_interval(res, horizon=c.horizon)
    ranges = pd.Series({
        "quantile regression (p10/p90 models)": evaluate_range(res.iloc[15:])["coverage"],
        "empirical error quantiles": coverage(res_emp),
        "conformal (absolute errors)": coverage(res_conf),
    }, name="coverage")
    print("80% range coverage:\n", ranges.round(3), "\n")

    # 3. Q1 2027 starts plan under 3 mortgage-rate scenarios
    cost_over = c.home_price * (c.carrying_cost + c.extra_incentive)   # unsold home
    cost_under = c.home_price * c.gross_margin                         # missed sale
    p_star = critical_ratio(cost_over, cost_under)
    log_err = res_conf["log_err"]

    scenarios = scenario_features(quarterly, c.origin, c.rate_scenarios, c.horizon)
    pred_log = forecast_scenarios(features, scenarios, c.cols, c.target)
    plans = pd.DataFrame({
        "dfw_permits_median": np.exp(pred_log),
        "median_starts": [plan_starts(p, log_err, 0.5, c.market_share) for p in pred_log],
        "plan_starts": [plan_starts(p, log_err, p_star, c.market_share) for p in pred_log],
    })
    plans["cost_median_plan"] = [expected_cost(s, p, log_err, c.market_share, cost_over, cost_under)
                                 for s, p in zip(plans.median_starts, pred_log)]
    plans["cost_plan"] = [expected_cost(s, p, log_err, c.market_share, cost_over, cost_under)
                          for s, p in zip(plans.plan_starts, pred_log)]
    plans["savings"] = plans.cost_median_plan - plans.cost_plan
    print(f"critical ratio: {p_star:.3f}")
    print(plans.round(0), "\n")

    sens_df = incentive_sensitivity(pred_log["7.20%"], log_err, c.market_share, c.carrying_cost,
                                    c.gross_margin, np.arange(0.01, 0.09, 0.01))
    print(sens_df.round(2))

    # saving the tables and the charts
    res_conf.to_csv(out / "backtest.csv", index=False)
    plans.to_csv(out / "q1_2027_plan.csv")
    sens_df.to_csv(out / "incentive_sensitivity.csv", index=False)
    plot_history(quarterly)
    plot_backtest(res_conf, evaluation.loc["model", "mae"], evaluation.loc["baseline", "mae"], coverage(res_conf))
    plot_decision(plans, sens_df)
    print("\nsaved results/*.csv and figures/1_history.png, 2_backtest.png, 3_decision.png")


if __name__ == "__main__":
    main()
