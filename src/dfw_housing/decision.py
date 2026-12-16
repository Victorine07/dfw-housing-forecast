# Q1 2027 starts plan: mortgage-rate scenarios, newsvendor rule and expected cost
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor


def scenario_features(quarterly, origin, rates, horizon=2):
    "one feature row per mortgage-rate scenario, for the target quarter origin+horizon"
    origin = pd.Timestamp(origin)
    target_quarter = origin + pd.offsets.QuarterEnd(horizon)
    last_year = target_quarter - pd.offsets.QuarterEnd(4)  # same quarter, one year earlier

    row = {
        "log_permits_now": np.log(quarterly.permits[origin]),
        "log_permits_yoy": np.log(quarterly.permits[last_year]),
        "rate_now": quarterly.mortgages[origin],
    }
    dummies = {f"q{q}": float(target_quarter.quarter == q) for q in (2, 3, 4)}
    scenarios = [{**row, "rate_target": rate, **dummies} for rate in rates]
    return pd.DataFrame(scenarios, index=[f"{rate:.2f}%" for rate in rates])


def forecast_scenarios(features, scenarios, cols, target):
    "fits the median model on all the known history and predicts each scenario (log scale)"
    model = QuantileRegressor(quantile=0.5, alpha=0.0)
    model.fit(features[cols], features[target])
    return pd.Series(model.predict(scenarios[cols]), index=scenarios.index)


def critical_ratio(cost_over, cost_under):
    "newsvendor rule: plan at the quantile cost_under / (cost_under + cost_over) of demand"
    return cost_under / (cost_under + cost_over)


def demand_samples(pred_log, log_err, market_share):
    "builder's demand distribution: the median forecast with the back-test errors applied, times the market share"
    return np.exp(pred_log + np.asarray(log_err)) * market_share


def plan_starts(pred_log, log_err, quantile, market_share):
    "starts plan at a given quantile of the builder's demand"
    return np.exp(pred_log + np.quantile(log_err, quantile)) * market_share


def expected_cost(starts, pred_log, log_err, market_share, cost_over, cost_under):
    "expected cost of a plan: unsold homes cost cost_over each, missed sales cost cost_under each"
    demand = demand_samples(pred_log, log_err, market_share)
    return np.mean(np.maximum(0, starts - demand) * cost_over + np.maximum(0, demand - starts) * cost_under)


def incentive_sensitivity(pred_log, log_err, market_share, carrying_cost, gross_margin, incentives):
    "how the plan moves when clearing an unsold home needs a bigger incentive (all costs in % of the price)"
    sens_rows = []
    for inc in incentives:
        p_star = critical_ratio(carrying_cost + inc, gross_margin)
        sens_rows.append({
            "extra_incentive_pct": round(inc * 100, 1),
            "p_star": p_star,
            "starts": plan_starts(pred_log, log_err, p_star, market_share),
        })
    return pd.DataFrame(sens_rows)
