# unit tests on small fake data (no download needed): python -m pytest -q
import numpy as np
import pandas as pd
import pytest

from dfw_housing.backtest import expanding_window_train_backtest
from dfw_housing.config import cols, target
from dfw_housing.data import to_quarterly
from dfw_housing.features import build_features
from dfw_housing.metrics import evaluate_range


def fake_quarterly(n=60, seed=0):
    "quarterly permits with seasonality and a rate effect, plus a random-walk mortgage rate"
    rng = np.random.default_rng(seed)
    index = pd.date_range("2000-03-31", periods=n, freq="QE")
    season = np.tile([0.95, 1.10, 1.02, 0.90], n // 4 + 1)[:n]
    mortgages = 5 + np.cumsum(rng.normal(0, 0.2, n))
    permits = 8000 * season * np.exp(-0.05 * (mortgages - 5)) * np.exp(rng.normal(0, 0.05, n))
    return pd.DataFrame({"permits": permits.round(), "mortgages": mortgages}, index=index)


def test_quarterly_drops_incomplete_quarter():
    # q4 2020 only has october, so it should be dropped
    months = pd.date_range("2020-01-01", "2020-10-01", freq="MS")
    permits = pd.DataFrame({"DALL148BP1FH": 100.0}, index=months)
    weeks = pd.date_range("2020-01-03", "2020-10-30", freq="W-FRI")
    mortgages = pd.DataFrame({"MORTGAGE30US": 3.0}, index=weeks)

    quarterly = to_quarterly(permits, mortgages, start="2020-01-01")
    assert list(quarterly.index.quarter) == [1, 2, 3]
    assert (quarterly.permits == 300).all()          # sum of 3 months
    assert np.allclose(quarterly.mortgages, 3.0)     # mean of the weeks


def test_target_and_baseline():
    # target is t+2, baseline is t-2 (same quarter as the target, one year earlier)
    quarterly = fake_quarterly()
    features = build_features(quarterly, horizon=2, dropna=False)
    t = quarterly.index[10]
    assert features.loc[t, "target"] == quarterly.permits.iloc[12]
    assert features.loc[t, "baseline"] == quarterly.permits.iloc[8]
    assert quarterly.index[8].quarter == quarterly.index[12].quarter
    assert features.loc[t, "rate_target"] == quarterly.mortgages.iloc[12]


def test_quarter_dummies():
    # the dummies should point to the quarter of the target (t+2), not the origin
    features = build_features(fake_quarterly(), horizon=2)
    target_quarter = (features.index + pd.offsets.QuarterEnd(2)).quarter
    for q in (2, 3, 4):
        assert ((features[f"q{q}"] == 1) == (target_quarter == q)).all()
    assert (features.loc[target_quarter == 1, ["q2", "q3", "q4"]].sum(axis=1) == 0).all()


def test_backtest_no_peeking():
    # at each origin, the last training row must have a target that was already known
    features = build_features(fake_quarterly(), horizon=2)
    res = expanding_window_train_backtest(features, target, cols, start=30, horizon=2)
    for quarter, n_train in zip(res.quarter, res.n_train):
        last_train_target = features.index[n_train - 1] + pd.offsets.QuarterEnd(2)
        assert last_train_target <= quarter
    assert (res.target_quarter == res.quarter + pd.offsets.QuarterEnd(2)).all()


def test_range_coverage():
    res = pd.DataFrame({"actual": [10, 20, 30, 40],
                        "pred_lo": [5, 25, 25, 35],
                        "pred_median": [10, 26, 30, 40],
                        "pred_hi": [15, 30, 35, 45]})
    evaluation = evaluate_range(res)
    assert evaluation["coverage"] == pytest.approx(0.75)   # 20 is below its 10th quantile
    assert evaluation["crossing"] == 0


def test_ranges_use_only_known_errors():
    # the range at row i may only use errors of rows j <= i-2 (their actual is known 2 quarters later)
    from dfw_housing.intervals import add_log_errors, empirical_interval, past_errors
    res = pd.DataFrame({"actual": np.linspace(100, 200, 30), "pred_median": np.linspace(100, 200, 30) * 1.05})
    res = add_log_errors(res)
    assert len(past_errors(res, 20, horizon=2)) == 19
    # changing a future error must not change today's range
    changed = res.copy()
    changed.loc[19:, "actual"] *= 3
    assert empirical_interval(res).p10.iloc[20] == empirical_interval(changed).p10.iloc[20]


def test_newsvendor_plan_and_cost():
    from dfw_housing.decision import critical_ratio, expected_cost, plan_starts
    # unsold home costs 6% of the price, a missed sale 20%: plan at the ~77th percentile
    assert critical_ratio(0.06, 0.20) == pytest.approx(0.769, abs=1e-3)
    log_err = np.random.default_rng(0).normal(0, 0.1, 500)
    pred_log = np.log(1000)
    p50 = plan_starts(pred_log, log_err, 0.5, 1.0)
    p77 = plan_starts(pred_log, log_err, 0.769, 1.0)
    assert p77 > p50
    # the critical-ratio plan has a lower expected cost than the median plan
    assert expected_cost(p77, pred_log, log_err, 1.0, 6, 20) < expected_cost(p50, pred_log, log_err, 1.0, 6, 20)


def test_scenario_rows():
    from dfw_housing.decision import scenario_features
    quarterly = fake_quarterly()
    origin = quarterly.index[40]                         # Q1 origin -> target Q3
    scenarios = scenario_features(quarterly, origin, [6.0, 7.0], horizon=2)
    assert list(scenarios.rate_target) == [6.0, 7.0]
    assert (scenarios.q3 == 1).all() and (scenarios[["q2", "q4"]] == 0).all().all()
    assert scenarios.log_permits_yoy.iloc[0] == np.log(quarterly.permits.iloc[38])   # same quarter last year
