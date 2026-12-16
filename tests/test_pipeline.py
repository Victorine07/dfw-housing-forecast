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
