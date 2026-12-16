# training function (expanding window) for the quantile regression
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor


def expanding_window_train_backtest(df, target, features, start=10, horizon=2, lo=0.1, hi=0.9):
    "at origin, t: train on rows[0, t-2], predict row t (horizon=2 ahead)"
    results = []

    for t in range(start, len(df)):
        # train only on data in the past:
        # 2 quarters gap ensures lag features don't peek at t's target
        train = df.iloc[:t - horizon + 1]
        test_row = df.iloc[[t]]

        # one quantile regression for the median, and one for each end of the range
        preds = {}
        for name, quantile in [("pred_lo", lo), ("pred_median", 0.5), ("pred_hi", hi)]:
            model = QuantileRegressor(quantile=quantile, alpha=0.0)
            model.fit(train[features], train[target])
            pred_log = model.predict(test_row[features])
            preds[name] = np.exp(pred_log)[0]  # back to original scale

        actual = np.exp(test_row[target])

        # baseline: same quarter last year
        baseline = test_row["baseline"].iloc[0]

        results.append({
            "quarter": test_row.index[0],
            "target_quarter": test_row.index[0] + pd.offsets.QuarterEnd(horizon),
            "n_train": len(train),
            "actual": actual.iloc[0],
            **preds,
            "baseline": baseline,
        })
    return pd.DataFrame(results)
