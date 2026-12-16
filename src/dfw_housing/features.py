# building the target, the baseline and the model features
import numpy as np
import pandas as pd

from .config import horizon as default_horizon


def build_features(quarterly, horizon=default_horizon, dropna=True):
    "one row per origin t: what we know at t, and the target at t+horizon"
    data = quarterly.copy()

    data["target"] = quarterly.permits.shift(-horizon)  # t+2 in the future (pulls a value up from 2 rows below)
    # baseline is just predicting from the same season last year
    data["baseline"] = quarterly.permits.shift(4 - horizon)  # t-2 in the past (pushes values down from 2 rows above)

    # using log, as it turns regression coeff into percentages
    features = data.copy()
    features["log_target"] = np.log(features.target)
    features["log_permits_now"] = np.log(features.permits)
    features["log_permits_yoy"] = np.log(features.baseline)
    features["rate_now"] = features.mortgages
    features["rate_target"] = features.mortgages.shift(-horizon)  # rate scenario for the target quarter

    # dummies for the quarter of the target (t+2), q1 is the reference
    target_quarter = (features.index.quarter + horizon - 1) % 4 + 1
    target_quarter = pd.Categorical(target_quarter, categories=[1, 2, 3, 4])
    features[["q2", "q3", "q4"]] = pd.get_dummies(target_quarter, drop_first=True, dtype=float).values

    if dropna:
        features = features.dropna()
    return features
