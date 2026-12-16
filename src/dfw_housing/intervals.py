# prediction intervals built from the back-test errors of the median model
# no peeking: at each origin, only the errors whose actual value was already observed are used
import numpy as np


def add_log_errors(res):
    "log error of the median prediction: log(actual) - log(pred_median)"
    res = res.copy()
    res["log_err"] = np.log(res["actual"]) - np.log(res["pred_median"])
    return res


def past_errors(res, i, horizon=2):
    "errors known at row i: the actual of row j is observed at quarter j+horizon, so only rows j <= i-horizon"
    return res["log_err"].iloc[:i - horizon + 1]


def empirical_interval(res, lo=0.1, hi=0.9, start=15, horizon=2):
    "p10-p90 range: the median prediction shifted by the 10th and 90th quantiles of the past errors"
    res = add_log_errors(res)
    p10, p90 = [np.nan] * start, [np.nan] * start
    for i in range(start, len(res)):
        q10, q90 = np.quantile(past_errors(res, i, horizon), [lo, hi])
        pred_log = np.log(res["pred_median"].iloc[i])
        p10.append(np.exp(pred_log + q10))
        p90.append(np.exp(pred_log + q90))
    res["p10"], res["p90"] = p10, p90
    return res


def conformal_interval(res, level=0.8, start=15, horizon=2):
    "symmetric range (split conformal): median +/- a quantile of the absolute past errors, with the (n+1)/n small-sample correction"
    res = add_log_errors(res)
    p10, p90 = [np.nan] * start, [np.nan] * start
    for i in range(start, len(res)):
        past_errs = past_errors(res, i, horizon)
        n = len(past_errs)
        q = min(1.0, level * (n + 1) / n)
        rad = np.quantile(np.abs(past_errs), q, method="higher")
        pred_log = np.log(res["pred_median"].iloc[i])
        p10.append(np.exp(pred_log - rad))
        p90.append(np.exp(pred_log + rad))
    res["p10"], res["p90"] = p10, p90
    return res


def coverage(res, lower="p10", upper="p90"):
    "share of the quarters (with a range) where the actual value lands inside the range"
    known = res[[lower, upper]].notna().all(axis=1)
    inside = (res["actual"] >= res[lower]) & (res["actual"] <= res[upper])
    return inside[known].mean()
