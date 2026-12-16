# evaluation of the back-test: the median vs the baseline, and the 10th-90th range
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_pinball_loss


def evaluate_backtest(res):
    "MAE and MAPE of the median prediction vs the baseline, on the same quarters"
    mae_backtest = mean_absolute_error(y_true=res["actual"], y_pred=res["pred_median"])
    mape_backtest = mean_absolute_percentage_error(y_true=res["actual"], y_pred=res["pred_median"])

    mae_base = mean_absolute_error(res["actual"], res["baseline"])
    mape_base = mean_absolute_percentage_error(res["actual"], res["baseline"])

    # how often the model is closer to the actual value than the baseline
    wins = ((res["pred_median"] - res["actual"]).abs() < (res["baseline"] - res["actual"]).abs()).mean()

    return pd.DataFrame({
        "mae": [mae_backtest, mae_base],
        "mape": [mape_backtest, mape_base],
        "beats_baseline": [wins, None],
    }, index=["model", "baseline"])


def evaluate_range(res, lo=0.1, hi=0.9):
    "is the range honest? a 10th-90th range should contain the actual value ~80% of the time"
    inside = (res["actual"] >= res["pred_lo"]) & (res["actual"] <= res["pred_hi"])

    # quantiles are fitted separately, so they can cross (e.g. the 10th above the median)
    crossing = ((res["pred_lo"] > res["pred_median"]) | (res["pred_median"] > res["pred_hi"])).mean()

    # evaluating each end of the range with pinball loss (not MAE or MAPE)
    mpl_lo = mean_pinball_loss(y_true=res["actual"], y_pred=res["pred_lo"], alpha=lo)
    mpl_hi = mean_pinball_loss(y_true=res["actual"], y_pred=res["pred_hi"], alpha=hi)

    return {
        "expected_coverage": hi - lo,
        "coverage": inside.mean(),
        "crossing": crossing,
        "avg_width": (res["pred_hi"] - res["pred_lo"]).mean(),
        "pinball_lo": mpl_lo,
        "pinball_hi": mpl_hi,
    }
