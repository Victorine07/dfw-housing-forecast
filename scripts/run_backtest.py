# runs the whole pipeline: python scripts/run_backtest.py
# loads the data (downloads it from FRED if needed), builds the features, runs the back-test,
# prints the evaluation and saves the plots (figures/) and the results (results/backtest.csv)
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfw_housing.backtest import expanding_window_train_backtest  # noqa: E402
from dfw_housing.config import ROOT, backtest_start, cols, horizon, target  # noqa: E402
from dfw_housing.data import load_quarterly  # noqa: E402
from dfw_housing.features import build_features  # noqa: E402
from dfw_housing.metrics import evaluate_backtest, evaluate_range  # noqa: E402
from dfw_housing.plots import plot_backtest, plot_history  # noqa: E402


def main():
    warnings.filterwarnings("ignore", category=UserWarning)

    quarterly = load_quarterly()
    features = build_features(quarterly)

    start = features.index.searchsorted(backtest_start)
    res = expanding_window_train_backtest(features, target, cols, start, horizon)

    print(f"quarters: {quarterly.index[0].date()} -> {quarterly.index[-1].date()} ({len(quarterly)})")
    print(f"back-test: {len(res)} origins\n")
    print(evaluate_backtest(res).round(4), "\n")
    for k, v in evaluate_range(res).items():
        print(f"{k}: {v:.4f}")

    # saving the results and the plots
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "backtest.csv", index=False)
    plot_history(quarterly)
    plot_backtest(res)
    print("\nsaved results/backtest.csv, figures/1_history.png, figures/2_backtest.png")


if __name__ == "__main__":
    main()
