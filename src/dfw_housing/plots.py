# plotting the values to see the trends, and the back-test results
import matplotlib.pyplot as plt

from .config import figures


def save(fig, name):
    "saves the figure in figures/"
    if name:
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures.joinpath(name), dpi=150, bbox_inches="tight")


def plot_history(quarterly, name="1_history.png"):
    "permits per quarter (bars) and the mortgage rate (red line)"
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(quarterly.index, quarterly.permits, width=40, label="DFW single-family permits")
    ax1.set_ylabel("permits per quarter")

    ax2 = ax1.twinx()
    ax2.plot(quarterly.index, quarterly.mortgages, color="red", label="30-year mortgage rate")
    ax2.set_ylabel("mortgage rate (%)")

    ax1.set_title("DFW single-family permits vs. mortgage rates")
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02))
    save(fig, name)
    return fig


def plot_backtest(res, name="2_backtest.png"):
    "actual vs predicted (median and 10th-90th range) vs baseline, by target quarter"
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(res.target_quarter, res.pred_lo, res.pred_hi, alpha=0.3, label="model range (10th-90th)")
    ax.plot(res.target_quarter, res.actual, color="black", linewidth=2, label="actual")
    ax.plot(res.target_quarter, res.pred_median, label="model median")
    ax.plot(res.target_quarter, res.baseline, linestyle="--", label="baseline (same quarter last year)")

    ax.set_ylabel("permits per quarter")
    ax.set_title("Back-test: predicting 2 quarters ahead (expanding window)")
    ax.legend(frameon=False)
    save(fig, name)
    return fig
