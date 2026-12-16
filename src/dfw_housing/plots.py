# charts for the analysis and the README, saved in figures/
import matplotlib.pyplot as plt

from .config import figures

blue, red, gray = "#4C78A8", "#E45756", "gray"
plt.rcParams.update({"font.size": 11})


def save(fig, name):
    "saves the figure in figures/"
    if name:
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures.joinpath(name), dpi=150, bbox_inches="tight")


def plot_history(quarterly, name="1_history.png"):
    "quarterly DFW permits (bars) vs the 30-year mortgage rate (line)"
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(quarterly.index, quarterly.permits, width=60, color=blue, alpha=0.8, label="DFW single-family permits")
    ax1.set_ylabel("Quarterly permits", color=blue)

    ax2 = ax1.twinx()
    ax2.plot(quarterly.index, quarterly.mortgages, color=red, linewidth=2, label="30-year mortgage rate")
    ax2.set_ylabel("30-year fixed mortgage rate (%)", color=red)

    ax1.set_title("DFW permits rebounded after the 2022 rate shock, even with rates above 6.5%")
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout()
    save(fig, name)
    return fig


def plot_backtest(res, mae_model, mae_base, coverage, name="2_backtest.png"):
    "out-of-sample forecasts vs actual permits, with the conformal p10-p90 range, by target quarter"
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(res.target_quarter, res.p10, res.p90, color=blue, alpha=0.2, label="P10-P90 range (conformal)")
    ax.plot(res.target_quarter, res.actual, color="black", linewidth=2, label="Actual permits")
    ax.plot(res.target_quarter, res.pred_median, color=blue, linewidth=2, linestyle="--", label="Model median")
    ax.plot(res.target_quarter, res.baseline, color=gray, linewidth=1.5, linestyle=":", label="Seasonal naive baseline")

    ax.set_ylabel("Quarterly DFW permits")
    ax.set_title(f"Out-of-sample back-test, 2 quarters ahead: MAE {mae_model:,.0f} vs {mae_base:,.0f} baseline, "
                 f"{coverage:.0%} range coverage", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, name)
    return fig


def plot_decision(plans, sens_df, current="7.20%", name="3_decision.png"):
    "left: Q1 2027 starts plan by rate scenario; right: how the plan moves with the incentive needed"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    labels = [f"{s}\n(current)" if s == current else s for s in plans.index]
    ax1.bar(labels, plans["plan_starts"], color=blue, alpha=0.85, label="Cost-optimal plan (P77)")
    ax1.scatter(labels, plans["median_starts"], color=red, s=100, zorder=5, label="Median plan (P50)")
    for i, v in enumerate(plans["plan_starts"]):
        ax1.text(i, v + 25, f"{v:,.0f}", ha="center", fontweight="bold")
    ax1.set_ylim(0, plans["plan_starts"].max() * 1.3)
    ax1.set_ylabel("Recommended Q1 2027 starts")
    savings = plans.loc[current, "savings"]
    ax1.set_title(f"Q1 2027 starts plan by mortgage-rate scenario\n"
                  f"(expected cost ${savings / 1e6:.1f}M lower than the median plan at {current})", fontsize=11)
    ax1.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.93))

    ax2.plot(sens_df.extra_incentive_pct, sens_df.starts, marker="o", color=blue, linewidth=2)
    ax2.set_xlabel("Extra incentive needed to sell an unsold home (% of price)")
    ax2.set_ylabel(f"Recommended starts ({current} scenario)")
    ax2.set_title("The plan pulls back as incentives get more expensive", fontsize=11)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    save(fig, name)
    return fig
