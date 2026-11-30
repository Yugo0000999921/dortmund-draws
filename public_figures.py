"""Regenerate the two public figures from aggregate CSV tables."""
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from src.figures import BLUE, GREY, METADATA, style


ROOT = Path(__file__).resolve().parent


def plot_draw_fit(fit, path):
    fig, ax = plt.subplots(figsize=(7.0, 4.0), layout="constrained")
    ax.grid(axis="y", color="#e1e5e8", linewidth=0.65)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.axvline(0, color=GREY, linewidth=0.8, linestyle=":")
    band = ax.fill_between(fit.surprise_points, fit.mean_ci_lower, fit.mean_ci_upper,
                           color="#cddfe7", label="95% confidence band for the mean (HC3)")
    line, = ax.plot(fit.surprise_points, fit["mean"], color=BLUE, linewidth=2, label="Fitted mean")
    ax.set(title="Expectation gap and share-price response in drawn matches",
           xlabel="League points above expectation (1 − expected points)",
           ylabel="Market-adjusted return (percentage points)")
    ax.legend(handles=[line, band], loc="upper left", fontsize=8)
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)


def plot_return_differences(estimates, path):
    primary = estimates.loc[estimates.caliper.eq(0.1)]
    cases = [
        ("All draws and losses", estimates[estimates.analysis.eq("raw_draw_minus_loss")]),
        ("Matched draws and losses", primary[primary.analysis.eq("matched_draw_minus_loss")]),
        ("Same pairs before the match", primary[primary.analysis.eq("matched_prior_draw_minus_loss")]),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.4), layout="constrained")
    ax.grid(axis="x", color="#e1e5e8", linewidth=0.65)
    ax.axvline(0, color=GREY, linewidth=0.9)
    labels = []
    for i, (label, rows) in enumerate(cases):
        row, = rows.itertuples()
        y = len(cases) - i - 1
        ax.errorbar(row.estimate, y, xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
                    fmt="o", color=BLUE, capsize=4, linewidth=1.8, markersize=6)
        labels.append(f"{label}\n{row.n_draw} draws, {row.n_loss} losses")
    ax.set_yticks(list(reversed(range(len(cases)))), labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.55, len(cases) - 0.45)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set(title="Draws minus losses in market-adjusted share returns",
           xlabel="Mean difference (percentage points) with 95% season-bootstrap intervals")
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)


def main():
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    style()
    plot_draw_fit(pd.read_csv(ROOT / "tables/draw_fit.csv"), output / "draw_expectation_fit.png")
    plot_return_differences(pd.read_csv(ROOT / "tables/estimates.csv"), output / "draw_loss_estimates.png")


if __name__ == "__main__":
    main()
