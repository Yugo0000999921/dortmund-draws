"""PNG figures for the match analysis. Plotted values are also exported to CSV."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

from .comparison import Q, common_support
from .estimates import X
from .events import Y

BLUE = "#145579"
ORANGE = "#b14d28"
GREY = "#657079"
METADATA = {"Software": "dortmund-draws"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 300,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#858b90",
                         "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
                         "legend.frameon": False, "axes.axisbelow": True})


def draw_plot(draws, fit, path):
    style()
    fig, ax = plt.subplots(figsize=(6.2, 3.9), layout="constrained")
    ax.grid(axis="y", color="#e1e5e8", linewidth=.65)
    ax.axhline(0, color=GREY, linewidth=.85)
    ax.axvline(0, color=GREY, linewidth=.85, linestyle=":")
    band = ax.fill_between(fit[X], fit.mean_ci_lower, fit.mean_ci_upper, color="#cddfe7",
                           label="95% CI for mean (HC3)")
    line, = ax.plot(fit[X], fit["mean"], color=BLUE, linewidth=1.8, label="OLS fit")
    dots = ax.scatter(draws[X], draws[Y], s=29, color=BLUE, edgecolors="white",
                      linewidth=.5, alpha=.86, zorder=3, label=f"Draws (n = {len(draws)})")
    ax.set(title="Expectation gap and share-price response in draws",
           xlabel="League points above expectation (1 − expected points)", ylabel="Market-adjusted return (pp)")
    ax.legend(handles=[dots, line, band], loc="lower right", fontsize=8, frameon=True,
              facecolor="white", edgecolor="none", framealpha=1)
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)


def ecdf_table(sample):
    x = np.unique(np.r_[0., sample[Q].to_numpy(), 1.])
    table = pd.DataFrame({Q: x})
    for result, name in (("D", "draw"), ("L", "loss")):
        q = np.sort(sample.loc[sample.result == result, Q].to_numpy())
        table[name + "_ecdf"] = np.searchsorted(q, x, side="right") / len(q)
    return table


def overlap_plot(sample, pairs, ecdf, path):
    style()
    fig, (joint, cum) = plt.subplots(1, 2, figsize=(8.0, 3.8))
    fig.subplots_adjust(left=.09, right=.975, top=.89, bottom=.29, wspace=.35)
    for p in pairs.itertuples():
        joint.plot([p.draw_p_win, p.loss_p_win], [p.draw_p_draw, p.loss_p_draw],
                   lw=.85, color="#959ca2", alpha=.85, zorder=1)
    lo, hi = common_support(sample)
    cum.axvspan(lo, hi, color="#e2e7eb")
    handles = []
    for result, name, color, marker, ls in [("D", "Draw", BLUE, "o", "-"), ("L", "Loss", ORANGE, "^", "--")]:
        sub = sample[sample.result == result]
        joint.scatter(sub.p_win, sub.p_draw, marker=marker, s=25, color=color, alpha=.84,
                      linewidth=.4, edgecolor="white", zorder=2)
        handles.append(Line2D([], [], color=color, marker=marker, ls=ls, markersize=4,
                              lw=1.2, label=f"{name} (n = {len(sub)})"))
        cum.step(ecdf[Q], ecdf[name.lower() + "_ecdf"], where="post", color=color, linestyle=ls, linewidth=1.7)
    joint.set(title="Pre-match 1X2 probabilities", xlabel="Dortmund win probability", ylabel="Draw probability")
    cum.set(title="Conditional draw probability", xlabel="P(draw | draw or loss)", ylabel="Share of matches at or below")
    cum.set_xlim(max(0, sample[Q].min()-.035), min(1, sample[Q].max()+.035))
    cum.set_ylim(-.025, 1.025)
    for ax in (joint, cum):
        ax.grid(axis="y", color="#dfe3e6", linewidth=.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    joint.yaxis.set_major_locator(MultipleLocator(.05))
    handles += [Line2D([], [], color="#959ca2", lw=1.2, label=f"Matched pairs (n = {len(pairs)})"),
                Patch(facecolor="#e2e7eb", label="Common observed range")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .02), ncol=4,
               handletextpad=.4, columnspacing=1.2, fontsize=8)
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)


def normal_qq_plot(points, path):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), layout="constrained")
    panels = [(Y, "all", "All matches"), (Y, "D", "Drawn matches"),
              ("post_mean_pp", "D-L", "Draw − loss"), ("post_mean_pp", "W-L", "Win − loss")]
    for ax, (variable, group, title) in zip(axes.flat, panels):
        sample = points[(points.variable == variable) & (points.group == group)]
        is_season = variable == "post_mean_pp"
        ax.grid(axis="y", color="#e1e5e8", linewidth=.65)
        ax.plot(sample.normal_quantile, sample.quartile_line_pp, linestyle="--",
                linewidth=1.1, color=GREY, label="Line through quartiles")
        ax.scatter(sample.normal_quantile, sample.observed_pp, s=26 if is_season else 13,
                   color=ORANGE if is_season else BLUE, alpha=.88, linewidths=0, zorder=3)
        count = f"{len(sample)} seasons" if is_season else f"n = {len(sample)}"
        ax.set_title(f"{title} ({count})")
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Season mean difference (pp)" if is_season else "Market-adjusted return (pp)")
        if is_season:
            ax.set_xlabel("Theoretical normal quantile")
            lowest = sample.iloc[0]
            ax.annotate(lowest.season, (lowest.normal_quantile, lowest.observed_pp),
                        xytext=(6, 2), textcoords="offset points", fontsize=8)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.savefig(path, metadata=METADATA)
    plt.close(fig)
