"""Draw the five figures from the saved backtest results."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WIDTH = 6.5  # Text width in inches, with one-inch margins on US letter paper.
COLORS = {
    "Merton": "tab:blue",
    "Brennan (v0=s2/T)": "tab:orange",
    "OU k=0.5": "tab:green",
}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=400)
    plt.close(fig)


def strategy_panels(performance, column, title, xlabel, filename):
    growth = column == "ce_growth_pa"
    scale, digits = (100, 1) if growth else (1, 2)
    total = (performance.windows + performance.skipped).max()
    complete = performance[performance.windows == total]
    limit = scale * complete[column].max() * 1.22
    strategies = performance.strategy.unique()
    groups = performance.groupby("gamma", sort=False)

    fig, axes = plt.subplots(1, len(groups), figsize=(WIDTH, 3.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.99, top=0.79, bottom=0.15, wspace=0.085)
    fig.suptitle(title)

    for ax, (gamma, group) in zip(axes, groups):
        ax.set_title(f"gamma = {gamma}\n(relative risk aversion {1 - gamma:.1f})")
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, limit)
        ax.set_xticks(np.arange(0, limit, 5 if growth else 1))
        if not growth:
            ax.axvline(1, color="black", lw=0.65, ls="--")

        table = group.set_index("strategy")
        for i, name in enumerate(strategies):
            row = table.loc[name]
            value = row[column] * scale
            if row.windows < total:
                note = f"not computed (0 of {total} windows)"
                if row.windows:
                    note = f"only {int(row.windows)} of {total} windows: {value:.{digits}f}"
                ax.annotate(note, (0, i), xytext=(2, 0), textcoords="offset points",
                            fontsize=6.8, va="center", style="italic", color="dimgray",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
                continue

            ax.barh(i, value, color=COLORS.get(name, "lightgray"))
            label_x = value if growth else max(1, value)
            ax.annotate(f"{value:.{digits}f}", (label_x, i), xytext=(1.6, 0),
                        textcoords="offset points", va="center", fontsize=7.2)

    axes[0].set_yticks(range(len(strategies)), strategies)
    axes[0].set_ylim(len(strategies) - 0.5, -0.5)
    save(fig, filename)


def terminal_wealth(windows, calibration):
    groups = windows[windows.strategy.isin(COLORS)].groupby("gamma", sort=False)
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 6.2), sharex=True,
                             height_ratios=[1.28, 1, 1])
    fig.subplots_adjust(left=0.105, right=0.99, top=0.89, bottom=0.052, hspace=0.20)
    fig.suptitle("Terminal wealth by test window\n(individual log scales; dashed line = break-even)")
    x = np.arange(len(calibration))
    width = 0.27

    for ax, (gamma, group) in zip(axes, groups):
        wealth = group.pivot(index="window", columns="strategy", values="terminal_wealth")
        ax.set_yscale("log")
        ax.set_title(f"gamma = {gamma}")
        ax.set_ylabel("Terminal wealth ($1)")
        ax.axhline(1, color="black", lw=0.65, ls="--")

        for i, (name, color) in enumerate(COLORS.items()):
            positions = x + (i - 1) * width
            values = wealth[name].to_numpy()
            ax.bar(positions, values - 1, width, bottom=1, color=color, label=name)
            for pos, value in zip(positions, values):
                label = f"{value:.3f}" if value < 0.1 else f"{value:.2f}"
                ax.annotate(label, (pos, value), xytext=(0, 2 if value >= 1 else -2),
                            textcoords="offset points", ha="center", rotation=90,
                            va="bottom" if value >= 1 else "top", fontsize=7.2)

        low, high = wealth.min().min(), wealth.max().max()
        pad = max(3, (high / low) ** 0.38)
        ticks = [v for v in (0.001, 0.01, 0.1, 1, 10, 100, 1000) if low / 3 <= v <= high * 3]
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(low / pad, high * pad)
        ax.set_xlim(-0.56, len(x) - 0.44)

    axes[0].legend(ncol=3, loc="upper right", handlelength=1.5, columnspacing=1.0)
    axes[-1].set_xticks(x, calibration.window_years)
    save(fig, "fig2_terminal_wealth")


def calibrated_inputs(calibration):
    panels = {
        "mu_hat": "mu-hat (drift)",
        "sigma": "sigma-hat (volatility)",
        "r": "r (avg Fama-French rf)",
        "prior_sd": "prior SD sqrt(v0)=sigma/sqrt(T_train)",
        "sharpe": "Sharpe ratio (mu-r)/sigma",
    }
    x = np.arange(len(calibration))
    fig, axes = plt.subplot_mosaic(
        [["mu_hat", "mu_hat", "sigma", "sigma"],
         ["r", "r", "prior_sd", "prior_sd"],
         [".", "sharpe", "sharpe", "."]],
        figsize=(WIDTH, 8.1), sharex=True, layout="constrained",
    )
    fig.suptitle("Parameters re-estimated on all data before each test window\n"
                 "(first four panels share one scale)", fontsize=11.5)

    axes["sharpe"].set_xlim(x[0] - 0.55, x[-1] + 0.55)
    axes["sharpe"].set_xticks(x, calibration.window_years)
    for column, title in panels.items():
        ax = axes[column]
        ax.set_box_aspect(0.82)
        rate = column != "sharpe"
        values = calibration[column] * (100 if rate else 1)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel("% per year" if rate else "ratio", fontsize=8.5)
        ax.set_ylim(0, 22 if rate else 0.64)
        ax.set_yticks([0, 5, 10, 15, 20] if rate else [0, 0.2, 0.4, 0.6])
        ax.tick_params(labelsize=8)
        ax.tick_params(axis="x", labelbottom=column not in ("mu_hat", "sigma"),
                       labelrotation=45)
        ax.plot(x, values, color="tab:blue", marker="o", markersize=4, lw=1.15)
        for i, value in enumerate(values):
            label = f"{value:.1f}" if rate else f"{value:.2f}"
            below = column == "sharpe" and i in (1, 3, 4)
            ax.annotate(label, (i, value), xytext=(0, -6 if below else 6),
                        textcoords="offset points", ha="center",
                        va="top" if below else "bottom", fontsize=8.5)

    save(fig, "fig4_calibration")


def weight_paths(paths, calibration):
    groups = paths.groupby("window")
    gamma = paths.gamma.iloc[0]
    # Allow space for the LaTeX caption on a dedicated figure page.
    fig, axes = plt.subplots(len(groups), 2, figsize=(WIDTH, 8.2), sharey="col")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.89, bottom=0.035,
                        wspace=0.26, hspace=0.48)
    fig.suptitle(f"Brennan vs Merton inside test windows, gamma = {gamma}\n"
                 "(same vertical scale down each column)", fontsize=12, y=0.99)

    for (left, right), (window, series) in zip(axes, groups):
        params = calibration.loc[window]
        left.set_title(f"Optimal weight,\n{params.window_years}", fontsize=9.8)
        left.set_ylabel("weight in index", fontsize=9)
        left.plot(series.date, series.merton_weight, color="tab:blue", label="Merton (constant)")
        left.plot(series.date, series.brennan_weight, color="tab:orange", label="Brennan (learning)")

        right.set_title(f"Brennan's updated drift estimate,\n{params.window_years}", fontsize=9.8)
        right.set_ylabel("% per year", fontsize=9)
        right.plot(series.date, 100 * series.filtered_drift, color="tab:orange",
                   label="filtered drift m_t")
        right.axhline(100 * params.mu_hat, color="tab:blue", ls="--",
                      label="Merton mu-hat (fixed)")
        right.axhline(100 * params.r, color="gray", ls=":", label="risk-free r")
        for ax in (left, right):
            ax.tick_params(labelsize=8.5)
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].legend(loc="lower right", fontsize=8.3)
    axes[0, 1].legend(loc="center right", bbox_to_anchor=(1, 0.47),
                      fontsize=8, labelspacing=0.15, borderpad=0.28)
    save(fig, "fig5_weight_path")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 7.6, "figure.titlesize": 10.5, "axes.titlesize": 8.2,
        "axes.titlepad": 4, "axes.labelpad": 3, "axes.linewidth": 0.6,
        "lines.linewidth": 0.85, "legend.fontsize": 7, "pdf.fonttype": 42,
        "xtick.labelsize": 7, "ytick.labelsize": 7.3, "xtick.major.size": 2.8,
        "ytick.major.size": 2.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })
    calibration = pd.read_csv(RESULTS / "calibration.csv", index_col="window")
    performance = pd.read_csv(RESULTS / "performance.csv")
    windows = pd.read_csv(RESULTS / "by_window.csv")
    paths = pd.read_csv(RESULTS / "weight_paths.csv", parse_dates=["date"])

    strategy_panels(
        performance, "ce_growth_pa",
        "Certainty-equivalent growth rate of 5-year terminal wealth\n"
        "(out-of-sample, 1990-2024); same scale in all panels",
        "CE growth rate, % per year\n(higher = better)", "fig1_ce_growth",
    )
    terminal_wealth(windows, calibration)
    strategy_panels(
        performance, "avg_weight",
        "Average portfolio weight in the risky index; same scale in all panels\n"
        "(dashed line = fully invested)",
        "average weight in index\n(1 = fully invested)", "fig3_avg_weight",
    )
    calibrated_inputs(calibration)
    weight_paths(paths, calibration)


if __name__ == "__main__":
    main()
