"""Publication figures built from the CSVs readers can inspect on GitHub."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK = "#152f47"
MUTED = "#50667b"
RULE = "#dbe3e7"
TEAL = "#007b75"
ORANGE = "#b94d1e"
BLUE = "#315fba"


def _frame(ax, grid="y"):
    ax.grid(axis=grid, color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig, path):
    fig.savefig(path, dpi=175, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def holdout(archive: pd.DataFrame, scores: pd.DataFrame, output: Path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.245, right=0.98, hspace=0.18, bottom=0.105, top=0.855)
    fig.text(
        0.02, 0.935, "Predictions for the last 52 observations", color=INK, weight="bold", size=17
    )
    legend = [
        Line2D([], [], color="#647386", lw=1.4, ls="--", label="Observed y"),
        Line2D([], [], color=INK, lw=2, label="Predicted y"),
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.99, 0.985),
        labelcolor=INK,
        fontsize=11,
    )
    specs = [
        ("arima", "ARIMA", "History only", ORANGE),
        ("ols", "OLS", "Five predictors", BLUE),
        ("sarimax", "SARIMAX", "History + predictors", TEAL),
    ]
    for ax, (key, name, inputs, color) in zip(axes, specs):
        _frame(ax)
        ax.plot(archive.time, archive.y, color="#647386", lw=1.45, ls="--")
        ax.plot(archive.time, archive[key], color=color, lw=1.95)
        ax.set_xlim(208, 259)
        ax.set_xticks([208, 218, 228, 238, 248, 259])
        ax.set_yticks([0, 4, 8])
        rmse = scores.loc[key, "rmse"]
        for y, text, size, c, weight in [
            (0.76, name, 14, color, "bold"),
            (0.49, inputs, 10, MUTED, "normal"),
            (0.20, f"RMSE  {rmse:.3f}", 12, INK, "bold"),
        ]:
            ax.text(
                -0.305,
                y,
                text,
                transform=ax.transAxes,
                va="center",
                size=size,
                color=c,
                weight=weight,
            )
    axes[-1].set_xlabel("Observation index", color=MUTED, labelpad=7)
    _save(fig, output / "holdout.png")


def interaction(slopes: pd.DataFrame, scores: pd.DataFrame, output: Path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.16, top=0.78, wspace=0.42)
    for ax, title, note in [
        (left, "How the slope of x₃ varies", "Full sample  ·  Pointwise 95% HC3 intervals"),
        (right, "Prediction error by test block", "26 steps per block  ·  Observed predictors"),
    ]:
        _frame(ax, "x")
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=14, weight="bold", color=INK)
        ax.text(0, 1.08, note, transform=ax.transAxes, fontsize=10, color=MUTED)
    y = np.arange(len(slopes))
    left.axvline(0, ls="--", lw=1.2, color=MUTED)
    left.errorbar(
        slopes.slope,
        y,
        xerr=slopes.slope - slopes.ci_low,
        fmt="o",
        ms=7,
        color=TEAL,
        elinewidth=2,
        capsize=4,
    )
    left.set_yticks(y, [f"x₅ = {v:.2f}" for v in slopes.x5])
    left.set_ylim(4.6, -0.6)
    left.set_xlabel("Change in fitted y per unit of x₃", color=INK, labelpad=9)

    table = scores[scores.train_end != "pooled"].pivot(
        index="train_end", columns="model", values="rmse"
    )
    blocks = [f"{int(i) + 1}–{int(i) + 26}" for i in table.index]
    y = np.arange(len(table))
    right.hlines(y, table.interaction, table.additive, color="#a1b2bd", lw=2)
    for model, label, color, marker in [
        ("additive", "Additive", BLUE, "s"),
        ("interaction", "With x₃ × x₅", TEAL, "o"),
    ]:
        right.scatter(table[model], y, s=60, color=color, label=label, marker=marker, zorder=4)
    right.set_yticks(y, blocks)
    right.set_ylim(3.95, -0.5)
    right.set_xlim(0.9, 3.5)
    right.legend(
        frameon=False, loc="lower left", ncol=2, fontsize=10, labelcolor=INK, handletextpad=0.3
    )
    right.set_xlabel("Root mean squared error", color=INK, labelpad=9)
    _save(fig, output / "interaction.png")


def draw_figures(data_dir: Path, results: Path) -> None:
    dest = results / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    holdout(
        pd.read_csv(data_dir / "original_predictions.csv"),
        pd.read_csv(results / "original_scores.csv", index_col="model"),
        dest,
    )
    interaction(
        pd.read_csv(results / "sensitivity/slopes.csv"),
        pd.read_csv(results / "sensitivity/scores.csv"),
        dest,
    )
