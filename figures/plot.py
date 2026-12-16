"""Imagenette accuracy across feed-forward pruning.

Rebuild from the repository root in an isolated Python 3.11 environment:

    python -m pip install matplotlib==3.11.2 seaborn==0.13.2 pandas==2.3.3
    python -m figures.plot
"""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/pruning-accuracy.svg"
FIGURE_TITLE = "Imagenette accuracy across feed-forward pruning"
INK, MUTED = "#182d41", "#44596a"
BLUE, RUST = "#135d86", "#af481c"


def style():
    """Consistent print scales and deterministic SVG identifiers."""
    sns.set_theme(
        context="paper",
        style="ticks",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#92a2ad",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 10,
            "grid.color": "#dce4e9",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "thesis-results",
            "savefig.facecolor": "white",
        },
    )


def heading(fig, note):
    fig.text(0.04, 0.94, FIGURE_TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(0.04, 0.94 - 0.35 / fig.get_figheight(), note, va="top", fontsize=10, color=MUTED)


def plot():
    folder = ROOT / "results"
    base = pd.read_csv(folder / "table-4-3.csv").set_index("activation")
    results = pd.read_csv(folder / "table-4-4.csv")
    if set(results.activation) != {"Rational", "GELU"}:
        raise ValueError("Unexpected activation in Table 4.4")
    if results.duplicated(["activation", "ffn_pruned_pct"]).any():
        raise ValueError("Duplicate Table 4.4 measurement")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.96), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.973, bottom=0.165, top=0.643, wspace=0.115)
    heading(fig, "SimpleViT L on Imagenette   ·   Seed 42   ·   Thesis tables 4.3 and 4.4")
    for letter, ax, activation in zip("ab", axes, ["Rational", "GELU"], strict=True):
        group = results[results.activation == activation].sort_values("ffn_pruned_pct")
        x = group.ffn_pruned_pct
        baseline = 100 * base.loc[activation, "validation_accuracy"]
        ax.axhline(baseline, linestyle=(0, (4, 3)), color=MUTED, lw=1.35, label="Dense baseline")
        for stage, label, color, marker in [
            ("pruning", "After pruning and recovery", RUST, "s"),
            ("compact", "Compact model + 80 epochs", BLUE, "o"),
        ]:
            ax.plot(
                x,
                100 * group[f"validation_accuracy_after_{stage}_training"],
                color=color,
                marker=marker,
                lw=1.8,
                ms=5.8,
                markeredgewidth=0.7,
                markeredgecolor="white",
                label=label,
            )
        ax.set_title(f"({letter})  {activation}", loc="left", pad=9)
        ax.set(
            xlim=(84.45, 99.55),
            ylim=(73, 78.05),
            xticks=[85, 89, 90, 92, 94, 96, 98, 99],
            yticks=range(73, 79),
            xlabel="FFN hidden channels pruned (%)",
        )
        ax.tick_params(length=3, pad=4)
        ax.grid(axis="y")
    axes[0].set_ylabel("Validation accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 0.765),
        columnspacing=2,
        handlelength=2.3,
    )
    return fig


def main():
    style()
    fig = plot()
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Date": None, "Title": FIGURE_TITLE, "Creator": "Matplotlib and Seaborn"},
    )
    plt.close(fig)
    # Matplotlib leaves spaces after SVG path segments. Keep the output diff-friendly.
    OUT.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
