"""Figures for the modelling phase."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fatigue.data.figures import GRID, TASK_COLOURS, TEXT, _style  # noqa: E402

SEED_STYLES = ["-", "--", ":", "-."]


def plot_learning_curves(histories: pd.DataFrame, out: Path) -> Path:
    """Validation AUC and loss per epoch; one panel per task and metric,
    one line style per seed, dashed vertical line where fine-tuning starts.
    The AUC axis is clipped near 1 because that is where the curves live."""
    tasks = list(histories["task"].unique())
    metrics = [("val_auc", "Validation AUC"), ("val_loss", "Validation loss")]
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(4.2 * len(tasks), 2.8 * len(metrics)),
                             sharex=True, squeeze=False)
    for col, task in enumerate(tasks):
        frame = histories[histories["task"] == task]
        seeds = list(frame["seed"].unique())
        head_epochs = int((frame[frame["seed"] == seeds[0]]["stage"] == "head").sum())
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row][col]
            for style, seed in zip(SEED_STYLES, seeds):
                run = frame[frame["seed"] == seed]
                ax.plot(run["epoch"], run[metric], style, color=TASK_COLOURS.get(task, "#2a78d6"),
                        linewidth=1.6, label=f"seed {seed}")
            if head_epochs < len(frame[frame["seed"] == seeds[0]]):
                ax.axvline(head_epochs + 0.5, color="#0b0b0b", linewidth=0.8, linestyle="--")
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            if metric == "val_auc":
                low = float(frame[metric].min())
                ax.set_ylim(min(low - 0.002, 0.99), 1.0005)
            ax.set_ylabel(label)
            ax.grid(True, **GRID)
            ax.set_axisbelow(True)
            _style(ax)
            if row == 0:
                ax.set_title(task, loc="left", fontsize=11)
                ax.legend(fontsize=8, frameon=False, loc="lower right")
        axes[-1][col].set_xlabel("Epoch")
    fig.suptitle("Learning curves (dashed line: fine-tuning starts)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
