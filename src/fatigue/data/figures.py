"""Figures for the data understanding phase.

Matplotlib only, saved to ``outputs/figures``. One hue per task, fixed
order; thin marks; recessive grid; no colour-only encodings.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fatigue.data.profiling import NEAR_DUPLICATE_MAX_DISTANCE  # noqa: E402

TASK_COLOURS = {"eyes": "#2a78d6", "mouth": "#eb6834"}
GRID = {"color": "#d9d9d6", "linewidth": 0.6}
TEXT = "#52514e"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ae")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.title.set_color("#0b0b0b")


def _class_panels(df: pd.DataFrame):
    classes = df[["task", "class"]].drop_duplicates().itertuples(index=False, name=None)
    classes = list(classes)
    fig, axes = plt.subplots(1, len(classes), figsize=(3 * len(classes), 3.2),
                             sharex=True, sharey=True, squeeze=False)
    return fig, axes[0], classes


def plot_class_counts(counts: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3))
    labels = counts["task"] + " / " + counts["class"]
    colours = counts["task"].map(TASK_COLOURS)
    bars = ax.barh(labels, counts["n_images"], color=colours, height=0.55)
    text = [f"{n}  ({s:.1%})" for n, s in zip(counts["n_images"], counts["share"])]
    ax.bar_label(bars, labels=text, padding=4, fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, counts["n_images"].max() * 1.3)
    ax.set_xlabel("Images")
    ax.set_title("Images per class", loc="left", fontsize=11)
    ax.xaxis.grid(True, **GRID)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_image_sizes(images: pd.DataFrame, out: Path) -> Path:
    fig, axes, classes = _class_panels(images)
    for ax, (task, class_name) in zip(axes, classes):
        group = images[(images["task"] == task) & (images["class"] == class_name)]
        ax.scatter(group["width"], group["height"], s=10, alpha=0.35,
                   color=TASK_COLOURS[task], edgecolors="none")
        n_sizes = (group["width"].astype(str) + "x" + group["height"].astype(str)).nunique()
        plural = "s" if n_sizes != 1 else ""
        ax.set_title(f"{task} / {class_name}\n{n_sizes} distinct size{plural}", loc="left", fontsize=10)
        ax.set_xlabel("Width (px)")
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_ylabel("Height (px)")
    fig.suptitle("Image dimensions per class", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_consecutive_distances(distances: pd.DataFrame, out: Path,
                               max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE) -> Path:
    fig, axes, classes = _class_panels(distances)
    bins = range(0, 66, 2)
    for ax, (task, class_name) in zip(axes, classes):
        group = distances[(distances["task"] == task) & (distances["class"] == class_name)]
        ax.hist(group["distance"], bins=bins, color=TASK_COLOURS[task], edgecolor="white", linewidth=0.5)
        ax.axvline(max_distance + 0.5, color="#0b0b0b", linewidth=1, linestyle="--")
        share = (group["distance"] <= max_distance).mean()
        ax.set_title(f"{task} / {class_name}\n{share:.0%} of pairs at distance <= {max_distance}",
                     loc="left", fontsize=10)
        ax.set_xlabel("dHash distance to next file")
        ax.grid(True, axis="y", **GRID)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_ylabel("Consecutive pairs")
    fig.suptitle("Similarity between consecutively numbered files", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
