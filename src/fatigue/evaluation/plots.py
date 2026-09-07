"""Figures for the evaluation phase."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fatigue.data.figures import GRID, TASK_COLOURS, TEXT, _style  # noqa: E402
from fatigue.evaluation.evaluate import ENSEMBLE  # noqa: E402

SEED_STYLES = ["--", ":", "-."]


def plot_roc_curves(roc: dict, metrics: pd.DataFrame, out: Path) -> Path:
    """One panel per task; seeds dashed, ensemble solid, AUC in the legend."""
    tasks = list(dict.fromkeys(task for task, _ in roc))
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.8), squeeze=False)
    aucs = metrics.set_index(["task", "model"])["auc"]
    for ax, task in zip(axes[0], tasks):
        colour = TASK_COLOURS.get(task, "#2a78d6")
        styles = iter(SEED_STYLES)
        for (t, model), (fpr, tpr) in roc.items():
            if t != task:
                continue
            style = "-" if model == ENSEMBLE else next(styles, "--")
            width = 2.0 if model == ENSEMBLE else 1.2
            name = "ensemble" if model == ENSEMBLE else f"seed {model}"
            ax.plot(fpr, tpr, style, color=colour, linewidth=width, label=f"{name} (AUC {aucs[(t, model)]:.3f})")
        ax.plot([0, 1], [0, 1], color="#b5b4ae", linewidth=0.8)
        ax.set_xlim(-0.01, 0.3)
        ax.set_ylim(0.7, 1.01)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"{task} (zoomed to the top-left corner)", loc="left", fontsize=10)
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        _style(ax)
    fig.suptitle("ROC curves on the test split", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrices(metrics: pd.DataFrame, positive: dict[str, str],
                            classes: dict[str, list[str]], out: Path, model: str = ENSEMBLE) -> Path:
    """2x2 counts per task for one model (ensemble by default)."""
    rows = metrics[metrics["model"] == model]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 3.2), squeeze=False)
    for ax, row in zip(axes[0], rows.itertuples(index=False)):
        pos = positive[row.task]
        neg = [c for c in classes[row.task] if c != pos][0]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        shade = matrix / matrix.sum()
        ax.imshow(shade, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if shade[i, j] > 0.5 else "#0b0b0b")
        ax.set_xticks([0, 1], [neg, pos])
        ax.set_yticks([0, 1], [neg, pos])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{row.task}: accuracy {row.accuracy:.3f}", loc="left", fontsize=10)
        ax.tick_params(colors=TEXT, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(f"Confusion matrices on the test split ({model})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_misclassified(wrong: pd.DataFrame, processed_root: Path, out: Path, max_per_task: int = 8) -> Path:
    """Grid of the most confident errors per task, titled actual -> predicted."""
    from PIL import Image

    tasks = list(wrong["task"].unique()) or ["(none)"]
    columns = max(1, min(max_per_task, int(wrong.groupby("task").size().max()) if len(wrong) else 1))
    fig, axes = plt.subplots(len(tasks), columns, figsize=(1.6 * columns + 1.2, 1.9 * len(tasks)), squeeze=False)
    for row_axes, task in zip(axes, tasks):
        sample = wrong[wrong["task"] == task].head(columns)
        for ax in row_axes:
            ax.axis("off")
        for ax, record in zip(row_axes, sample.to_dict("records")):
            with Image.open(Path(processed_root) / record["path"]) as image:
                ax.imshow(image)
            ax.set_title(f"{record['class']}\np={record['prob']:.2f}", fontsize=7, color=TEXT, pad=2)
        row_axes[0].text(-0.15, 0.5, task, transform=row_axes[0].transAxes, ha="right", va="center",
                         fontsize=9, color="#0b0b0b")
    fig.suptitle("Misclassified test images (ensemble): true class and P(positive)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_split_ablation(results: pd.DataFrame, out: Path) -> Path:
    """Test accuracy with group-bootstrap CIs per variant, plus how close
    each variant's test images sit to its training images."""
    labels, colours = [], []
    for row in results.itertuples(index=False):
        labels.append(f"{row.variant} / {row.input.replace('_', ' ')}")
        colours.append(TASK_COLOURS["mouth"] if row.input == "mouth_crop" else "#1baf7a")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 0.6 * len(results) + 1.8),
                                   gridspec_kw={"width_ratios": [3, 2]}, sharey=True)
    y = np.arange(len(results))
    err = np.vstack([results["accuracy"] - results["accuracy_ci_low"],
                     results["accuracy_ci_high"] - results["accuracy"]])
    ax1.barh(y, results["accuracy"], color=colours, height=0.55, xerr=err,
             error_kw={"ecolor": "#0b0b0b", "elinewidth": 1, "capsize": 3})
    for yi, row in zip(y, results.itertuples(index=False)):
        ax1.text(0.51, yi, f"{row.accuracy:.3f}", ha="left", va="center", fontsize=9, color="white")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.5, 1.0)
    ax1.set_xlabel("Test accuracy (95% CI over groups)")
    ax1.set_title("Mouth task: split and input ablations", loc="left", fontsize=11)
    ax1.xaxis.grid(True, **GRID)
    ax1.set_axisbelow(True)
    _style(ax1)

    ax2.barh(y, results["share_within_10"], color="#b5b4ae", height=0.55)
    for yi, value in zip(y, results["share_within_10"]):
        ax2.text(value + 0.01, yi, f"{value:.0%}", va="center", fontsize=9, color=TEXT)
    ax2.set_xlim(0, 1.05)
    ax2.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax2.set_xlabel("Test images with a training image\nwithin dHash distance 10")
    ax2.xaxis.grid(True, **GRID)
    ax2.set_axisbelow(True)
    _style(ax2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_gradcam_grid(panels: list, out: Path) -> Path:
    """``panels`` is a list of ``(row_label, [(rgb_image, title), ...])``."""
    columns = max(len(items) for _, items in panels)
    fig, axes = plt.subplots(len(panels), columns, figsize=(1.9 * columns + 1.2, 2.0 * len(panels)), squeeze=False)
    for row_axes, (label, items) in zip(axes, panels):
        for ax in row_axes:
            ax.axis("off")
        for ax, (image, title) in zip(row_axes, items):
            ax.imshow(image)
            ax.set_title(title, fontsize=7, color=TEXT, pad=2)
        row_axes[0].text(-0.1, 0.5, label, transform=row_axes[0].transAxes, ha="right", va="center",
                         fontsize=9, color="#0b0b0b")
    fig.suptitle("Grad-CAM: where each model looks (red = evidence for the predicted class)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
