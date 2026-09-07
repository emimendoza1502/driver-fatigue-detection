"""Figures for the deployment phase."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fatigue.data.figures import GRID, TASK_COLOURS, TEXT, _style  # noqa: E402

STATE_COLOURS = {"alert": "#1baf7a", "drowsy": "#e34948", "no_face": "#b5b4ae", "warming_up": "#eda100"}


def _shade_states(ax, timeline: pd.DataFrame) -> None:
    """Background bands for drowsy and no-face stretches."""
    states = timeline["state"].to_numpy()
    x = np.arange(len(states))
    for state in ("drowsy", "no_face", "warming_up"):
        mask = states == state
        if not mask.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        for start, end in zip(edges[::2], edges[1::2]):
            ax.axvspan(x[start] - 0.5, x[end - 1] + 0.5, color=STATE_COLOURS[state], alpha=0.18, linewidth=0)


def plot_timeline(timeline: pd.DataFrame, deployment: dict, out: Path, title: str) -> Path:
    """P(closed) with PERCLOS, and P(yawn), over frames; drowsy stretches
    shaded red, frames without a face grey."""
    x = np.arange(len(timeline))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

    ax1.plot(x, timeline["eye_prob"], color=TASK_COLOURS["eyes"], linewidth=1, label="P(eyes closed), per frame")
    ax1.plot(x, timeline["perclos"], color="#0b0b0b", linewidth=1.6,
             label=f"PERCLOS (window {deployment['window_frames']} frames)")
    ax1.axhline(deployment["perclos_drowsy"], color="#e34948", linewidth=0.9, linestyle="--",
                label=f"drowsy at PERCLOS >= {deployment['perclos_drowsy']}")
    _shade_states(ax1, timeline)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_ylabel("Eyes")
    ax1.legend(fontsize=8, frameon=False, loc="upper right", ncol=3)
    ax1.grid(True, **GRID)
    ax1.set_axisbelow(True)
    _style(ax1)

    ax2.plot(x, timeline["mouth_prob"], color=TASK_COLOURS["mouth"], linewidth=1, label="P(yawn), per frame")
    ax2.axhline(deployment["yawn_threshold"], color="#e34948", linewidth=0.9, linestyle="--",
                label=f"yawn if >= {deployment['yawn_threshold']} for {deployment['yawn_min_frames']} frames")
    _shade_states(ax2, timeline)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_ylabel("Mouth")
    ax2.set_xlabel("Frame")
    ax2.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    ax2.grid(True, **GRID)
    ax2.set_axisbelow(True)
    _style(ax2)

    fig.suptitle(f"{title}  (bands: red drowsy, yellow warming up, grey no face)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_annotated_frames(frames: list, out: Path, columns: int = 4) -> Path:
    """``frames`` is a list of ``(rgb_image, boxes, caption)``; boxes are
    drawn as rectangles with the region name."""
    from matplotlib.patches import Rectangle

    rows = (len(frames) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.0 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, boxes, caption) in zip(axes.flat, frames):
        ax.imshow(image)
        for name, (x0, y0, x1, y1) in boxes.items():
            colour = TASK_COLOURS["mouth"] if name == "mouth" else TASK_COLOURS["eyes"]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=1.2))
        ax.set_title(caption, fontsize=7, color=TEXT, pad=2)
    fig.suptitle("Inference on raw frames: crops used and the monitor state", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
