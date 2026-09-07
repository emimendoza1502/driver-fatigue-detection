"""Second-iteration experiments: how much do the split and the input matter?

Two ablations on the mouth task, both reusing the crops, the training
recipe and the evaluation code of the first iteration:

* **Split strictness.** Re-split the same images with groups of different
  strictness (frame-level random, similarity components at several dHash
  thresholds), retrain, and evaluate each model on its own test split.
* **Input.** Train on the full 640x480 frame instead of the mouth crop
  under the first-iteration split.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fatigue.data import splitting
from fatigue.data.profiling import pairwise_distances

RANDOM_SPLIT = "random"


def variant_name(max_distance: int | None) -> str:
    return RANDOM_SPLIT if max_distance is None else f"groups{max_distance}"


def split_variant(images: pd.DataFrame, manifest: pd.DataFrame, task: str,
                  max_distance: int | None, ratios: dict[str, float], seed: int) -> pd.DataFrame:
    """The usable manifest rows of ``task`` with ``split`` and ``group``
    replaced by a re-split at ``max_distance`` (None = every image its own
    group, i.e. a frame-level random split). Exclusions are kept as in
    the manifest, so every variant is evaluated on the same image pool."""
    profile = images[images["task"] == task]
    split = splitting.split_images(profile, -1 if max_distance is None else max_distance, ratios, seed)
    split = split[["task", "class", "filename", "group", "split"]]
    usable = manifest[(manifest["task"] == task) & (~manifest["excluded"].astype(bool))]
    usable = usable.drop(columns=["group", "split"]).merge(split, on=["task", "class", "filename"], how="left")
    if usable["split"].isna().any() or (usable["split"] == "").any():
        raise ValueError("re-split left usable images without a split")
    return usable.reset_index(drop=True)


def nearest_train_distance(variant: pd.DataFrame, images: pd.DataFrame) -> pd.Series:
    """For each test image, the dHash distance to its nearest training image."""
    keyed = variant.merge(images[["task", "class", "filename", "dhash"]], on=["task", "class", "filename"])
    train = keyed[keyed["split"] == "train"]["dhash"].to_numpy()
    test = keyed[keyed["split"] == "test"]
    dist = pairwise_distances(test["dhash"].to_numpy(), train).min(axis=1)
    return pd.Series(dist, index=test.index)


def distance_summary(distances: pd.Series, thresholds=(6, 8, 10)) -> dict:
    row = {"nearest_train_median": float(np.median(distances)),
           "nearest_train_p10": float(np.percentile(distances, 10))}
    for t in thresholds:
        row[f"share_within_{t}"] = float((distances <= t).mean())
    return row


def full_frame_manifest(manifest: pd.DataFrame, task: str) -> pd.DataFrame:
    """Same rows and split as the first iteration; ``path`` now points to a
    resized full frame under a different root (``<task>/<class>/<file>``)."""
    usable = manifest[(manifest["task"] == task) & (~manifest["excluded"].astype(bool))].copy()
    usable["path"] = [str(Path(task) / c / f) for c, f in zip(usable["class"], usable["filename"])]
    return usable.reset_index(drop=True)


def resize_full_frames(raw_root: Path, out_root: Path, frame: pd.DataFrame, size: tuple[int, int]) -> int:
    """Write ``size`` copies of the raw frames listed in ``frame``. Returns
    how many were written (existing files are kept)."""
    from PIL import Image

    written = 0
    for row in frame.to_dict("records"):
        dst = Path(out_root) / row["path"]
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(Path(raw_root) / row["class"] / row["filename"]) as image:
            image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(dst, quality=95)
        written += 1
    return written
