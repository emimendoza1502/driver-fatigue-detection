"""Group-aware train/validation/test split.

The data understanding phase showed that the mouth images are video frames
whose classes share scenes, and that filename numbering cannot delimit
clips. Groups are therefore the connected components of the perceptual
similarity graph (dHash distance <= ``similarity_max_distance``), built
across both classes of a task. Every image of a group lands on the same
side of the split, so near-duplicates never straddle train and test.

Frames that are perceptually identical under opposite labels are excluded
from every split: their label is not trustworthy.
"""

import numpy as np
import pandas as pd

from fatigue.data.profiling import pairwise_distances, similarity_components

SPLITS = ("train", "val", "test")
EXCLUSION_CROSS_LABEL = "cross_label_identical"


def assign_groups(images: pd.DataFrame, max_distance: int) -> pd.Series:
    """Group id per image (aligned with ``images.index``).

    Ids are unique across tasks, formatted ``<task>-<component>``.
    """
    groups = pd.Series(index=images.index, dtype=object)
    for task, frame in images.groupby("task", sort=False):
        labels = similarity_components(frame["dhash"].to_numpy(), max_distance)
        groups.loc[frame.index] = [f"{task}-{label:04d}" for label in labels]
    return groups


def cross_label_identical(images: pd.DataFrame) -> pd.DataFrame:
    """Pairs of images from different classes of one task with identical dHash.

    Returns one row per pair with the two filenames and classes.
    """
    rows = []
    for task, frame in images.groupby("task", sort=False):
        classes = list(frame["class"].unique())
        for i, class_a in enumerate(classes):
            for class_b in classes[i + 1:]:
                a = frame[frame["class"] == class_a]
                b = frame[frame["class"] == class_b]
                dist = pairwise_distances(a["dhash"].to_numpy(), b["dhash"].to_numpy())
                for ia, ib in zip(*np.nonzero(dist == 0)):
                    rows.append({
                        "task": task,
                        "class_a": class_a,
                        "filename_a": a["filename"].iloc[ia],
                        "class_b": class_b,
                        "filename_b": b["filename"].iloc[ib],
                    })
    return pd.DataFrame(rows, columns=["task", "class_a", "filename_a", "class_b", "filename_b"])


def _allocate(group_sizes: pd.Series, ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Assign each group to a split so that image counts approach ``ratios``.

    Groups are shuffled with ``seed`` and then handed out largest-first to
    whichever split is furthest below its target. Largest-first keeps the
    big groups from overshooting a small split; the shuffle breaks ties
    between equal-sized groups differently for each seed.
    """
    rng = np.random.default_rng(seed)
    order = group_sizes.index.to_numpy().copy()
    rng.shuffle(order)
    sizes = group_sizes.loc[order]
    sizes = sizes.iloc[np.argsort(-sizes.to_numpy(), kind="stable")]

    total = sizes.sum()
    target = {split: ratio * total for split, ratio in ratios.items()}
    filled = {split: 0 for split in ratios}
    assignment = {}
    for group, size in sizes.items():
        deficit = {split: target[split] - filled[split] for split in ratios}
        split = max(deficit, key=deficit.get)
        assignment[group] = split
        filled[split] += size
    return assignment


def split_images(images: pd.DataFrame, max_distance: int, ratios: dict[str, float],
                 seed: int) -> pd.DataFrame:
    """Return ``images`` with ``group``, ``split``, ``excluded`` and
    ``exclusion_reason`` columns. Excluded images carry an empty split."""
    if abs(sum(ratios.values()) - 1.0) > 1e-6 or set(ratios) != set(SPLITS):
        raise ValueError(f"ratios must cover {SPLITS} and sum to 1, got {ratios}")

    out = images.copy()
    out["group"] = assign_groups(out, max_distance)

    conflicts = cross_label_identical(out)
    bad = set(zip(conflicts["task"], conflicts["class_a"], conflicts["filename_a"])) | \
          set(zip(conflicts["task"], conflicts["class_b"], conflicts["filename_b"]))
    keys = list(zip(out["task"], out["class"], out["filename"]))
    out["excluded"] = [key in bad for key in keys]
    out["exclusion_reason"] = np.where(out["excluded"], EXCLUSION_CROSS_LABEL, "")

    out["split"] = ""
    for task, frame in out[~out["excluded"]].groupby("task", sort=False):
        sizes = frame.groupby("group").size()
        assignment = _allocate(sizes, ratios, seed)
        out.loc[frame.index, "split"] = frame["group"].map(assignment)
    return out


def split_summary(split: pd.DataFrame) -> pd.DataFrame:
    """Images and groups per task, class and split, plus the excluded count."""
    kept = split[~split["excluded"]]
    table = (kept.groupby(["task", "class", "split"])
                 .agg(n_images=("filename", "size"), n_groups=("group", "nunique"))
                 .reset_index())
    table["share_of_class"] = table["n_images"] / table.groupby(["task", "class"])["n_images"].transform("sum")
    excluded = (split[split["excluded"]].groupby(["task", "class"]).size()
                .rename("n_images").reset_index())
    excluded["split"] = "excluded"
    excluded["n_groups"] = np.nan
    excluded["share_of_class"] = np.nan
    return pd.concat([table, excluded], ignore_index=True)


def leakage_check(split: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    """Count near-duplicate pairs that straddle two different splits.

    Must be zero by construction; kept as an explicit assertion of the
    property the split is supposed to guarantee.
    """
    rows = []
    kept = split[~split["excluded"]]
    for task, frame in kept.groupby("task", sort=False):
        hashes = frame["dhash"].to_numpy()
        labels = frame["split"].to_numpy()
        dist = pairwise_distances(hashes, hashes)
        close = np.triu(dist <= max_distance, k=1)
        i, j = np.nonzero(close)
        straddling = int((labels[i] != labels[j]).sum())
        rows.append({"task": task, "near_duplicate_pairs": int(close.sum()),
                     "pairs_across_splits": straddling})
    return pd.DataFrame(rows)
