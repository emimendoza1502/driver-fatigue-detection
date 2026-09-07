"""Input pipeline for the modelling phase.

The single source of truth is ``outputs/processed/manifest.csv`` written by
the preparation phase: one row per raw image with its task, class, split and
the path of its 224x224 crop. Nothing here re-splits or re-crops.
"""

from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_NAME = "manifest.csv"


def load_manifest(processed_root: Path) -> pd.DataFrame:
    """Usable rows of the manifest (not excluded, with a saved crop)."""
    manifest = pd.read_csv(Path(processed_root) / MANIFEST_NAME)
    usable = manifest[(~manifest["excluded"].astype(bool)) & manifest["saved"].astype(bool)]
    missing = usable["split"].isna() | (usable["split"] == "")
    if missing.any():
        raise ValueError(f"{int(missing.sum())} usable images have no split")
    return usable.reset_index(drop=True)


def label_of(class_name: str, positive_class: str) -> int:
    """1 for the positive (fatigue) class, 0 otherwise."""
    return int(class_name == positive_class)


def task_frame(manifest: pd.DataFrame, task: str, split: str, positive_class: str) -> pd.DataFrame:
    """Rows of one task and split with a numeric ``label`` column."""
    frame = manifest[(manifest["task"] == task) & (manifest["split"] == split)].copy()
    frame["label"] = [label_of(c, positive_class) for c in frame["class"]]
    return frame.reset_index(drop=True)


def make_dataset(paths: list[str], labels: list[int], image_size: tuple[int, int],
                 batch_size: int, shuffle: bool, seed: int):
    """``tf.data`` pipeline of ``(image float32 [0, 255], label float32)``.

    Images are decoded and resized here; scaling to the backbone's expected
    range and augmentation happen inside the model so that a saved model is
    self-contained.
    """
    import tensorflow as tf

    height, width = image_size[1], image_size[0]

    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (height, width))
        return tf.cast(image, tf.float32), tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((np.array(paths, dtype=str), np.array(labels, dtype=np.int32)))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def datasets_for_task(manifest: pd.DataFrame, task: str, positive_class: str,
                      processed_root: Path, image_size: tuple[int, int],
                      batch_size: int, seed: int) -> dict:
    """Train/val/test datasets plus their frames, for one task."""
    out = {}
    for split in ("train", "val", "test"):
        frame = task_frame(manifest, task, split, positive_class)
        paths = [str(Path(processed_root) / p) for p in frame["path"]]
        out[split] = {
            "frame": frame,
            "dataset": make_dataset(paths, frame["label"].tolist(), image_size, batch_size,
                                    shuffle=(split == "train"), seed=seed),
        }
    return out
