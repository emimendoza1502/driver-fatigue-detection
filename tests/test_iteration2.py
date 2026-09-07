"""Tests for the second-iteration helpers (no TensorFlow needed)."""

import numpy as np
import pandas as pd
import pytest

from fatigue.evaluation import ablation, gradcam

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _images_and_manifest():
    base = [0b1111 << (6 * i) for i in range(10)]              # ten far-apart clips
    hashes, cls, names = [], [], []
    for i, b in enumerate(base):
        for j in range(4):                                       # four near-identical frames each
            hashes.append(b | j)
            cls.append("yawn" if i % 2 else "no_yawn")
            names.append(f"{i}_{j}.jpg")
    images = pd.DataFrame({"task": "mouth", "class": cls, "filename": names,
                           "dhash": np.array(hashes, dtype=np.uint64)})
    manifest = images.drop(columns="dhash").assign(
        group="old", split="old", excluded=False, exclusion_reason="", status="cropped", saved=True,
        path=[f"mouth/{c}/{n}" for c, n in zip(cls, names)])
    manifest.loc[0, ["excluded", "exclusion_reason", "saved", "path"]] = [True, "no_face", False, ""]
    return images, manifest


def test_variant_name():
    assert ablation.variant_name(None) == "random"
    assert ablation.variant_name(6) == "groups6"


def test_split_variant_groups_keep_clips_together_and_respect_exclusions():
    images, manifest = _images_and_manifest()
    variant = ablation.split_variant(images, manifest, "mouth", 2, RATIOS, seed=0)
    assert len(variant) == 39                                    # the excluded frame is gone
    assert set(variant["split"]) <= {"train", "val", "test"}
    clip = variant["filename"].str.split("_").str[0]
    assert (variant.groupby(clip)["split"].nunique() == 1).all()


def test_split_variant_random_separates_frames_of_one_clip():
    images, manifest = _images_and_manifest()
    variant = ablation.split_variant(images, manifest, "mouth", None, RATIOS, seed=0)
    clip = variant["filename"].str.split("_").str[0]
    assert (variant.groupby(clip)["split"].nunique() > 1).any()
    assert variant["group"].nunique() == len(variant)


def test_nearest_train_distance_and_summary():
    images, manifest = _images_and_manifest()
    variant = ablation.split_variant(images, manifest, "mouth", None, RATIOS, seed=0)
    dist = ablation.nearest_train_distance(variant, images)
    assert len(dist) == (variant["split"] == "test").sum()
    summary = ablation.distance_summary(dist)
    assert 0 <= summary["share_within_10"] <= 1
    assert summary["nearest_train_median"] <= 2                 # random split: neighbours are in train


def test_full_frame_manifest_paths():
    _, manifest = _images_and_manifest()
    full = ablation.full_frame_manifest(manifest, "mouth")
    assert len(full) == 39
    assert full["path"].str.match(r"mouth[\\/](yawn|no_yawn)[\\/]\d+_\d+\.jpg").all()


def test_gradcam_helpers():
    cam = np.array([[-1.0, 0.0], [2.0, 4.0]])
    norm = gradcam.normalise(cam)
    assert norm.min() == 0 and norm.max() == 1 and norm[1, 0] == 0.5
    assert gradcam.normalise(np.zeros((2, 2))).sum() == 0
    big = gradcam.resize_map(norm, (8, 6))
    assert big.shape == (6, 8) and 0 <= big.min() and big.max() <= 1
    image = np.full((6, 8, 3), 128, dtype=np.uint8)
    blended = gradcam.overlay(image, big)
    assert blended.shape == image.shape and blended.dtype == np.uint8
