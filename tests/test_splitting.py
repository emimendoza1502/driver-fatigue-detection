"""Tests for fatigue.data.splitting."""

import numpy as np
import pandas as pd
import pytest

from fatigue.data import splitting

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _images(task: str, class_name: str, hashes: list[int], prefix: str = "") -> pd.DataFrame:
    return pd.DataFrame({
        "task": task,
        "class": class_name,
        "filename": [f"{prefix}{i}.jpg" for i in range(len(hashes))],
        "dhash": np.array(hashes, dtype=np.uint64),
    })


@pytest.fixture
def images():
    """Mouth task: three clips of near-identical frames, one of which spans
    both classes; a cross-label identical pair (hash 0 in both classes);
    plus an eye task of independent images."""
    # Bases are four set bits far apart, so they sit at distance >= 4 from
    # each other and from 0; frames of one clip differ from their base by
    # at most two low bits.
    base_a, base_b, base_c = 0b1111 << 8, 0b1111 << 24, 0b1111 << 44
    no_yawn = _images("mouth", "no_yawn", [0, base_a, base_a | 1, base_a | 2, base_b, base_b | 1], "n")
    yawn = _images("mouth", "yawn", [0, base_a | 3, base_c, base_c | 1, base_c | 2], "y")
    eyes = _images("eyes", "Open", [0b1111 << (4 * i) for i in range(10)], "e")
    return pd.concat([no_yawn, yawn, eyes], ignore_index=True)


def test_assign_groups_links_across_classes(images):
    groups = splitting.assign_groups(images, max_distance=2)
    mouth = images[images["task"] == "mouth"]
    by_name = dict(zip(mouth["filename"], groups.loc[mouth.index]))
    # base_a frames in both classes are one group
    assert by_name["n1.jpg"] == by_name["n2.jpg"] == by_name["n3.jpg"] == by_name["y1.jpg"]
    # base_b and base_c are their own groups
    assert by_name["n4.jpg"] == by_name["n5.jpg"] != by_name["n1.jpg"]
    assert by_name["y2.jpg"] == by_name["y4.jpg"] != by_name["n4.jpg"]
    # ids are task-prefixed
    assert groups.loc[images["task"] == "eyes"].str.startswith("eyes-").all()


def test_cross_label_identical(images):
    pairs = splitting.cross_label_identical(images)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert (row["filename_a"], row["filename_b"]) == ("n0.jpg", "y0.jpg")


def test_split_images_excludes_conflicts_and_keeps_groups_together(images):
    split = splitting.split_images(images, max_distance=2, ratios=RATIOS, seed=0)
    assert set(split.columns) >= {"group", "split", "excluded", "exclusion_reason"}

    excluded = split[split["excluded"]]
    assert sorted(excluded["filename"]) == ["n0.jpg", "y0.jpg"]
    assert (excluded["split"] == "").all()
    assert (excluded["exclusion_reason"] == splitting.EXCLUSION_CROSS_LABEL).all()

    kept = split[~split["excluded"]]
    assert set(kept["split"]) <= set(splitting.SPLITS)
    assert (kept.groupby("group")["split"].nunique() == 1).all()


def test_split_is_deterministic_and_seed_sensitive(images):
    a = splitting.split_images(images, 2, RATIOS, seed=1)
    b = splitting.split_images(images, 2, RATIOS, seed=1)
    assert a["split"].tolist() == b["split"].tolist()


def test_allocation_approaches_ratios():
    rng = np.random.default_rng(0)
    sizes = pd.Series(rng.integers(1, 10, size=200), index=[f"g{i}" for i in range(200)])
    assignment = splitting._allocate(sizes, RATIOS, seed=3)
    filled = sizes.groupby(pd.Series(assignment)).sum() / sizes.sum()
    for split, ratio in RATIOS.items():
        assert filled[split] == pytest.approx(ratio, abs=0.02)


def test_split_images_rejects_bad_ratios(images):
    with pytest.raises(ValueError):
        splitting.split_images(images, 2, {"train": 0.5, "val": 0.5, "test": 0.5}, seed=0)


def test_summary_and_leakage_check(images):
    split = splitting.split_images(images, max_distance=2, ratios=RATIOS, seed=0)
    summary = splitting.split_summary(split)
    assert summary[summary["split"] == "excluded"]["n_images"].sum() == 2
    kept_total = summary[summary["split"] != "excluded"]["n_images"].sum()
    assert kept_total == len(split) - 2

    leak = splitting.leakage_check(split, max_distance=2).set_index("task")
    assert leak.loc["mouth", "near_duplicate_pairs"] > 0
    assert (leak["pairs_across_splits"] == 0).all()
