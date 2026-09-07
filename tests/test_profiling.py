"""Tests for fatigue.data.profiling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fatigue.data import profiling

TASKS = {"eyes": ["Closed", "Open"], "mouth": ["no_yawn", "yawn"]}


def _image(seed: int, size=(32, 24)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def _save(folder: Path, name: str, img: Image.Image) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    img.save(path)
    return path


@pytest.fixture
def dataset(tmp_path):
    """Small dataset with known structure.

    Closed: numbers 1,2,3 then 20,21 -> two blocks (gap 5); 2 is a copy of 1.
    Open:   numbers 5,6 (distinct random images, 64x48).
    no_yawn/yawn: one image each; yawn/1.jpg duplicates no_yawn/1.jpg bytes
    (a cross-class duplicate).
    """
    root = tmp_path / "raw"
    _save(root / "Closed", "_1.jpg", _image(0))
    (root / "Closed" / "_2.jpg").write_bytes((root / "Closed" / "_1.jpg").read_bytes())
    _save(root / "Closed", "_3.jpg", _image(1))
    _save(root / "Closed", "_20.jpg", _image(2))
    _save(root / "Closed", "_21.jpg", _image(3))
    _save(root / "Open", "_5.jpg", _image(4, size=(64, 48)))
    _save(root / "Open", "_6.jpg", _image(5, size=(64, 48)))
    _save(root / "no_yawn", "1.jpg", _image(6))
    (root / "yawn").mkdir()
    (root / "yawn" / "1.jpg").write_bytes((root / "no_yawn" / "1.jpg").read_bytes())
    (root / "Closed" / "readme.txt").write_text("ignore me")
    return root


def test_list_images_filters_by_extension_and_sorts(tmp_path):
    for name in ["0.jpg", "1.jpg", "b.PNG", "notes.txt"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "subdir").mkdir()
    assert [p.name for p in profiling.list_images(tmp_path)] == ["0.jpg", "1.jpg", "b.PNG"]


def test_count_images_per_class(dataset):
    df = profiling.count_images_per_class(dataset, TASKS)
    assert df["n_images"].tolist() == [5, 2, 1, 1]
    assert df["share"].tolist() == pytest.approx([5 / 7, 2 / 7, 0.5, 0.5])


def test_count_images_per_class_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        profiling.count_images_per_class(tmp_path, {"eyes": ["Closed"]})


def test_task_classes_from_config():
    config = {"dataset": {"eye_classes": ["Closed", "Open"], "mouth_classes": ["no_yawn", "yawn"]}}
    assert profiling.task_classes_from_config(config) == TASKS


@pytest.mark.parametrize("name, expected", [("_102.jpg", 102), ("1003.jpg", 1003), ("frame.jpg", None)])
def test_filename_number(name, expected):
    assert profiling.filename_number(Path(name)) == expected


def test_dhash_is_stable_under_resize_and_hamming_counts_bits():
    img = _image(7, size=(200, 150))
    h1 = profiling.dhash(img)
    h2 = profiling.dhash(img.resize((100, 75)))
    assert 0 <= h1 < 2 ** 64
    assert profiling.hamming(h1, h1) == 0
    assert profiling.hamming(h1, h2) <= profiling.NEAR_DUPLICATE_MAX_DISTANCE
    assert profiling.hamming(0b1011, 0b0001) == 2


def test_profile_images_records(dataset):
    df = profiling.profile_images(dataset, TASKS)
    assert len(df) == 9
    closed = df[df["class"] == "Closed"].set_index("filename")
    assert closed.loc["_1.jpg", ["width", "height", "mode", "number"]].tolist() == [32, 24, "RGB", 1]
    assert closed.loc["_1.jpg", "md5"] == closed.loc["_2.jpg", "md5"]
    assert df[df["class"] == "Open"]["width"].unique().tolist() == [64]


def test_size_summary(dataset):
    sizes = profiling.size_summary(profiling.profile_images(dataset, TASKS))
    open_row = sizes.set_index("class").loc["Open"]
    assert open_row["n_distinct_sizes"] == 1
    assert open_row["most_common_size"] == "64x48"
    assert open_row["most_common_share"] == 1.0


def test_exact_duplicates_scopes(dataset):
    dupes = profiling.exact_duplicates(profiling.profile_images(dataset, TASKS))
    by_class = dupes.groupby("class")["scope"].first()
    assert by_class["Closed"] == "within_class"
    assert by_class["no_yawn"] == "cross_class"
    assert by_class["yawn"] == "cross_class"
    assert dupes["md5"].nunique() == 2


def test_exact_duplicates_empty():
    images = pd.DataFrame({"task": ["eyes"], "class": ["Open"], "md5": ["a"]})
    result = profiling.exact_duplicates(images)
    assert result.empty
    assert "scope" in result.columns


def test_consecutive_distances_and_near_duplicates(dataset):
    distances = profiling.consecutive_distances(profiling.profile_images(dataset, TASKS))
    closed = distances[distances["class"] == "Closed"].set_index("number")
    assert closed.index.tolist() == [1, 2, 3, 20]
    assert closed.loc[1, "distance"] == 0          # byte-identical copy
    assert closed.loc[3, "gap"] == 17
    # Only one file per mouth class -> no pairs
    assert set(distances["task"]) == {"eyes"}

    near = profiling.near_duplicate_summary(distances).set_index("class")
    assert near.loc["Closed", "n_pairs"] == 4
    assert near.loc["Closed", "n_near_duplicate_pairs"] >= 1


def test_filename_blocks_and_summary(dataset):
    images = profiling.profile_images(dataset, TASKS)
    blocks = profiling.filename_blocks(images, group_gap=5)
    closed = blocks[blocks["class"] == "Closed"]
    assert closed[["first", "last", "size"]].values.tolist() == [[1, 3, 3], [20, 21, 2]]

    summary = profiling.block_summary(blocks).set_index("class")
    assert summary.loc["Closed", "n_blocks"] == 2
    assert summary.loc["Closed", "max_block"] == 3
    assert summary.loc["Open", "n_blocks"] == 1


def test_pairwise_distances_matches_hamming():
    a = np.array([0, 0b1111], dtype=np.uint64)
    b = np.array([0b1, 0b1111, 2 ** 64 - 1], dtype=np.uint64)
    d = profiling.pairwise_distances(a, b)
    assert d.shape == (2, 3)
    assert d.tolist() == [[1, 4, 64], [3, 0, 60]]


def test_near_duplicate_pairs(dataset):
    pairs = profiling.near_duplicate_pairs(profiling.profile_images(dataset, TASKS))
    pairs = pairs.set_index(["task", "class_a", "class_b"])
    closed = pairs.loc[("eyes", "Closed", "Closed")]
    assert closed["n_pairs"] == 10                      # C(5, 2)
    assert closed["n_identical_pairs"] >= 1             # _1 and _2 are copies
    assert closed["n_images_involved"] >= 2
    cross = pairs.loc[("mouth", "no_yawn", "yawn")]
    assert cross["n_pairs"] == 1
    assert cross["n_identical_pairs"] == 1
    assert cross["n_images_involved"] == 2


def test_similarity_blocks_split_on_gap_or_distance(dataset):
    images = profiling.profile_images(dataset, TASKS)
    blocks = profiling.similarity_blocks(images, group_gap=5, max_distance=10)
    closed = blocks[blocks["class"] == "Closed"]
    # _1/_2 are copies (distance 0) so they stay together; _3, _20, _21 are
    # random images, so the distance criterion separates them even when the
    # numbering is contiguous.
    assert closed.iloc[0][["first", "last", "size"]].tolist() == [1, 2, 2]
    assert closed["size"].sum() == 5
    assert len(closed) >= 4
    # With a permissive distance the numbering gap alone decides: two blocks.
    loose = profiling.similarity_blocks(images, group_gap=5, max_distance=64)
    assert len(loose[loose["class"] == "Closed"]) == 2


def test_similarity_components_and_summary():
    # 0 and 1 are one bit apart, 2 is one bit from 1, 3 is far from all
    hashes = np.array([0b0000, 0b0001, 0b0011, 0b1111 << 60], dtype=np.uint64)
    labels = profiling.similarity_components(hashes, max_distance=1)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]

    images = pd.DataFrame({"task": ["t"] * 4, "class": ["a"] * 4, "dhash": hashes})
    summary = profiling.component_summary(images, thresholds=(0, 1))
    assert summary.set_index("max_distance").loc[0, "n_components"] == 4
    assert summary.set_index("max_distance").loc[1, "n_components"] == 2
    assert summary.set_index("max_distance").loc[1, "largest_size"] == 3
