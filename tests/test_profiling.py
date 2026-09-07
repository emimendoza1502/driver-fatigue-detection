"""Tests for fatigue.data.profiling."""

from pathlib import Path

import pytest

from fatigue.data import profiling


def _make_images(folder: Path, n: int, suffix: str = ".jpg") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (folder / f"{i}{suffix}").write_bytes(b"")


def test_list_images_filters_by_extension_and_sorts(tmp_path):
    _make_images(tmp_path, 3)
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "b.PNG").write_bytes(b"")
    (tmp_path / "subdir").mkdir()

    names = [p.name for p in profiling.list_images(tmp_path)]
    assert names == ["0.jpg", "1.jpg", "2.jpg", "b.PNG"]


def test_count_images_per_class(tmp_path):
    _make_images(tmp_path / "Closed", 3)
    _make_images(tmp_path / "Open", 1)
    _make_images(tmp_path / "no_yawn", 2)
    _make_images(tmp_path / "yawn", 2)

    df = profiling.count_images_per_class(
        tmp_path, {"eyes": ["Closed", "Open"], "mouth": ["no_yawn", "yawn"]}
    )

    assert df["n_images"].tolist() == [3, 1, 2, 2]
    assert df["share"].tolist() == pytest.approx([0.75, 0.25, 0.5, 0.5])
    assert df["task"].tolist() == ["eyes", "eyes", "mouth", "mouth"]


def test_count_images_per_class_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        profiling.count_images_per_class(tmp_path, {"eyes": ["Closed"]})


def test_task_classes_from_config():
    config = {"dataset": {"eye_classes": ["Closed", "Open"], "mouth_classes": ["no_yawn", "yawn"]}}
    assert profiling.task_classes_from_config(config) == {
        "eyes": ["Closed", "Open"],
        "mouth": ["no_yawn", "yawn"],
    }
