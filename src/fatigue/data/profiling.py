"""Data understanding: profile the raw dataset before touching it.

Step 1 (this module so far): how many images does each class folder hold?
Later steps will add image sizes, duplicate detection and filename patterns.
"""

from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(directory: Path) -> list[Path]:
    """Return the image files directly inside ``directory``, sorted by name."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_images_per_class(raw_data: Path, task_classes: dict[str, list[str]]) -> pd.DataFrame:
    """Count the images in each class folder.

    ``task_classes`` maps a task name (e.g. ``"eyes"``) to its class folder
    names (e.g. ``["Closed", "Open"]``). Returns one row per class with the
    task, the class, the number of images and the share within its task.
    """
    rows = []
    for task, classes in task_classes.items():
        for class_name in classes:
            folder = raw_data / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Class folder not found: {folder}")
            rows.append({"task": task, "class": class_name, "n_images": len(list_images(folder))})

    df = pd.DataFrame(rows)
    df["share"] = df["n_images"] / df.groupby("task")["n_images"].transform("sum")
    return df


def task_classes_from_config(config: dict) -> dict[str, list[str]]:
    """Read the eye and mouth class lists from the project configuration."""
    return {
        "eyes": config["dataset"]["eye_classes"],
        "mouth": config["dataset"]["mouth_classes"],
    }
