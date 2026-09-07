"""Data understanding: profile the raw dataset before touching it.

Answers four questions, each of which drives a decision in ``config.yaml``:

1. How many images per class? (class balance)
2. What size are they? (are the eye crops already cropped? -> min_bbox_area_ratio)
3. Are there exact or near duplicates? (leakage risk -> group-aware split)
4. How are the files numbered? (contiguous blocks of frames -> group_gap)
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
NEAR_DUPLICATE_MAX_DISTANCE = 10  # Hamming distance on a 64-bit dHash
_TRAILING_NUMBER = re.compile(r"(\d+)$")


# ---------------------------------------------------------------------------
# 1. Listing and counting
# ---------------------------------------------------------------------------

def list_images(directory: Path) -> list[Path]:
    """Return the image files directly inside ``directory``, sorted by name."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def task_classes_from_config(config: dict) -> dict[str, list[str]]:
    """Read the eye and mouth class lists from the project configuration."""
    return {
        "eyes": config["dataset"]["eye_classes"],
        "mouth": config["dataset"]["mouth_classes"],
    }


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


# ---------------------------------------------------------------------------
# 2. Per-image records: size, bytes, exact hash, perceptual hash
# ---------------------------------------------------------------------------

def dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Difference hash: a 64-bit fingerprint that is stable under resizing
    and small compression changes, so near-identical frames hash close."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def filename_number(path: Path) -> int | None:
    """Trailing integer in the file stem (``_102.jpg`` -> 102), or None."""
    match = _TRAILING_NUMBER.search(path.stem)
    return int(match.group(1)) if match else None


def image_record(path: Path) -> dict:
    """Everything the profiling needs to know about one image file."""
    data = path.read_bytes()
    with Image.open(path) as img:
        width, height = img.size
        mode = img.mode
        fingerprint = dhash(img)
    return {
        "filename": path.name,
        "number": filename_number(path),
        "width": width,
        "height": height,
        "mode": mode,
        "bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
        "dhash": fingerprint,
    }


def profile_images(raw_data: Path, task_classes: dict[str, list[str]]) -> pd.DataFrame:
    """One row per image across every class folder."""
    rows = []
    for task, classes in task_classes.items():
        for class_name in classes:
            folder = raw_data / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Class folder not found: {folder}")
            for path in list_images(folder):
                rows.append({"task": task, "class": class_name, **image_record(path)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Summaries
# ---------------------------------------------------------------------------

def size_summary(images: pd.DataFrame) -> pd.DataFrame:
    """Per class: how many distinct sizes, the range, and the dominant size."""
    rows = []
    for (task, class_name), group in images.groupby(["task", "class"], sort=False):
        sizes = group["width"].astype(str) + "x" + group["height"].astype(str)
        top = sizes.value_counts()
        rows.append({
            "task": task,
            "class": class_name,
            "n_images": len(group),
            "n_distinct_sizes": sizes.nunique(),
            "min_width": group["width"].min(),
            "max_width": group["width"].max(),
            "min_height": group["height"].min(),
            "max_height": group["height"].max(),
            "median_width": group["width"].median(),
            "median_height": group["height"].median(),
            "most_common_size": top.index[0],
            "most_common_share": top.iloc[0] / len(group),
        })
    return pd.DataFrame(rows)


def exact_duplicates(images: pd.DataFrame) -> pd.DataFrame:
    """Files whose bytes are identical to another file (same md5).

    Adds a ``scope`` column: ``"within_class"`` if all copies share a class,
    ``"cross_class"`` if the same bytes appear under two labels of the same
    task (a labelling conflict), ``"cross_task"`` otherwise.
    """
    dupes = images[images.duplicated("md5", keep=False)].copy()
    if dupes.empty:
        dupes["scope"] = pd.Series(dtype=str)
        return dupes

    def scope(group: pd.DataFrame) -> str:
        if group["class"].nunique() == 1:
            return "within_class"
        if group["task"].nunique() == 1:
            return "cross_class"
        return "cross_task"

    scopes = {md5: scope(group) for md5, group in dupes.groupby("md5")}
    dupes["scope"] = dupes["md5"].map(scopes)
    return dupes.sort_values(["md5", "task", "class", "filename"]).reset_index(drop=True)


def consecutive_distances(images: pd.DataFrame) -> pd.DataFrame:
    """For each class, sort files by their number and compare each file with
    the next one: the gap in numbering and the dHash Hamming distance.

    Near-identical consecutive frames are the signature of video-derived data
    and the reason a random split leaks between train and test.
    """
    rows = []
    numbered = images.dropna(subset=["number"])
    for (task, class_name), group in numbered.groupby(["task", "class"], sort=False):
        group = group.sort_values("number")
        numbers = group["number"].astype(int).to_numpy()
        hashes = group["dhash"].to_numpy()
        for i in range(len(group) - 1):
            rows.append({
                "task": task,
                "class": class_name,
                "number": numbers[i],
                "next_number": numbers[i + 1],
                "gap": numbers[i + 1] - numbers[i],
                "distance": hamming(int(hashes[i]), int(hashes[i + 1])),
            })
    return pd.DataFrame(rows, columns=["task", "class", "number", "next_number", "gap", "distance"])


def near_duplicate_summary(distances: pd.DataFrame,
                           max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE) -> pd.DataFrame:
    """Per class: share of consecutive pairs that look like the same frame."""
    rows = []
    for (task, class_name), group in distances.groupby(["task", "class"], sort=False):
        near = group["distance"] <= max_distance
        rows.append({
            "task": task,
            "class": class_name,
            "n_pairs": len(group),
            "n_near_duplicate_pairs": int(near.sum()),
            "near_duplicate_share": near.mean(),
            "median_distance": group["distance"].median(),
        })
    return pd.DataFrame(rows)


def _hash_bits(hashes: np.ndarray) -> np.ndarray:
    """(n, 64) array of bits for a vector of 64-bit hashes."""
    as_bytes = np.asarray(hashes, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    return np.unpackbits(as_bytes, axis=1)


def pairwise_distances(hashes_a: np.ndarray, hashes_b: np.ndarray) -> np.ndarray:
    """Hamming distance between every hash in ``a`` and every hash in ``b``."""
    bits_a = _hash_bits(hashes_a)
    bits_b = _hash_bits(hashes_b)
    return (bits_a[:, None, :] != bits_b[None, :, :]).sum(axis=2)


def near_duplicate_pairs(images: pd.DataFrame,
                         max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE) -> pd.DataFrame:
    """Compare every image with every other image of the same task.

    Consecutive-file checks only find duplicates that sit next to each other
    in the numbering. This finds them wherever they are. One row per
    (class A, class B) pair within a task; A == B is the within-class case.
    """
    rows = []
    for task, group in images.groupby("task", sort=False):
        classes = list(group["class"].unique())
        for i, class_a in enumerate(classes):
            for class_b in classes[i:]:
                a = group[group["class"] == class_a]
                b = group[group["class"] == class_b]
                dist = pairwise_distances(a["dhash"].to_numpy(), b["dhash"].to_numpy())
                if class_a == class_b:
                    iu = np.triu_indices(len(a), k=1)
                    dist = dist[iu]
                    n_pairs = len(dist)
                    close = dist <= max_distance
                    involved = len(np.unique(np.concatenate([iu[0][close], iu[1][close]])))
                else:
                    n_pairs = dist.size
                    close = dist <= max_distance
                    involved = int((close.any(axis=1)).sum() + (close.any(axis=0)).sum())
                rows.append({
                    "task": task,
                    "class_a": class_a,
                    "class_b": class_b,
                    "n_pairs": int(n_pairs),
                    "n_near_duplicate_pairs": int(close.sum()),
                    "n_identical_pairs": int((dist == 0).sum()),
                    "n_images_involved": involved,
                })
    return pd.DataFrame(rows)


def similarity_components(hashes: np.ndarray, max_distance: int) -> np.ndarray:
    """Label each hash with the id of its connected component, where two
    hashes are connected when their distance is at most ``max_distance``.

    Components link look-alike images regardless of class or numbering; a
    split that keeps every component on one side cannot leak between train
    and test through near-duplicates.
    """
    n = len(hashes)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    close = pairwise_distances(hashes, hashes) <= max_distance
    for i, j in zip(*np.nonzero(np.triu(close, k=1))):
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def component_summary(images: pd.DataFrame, thresholds: tuple[int, ...] = (4, 6, 8, 10)) -> pd.DataFrame:
    """Per task and threshold: how many components, how big is the largest.

    Used to choose ``similarity_max_distance``: too high and everything
    collapses into one giant component (useless for splitting); too low and
    consecutive frames of one clip end up in different components (leakage).
    """
    rows = []
    for task, group in images.groupby("task", sort=False):
        hashes = group["dhash"].to_numpy()
        for threshold in thresholds:
            labels = similarity_components(hashes, threshold)
            sizes = np.bincount(labels)
            rows.append({
                "task": task,
                "max_distance": threshold,
                "n_images": len(group),
                "n_components": len(sizes),
                "n_singletons": int((sizes == 1).sum()),
                "median_size": float(np.median(sizes)),
                "largest_size": int(sizes.max()),
                "largest_share": sizes.max() / len(group),
            })
    return pd.DataFrame(rows)


def similarity_blocks(images: pd.DataFrame, group_gap: int,
                      max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE) -> pd.DataFrame:
    """Group files into runs of look-alike consecutive frames.

    Files are sorted by number within each class. A new block starts when the
    numbering jumps by more than ``group_gap`` *or* the dHash distance to the
    previous file exceeds ``max_distance``. Unlike :func:`filename_blocks`,
    this still separates clips when the numbering is continuous.
    """
    rows = []
    numbered = images.dropna(subset=["number"])
    for (task, class_name), group in numbered.groupby(["task", "class"], sort=False):
        group = group.sort_values("number")
        numbers = group["number"].astype(int).to_numpy()
        hashes = group["dhash"].to_numpy()
        if len(numbers) == 0:
            continue
        distances = np.array([hamming(int(hashes[i]), int(hashes[i + 1])) for i in range(len(hashes) - 1)])
        new_block = (np.diff(numbers) > group_gap) | (distances > max_distance)
        starts = np.flatnonzero(new_block) + 1
        for block_id, chunk in enumerate(np.split(numbers, starts)):
            rows.append({
                "task": task,
                "class": class_name,
                "block": block_id,
                "first": int(chunk[0]),
                "last": int(chunk[-1]),
                "size": len(chunk),
            })
    return pd.DataFrame(rows)


def filename_blocks(images: pd.DataFrame, group_gap: int) -> pd.DataFrame:
    """Group files into blocks of contiguous numbering.

    A new block starts whenever the numbering jumps by more than
    ``group_gap``. Returns one row per block with its range and size; this is
    the grouping the split phase will keep on one side of train/test.
    """
    rows = []
    numbered = images.dropna(subset=["number"])
    for (task, class_name), group in numbered.groupby(["task", "class"], sort=False):
        numbers = np.sort(group["number"].astype(int).to_numpy())
        if len(numbers) == 0:
            continue
        starts = np.flatnonzero(np.diff(numbers) > group_gap) + 1
        for block_id, chunk in enumerate(np.split(numbers, starts)):
            rows.append({
                "task": task,
                "class": class_name,
                "block": block_id,
                "first": int(chunk[0]),
                "last": int(chunk[-1]),
                "size": len(chunk),
            })
    return pd.DataFrame(rows)


def block_summary(blocks: pd.DataFrame) -> pd.DataFrame:
    """Per class: number of blocks and their size distribution."""
    rows = []
    for (task, class_name), group in blocks.groupby(["task", "class"], sort=False):
        rows.append({
            "task": task,
            "class": class_name,
            "n_blocks": len(group),
            "n_images": int(group["size"].sum()),
            "min_block": int(group["size"].min()),
            "median_block": float(group["size"].median()),
            "max_block": int(group["size"].max()),
            "largest_block_share": group["size"].max() / group["size"].sum(),
        })
    return pd.DataFrame(rows)
