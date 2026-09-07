"""Frame sources for the inference script: a video file, a folder of
images in name order, or a folder in *numeric* order (the raw YawDD frames
are numbered, so sorting by the trailing integer replays a clip)."""

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from fatigue.data.profiling import IMAGE_EXTENSIONS, filename_number


def image_folder(folder: Path, numeric_order: bool = True) -> Iterator[tuple[str, np.ndarray]]:
    files = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if numeric_order:
        files.sort(key=lambda p: (filename_number(p) is None, filename_number(p) or 0, p.name))
    else:
        files.sort(key=lambda p: p.name)
    for path in files:
        with Image.open(path) as image:
            yield path.name, np.asarray(image.convert("RGB"))


def video_file(path: Path, every_nth: int = 1) -> Iterator[tuple[str, np.ndarray]]:
    """Frames of a video as RGB arrays, keyed by frame index."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every_nth == 0:
                yield str(index), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()


def open_source(source: str, every_nth: int = 1) -> Iterator[tuple[str, np.ndarray]]:
    path = Path(source)
    if path.is_dir():
        return image_folder(path)
    if path.is_file():
        return video_file(path, every_nth)
    raise FileNotFoundError(f"Source not found: {source}")
