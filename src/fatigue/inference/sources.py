"""Frame sources for the inference script: a video file, a folder of
images in name order, or a folder in *numeric* order (the raw YawDD frames
are numbered, so sorting by the trailing integer replays a clip).

Video decoding uses OpenCV (``cv2``), which MediaPipe installs as a
dependency in the runtime environment; it is imported lazily so the
folder path works without it.
"""

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from fatigue.data.profiling import IMAGE_EXTENSIONS, filename_number


class StridedBuffer:
    """Keep a bounded, evenly spaced sample of a stream of unknown length.

    Items are kept every ``stride`` steps; when the buffer exceeds
    ``capacity`` every other kept item is dropped and the stride doubles,
    so memory stays bounded and the kept items stay spread over the whole
    stream. Used to pick example frames without holding every frame.
    """

    def __init__(self, capacity: int):
        if capacity < 2:
            raise ValueError("capacity must be at least 2")
        self.capacity = capacity
        self.stride = 1
        self.items: list = []
        self._seen = 0

    def push(self, item) -> None:
        if self._seen % self.stride == 0:
            self.items.append(item)
            if len(self.items) > self.capacity:
                self.items = self.items[::2]
                self.stride *= 2
        self._seen += 1

    def sample(self, n: int) -> list:
        """Up to ``n`` kept items, evenly spaced, in stream order."""
        if not self.items:
            return []
        picks = np.linspace(0, len(self.items) - 1, min(n, len(self.items))).astype(int)
        return [self.items[i] for i in dict.fromkeys(picks)]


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
