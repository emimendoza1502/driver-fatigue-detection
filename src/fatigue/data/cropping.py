"""Crop the eye or mouth region out of an image using face landmarks.

MediaPipe's FaceLandmarker returns 478 normalised landmarks. A region is
the padded bounding box of a subset of them. Two things can go wrong:

* no face is found (``no_face``);
* a face is found but the region box covers less than
  ``min_bbox_area_ratio`` of the image (``box_too_small``), which on an
  already-cropped eye image means the detection was spurious.

What happens then is a per-task policy (``fallback``): ``"whole_image"``
keeps the image uncropped, which is right for the eye images because most
of them are already single-eye crops; ``"exclude"`` drops the image, which
is right for the mouth frames because a full 640x480 frame is not a mouth
crop and would teach the model the scene instead of the mouth.

The geometry here is pure NumPy so it can be tested without MediaPipe;
only :class:`LandmarkDetector` imports it, lazily.
"""

from pathlib import Path

import numpy as np
from PIL import Image

# FaceLandmarker (Face Mesh topology) indices. Eye contours and the outer
# and inner lip corners / midpoints.
LEFT_EYE = [33, 133, 160, 159, 158, 144, 145, 153]
RIGHT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]
MOUTH = [61, 291, 0, 17, 78, 308, 13, 14, 87, 317]

REGIONS = {
    "eyes": LEFT_EYE + RIGHT_EYE,
    "mouth": MOUTH,
}

STATUS_CROPPED = "cropped"
STATUS_NO_FACE = "no_face"
STATUS_BOX_TOO_SMALL = "box_too_small"

FALLBACK_WHOLE_IMAGE = "whole_image"
FALLBACK_EXCLUDE = "exclude"
FALLBACKS = (FALLBACK_WHOLE_IMAGE, FALLBACK_EXCLUDE)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def bbox_from_points(points: np.ndarray, width: int, height: int,
                     margin_ratio: float) -> tuple[int, int, int, int]:
    """Padded, clipped integer box ``(x0, y0, x1, y1)`` around pixel points."""
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    pad_x = (x_max - x_min) * margin_ratio
    pad_y = (y_max - y_min) * margin_ratio
    x0 = int(max(0, np.floor(x_min - pad_x)))
    y0 = int(max(0, np.floor(y_min - pad_y)))
    x1 = int(min(width, np.ceil(x_max + pad_x)))
    y1 = int(min(height, np.ceil(y_max + pad_y)))
    return x0, y0, x1, y1


def bbox_area_ratio(bbox: tuple[int, int, int, int], width: int, height: int) -> float:
    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0) / (width * height)


def region_box(landmarks: np.ndarray | None, region: str, width: int, height: int,
               margin_ratio: float, min_bbox_area_ratio: float):
    """Decide the crop box for one image.

    ``landmarks`` is an ``(n, 2)`` array of normalised coordinates or None.
    Returns ``(box or None, status, candidate_area_ratio)``. The area ratio
    is that of the box the landmarks proposed, reported even when the box
    is rejected so the threshold can be audited; NaN when no face was found.
    """
    if landmarks is None:
        return None, STATUS_NO_FACE, float("nan")
    points = landmarks[REGIONS[region]] * np.array([width, height])
    box = bbox_from_points(points, width, height, margin_ratio)
    area_ratio = bbox_area_ratio(box, width, height)
    if area_ratio < min_bbox_area_ratio:
        return None, STATUS_BOX_TOO_SMALL, area_ratio
    return box, STATUS_CROPPED, area_ratio


def crop_and_resize(image: Image.Image, box, size: tuple[int, int]) -> Image.Image:
    """Crop ``image`` to ``box`` (or keep it whole) and resize to ``size``."""
    region = image if box is None else image.crop(box)
    return region.resize(size, Image.Resampling.LANCZOS)


class LandmarkDetector:
    """Thin wrapper around MediaPipe's FaceLandmarker (image mode).

    The model file is downloaded to ``model_path`` on first use.
    """

    def __init__(self, model_path: Path, min_detection_confidence: float):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = Path(model_path)
        if not model_path.exists():
            self.download_model(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def download_model(model_path: Path, url: str = MODEL_URL) -> None:
        import urllib.request

        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model to {model_path} ...")
        urllib.request.urlretrieve(url, model_path)

    def detect(self, image: Image.Image) -> np.ndarray | None:
        """``(478, 2)`` normalised landmark coordinates, or None if no face."""
        rgb = np.ascontiguousarray(np.asarray(image.convert("RGB")))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        face = result.face_landmarks[0]
        return np.array([[lm.x, lm.y] for lm in face], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()


def process_image(src: Path, dst: Path, region: str, detector: LandmarkDetector,
                  size: tuple[int, int], margin_ratio: float, min_bbox_area_ratio: float,
                  fallback: str = FALLBACK_WHOLE_IMAGE) -> dict:
    """Crop one image to ``region`` and save it to ``dst``.

    When no usable box is found, ``fallback`` decides: ``"whole_image"``
    saves the image uncropped, ``"exclude"`` saves nothing. Returns a
    manifest row with ``status``, ``box_area_ratio``, ``box`` and ``saved``.
    """
    if fallback not in FALLBACKS:
        raise ValueError(f"fallback must be one of {FALLBACKS}, got {fallback!r}")
    with Image.open(src) as image:
        image = image.convert("RGB")
        width, height = image.size
        landmarks = detector.detect(image)
        box, status, area_ratio = region_box(landmarks, region, width, height,
                                             margin_ratio, min_bbox_area_ratio)
        saved = box is not None or fallback == FALLBACK_WHOLE_IMAGE
        if saved:
            out = crop_and_resize(image, box, size)
    if saved:
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst, quality=95)
    return {
        "status": status,
        "box_area_ratio": area_ratio,
        "box": "" if box is None else ",".join(map(str, box)),
        "saved": saved,
    }
