"""Tests for fatigue.data.cropping (geometry only; MediaPipe is optional)."""

import numpy as np
import pytest
from PIL import Image

from fatigue.data import cropping


def test_bbox_from_points_pads_and_clips():
    points = np.array([[10.0, 20.0], [30.0, 40.0]])
    # 20 px wide and tall, 50% margin -> 10 px of padding each side
    assert cropping.bbox_from_points(points, 100, 100, 0.5) == (0, 10, 40, 50)
    # clipped at the image border
    assert cropping.bbox_from_points(points, 35, 45, 0.5) == (0, 10, 35, 45)


def test_bbox_area_ratio():
    assert cropping.bbox_area_ratio((0, 0, 50, 50), 100, 100) == 0.25
    assert cropping.bbox_area_ratio((10, 10, 10, 20), 100, 100) == 0.0


def _landmarks_with_region(region: str, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """478 landmarks somewhere in the middle, with ``region`` spanning a box."""
    landmarks = np.full((478, 2), 0.5)
    idx = cropping.REGIONS[region]
    landmarks[idx] = [x0, y0]
    landmarks[idx[-1]] = [x1, y1]
    return landmarks


def test_region_box_no_face():
    box, status, area = cropping.region_box(None, "mouth", 640, 480, 0.35, 0.05)
    assert box is None and status == cropping.STATUS_NO_FACE
    assert np.isnan(area)


def test_region_box_cropped():
    landmarks = _landmarks_with_region("mouth", 0.4, 0.6, 0.6, 0.8)
    box, status, area = cropping.region_box(landmarks, "mouth", 640, 480, 0.0, 0.01)
    assert status == cropping.STATUS_CROPPED
    assert box == (256, 288, 384, 384)
    assert area == pytest.approx(128 * 96 / (640 * 480))


def test_region_box_too_small_reports_candidate_area():
    landmarks = _landmarks_with_region("eyes", 0.50, 0.50, 0.52, 0.52)
    box, status, area = cropping.region_box(landmarks, "eyes", 200, 200, 0.35, 0.05)
    assert box is None and status == cropping.STATUS_BOX_TOO_SMALL
    assert 0 < area < 0.05


def test_crop_and_resize():
    image = Image.new("RGB", (100, 50), "white")
    image.paste("black", (0, 0, 50, 50))
    out = cropping.crop_and_resize(image, (0, 0, 50, 50), (8, 8))
    assert out.size == (8, 8)
    assert out.getpixel((4, 4)) == (0, 0, 0)
    whole = cropping.crop_and_resize(image, None, (10, 5))
    assert whole.size == (10, 5)


def test_process_image_with_stub_detector(tmp_path):
    class Stub:
        def detect(self, image):
            return _landmarks_with_region("mouth", 0.25, 0.25, 0.75, 0.75)

    src = tmp_path / "in.jpg"
    Image.new("RGB", (80, 80), "gray").save(src)
    dst = tmp_path / "out" / "in.jpg"
    row = cropping.process_image(src, dst, "mouth", Stub(), (16, 16), 0.0, 0.05)
    assert dst.exists()
    assert Image.open(dst).size == (16, 16)
    assert row["status"] == cropping.STATUS_CROPPED
    assert row["box"] == "20,20,60,60"
    assert row["box_area_ratio"] == pytest.approx(0.25)
    assert row["saved"] is True


def test_process_image_fallback_policies(tmp_path):
    class NoFace:
        def detect(self, image):
            return None

    src = tmp_path / "in.jpg"
    Image.new("RGB", (80, 80), "gray").save(src)

    kept = tmp_path / "kept.jpg"
    row = cropping.process_image(src, kept, "eyes", NoFace(), (16, 16), 0.35, 0.05,
                                 fallback=cropping.FALLBACK_WHOLE_IMAGE)
    assert row["status"] == cropping.STATUS_NO_FACE and row["saved"] is True
    assert kept.exists() and np.isnan(row["box_area_ratio"])

    dropped = tmp_path / "dropped.jpg"
    row = cropping.process_image(src, dropped, "mouth", NoFace(), (16, 16), 0.35, 0.05,
                                 fallback=cropping.FALLBACK_EXCLUDE)
    assert row["status"] == cropping.STATUS_NO_FACE and row["saved"] is False
    assert not dropped.exists()

    with pytest.raises(ValueError):
        cropping.process_image(src, dropped, "mouth", NoFace(), (16, 16), 0.35, 0.05, fallback="skip")


def test_landmark_detector_on_real_face(tmp_path):
    """Runs only where MediaPipe is installed (the fatigue-prep environment)."""
    pytest.importorskip("mediapipe")
    from pathlib import Path
    raw = Path("D:/Dissertation_FatigueDetection/data/raw/train/yawn/1.jpg")
    if not raw.exists():
        pytest.skip("raw dataset not available")
    model = Path("D:/driver-fatigue-detection/outputs/models/face_landmarker.task")
    detector = cropping.LandmarkDetector(model, 0.4)
    try:
        landmarks = detector.detect(Image.open(raw))
    finally:
        detector.close()
    assert landmarks is not None and landmarks.shape == (478, 2)
    assert ((landmarks >= 0) & (landmarks <= 1)).all()
