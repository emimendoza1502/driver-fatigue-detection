"""Tests for fatigue.inference (no TensorFlow or MediaPipe needed)."""

import math

import numpy as np
import pytest
from PIL import Image

from fatigue.data.cropping import LEFT_EYE, MOUTH, RIGHT_EYE
from fatigue.inference import monitor as mon
from fatigue.inference import pipeline, sources


class StubLandmarker:
    """Face with the left eye top-left, right eye top-right, mouth bottom."""

    def __init__(self, found: bool = True):
        self.found = found

    def detect(self, image):
        if not self.found:
            return None
        lm = np.full((478, 2), 0.5)
        lm[LEFT_EYE] = [0.30, 0.35]
        lm[LEFT_EYE[-1]] = [0.40, 0.40]
        lm[RIGHT_EYE] = [0.60, 0.35]
        lm[RIGHT_EYE[-1]] = [0.70, 0.40]
        lm[MOUTH] = [0.40, 0.70]
        lm[MOUTH[-1]] = [0.60, 0.80]
        return lm


def _mean_model(batch):
    """A 'model' whose probability is the mean red intensity of each crop."""
    return np.asarray(batch)[..., 0].mean(axis=(1, 2)) / 255.0


def _frame():
    image = Image.new("RGB", (200, 100), (0, 0, 0))
    image.paste((255, 0, 0), (55, 30, 85, 45))     # bright left eye region -> "closed"
    image.paste((0, 0, 0), (115, 30, 145, 45))     # dark right eye -> "open"
    image.paste((255, 0, 0), (75, 65, 125, 85))    # bright mouth -> "yawn"
    return np.asarray(image)


def test_predict_frame_crops_each_region_and_averages_eyes():
    det = pipeline.FatigueDetector(StubLandmarker(), _mean_model, _mean_model, (16, 16), 0.0)
    result = det.predict_frame(_frame())
    assert result.status == pipeline.STATUS_OK and result.has_estimate
    # The squared left-eye box (20x20) holds the 20x15 red patch: mean red 0.75
    assert 0.6 < result.left_eye_prob < 0.9 and result.right_eye_prob < 0.1
    assert result.eye_prob == pytest.approx((result.left_eye_prob + result.right_eye_prob) / 2)
    assert result.mouth_prob > 0.9
    assert result.boxes["left_eye"] == (60, 28, 80, 48)      # squared around the 20x5 strip
    assert result.boxes["mouth"] == (80, 70, 120, 80)        # mouth keeps its aspect


def test_predict_frame_no_face_gives_no_estimate():
    det = pipeline.FatigueDetector(StubLandmarker(found=False), _mean_model, _mean_model, (16, 16), 0.35)
    result = det.predict_frame(_frame())
    assert result.status == pipeline.STATUS_NO_FACE
    assert not result.has_estimate and math.isnan(result.eye_prob) and math.isnan(result.mouth_prob)


def _result(eye, mouth):
    return pipeline.FrameResult(pipeline.STATUS_OK, eye_prob=eye, mouth_prob=mouth)


def test_monitor_perclos_and_states():
    m = mon.FatigueMonitor(window_frames=4, eye_closed_threshold=0.5, perclos_drowsy=0.5,
                           yawn_threshold=0.5, yawn_min_frames=3)
    states = [m.update(_result(e, 0.1)) for e in (0.9, 0.1, 0.1, 0.1)]
    assert [s.perclos for s in states] == pytest.approx([1.0, 0.5, 1 / 3, 0.25])
    assert [s.state for s in states] == ["drowsy", "drowsy", "alert", "alert"]
    # window slides: four closed frames -> PERCLOS 1
    for _ in range(4):
        s = m.update(_result(0.9, 0.1))
    assert s.perclos == 1.0 and s.state == "drowsy" and s.n_estimates == 4


def test_monitor_warm_up_before_perclos_counts():
    m = mon.FatigueMonitor(4, 0.5, 0.5, 0.5, 3, perclos_min_frames=3)
    states = [m.update(_result(0.9, 0.1)) for _ in range(3)]
    assert [s.state for s in states] == ["warming_up", "warming_up", "drowsy"]
    # a yawn overrides the warm-up
    m.reset()
    for _ in range(3):
        s = m.update(_result(0.1, 0.9))
    assert s.state == "drowsy" and s.yawning
    with pytest.raises(ValueError):
        mon.FatigueMonitor(4, 0.5, 0.5, 0.5, 3, perclos_min_frames=5)


def test_monitor_yawn_requires_consecutive_frames_and_ignores_gaps():
    m = mon.FatigueMonitor(4, 0.5, 0.9, 0.5, yawn_min_frames=3)
    assert not m.update(_result(0.1, 0.9)).yawning
    assert not m.update(_result(0.1, 0.9)).yawning
    assert m.update(_result(0.1, 0.9)).yawning                      # third in a row
    s = m.update(pipeline.FrameResult(pipeline.STATUS_NO_FACE))    # gap keeps the run
    assert s.yawning and s.state == "drowsy"
    s = m.update(_result(0.1, 0.1))                                 # open mouth breaks it
    assert not s.yawning and s.state == "alert"


def test_monitor_no_face_window():
    m = mon.FatigueMonitor(3, 0.5, 0.5, 0.5, 2)
    s = m.update(pipeline.FrameResult(pipeline.STATUS_NO_FACE))
    assert s.state == "no_face" and math.isnan(s.perclos) and s.n_estimates == 0
    with pytest.raises(ValueError):
        mon.FatigueMonitor(0, 0.5, 0.5, 0.5, 2)


def test_monitor_from_config():
    cfg = {"deployment": {"window_frames": 30, "eye_closed_threshold": 0.5, "perclos_drowsy": 0.3,
                          "yawn_threshold": 0.5, "yawn_min_frames": 15, "perclos_min_frames": 10}}
    m = mon.monitor_from_config(cfg)
    assert m.window_frames == 30 and m.yawn_min_frames == 15 and m.perclos_min_frames == 10


def test_image_folder_numeric_order(tmp_path):
    for name in ["10.jpg", "2.jpg", "1.jpg", "notes.txt"]:
        if name.endswith(".jpg"):
            Image.new("RGB", (4, 4)).save(tmp_path / name)
        else:
            (tmp_path / name).write_text("x")
    names = [n for n, _ in sources.image_folder(tmp_path)]
    assert names == ["1.jpg", "2.jpg", "10.jpg"]
    assert [n for n, _ in sources.image_folder(tmp_path, numeric_order=False)] == ["1.jpg", "10.jpg", "2.jpg"]
    with pytest.raises(FileNotFoundError):
        list(sources.open_source(str(tmp_path / "missing")))


def test_square_box():
    assert pipeline.square_box((60, 35, 80, 40), 200, 100) == (60, 28, 80, 48)
    assert pipeline.square_box((0, 0, 10, 4), 200, 100) == (0, 0, 10, 10)          # clipped at the top
    assert pipeline.square_box((190, 90, 200, 100), 200, 100) == (190, 90, 200, 100)


def test_strided_buffer_stays_bounded_and_evenly_spaced():
    buf = sources.StridedBuffer(capacity=4)
    for i in range(100):
        buf.push(i)
    assert len(buf.items) <= 4
    assert buf.items == sorted(buf.items)
    assert buf.stride >= 16                       # doubled at least four times
    sample = buf.sample(3)
    assert len(sample) == min(3, len(buf.items)) and sample == sorted(sample)
    assert sources.StridedBuffer(2).sample(5) == []
    with pytest.raises(ValueError):
        sources.StridedBuffer(1)


def test_video_file_yields_rgb_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(6):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        frame[..., 0] = 200                       # blue in BGR -> must come back as blue in RGB
        writer.write(frame)
    writer.release()

    frames = list(sources.video_file(path, every_nth=2))
    assert [k for k, _ in frames] == ["0", "2", "4"]
    image = frames[0][1]
    assert image.shape == (24, 32, 3) and image[..., 2].mean() > image[..., 0].mean()
    assert [k for k, _ in sources.open_source(str(path))][:2] == ["0", "1"]
