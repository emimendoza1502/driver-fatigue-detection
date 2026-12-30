"""Tests for fatigue.inference.demo (Pillow only)."""

import numpy as np
import pytest
from PIL import Image

from fatigue.data.figures import TASK_COLOURS
from fatigue.inference.demo import annotate_frame, save_gif
from fatigue.inference.monitor import MonitorState
from fatigue.inference.plots import STATE_COLOURS


def make_state(name: str = "alert", perclos: float = 0.1, yawning: bool = False) -> MonitorState:
    return MonitorState(frame_index=0, state=name, perclos=perclos, yawning=yawning, n_estimates=40,
                        eye_prob=0.2, mouth_prob=0.7)


def hex_rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def test_annotate_frame_resizes_to_width_and_keeps_aspect():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = annotate_frame(frame, {}, make_state(), width=320)
    assert out.size == (320, 240)
    assert out.mode == "RGB"


def test_annotate_frame_draws_boxes_in_scaled_coordinates():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = annotate_frame(frame, {"mouth": (200, 300, 400, 400)}, make_state(), width=320)
    # Half scale: the box spans x 100..200, y 150..200 in the output.
    assert out.getpixel((100, 175)) == hex_rgb(TASK_COLOURS["mouth"])
    assert out.getpixel((150, 175)) == (0, 0, 0)


def test_annotate_frame_banner_shows_state_colour():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = annotate_frame(frame, {}, make_state("drowsy", yawning=True), width=320)
    assert out.getpixel((318, 2)) == hex_rgb(STATE_COLOURS["drowsy"])


def test_annotate_frame_accepts_missing_estimates():
    state = MonitorState(frame_index=0, state="no_face", perclos=float("nan"), yawning=False,
                         n_estimates=0, eye_prob=float("nan"), mouth_prob=float("nan"))
    out = annotate_frame(Image.new("RGB", (100, 80)), {}, state, width=100)
    assert out.size == (100, 80)


def test_save_gif_writes_every_frame_at_the_requested_rate(tmp_path):
    frames = [Image.new("RGB", (32, 24), (40 * i, 0, 0)) for i in range(5)]
    out = save_gif(frames, tmp_path / "sub" / "demo.gif", fps=10)
    with Image.open(out) as gif:
        assert gif.n_frames == 5
        assert gif.info["duration"] == 100
        assert gif.info["loop"] == 0


def test_save_gif_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        save_gif([], tmp_path / "empty.gif", fps=10)
    with pytest.raises(ValueError):
        save_gif([Image.new("RGB", (4, 4))], tmp_path / "zero.gif", fps=0)
