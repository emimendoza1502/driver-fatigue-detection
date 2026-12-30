"""Annotated frames and a looping GIF, for a short demo of the detector.

Drawing uses Pillow only, so it is tested without TensorFlow or MediaPipe;
``scripts/make_demo_gif.py`` feeds it the real detector and monitor.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fatigue.data.figures import TASK_COLOURS
from fatigue.inference.monitor import MonitorState
from fatigue.inference.plots import STATE_COLOURS

STATE_LABELS = {"alert": "ALERT", "drowsy": "DROWSY", "warming_up": "WARMING UP", "no_face": "NO FACE"}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def _fmt(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.2f}"


def annotate_frame(image: np.ndarray | Image.Image, boxes: dict, state: MonitorState,
                   width: int = 480) -> Image.Image:
    """The frame resized to ``width`` (aspect kept), with the eye and mouth
    crop boxes and a banner showing the monitor state and probabilities.

    ``boxes`` are in the pixel coordinates of the original frame, as in
    ``FrameResult.boxes``; an empty dict (no face) draws no boxes.
    """
    frame = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    frame = frame.convert("RGB")
    scale = width / frame.width
    frame = frame.resize((width, max(1, round(frame.height * scale))), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(frame)

    line = max(2, round(width / 240))
    for name, (x0, y0, x1, y1) in boxes.items():
        colour = TASK_COLOURS["mouth"] if name == "mouth" else TASK_COLOURS["eyes"]
        draw.rectangle([x0 * scale, y0 * scale, x1 * scale, y1 * scale], outline=colour, width=line)

    banner = max(24, round(frame.height * 0.16))
    draw.rectangle([0, 0, width, banner], fill=STATE_COLOURS.get(state.state, STATE_COLOURS["no_face"]))
    label = STATE_LABELS.get(state.state, state.state.upper()) + (" (yawn)" if state.yawning else "")
    details = (f"P(eyes closed) {_fmt(state.eye_prob)}   P(yawn) {_fmt(state.mouth_prob)}   "
               f"PERCLOS {_fmt(state.perclos)}")
    draw.text((8, round(banner * 0.06)), label, fill="white", font=_font(round(banner * 0.45)))
    draw.text((8, round(banner * 0.60)), details, fill="white", font=_font(round(banner * 0.27)))
    return frame


def save_gif(frames: list[Image.Image], out: Path, fps: float) -> Path:
    """Write ``frames`` as a looping GIF that plays at ``fps``."""
    if not frames:
        raise ValueError("no frames to save")
    if fps <= 0:
        raise ValueError("fps must be positive")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / fps),
                   loop=0, optimize=True)
    return out
