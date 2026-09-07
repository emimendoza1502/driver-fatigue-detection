"""Frame-level inference: from an RGB frame to eye and mouth probabilities.

The pipeline mirrors training exactly: MediaPipe landmarks, the same
region indices and margin as ``fatigue.data.cropping``, resize to the
training size, and the saved models (which contain their own input
scaling). Each eye is cropped on its own, because the eye training data
are single-eye crops; the two probabilities are averaged.

Decided in the second iteration (docs/07, 7.5): a frame without a
detected face yields *no estimate*, never a prediction on the whole
frame.

Models are injected as callables ``(N, H, W, 3) float32 -> (N,) probs`` so
the pipeline can be tested without TensorFlow.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from fatigue.data.cropping import LEFT_EYE, MOUTH, RIGHT_EYE, bbox_from_points

Predictor = Callable[[np.ndarray], np.ndarray]

STATUS_OK = "ok"
STATUS_NO_FACE = "no_face"


@dataclass
class FrameResult:
    status: str
    eye_prob: float = float("nan")        # P(eyes closed), mean of both eyes
    mouth_prob: float = float("nan")      # P(yawn)
    left_eye_prob: float = float("nan")
    right_eye_prob: float = float("nan")
    boxes: dict = field(default_factory=dict)

    @property
    def has_estimate(self) -> bool:
        return self.status == STATUS_OK


def square_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Grow the shorter side of ``box`` so it becomes square around its
    centre, clipped to the image."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = int(max(0, round(cx - side / 2)))
    ny0 = int(max(0, round(cy - side / 2)))
    return nx0, ny0, int(min(width, nx0 + side)), int(min(height, ny0 + side))


def crop_region(image: Image.Image, landmarks: np.ndarray, indices: list[int],
                margin_ratio: float, size: tuple[int, int],
                square: bool = False) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Padded crop of ``indices`` resized to ``size``; returns array and box.

    ``square`` makes the box square before cropping. The eye training
    images are roughly square crops of one eye (docs/02, 2.2), whereas the
    padded landmark box of an eye is a thin strip; a square box keeps the
    inference input close to what the eye model saw in training.
    """
    width, height = image.size
    points = landmarks[indices] * np.array([width, height])
    box = bbox_from_points(points, width, height, margin_ratio)
    if square:
        box = square_box(box, width, height)
    crop = image.crop(box).resize(size, Image.Resampling.LANCZOS)
    return np.asarray(crop, dtype=np.float32), box


class FatigueDetector:
    """Per-frame eye-closure and yawn probabilities."""

    def __init__(self, landmarker, eye_model: Predictor, mouth_model: Predictor,
                 image_size: tuple[int, int], margin_ratio: float):
        self.landmarker = landmarker
        self.eye_model = eye_model
        self.mouth_model = mouth_model
        self.image_size = image_size
        self.margin_ratio = margin_ratio

    def predict_frame(self, frame: np.ndarray | Image.Image) -> FrameResult:
        image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame)).convert("RGB")
        landmarks = self.landmarker.detect(image)
        if landmarks is None:
            return FrameResult(STATUS_NO_FACE)

        left, left_box = crop_region(image, landmarks, LEFT_EYE, self.margin_ratio, self.image_size, square=True)
        right, right_box = crop_region(image, landmarks, RIGHT_EYE, self.margin_ratio, self.image_size, square=True)
        mouth, mouth_box = crop_region(image, landmarks, MOUTH, self.margin_ratio, self.image_size)

        eye_probs = np.asarray(self.eye_model(np.stack([left, right]))).reshape(-1)
        mouth_prob = float(np.asarray(self.mouth_model(mouth[None])).reshape(-1)[0])
        return FrameResult(
            status=STATUS_OK,
            eye_prob=float(eye_probs.mean()),
            mouth_prob=mouth_prob,
            left_eye_prob=float(eye_probs[0]),
            right_eye_prob=float(eye_probs[1]),
            boxes={"left_eye": left_box, "right_eye": right_box, "mouth": mouth_box},
        )


# ---------------------------------------------------------------------------
# Loading the real components
# ---------------------------------------------------------------------------

def keras_ensemble(model_paths: list[Path]) -> Predictor:
    """Average of several saved Keras models, as a plain callable."""
    import keras

    import tensorflow as tf

    models = [keras.saving.load_model(p) for p in model_paths]
    # Compiled forward passes: model.predict() rebuilds its iterator on every
    # call and an eager call re-dispatches every layer, both of which cost
    # more than MobileNetV2 itself on a batch of one or two crops.
    signature = [tf.TensorSpec([None, *models[0].input_shape[1:]], tf.float32)]
    forwards = [tf.function(lambda x, m=m: m(x, training=False), input_signature=signature) for m in models]

    def predict(batch: np.ndarray) -> np.ndarray:
        x = tf.constant(np.ascontiguousarray(batch, dtype=np.float32))
        probs = [np.asarray(f(x)).reshape(-1) for f in forwards]
        return np.mean(probs, axis=0)

    return predict


def load_detector(config: dict, seeds: list[int] | None = None) -> FatigueDetector:
    """Build the detector from ``config.yaml``: landmarker model, the seed
    ensembles of both tasks, training image size and crop margin."""
    from fatigue.data.cropping import LandmarkDetector
    from fatigue.models.train import run_name

    paths = {k: Path(v) for k, v in config["paths"].items()}
    prep = config["preprocessing"]
    seeds = seeds or config["training"]["seeds"]
    landmarker = LandmarkDetector(paths["models"] / prep["landmarker_model"], prep["min_detection_confidence"])
    eye = keras_ensemble([paths["models"] / f"{run_name('eyes', s)}.keras" for s in seeds])
    mouth = keras_ensemble([paths["models"] / f"{run_name('mouth', s)}.keras" for s in seeds])
    return FatigueDetector(landmarker, eye, mouth, tuple(config["dataset"]["image_size"]), prep["margin_ratio"])
