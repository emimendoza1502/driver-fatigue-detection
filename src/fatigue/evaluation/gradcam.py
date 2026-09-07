"""Grad-CAM for the models of this project.

The saved model is ``image -> augmentation -> rescale -> backbone -> pool
-> dropout -> prob``. Grad-CAM needs the last convolutional feature map
of the backbone and the gradient of the output with respect to it, so the
model is walked in two parts: the layers before the backbone are applied
as-is, and the backbone is re-wrapped to expose its last activation.
"""

from pathlib import Path

import numpy as np

from fatigue.models.build import backbone_of

# Keyed by a substring of the Keras sub-model name ("mobilenetv2_1.00_224", "resnet50").
LAST_CONV = {"mobilenet": "out_relu", "resnet": "conv5_block3_out"}


def normalise(cam: np.ndarray) -> np.ndarray:
    """ReLU then scale to [0, 1]; all-zero maps stay all-zero."""
    cam = np.maximum(cam, 0)
    top = cam.max()
    return cam / top if top > 0 else cam


def resize_map(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a 2-D map to ``(width, height)``."""
    from PIL import Image

    image = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


class GradCAM:
    def __init__(self, model, last_conv: str | None = None):
        import keras
        import tensorflow as tf

        self._tf = tf
        self.model = model
        base = backbone_of(model)
        if last_conv is None:
            last_conv = next(v for k, v in LAST_CONV.items() if k in base.name)
        layers = model.layers
        base_index = next(i for i, layer in enumerate(layers) if layer is base)
        self.pre = list(layers[1:base_index])        # after the Input layer, before the backbone
        self.post = list(layers[base_index + 1:])    # pool, dropout, prob
        self.grad_model = keras.Model(base.inputs, [base.get_layer(last_conv).output, base.output])

    def __call__(self, image: np.ndarray, predicted_class: bool = True) -> tuple[np.ndarray, float]:
        """Heat map in [0, 1] at the image's size and P(positive) for one
        ``(H, W, 3)`` uint8/float RGB image in [0, 255].

        With ``predicted_class`` the map explains the class the model
        chose: P(positive) when it is at least 0.5, 1 - P(positive)
        otherwise. Without it the map always explains P(positive), which
        leaves negatives nearly blank.
        """
        tf = self._tf
        x = tf.convert_to_tensor(np.asarray(image, dtype=np.float32)[None])
        for layer in self.pre:
            x = layer(x, training=False)
        with tf.GradientTape() as tape:
            conv, feats = self.grad_model(x, training=False)
            tape.watch(conv)
            y = feats
            for layer in self.post:
                y = layer(y, training=False)
            prob = y[:, 0]
            target = prob
            if predicted_class and float(prob[0]) < 0.5:
                target = 1.0 - prob
        grads = tape.gradient(target, conv)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.reduce_sum(weights * conv, axis=-1)[0].numpy()
        height, width = image.shape[:2]
        return resize_map(normalise(cam), (width, height)), float(prob[0])


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a jet-coloured heat map over an RGB image; returns uint8."""
    import matplotlib

    colours = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * colours
    return np.clip(blended, 0, 255).astype(np.uint8)
