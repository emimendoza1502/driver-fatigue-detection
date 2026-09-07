"""Model definition: an ImageNet-pretrained backbone with a binary head.

Stage 1 trains only the head on top of a frozen backbone. Stage 2
(optional) unfreezes the top of the backbone at a much lower learning
rate. Augmentation and input scaling are layers of the model, so the
saved ``.keras`` file takes raw ``[0, 255]`` RGB and is self-contained.
"""

BACKBONES = {
    # name: (constructor path, rescale (scale, offset) to the backbone's input range)
    "mobilenet_v2": ("MobileNetV2", (1 / 127.5, -1.0)),
    "resnet50": ("ResNet50", None),   # uses its own preprocess (caffe-style); see below
}

METRIC_NAMES = ("loss", "accuracy", "auc", "precision", "recall")


def build_model(image_size: tuple[int, int], backbone: str, dropout: float,
                learning_rate: float, augment: bool = True, weights: str | None = "imagenet"):
    """Frozen ``backbone`` + global pooling + dropout + sigmoid unit."""
    import keras

    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}, got {backbone!r}")
    ctor_name, rescale = BACKBONES[backbone]
    width, height = image_size
    inputs = keras.Input(shape=(height, width, 3), name="image")

    x = inputs
    if augment:
        x = keras.layers.RandomFlip("horizontal", name="aug_flip")(x)
        x = keras.layers.RandomRotation(0.05, name="aug_rotate")(x)
        x = keras.layers.RandomZoom(0.1, name="aug_zoom")(x)
        x = keras.layers.RandomContrast(0.1, name="aug_contrast")(x)

    if rescale is not None:
        x = keras.layers.Rescaling(rescale[0], offset=rescale[1], name="rescale")(x)
    else:
        # ResNet50 expects BGR, mean-subtracted; Keras ships this as a function.
        x = keras.layers.Lambda(keras.applications.resnet50.preprocess_input, name="preprocess")(x)

    base = getattr(keras.applications, ctor_name)(
        include_top=False, weights=weights, input_shape=(height, width, 3))
    base.trainable = False
    x = base(x, training=False)   # keeps BatchNorm in inference mode even when fine-tuning
    x = keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="prob")(x)

    model = keras.Model(inputs, outputs, name=f"{backbone}_binary")
    compile_model(model, learning_rate)
    return model


def compile_model(model, learning_rate: float) -> None:
    import keras

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )


def backbone_of(model):
    """The pretrained sub-model inside ``model``."""
    import keras

    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("model has no backbone sub-model")


def unfreeze_top(model, from_layer: int, learning_rate: float) -> int:
    """Make backbone layers from index ``from_layer`` onwards trainable and
    recompile at ``learning_rate``. Returns the number of trainable layers."""
    base = backbone_of(model)
    base.trainable = True
    for layer in base.layers[:from_layer]:
        layer.trainable = False
    compile_model(model, learning_rate)
    return sum(layer.trainable for layer in base.layers)
