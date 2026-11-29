"""Transfer-learning model: pre-trained base (no top) + new classification head.

`--trainable-layers N` semantics (see set_trainable_layers):
    0   freeze the whole base (pure feature extraction)   <- default
    N>0 unfreeze the LAST N layers of the base (fine-tuning)
    -1  unfreeze every layer of the base
BatchNormalization layers always stay frozen, which is the recommended practice
when fine-tuning.
"""

from typing import Callable, Dict, Tuple

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# name -> (class in keras.applications, module holding its preprocess_input)
BASE_MODELS: Dict[str, Tuple[str, str]] = {
    "mobilenet_v2": ("MobileNetV2", "mobilenet_v2"),
    "resnet50": ("ResNet50", "resnet50"),
    "efficientnet_b0": ("EfficientNetB0", "efficientnet"),
    "densenet121": ("DenseNet121", "densenet"),
    "vgg16": ("VGG16", "vgg16"),
}


def _check_name(name: str) -> None:
    if name not in BASE_MODELS:
        raise ValueError(f"Unknown base model '{name}'. Choose from: {sorted(BASE_MODELS)}")


def get_preprocess_fn(name: str) -> Callable:
    """The preprocess_input function that matches the chosen base model."""
    _check_name(name)
    return getattr(getattr(keras.applications, BASE_MODELS[name][1]), "preprocess_input")


def set_trainable_layers(base, n: int) -> int:
    """Freeze/unfreeze layers of `base` in place and return how many layers are trainable.

    See the module docstring for the meaning of `n`. Values larger than the number
    of layers unfreeze everything.
    """
    if n < -1:
        raise ValueError("trainable layers must be -1 (all), 0 (none) or a positive number.")
    if n == 0:
        base.trainable = False
        return 0

    total = len(base.layers)
    unfreeze = total if (n == -1 or n >= total) else n
    base.trainable = True
    for index, layer in enumerate(base.layers):
        is_batch_norm = layer.__class__.__name__ == "BatchNormalization"
        layer.trainable = (index >= total - unfreeze) and not is_batch_norm
    return sum(1 for layer in base.layers if layer.trainable)


def count_params(model) -> Tuple[int, int]:
    """Return (trainable parameters, total parameters)."""
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    return trainable, total


def build_transfer_model(
    base_name: str,
    num_classes: int,
    img_size: Tuple[int, int] = (224, 224),
    trainable_layers: int = 0,
    weights: str = "imagenet",
    dropout: float = 0.3,
    head_units: int = 128,
):
    """Build (model, base): a pre-trained base without top layers plus a new head.

    weights: "imagenet" (download pre-trained weights) or "none" (random init).
    The base is called with training=False so its BatchNorm layers keep their
    pre-trained statistics, even when some layers are unfrozen.
    """
    _check_name(base_name)
    base_cls = getattr(keras.applications, BASE_MODELS[base_name][0])
    base = base_cls(
        include_top=False,
        weights=None if weights == "none" else weights,
        input_shape=(img_size[0], img_size[1], 3),
    )
    set_trainable_layers(base, trainable_layers)

    inputs = keras.Input(shape=(img_size[0], img_size[1], 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    if head_units > 0:
        x = layers.Dense(head_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name=f"{base_name}_classifier")
    return model, base
