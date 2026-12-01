import tensorflow as tf
from tensorflow.keras import layers, models

from .config import IMAGE_SIZE, NUM_CLASSES


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile a multi-class classifier; MSE is tracked as an extra metric."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.MeanSquaredError(name="mse"),
        ],
    )
    return model


def build_transfer_model(
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build EfficientNetB0 transfer-learning classifier."""
    inputs = layers.Input(shape=(image_size, image_size, 3), name="image")
    augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )
    x = augmentation(inputs)

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=(image_size, image_size, 3),
        pooling=None,
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.BatchNormalization(name="head_batch_norm")(x)
    x = layers.Dropout(0.35, name="head_dropout_1")(x)
    x = layers.Dense(512, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="oxford_flowers102_efficientnetb0")
    return model, backbone


def unfreeze_backbone(backbone: tf.keras.Model, last_n_layers: int = 40) -> None:
    """Unfreeze only the tail of the backbone; keep BatchNorm layers frozen."""
    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - last_n_layers)
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )


def build_custom_cnn(
    num_blocks: int,
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Model:
    """Build a CNN from scratch with a configurable number of conv blocks.

    Each block contains two Conv2D layers followed by max-pooling and dropout.
    The comparison script uses this builder to isolate the effect of depth.
    """
    if num_blocks < 1 or num_blocks > 5:
        raise ValueError("num_blocks must be between 1 and 5.")

    inputs = layers.Input(shape=(image_size, image_size, 3), name="image")
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.12)(x)
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    filters = [32, 64, 128, 256, 384]
    for block_index in range(num_blocks):
        width = filters[block_index]
        x = layers.Conv2D(
            width, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal", name=f"block{block_index + 1}_conv1",
        )(x)
        x = layers.BatchNormalization(name=f"block{block_index + 1}_bn1")(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(
            width, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal", name=f"block{block_index + 1}_conv2",
        )(x)
        x = layers.BatchNormalization(name=f"block{block_index + 1}_bn2")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=2)(x)
        x = layers.Dropout(min(0.10 + block_index * 0.04, 0.30))(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(256, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs, outputs, name=f"custom_cnn_{num_blocks}_blocks")
