from typing import Tuple

import tensorflow as tf
import tensorflow_datasets as tfds

from .config import BATCH_SIZE, IMAGE_SIZE, NUM_CLASSES, SEED


def load_datasets(
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load the official Oxford Flowers 102 splits and prepare tf.data pipelines.

    Images remain in the [0, 255] range. EfficientNetB0 includes its own
    input rescaling; scratch CNNs rescale inside their model definitions.
    Labels are one-hot encoded for categorical cross-entropy and MSE.
    """
    (train_raw, val_raw, test_raw), info = tfds.load(
        "oxford_flowers102",
        split=["train", "validation", "test"],
        as_supervised=True,
        with_info=True,
        shuffle_files=False,
    )

    class_names = info.features["label"].names
    if class_names is None:
        class_names = [f"class_{index:03d}" for index in range(NUM_CLASSES)]
    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, but TFDS returned {len(class_names)}."
        )

    def preprocess(image: tf.Tensor, label: tf.Tensor):
        image = tf.image.resize(
            image,
            (image_size, image_size),
            method="bilinear",
            antialias=True,
        )
        image = tf.cast(image, tf.float32)
        label = tf.one_hot(tf.cast(label, tf.int32), depth=NUM_CLASSES)
        return image, label

    def prepare(dataset: tf.data.Dataset, training: bool) -> tf.data.Dataset:
        # Shuffle the original uint8 records before resizing to reduce RAM use.
        if training:
            dataset = dataset.shuffle(
                buffer_size=1020,
                seed=seed,
                reshuffle_each_iteration=True,
            )
        dataset = dataset.map(
            preprocess,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=not training,
        )
        dataset = dataset.batch(batch_size, drop_remainder=False)
        return dataset.prefetch(tf.data.AUTOTUNE)

    return (
        prepare(train_raw, training=True),
        prepare(val_raw, training=False),
        prepare(test_raw, training=False),
        list(class_names),
    )
