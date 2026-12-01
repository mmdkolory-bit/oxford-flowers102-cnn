import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .config import BATCH_SIZE, DEFAULT_OUTPUT_DIR, EPOCHS, IMAGE_SIZE, SEED
from .data import load_datasets
from .models import build_custom_cnn, compile_model
from .plots import plot_architecture_comparison
from .utils import configure_gpu_memory_growth, ensure_dir, set_seed


def metrics_from_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_count: int,
) -> dict[str, float]:
    eval_values = model.evaluate(dataset, verbose=0, return_dict=True)
    probabilities = model.predict(dataset, verbose=0)
    y_true = np.concatenate(
        [np.argmax(y.numpy(), axis=1) for _, y in dataset], axis=0
    )
    y_pred = np.argmax(probabilities, axis=1)
    labels = np.arange(class_count)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "mse": float(eval_values["mse"]),
        "val_loss": float(eval_values["loss"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare custom CNNs with different convolutional depths."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1.")

    set_seed(args.seed)
    configure_gpu_memory_growth()
    output_dir = ensure_dir(args.output_dir)
    comparison_dir = ensure_dir(output_dir / "architecture_comparison")

    train_ds, val_ds, _, class_names = load_datasets(
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # Keep the same data, optimizer, batch size and stopping policy for each run.
    architectures = [("Shallow (2 blocks)", 2), ("Medium (3 blocks)", 3), ("Deep (4 blocks)", 4)]
    records = []
    for name, block_count in architectures:
        print(f"\nTraining {name}...")
        set_seed(args.seed)
        model = build_custom_cnn(
            num_blocks=block_count,
            image_size=args.image_size,
            num_classes=len(class_names),
        )
        compile_model(model, learning_rate=1e-3)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=5,
                restore_best_weights=True, verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.2, patience=2,
                min_lr=1e-7, verbose=1,
            ),
        ]
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1,
        )
        result = metrics_from_predictions(model, val_ds, len(class_names))
        result.update(
            {
                "architecture": name,
                "conv_blocks": block_count,
                "conv_layers": block_count * 2,
                "parameters": int(model.count_params()),
            }
        )
        records.append(result)
        model.save(comparison_dir / f"custom_cnn_{block_count}_blocks.keras")

    results_df = pd.DataFrame(records)
    results_df = results_df[
        [
            "architecture", "conv_blocks", "conv_layers", "parameters",
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "mse", "val_loss",
        ]
    ]
    results_df.to_csv(comparison_dir / "architecture_comparison.csv", index=False)
    plot_architecture_comparison(
        results_df,
        comparison_dir / "architecture_comparison.png",
    )
    print("\nValidation comparison:")
    print(results_df.to_string(index=False))
    print(f"\nComparison artifacts saved in: {comparison_dir.resolve()}")


if __name__ == "__main__":
    main()
