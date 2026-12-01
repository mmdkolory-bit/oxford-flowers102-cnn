import argparse
from pathlib import Path

import pandas as pd
import tensorflow as tf

from .config import (
    BATCH_SIZE,
    DEFAULT_OUTPUT_DIR,
    EPOCHS,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LEARNING_RATE,
    IMAGE_SIZE,
    LEARNING_RATE,
    SEED,
)
from .data import load_datasets
from .evaluation import evaluate_classifier
from .models import build_transfer_model, compile_model, unfreeze_backbone
from .plots import plot_training_history
from .utils import configure_gpu_memory_growth, ensure_dir, save_json, set_seed


def make_callbacks(checkpoint_callback, patience: int = 5):
    return [
        checkpoint_callback,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def merge_histories(histories: list[dict[str, list[float]]]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    epoch_number = 0
    for history in histories:
        length = len(next(iter(history.values()))) if history else 0
        for index in range(length):
            row = {key: float(values[index]) for key, values in history.items()}
            epoch_number += 1
            row["epoch"] = epoch_number
            rows.append(row)
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an EfficientNetB0 model on Oxford Flowers 102."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--fine-tune-epochs", type=int, default=FINE_TUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.fine_tune_epochs < 0:
        raise ValueError("epochs must be >= 1 and fine-tune-epochs must be >= 0.")

    set_seed(args.seed)
    configure_gpu_memory_growth()
    output_dir = ensure_dir(args.output_dir)
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    checkpoint_path = checkpoint_dir / "best_model.keras"
    # Reuse one callback across both phases so phase 2 cannot overwrite a
    # stronger phase-1 checkpoint with a weaker validation result.
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    print("Loading Oxford Flowers 102...")
    train_ds, val_ds, test_ds, class_names = load_datasets(
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    save_json(class_names, output_dir / "class_names.json")

    print("Building EfficientNetB0 transfer-learning model...")
    model, backbone = build_transfer_model(image_size=args.image_size)
    compile_model(model, LEARNING_RATE)
    model.summary()

    histories = []
    print("\nPhase 1/2: train the classification head...")
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=make_callbacks(checkpoint_callback),
        verbose=1,
    )
    histories.append(head_history.history)

    if args.fine_tune_epochs > 0:
        print("\nPhase 2/2: fine-tune the final backbone layers...")
        unfreeze_backbone(backbone, last_n_layers=40)
        compile_model(model, FINE_TUNE_LEARNING_RATE)
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=make_callbacks(checkpoint_callback, patience=4),
            verbose=1,
        )
        histories.append(fine_tune_history.history)

    history_df = merge_histories(histories)
    history_df.to_csv(output_dir / "training_history.csv", index=False)
    plot_training_history(history_df, output_dir)

    if checkpoint_path.exists():
        print("Loading the checkpoint with the best validation accuracy...")
        best_model = tf.keras.models.load_model(checkpoint_path)
    else:
        best_model = model

    final_model_path = output_dir / "oxford_flowers102_efficientnetb0.keras"
    best_model.save(final_model_path)
    print(f"Saved model to: {final_model_path}")

    print("\nEvaluating on the untouched test split...")
    test_metrics = evaluate_classifier(
        best_model,
        test_ds,
        class_names,
        output_dir,
        prefix="test",
    )
    print("\nTest metrics:")
    for name, value in test_metrics.items():
        print(f"  {name:20s}: {value:.6f}")

    save_json(
        {
            "dataset": "Oxford Flowers 102",
            "model": "EfficientNetB0 + custom classification head",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "head_epochs_requested": args.epochs,
            "fine_tune_epochs_requested": args.fine_tune_epochs,
            "num_classes": len(class_names),
        },
        output_dir / "experiment_config.json",
    )
    print(f"\nAll outputs are saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
