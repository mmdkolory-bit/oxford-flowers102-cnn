from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .plots import plot_confusion_matrix
from .utils import ensure_dir, save_json


def evaluate_classifier(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: list[str],
    output_dir: str | Path,
    prefix: str = "test",
) -> dict[str, float]:
    """Evaluate a model and save scalar metrics, reports and confusion matrix."""
    output_dir = ensure_dir(output_dir)
    keras_metrics = model.evaluate(dataset, verbose=1, return_dict=True)
    probabilities = model.predict(dataset, verbose=1)

    y_true = np.concatenate(
        [np.argmax(labels.numpy(), axis=1) for _, labels in dataset], axis=0
    )
    y_pred = np.argmax(probabilities, axis=1)
    labels = np.arange(len(class_names))

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    metrics = {
        "loss": float(keras_metrics["loss"]),
        "mse": float(keras_metrics["mse"]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
    }
    save_json(metrics, output_dir / f"{prefix}_metrics.json")

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"{prefix}_classification_report.csv", encoding="utf-8-sig"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        output_dir / f"{prefix}_confusion_matrix.csv", encoding="utf-8-sig"
    )
    plot_confusion_matrix(
        matrix,
        class_names,
        output_dir / f"{prefix}_confusion_matrix.png",
    )
    return metrics
