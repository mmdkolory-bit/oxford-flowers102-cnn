from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_history(history_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if {"mse", "val_mse"}.issubset(history_df.columns):
        plt.figure(figsize=(9, 5))
        plt.plot(history_df["epoch"], history_df["mse"], label="Training MSE")
        plt.plot(history_df["epoch"], history_df["val_mse"], label="Validation MSE")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Squared Error")
        plt.title("MSE vs. Epochs")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "mse_vs_epochs.png", dpi=180)
        plt.close()

    if {"loss", "val_loss"}.issubset(history_df.columns):
        plt.figure(figsize=(9, 5))
        plt.plot(history_df["epoch"], history_df["loss"], label="Training loss")
        plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Categorical Cross-Entropy")
        plt.title("Loss vs. Epochs")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "loss_vs_epochs.png", dpi=180)
        plt.close()

    if {"accuracy", "val_accuracy"}.issubset(history_df.columns):
        plt.figure(figsize=(9, 5))
        plt.plot(history_df["epoch"], history_df["accuracy"], label="Training accuracy")
        plt.plot(history_df["epoch"], history_df["val_accuracy"], label="Validation accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy vs. Epochs")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "accuracy_vs_epochs.png", dpi=180)
        plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 13))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Number of images")
    tick_positions = np.arange(0, len(class_names), 10)
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels([class_names[i] for i in tick_positions], rotation=90, fontsize=7)
    ax.set_yticklabels([class_names[i] for i in tick_positions], fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion Matrix — Oxford Flowers 102 Test Set")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_architecture_comparison(results: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(results))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for index, (metric, label) in enumerate(zip(metrics, labels)):
        ax.bar(x + (index - 1.5) * width, results[metric], width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(results["architecture"], rotation=0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Validation score")
    ax.set_title("Effect of CNN Depth on Validation Performance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
