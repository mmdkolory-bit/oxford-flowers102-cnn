# Oxford Flowers 102 — CNN Image Classification

A reproducible deep-learning project for classifying the **102 flower categories** in the Oxford Flowers 102 dataset. The main model uses **EfficientNetB0 transfer learning**; a separate controlled experiment compares shallow, medium, and deep CNNs to study the effect of convolutional depth.

## Repository highlights

- Official TFDS `train`, `validation`, and `test` splits.
- EfficientNetB0 with ImageNet weights, data augmentation, a custom 102-class head, and two-stage training (frozen backbone, then fine-tuning).
- Three from-scratch CNN variants: 2, 3, and 4 convolutional blocks (two convolutional layers per block).
- Accuracy, macro/weighted precision, recall and F1-score.
- One-hot multiclass MSE tracked during training and plotted against epochs. Categorical cross-entropy remains the optimization loss, which is appropriate for mutually exclusive multi-class classification.
- 102 × 102 confusion matrix (PNG and CSV), per-class classification report, training curves, and experiment configuration.
- Fixed random seeds, early stopping, learning-rate reduction, and best-validation checkpointing.

## Dataset

The project downloads `oxford_flowers102` automatically through TensorFlow Datasets on the first run. The official split contains:

| Split | Images |
|---|---:|
| Train | 1,020 |
| Validation | 1,020 |
| Test | 6,149 |
| **Total** | **8,189** |

There are 102 classes. The training split is intentionally small (10 images per class), which is why the main experiment uses transfer learning and augmentation. The test split is not used to select between the depth variants; those variants are compared on validation data.

Dataset source: [TensorFlow Datasets — Oxford Flowers 102](https://www.tensorflow.org/datasets/catalog/oxford_flowers102).

## Project structure

```text
oxford-flowers102-cnn/
├── src/
│   ├── config.py                 # Shared configuration
│   ├── data.py                   # Dataset download and tf.data pipeline
│   ├── models.py                 # EfficientNetB0 and custom CNN builders
│   ├── train.py                  # Main training + final test evaluation
│   ├── compare_architectures.py  # CNN depth ablation study
│   ├── evaluate.py               # Re-evaluate a saved model
│   ├── evaluation.py             # Metrics, report, confusion matrix
│   ├── plots.py                  # Training and comparison plots
│   └── utils.py                  # Reproducibility and helpers
├── results/                      # Generated outputs (ignored by Git)
├── requirements.txt
├── .gitignore
├── README.md
└── README_FA.md
```

## Installation

Python 3.10–3.12 is recommended. A CUDA-enabled TensorFlow installation and a supported NVIDIA GPU are recommended for faster training; CPU execution is possible but slower.

```bash
git clone https://github.com/<YOUR-USERNAME>/oxford-flowers102-cnn.git
cd oxford-flowers102-cnn

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads the dataset (about 329 MiB) and the ImageNet-pretrained EfficientNetB0 weights. Internet access is required for these downloads.

## 1. Train the main model and evaluate on the test set

Run from the repository root:

```bash
python -m src.train
```

Optional arguments:

```bash
python -m src.train --epochs 20 --fine-tune-epochs 10 --batch-size 16 --image-size 224
```

The default run trains the classifier head first and then fine-tunes the final backbone layers at a lower learning rate. Early stopping may finish either phase before its maximum epoch count.

## 2. Study the effect of CNN depth

```bash
python -m src.compare_architectures
```

Optional:

```bash
python -m src.compare_architectures --epochs 20 --batch-size 16
```

The comparison trains three CNNs from scratch with the same data pipeline, optimizer, batch size, and stopping policy. Their validation accuracy, macro precision, macro recall, macro F1-score, MSE, validation loss, and parameter counts are recorded. This isolates the effect of adding convolutional blocks more clearly than comparing results on the test split.

## 3. Re-evaluate a saved model

After completing the main training run:

```bash
python -m src.evaluate --model results/oxford_flowers102_efficientnetb0.keras
```

## Outputs

The main training command creates the following files in `results/`:

| File | Description |
|---|---|
| `oxford_flowers102_efficientnetb0.keras` | Trained Keras model |
| `training_history.csv` | Per-epoch training and validation metrics |
| `mse_vs_epochs.png` | Required MSE vs. epochs plot |
| `loss_vs_epochs.png` | Cross-entropy loss curves |
| `accuracy_vs_epochs.png` | Accuracy curves |
| `test_metrics.json` | Accuracy, macro/weighted precision, recall, F1, MSE and loss |
| `test_classification_report.csv` | Per-class precision, recall and F1-score |
| `test_confusion_matrix.png` | Confusion matrix visualization |
| `test_confusion_matrix.csv` | Numeric confusion matrix |
| `class_names.json` | Class-index to class-name mapping |
| `experiment_config.json` | Run configuration |

The architecture experiment writes `results/architecture_comparison/architecture_comparison.csv`, `architecture_comparison.png`, and the three trained scratch CNNs.

> **Important:** Metrics and plots are generated by running the experiments. No performance values are hard-coded in this repository. Actual scores depend on the runtime, TensorFlow version, hardware, and training settings.

## Methodology notes

- **Input:** RGB images resized to 224 × 224 pixels.
- **Classes:** 102; the model output uses softmax.
- **Main loss:** categorical cross-entropy.
- **MSE:** mean squared error between one-hot labels and predicted class probabilities, logged as an additional metric. It is not substituted for categorical cross-entropy.
- **Optimization:** Adam; lower learning rate during fine-tuning.
- **Regularization:** random augmentation, dropout, batch normalization, early stopping, and learning-rate reduction.
- **Final evaluation:** the selected best-validation checkpoint is evaluated once on the official test split.

## References

1. Nilsback, M.-E. and Zisserman, A. (2008). *Automated Flower Classification over a Large Number of Classes*. Indian Conference on Computer Vision, Graphics and Image Processing.
2. [Oxford Flowers 102 dataset — TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/oxford_flowers102).
3. [EfficientNet models — Keras Applications](https://keras.io/api/applications/efficientnet/).

## Suggested GitHub metadata

- **Repository name:** `oxford-flowers102-cnn`
- **Description:** `Oxford Flowers 102 classification using CNNs, EfficientNetB0 transfer learning, model evaluation, and CNN depth comparison.`
- **Topics:** `deep-learning`, `cnn`, `image-classification`, `transfer-learning`, `efficientnet`, `tensorflow`, `keras`, `computer-vision`, `oxford-flowers102`, `python`
