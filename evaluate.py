import argparse
import json
from pathlib import Path

import tensorflow as tf

from .config import BATCH_SIZE, IMAGE_SIZE
from .data import load_datasets
from .evaluation import evaluate_classifier
from .utils import configure_gpu_memory_growth, ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a saved Oxford Flowers 102 model.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("results/oxford_flowers102_efficientnetb0.keras"),
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=Path("results/re_evaluation"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    configure_gpu_memory_growth()
    _, _, test_ds, class_names = load_datasets(
        image_size=args.image_size,
        batch_size=args.batch_size,
    )
    model = tf.keras.models.load_model(args.model)
    output_dir = ensure_dir(args.output_dir)
    with (output_dir / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2, ensure_ascii=False)
    metrics = evaluate_classifier(
        model, test_ds, class_names, output_dir, prefix="test"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
