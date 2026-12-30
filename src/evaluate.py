"""Evaluate a trained MNIST CNN and save a confusion matrix/report."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from src.data_loader import load_mnist

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "mnist_cnn.keras"


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. Run 'python -m src.train' first."
        )

    _, _, x_test, y_test = load_mnist(ROOT / "dataset")
    print(f"[EVAL] Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, batch_size=256, verbose=1)
    predictions = np.argmax(probabilities, axis=1)

    report = classification_report(y_test, predictions, digits=4, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(range(10)),
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("MNIST CNN - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "correct_predictions": int(np.sum(predictions == y_test)),
        "total_predictions": len(y_test),
    }
    with (OUTPUT_DIR / "evaluation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n[RESULT]")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Test loss: {loss:.4f}")
    print(
        "Correct predictions: "
        f"{metrics['correct_predictions']}/{metrics['total_predictions']}"
    )
    print("\nClassification report:\n")
    print(report)
    print(f"[SAVED] {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"[SAVED] {OUTPUT_DIR / 'classification_report.txt'}")


if __name__ == "__main__":
    main()
