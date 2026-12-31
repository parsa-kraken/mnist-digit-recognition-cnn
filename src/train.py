
"""Train the MNIST CNN and save the model plus training curves."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.data_loader import load_mnist
from src.model import build_model


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "mnist_cnn.keras"


def main() -> None:
    """Load MNIST, train the CNN, and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    print("=" * 62)
    print(" MNIST HANDWRITTEN DIGIT RECOGNITION - CNN TRAINING")
    print("=" * 62)
    print(f"TensorFlow version: {tf.__version__}")

    devices = tf.config.list_physical_devices("GPU")
    print("GPU devices:", devices if devices else "None (training on CPU)")

    x_train, y_train, x_test, y_test = load_mnist(ROOT / "dataset")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print("\n[TRAIN] Starting training for up to 8 epochs...")

    history = model.fit(
        x_train,
        y_train,
        epochs=8,
        batch_size=128,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(MODEL_PATH)

    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0,
    )

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    history_path = OUTPUT_DIR / "training_history.json"

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(
        history.history["accuracy"],
        label="Training accuracy",
    )
    axes[0].plot(
        history.history["val_accuracy"],
        label="Validation accuracy",
    )
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        history.history["loss"],
        label="Training loss",
    )
    axes[1].plot(
        history.history["val_loss"],
        label="Validation loss",
    )
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    chart_path = OUTPUT_DIR / "training_curves.png"

    fig.savefig(
        chart_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    result = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_completed": len(history.history["loss"]),
        "training_samples": len(x_train),
        "test_samples": len(x_test),
        "model_file": str(MODEL_PATH.relative_to(ROOT)),
    }

    summary_path = OUTPUT_DIR / "training_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n" + "=" * 62)
    print(f"[DONE] Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"[DONE] Test loss: {test_loss:.4f}")
    print(f"[DONE] Completed epochs: {result['epochs_completed']}")
    print(f"[DONE] Model saved: {MODEL_PATH}")
    print(f"[DONE] Training chart: {chart_path}")
    print(f"[DONE] Training summary: {summary_path}")
    print("Run evaluation with: python -m src.evaluate")
    print("=" * 62)


if __name__ == "__main__":
    main()
