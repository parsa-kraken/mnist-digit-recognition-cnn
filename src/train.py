
"""Train the MNIST CNN and save the model plus training curves."""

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
from tensorflow import keras

from src.data_loader import load_mnist
from src.model import build_model


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "mnist_cnn.keras"
RANDOM_SEED = 42
VALIDATION_SPLIT = 0.1
BATCH_SIZE = 128
DEFAULT_EPOCHS = 8
DEFAULT_MAX_TRAIN_SAMPLES = 0


def _read_int_setting(name: str, default: int, minimum: int = 0) -> int:
    """Read and validate an integer setting from the environment."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer; "
            f"received {raw_value!r}."
        ) from exc

    if value < minimum:
        raise ValueError(
            f"Environment variable {name} must be at least {minimum}; "
            f"received {value}."
        )

    return value


def _validate_dataset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Fail early if the loaded arrays do not match the model's contract."""
    expected_image_shape = (28, 28, 1)

    if x_train.ndim != 4 or x_train.shape[1:] != expected_image_shape:
        raise ValueError(
            "Training images must have shape (N, 28, 28, 1); "
            f"received {x_train.shape}."
        )

    if x_test.ndim != 4 or x_test.shape[1:] != expected_image_shape:
        raise ValueError(
            "Test images must have shape (N, 28, 28, 1); "
            f"received {x_test.shape}."
        )

    if y_train.ndim != 1 or y_test.ndim != 1:
        raise ValueError("MNIST labels must be one-dimensional arrays.")

    if len(x_train) != len(y_train):
        raise ValueError("Training image and label counts do not match.")

    if len(x_test) != len(y_test):
        raise ValueError("Test image and label counts do not match.")

    if len(x_train) < 10:
        raise ValueError(
            "At least 10 training examples are required for a 10% "
            "validation split."
        )

    if len(x_test) == 0:
        raise ValueError("The MNIST test dataset is empty.")

    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("The dataset contains NaN or infinite pixel values.")

    if np.min(x_train) < 0.0 or np.max(x_train) > 1.0:
        raise ValueError("Training pixels must be normalized to the [0, 1] range.")

    if np.min(x_test) < 0.0 or np.max(x_test) > 1.0:
        raise ValueError("Test pixels must be normalized to the [0, 1] range.")

    if np.min(y_train) < 0 or np.max(y_train) > 9:
        raise ValueError("Training labels must be integers between 0 and 9.")

    if np.min(y_test) < 0 or np.max(y_test) > 9:
        raise ValueError("Test labels must be integers between 0 and 9.")


def _select_and_shuffle_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    max_train_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a reproducible subset and shuffle before validation splitting."""
    rng = np.random.default_rng(RANDOM_SEED)

    if max_train_samples > 0:
        available_count = len(x_train)
        selected_count = min(max_train_samples, available_count)
        selected_indices = rng.choice(
            available_count,
            size=selected_count,
            replace=False,
        )
        x_train = x_train[selected_indices]
        y_train = y_train[selected_indices]
        print(
            f"[CONFIG] Selected {selected_count} of {available_count} "
            "available training examples for this run."
        )
    else:
        print("[CONFIG] Using the complete training dataset.")

    permutation = rng.permutation(len(x_train))
    return x_train[permutation], y_train[permutation]


def _save_training_curves(history: keras.callbacks.History) -> Path:
    """Save accuracy and loss plots for the completed training run."""
    required_metrics = {"accuracy", "val_accuracy", "loss", "val_loss"}
    missing_metrics = required_metrics.difference(history.history)
    if missing_metrics:
        raise RuntimeError(
            "Training history is missing required metrics: "
            + ", ".join(sorted(missing_metrics))
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history["accuracy"], label="Training accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(history.history["loss"], label="Training loss")
    axes[1].plot(history.history["val_loss"], label="Validation loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    chart_path = OUTPUT_DIR / "training_curves.png"
    fig.savefig(chart_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return chart_path


def main() -> None:
    """Load MNIST, train the CNN, and write model and run metadata."""
    epochs = _read_int_setting("MNIST_EPOCHS", DEFAULT_EPOCHS, minimum=1)
    max_train_samples = _read_int_setting(
        "MNIST_MAX_TRAIN_SAMPLES",
        DEFAULT_MAX_TRAIN_SAMPLES,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    keras.utils.set_random_seed(RANDOM_SEED)

    print("=" * 62)
    print(" MNIST HANDWRITTEN DIGIT RECOGNITION - CNN TRAINING")
    print("=" * 62)
    print(f"TensorFlow version: {tf.__version__}")

    devices = tf.config.list_physical_devices("GPU")
    print("GPU devices:", devices if devices else "None (training on CPU)")
    print(f"[CONFIG] Epochs: {epochs}")

    x_train, y_train, x_test, y_test = load_mnist(ROOT / "dataset")
    _validate_dataset(x_train, y_train, x_test, y_test)

    available_train_samples = len(x_train)
    x_train, y_train = _select_and_shuffle_training_data(
        x_train,
        y_train,
        max_train_samples,
    )

    if len(x_train) < 10:
        raise ValueError(
            "MNIST_MAX_TRAIN_SAMPLES must select at least 10 examples."
        )

    validation_samples = len(x_train) - int(len(x_train) * (1.0 - VALIDATION_SPLIT))
    training_samples = len(x_train) - validation_samples

    if training_samples < 1 or validation_samples < 1:
        raise ValueError(
            "The selected training dataset is too small to create "
            "separate training and validation sets."
        )

    print(f"[DATA] Available training examples: {available_train_samples}")
    print(f"[DATA] Training examples: {training_samples}")
    print(f"[DATA] Validation examples: {validation_samples}")
    print(f"[DATA] Test examples: {len(x_test)}")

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
        keras.callbacks.TerminateOnNaN(),
    ]

    print("\n[TRAIN] Starting training...")
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    if not history.history.get("loss"):
        raise RuntimeError("Training finished without completing an epoch.")

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            "The best model checkpoint was not created: "
            f"{MODEL_PATH}"
        )

    # EarlyStopping restores the best validation weights before this save.
    model.save(MODEL_PATH)

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    history_path = OUTPUT_DIR / "training_history.json"
    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=2)

    chart_path = _save_training_curves(history)

    result = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_requested": epochs,
        "epochs_completed": len(history.history["loss"]),
        "available_training_samples": available_train_samples,
        "training_samples": training_samples,
        "validation_samples": validation_samples,
        "test_samples": len(x_test),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "best_validation_loss": float(min(history.history["val_loss"])),
        "model_file": str(MODEL_PATH.relative_to(ROOT)),
        "history_file": str(history_path.relative_to(ROOT)),
        "training_curves_file": str(chart_path.relative_to(ROOT)),
    }

    summary_path = OUTPUT_DIR / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
        raise RuntimeError("The trained model file is missing or empty.")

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
