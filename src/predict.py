"""Predict a handwritten digit from a user-provided image file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from src.evaluate import MODEL_PATH


def prepare_image(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("L")
    image = ImageOps.fit(image, (28, 28), method=Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32)

    # MNIST uses a dark background with a bright digit; invert common white-paper scans.
    if float(array.mean()) > 127.0:
        array = 255.0 - array

    array = array / 255.0
    return array.reshape(1, 28, 28, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict a handwritten digit with the trained CNN."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to a handwritten digit image (PNG/JPG).",
    )
    args = parser.parse_args()
    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Train the model first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(prepare_image(image_path), verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])

    print("\n[ PREDICTION ]")
    print(f"Predicted digit : {predicted_digit}")
    print(f"Confidence      : {confidence * 100:.2f}%")
    print("\nClass probabilities:")
    for digit, probability in enumerate(probabilities):
        print(f"  {digit}: {probability * 100:6.2f}%")
    print(
        "\nNote: Best results are expected with one centered, "
        "high-contrast handwritten digit."
    )


if __name__ == "__main__":
    main()
