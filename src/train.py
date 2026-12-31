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
RANDOM_SEED = 42
EPOCHS = 8
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.1


def main() -> None:
    """Load MNIST, train the CNN, evaluate it, and save all outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    keras.utils.set_random_seed(RANDOM_SEED)
