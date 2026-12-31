"""Train the MNIST CNN and save the model plus training curves."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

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
