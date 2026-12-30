"""Load the MNIST dataset from local IDX gzip files or Keras' official cache."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Tuple

import numpy as np

EXPECTED_FILES = {
    "train_images": "train-images.gz",
    "train_labels": "train-labels.gz",
    "test_images": "test-images.gz",
    "test_labels": "test-labels.gz",
}


def _read_gzip_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        header = file.read(16)
        if len(header) != 16:
            raise ValueError(f"Invalid MNIST image file (header too short): {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(
                f"Invalid image magic number in {path}: {magic}; expected 2051. "
                "Make sure this is the original MNIST IDX gzip file."
            )
        raw = file.read()
    expected = count * rows * cols
    if len(raw) != expected:
        raise ValueError(
            f"Invalid image data in {path}: expected {expected} bytes, got {len(raw)}."
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, cols).copy()


def _read_gzip_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        header = file.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid MNIST label file (header too short): {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(
                f"Invalid label magic number in {path}: {magic}; expected 2049. "
                "Make sure this is the original MNIST IDX gzip file."
            )
        raw = file.read()
    if len(raw) != count:
        raise ValueError(
            f"Invalid label data in {path}: expected {count} bytes, got {len(raw)}."
        )
    return np.frombuffer(raw, dtype=np.uint8).copy()


def _load_from_local_gz(dataset_dir: Path) -> Tuple[np.ndarray, ...]:
    paths = {key: dataset_dir / filename for key, filename in EXPECTED_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing MNIST files: " + ", ".join(missing))

    x_train = _read_gzip_idx_images(paths["train_images"])
    y_train = _read_gzip_idx_labels(paths["train_labels"])
    x_test = _read_gzip_idx_images(paths["test_images"])
    y_test = _read_gzip_idx_labels(paths["test_labels"])

    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("The number of images and labels does not match.")
    return x_train, y_train, x_test, y_test


def load_mnist(dataset_dir: str | Path = "dataset") -> Tuple[np.ndarray, ...]:
    """Load local files, or use Keras' MNIST download/cache when none are present."""
    dataset_path = Path(dataset_dir)
    dataset_path.mkdir(parents=True, exist_ok=True)
    local_paths = [dataset_path / name for name in EXPECTED_FILES.values()]
    local_count = sum(path.is_file() for path in local_paths)

    if local_count == len(local_paths):
        print(f"[DATA] Loading MNIST from local gzip files: {dataset_path.resolve()}")
        data = _load_from_local_gz(dataset_path)
    elif local_count == 0:
        print("[DATA] Local MNIST gzip files were not found.")
        print(
            "[DATA] Downloading/caching MNIST through TensorFlow Keras "
            "(internet required once)..."
        )
        try:
            from tensorflow.keras.datasets import mnist

            (x_train, y_train), (x_test, y_test) = mnist.load_data()
            data = (x_train, y_train, x_test, y_test)
        except Exception as exc:
            raise RuntimeError(
                "Could not load MNIST. Put all four original IDX .gz files in the "
                "dataset/ folder, or connect to the internet for the first Keras "
                "download."
            ) from exc
    else:
        missing = [str(path) for path in local_paths if not path.is_file()]
        raise FileNotFoundError(
            "Some local MNIST files are present but the dataset is incomplete. "
            "Missing: "
            + ", ".join(missing)
            + ". Add all four files, or remove the partial files to use Keras "
            "auto-download."
        )

    x_train, y_train, x_test, y_test = data
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    y_train = y_train.astype("int64")
    y_test = y_test.astype("int64")

    print(f"[DATA] Train images: {x_train.shape}; train labels: {y_train.shape}")
    print(f"[DATA] Test images : {x_test.shape}; test labels : {y_test.shape}")
    print("[DATA] Pixel values normalized to [0, 1].")
    return x_train, y_train, x_test, y_test
