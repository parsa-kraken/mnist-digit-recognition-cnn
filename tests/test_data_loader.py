"""Tests for loading the local MNIST IDX gzip files."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_mnist


def _write_images(path: Path, images: np.ndarray) -> None:
    count, rows, columns = images.shape
    with gzip.open(path, "wb") as file:
        file.write(struct.pack(">IIII", 2051, count, rows, columns))
        file.write(images.tobytes())


def _write_labels(path: Path, labels: np.ndarray) -> None:
    with gzip.open(path, "wb") as file:
        file.write(struct.pack(">II", 2049, len(labels)))
        file.write(labels.tobytes())


def _create_dataset(dataset_dir: Path) -> tuple[np.ndarray, ...]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_images = np.array(
        [
            [[0, 127], [255, 64]],
            [[10, 20], [30, 40]],
        ],
        dtype=np.uint8,
    )
    train_labels = np.array([3, 8], dtype=np.uint8)
    test_images = np.array([[[255, 0], [127, 64]]], dtype=np.uint8)
    test_labels = np.array([5], dtype=np.uint8)

    _write_images(dataset_dir / "train-images.gz", train_images)
    _write_labels(dataset_dir / "train-labels.gz", train_labels)
    _write_images(dataset_dir / "test-images.gz", test_images)
    _write_labels(dataset_dir / "test-labels.gz", test_labels)
    return train_images, train_labels, test_images, test_labels


def test_load_mnist_reads_and_normalizes_local_files(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    train_images, train_labels, test_images, test_labels = _create_dataset(
        dataset_dir
    )

    x_train, y_train, x_test, y_test = load_mnist(dataset_dir)

    assert x_train.shape == (2, 2, 2, 1)
    assert x_test.shape == (1, 2, 2, 1)
    assert x_train.dtype == np.float32
    assert x_test.dtype == np.float32
    assert y_train.dtype == np.int64
    assert y_test.dtype == np.int64
    np.testing.assert_allclose(x_train[..., 0], train_images / 255.0)
    np.testing.assert_allclose(x_test[..., 0], test_images / 255.0)
    np.testing.assert_array_equal(y_train, train_labels)
    np.testing.assert_array_equal(y_test, test_labels)


def test_load_mnist_rejects_an_incomplete_local_dataset(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    _write_images(
        dataset_dir / "train-images.gz",
        np.zeros((1, 2, 2), dtype=np.uint8),
    )

    with pytest.raises(FileNotFoundError, match="dataset is incomplete"):
        load_mnist(dataset_dir)


def test_load_mnist_rejects_mismatched_image_and_label_counts(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    train_images, _, test_images, test_labels = _create_dataset(dataset_dir)
    _write_labels(
        dataset_dir / "train-labels.gz",
        np.array([3], dtype=np.uint8),
    )
    _write_images(dataset_dir / "train-images.gz", train_images)
    _write_images(dataset_dir / "test-images.gz", test_images)
    _write_labels(dataset_dir / "test-labels.gz", test_labels)

    with pytest.raises(ValueError, match="number of images and labels"):
        load_mnist(dataset_dir)
