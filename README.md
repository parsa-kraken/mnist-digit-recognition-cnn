# MNIST Digit Recognition with CNN

[![Python CI and Runtime Testing](https://github.com/parsa-kraken/mnist-digit-recognition-cnn/actions/workflows/python-ci.yml/badge.svg?branch=main)](https://github.com/parsa-kraken/mnist-digit-recognition-cnn/actions/workflows/python-ci.yml)

A beginner-friendly deep learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN), Python, and TensorFlow/Keras.

## Project features

- Reads the original MNIST IDX gzip files from `dataset/`.
- If none of the local MNIST files are present, downloads and caches MNIST through `tf.keras.datasets.mnist`.
- Rejects an incomplete local dataset instead of mixing local files with downloaded data.
- Builds and trains a CNN with two convolutional and pooling stages.
- Uses a validation split, model checkpointing, and early stopping.
- Evaluates the trained model on the MNIST test set.
- Generates a confusion matrix and a classification report.
- Predicts a digit from a user-provided PNG or JPG image.
- Saves the trained model, training history, plots, and evaluation results in `outputs/`.

## Repository structure

```text
mnist-digit-recognition-cnn/
├── .github/
│   └── workflows/
│       └── python-ci.yml
├── dataset/
│   ├── train-images.gz
│   ├── train-labels.gz
│   ├── test-images.gz
│   └── test-labels.gz
├── outputs/                  # Generated files; not required in Git
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   └── test_data_loader.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── setup.bat
├── run.bat
└── README.md
```

## Requirements

- Python 3.12 is recommended; this is the Python version used by the GitHub Actions workflow.
- Windows 10/11, Linux, or macOS.
- Internet access for the initial package installation and, when local MNIST files are absent, the initial dataset download.
- A GPU is not required; the project can run on CPU.

The `setup.bat` helper currently accepts 64-bit Python 3.10–3.14, but the automated CI run is configured and verified with Python 3.12. For the closest match to CI, use Python 3.12 locally.

## Quick start on Windows

1. Open the project folder in File Explorer.
2. Double-click `setup.bat` and let it create the virtual environment and install dependencies.
3. Double-click `run.bat`.
4. Choose `1` to train the CNN.
5. Run `run.bat` again and choose `2` to evaluate the trained model, or choose `3` to predict a digit from an image.

You can also run the project from PowerShell in the project directory:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

## Dataset files

The loader looks for these exact filenames in `dataset/`:

- `train-images.gz`
- `train-labels.gz`
- `test-images.gz`
- `test-labels.gz`

These must be the original compressed MNIST IDX files, not renamed CSV files or extracted image folders. If all four local files are absent, the loader uses Keras' MNIST loader and its normal dataset cache. If only some local files are present, loading stops with an error so that local and downloaded datasets are not mixed.

## Run prediction on your own image

Train the model first. Prepare an image containing one clearly visible handwritten digit. A centered digit with high contrast and a plain background generally gives better results.

```powershell
.venv\Scripts\python.exe -m src.predict --image "D:\path\to\digit.png"
```

The prediction helper converts the image to grayscale, resizes it to 28×28 pixels, and inverts a typical dark digit on white paper. Photos and handwriting that differ substantially from the MNIST style may be less accurate.

## Automated CI and runtime testing

The GitHub Actions workflow runs on pushes to `main`, pull requests targeting `main`, and manual dispatches from the Actions tab.

The workflow performs the following steps:

1. Installs the project dependencies.
2. Runs Ruff lint checks.
3. Checks Python syntax with `compileall`.
4. Runs the test suite with Pytest.
5. Trains the CNN model for up to 8 epochs using the full MNIST training set (early stopping may stop training sooner).
6. Evaluates the trained model on the MNIST test set.
7. Creates a prediction image from an MNIST test sample and runs inference on it.
8. Verifies that the expected model, evaluation, and prediction output files were created.
9. Uploads the generated files as a GitHub Actions artifact named `mnist-runtime-results`.

The current CI workflow checks Ruff lint rules; it does not run `ruff format --check` as a blocking step.

You can run the same lint, syntax, and unit-test checks locally:

```powershell
python -m pip install ruff pytest
ruff check .
python -m compileall -q src tests
python -m pytest -q
```

### View workflow runs

[Open GitHub Actions](https://github.com/parsa-kraken/mnist-digit-recognition-cnn/actions)

### Download CI results

Open a successful workflow run and download the `mnist-runtime-results` artifact from its **Artifacts** section. The workflow currently retains this artifact for 7 days.

## Output files

After training:

- `outputs/mnist_cnn.keras` — trained CNN model.
- `outputs/training_curves.png` — training and validation accuracy/loss plots.
- `outputs/training_history.json` — metrics recorded for each completed epoch.
- `outputs/training_summary.json` — training configuration summary and test metrics.

After evaluation:

- `outputs/confusion_matrix.png` — confusion matrix for the test set.
- `outputs/classification_report.txt` — precision, recall, and F1-score for each digit.
- `outputs/evaluation_metrics.json` — test loss, test accuracy, and prediction counts.

The CI workflow also creates `outputs/ci_sample.png` and `outputs/prediction.txt` for its inference check. These are CI-generated files, not required inputs for normal local use.

## CNN architecture

```text
Input: 28 × 28 × 1
       │
Conv2D (32 filters, 3×3, ReLU)
       │
MaxPooling2D (2×2)
       │
Conv2D (64 filters, 3×3, ReLU)
       │
MaxPooling2D (2×2)
       │
Flatten
       │
Dense (128, ReLU)
       │
Dropout (0.30)
       │
Dense (10, Softmax)
       │
Predicted digit: 0–9
```

## Notes

- The test set is reserved for final evaluation and is not used as the training validation split.
- Training runs for up to 8 epochs and may stop earlier if validation accuracy stops improving.
- Results depend on the environment and training run; no fixed accuracy is promised.
