# MNIST Digit Recognition with CNN

![Python CI](https://github.com/parsa-kraken/mnist-digit-recognition-cnn/actions/workflows/python-ci.yml/badge.svg)

A beginner-friendly Deep Learning project that classifies handwritten digits (0–9) using a Convolutional Neural Network (CNN), Python, and TensorFlow/Keras.

## Project features

- Reads the four original MNIST IDX gzip files from `dataset/`.
- If no local dataset files are present, downloads/caches MNIST using `tf.keras.datasets.mnist`.
- Builds and trains a CNN with two convolutional and pooling stages.
- Uses a validation split, model checkpointing, and early stopping.
- Evaluates the model and creates a confusion matrix and classification report.
- Predicts a digit from a user-supplied PNG/JPG image.
- Saves the trained model and result files in `outputs/`.

## Folder structure

```text
mnist-digit-recognition-cnn/
├── dataset/
│   ├── train-images.gz
│   ├── train-labels.gz
│   ├── test-images.gz
│   └── test-labels.gz
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── outputs/
├── requirements.txt
├── setup.bat
├── run.bat
└── README.md
```

## Requirements

- 64-bit Python 3.10–3.14
- Windows 10/11, Linux, or macOS
- Internet access for the first package installation and, when local MNIST files are absent, the first dataset download

TensorFlow on native Windows runs on CPU with current releases. For NVIDIA GPU acceleration, use a supported Linux/WSL2 TensorFlow setup. The project works on CPU; a GPU is not required for MNIST.

## Quick start on Windows

1. Open this folder in File Explorer.
2. Double-click `setup.bat` and let dependencies install.
3. Double-click `run.bat`.
4. Choose `1` to train the CNN.
5. After training, run `run.bat` again and choose `2` for the evaluation report.

You can also run commands from PowerShell in the project directory:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

## Dataset files

The loader expects these exact names in `dataset/`:

- `train-images.gz`
- `train-labels.gz`
- `test-images.gz`
- `test-labels.gz`

They must be the original compressed MNIST IDX files, not renamed CSVs or extracted image folders. If all four are not present, the loader uses Keras' MNIST loader and stores its cache in the normal Keras dataset cache location. If only some local files are present, it stops with an error so it does not accidentally mix datasets.

## Run prediction on your own image

First train the model. Prepare an image containing one clearly visible handwritten digit, preferably centered and high-contrast. Then run:

```powershell
.venv\Scripts\python.exe -m src.predict --image "D:\path\to\digit.png"
```

The prediction helper resizes the image to 28×28 grayscale and automatically inverts a typical white-paper image. Real-world photos may be less accurate than MNIST-like handwriting.

## Automated quality checks

GitHub Actions runs Ruff linting, formatting checks, Python syntax checks, and the test suite on pushes and pull requests targeting `main`. You can run the same checks locally from the project directory:

```powershell
python -m pip install ruff pytest
ruff check .
ruff format --check .
python -m compileall -q src tests
python -m pytest -q
```

## Output files

After training:

- `outputs/mnist_cnn.keras` — trained CNN model
- `outputs/training_curves.png` — training/validation accuracy and loss
- `outputs/training_history.json` — metrics for each epoch
- `outputs/training_summary.json` — final test metrics

After evaluation:

- `outputs/confusion_matrix.png` — confusion matrix
- `outputs/classification_report.txt` — precision, recall, and F1-score for each digit
- `outputs/evaluation_metrics.json` — test loss and accuracy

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

- The final test set is not used for selecting model parameters; it is used for the final evaluation.
- Training runs for up to 8 epochs and may stop earlier if validation accuracy stops improving.
- Results depend on the environment and training run; no fixed accuracy is promised.
