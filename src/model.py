"""CNN architecture for classifying MNIST handwritten digits."""

from tensorflow import keras
from tensorflow.keras import layers


def build_model() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1), name="input_image"),
            layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(10, activation="softmax", name="digit_probabilities"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
