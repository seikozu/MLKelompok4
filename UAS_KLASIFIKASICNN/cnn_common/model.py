"""Arsitektur 1D CNN bersama untuk Skenario 1-4 (dan referensi Orang C)."""

import time
import numpy as np
from .config import BATCH_SIZE, EPOCHS, LEARNING_RATE


def reshape_cnn_input(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype="float32").reshape(-1, X.shape[1], 1)


def build_cnn_model(
    num_features: int,
    num_classes: int,
    filters_1: int = 64,
    filters_2: int = 128,
    kernel_size: int = 3,
    dense_units: int = 256,
    dropout_conv: float = 0.2,
    dropout_dense: float = 0.3,
    learning_rate: float = LEARNING_RATE,
):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(num_features, 1)),
        layers.Conv1D(filters_1, kernel_size=kernel_size, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),
        layers.Conv1D(filters_1, kernel_size=kernel_size, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(dropout_conv),
        layers.Conv1D(filters_2, kernel_size=kernel_size, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(dropout_conv),
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout_dense),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn_model(
    model,
    X_tr_cnn: np.ndarray,
    y_tr: np.ndarray,
    X_va_cnn: np.ndarray,
    y_va: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    from tensorflow.keras import callbacks

    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]
    t0 = time.perf_counter()
    history = model.fit(
        X_tr_cnn,
        y_tr,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_va_cnn, y_va),
        callbacks=cb,
        verbose=2,
    )
    train_time = time.perf_counter() - t0
    return history, train_time
