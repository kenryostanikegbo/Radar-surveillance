"""
Train the v2 per-target MLP: 17-dim input -> 3-class softmax.

Unlike the v1 scene model (72-dim input, one class per window), this
model classifies ONE object at a time from that object's own 16-frame
trajectory. The tracker feeds each track's history to the firmware
feature extractor, which produces the same 17 features used here.

Artifacts (v1 files at models/model.keras, models/norm_params.npz etc.
are never touched -- v2 adds versioned files alongside them):
    models/model_v2.keras        float32 Keras model
    models/norm_params_v2.npz    z-score stats from the training split

Usage:
    python scripts/train_target_mlp.py \
        --data data/target_features.npz --out models/
"""

import argparse
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["human", "vehicle", "unknown"]


def build_model(input_dim=17, n_classes=3):
    """Same topology as the v1 MLP, just a narrower input layer."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,), name="input"),
        tf.keras.layers.Dense(32, activation="relu", name="dense_1"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu", name="dense_2"),
        tf.keras.layers.Dense(n_classes, activation="softmax", name="output"),
    ])
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/target_features.npz")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="models/")
    args = p.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    X, y_str = data["X"], data["y"]
    label_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    y = np.array([label_to_idx[label] for label in y_str])

    print(f"Dataset: {X.shape}, classes: "
          f"{dict(zip(*np.unique(y_str, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6
    X_train_n = (X_train - mean) / std
    X_test_n = (X_test - mean) / std

    np.savez(os.path.join(args.out, "norm_params_v2.npz"),
             mean=mean, std=std)
    print(f"Saved normalization params -> {args.out}/norm_params_v2.npz")

    model = build_model(input_dim=X.shape[1], n_classes=len(CLASS_NAMES))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    n_params = model.count_params()
    print(f"Trainable parameters: {n_params}")

    model.fit(
        X_train_n, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.15,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=8, restore_best_weights=True, verbose=1),
        ],
    )

    test_loss, test_acc = model.evaluate(X_test_n, y_test, verbose=0)
    print(f"\nFloat test accuracy: {test_acc * 100:.1f}%")

    y_pred = np.argmax(model.predict(X_test_n, verbose=0), axis=1)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                digits=3))
    print("Confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(f"        {'  '.join(f'{c:>8}' for c in CLASS_NAMES)}")
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>8} {'  '.join(f'{v:>8}' for v in row)}")

    keras_path = os.path.join(args.out, "model_v2.keras")
    model.save(keras_path)
    print(f"\nSaved Keras model -> {keras_path}")


if __name__ == "__main__":
    main()
