"""
Experiment 5: Deep Neural Network
Goal: Binary classification using a Deep Neural Network
Dataset: Breast Cancer dataset (sklearn built-in)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import load_breast_cancer
from pathlib import Path
import sys

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("outputs")
OUTPUT_PLOT = OUTPUT_DIR / "exp05_training_curves.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
EPOCHS = 50
BATCH_SIZE = 16


def setup_directories() -> None:
    """Create outputs/ directory if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_training_curves(history, save_path: Path) -> None:
    """Plot and save training & validation accuracy/loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    ax1.plot(history.history["accuracy"], label="Training Accuracy", marker=".")
    ax1.plot(history.history["val_accuracy"], label="Validation Accuracy", marker=".")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Training & Validation Accuracy")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Loss
    ax2.plot(history.history["loss"], label="Training Loss", marker=".")
    ax2.plot(history.history["val_loss"], label="Validation Loss", marker=".")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training & Validation Loss")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Training curves saved to {save_path}")
    plt.close()


def build_model(input_dim: int):
    """
    Build a Keras Sequential model with:
      - Input layer
      - Hidden: 64 ReLU
      - Hidden: 32 ReLU
      - Hidden: 16 ReLU
      - Output: 1 Sigmoid
    """
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Input

    tf.random.set_seed(RANDOM_STATE)

    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu", name="hidden_64"),
        Dense(32, activation="relu", name="hidden_32"),
        Dense(16, activation="relu", name="hidden_16"),
        Dense(1, activation="sigmoid", name="output"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    # 1. Setup
    setup_directories()

    # 2. Load dataset
    print("[INFO] Dataset loaded.")
    data = load_breast_cancer()
    X = data.data
    y = data.target
    class_names = data.target_names.tolist()

    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape:  {y.shape}")
    print(f"Classes:              {class_names}\n")

    # 3. Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Testing samples:    {X_test.shape[0]}\n")

    # 4. Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 5. Build and train DNN
    print("[INFO] Training started...")
    model = build_model(X_train.shape[1])
    model.summary()
    print()

    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    )
    print("[INFO] Training completed.\n")

    # 6. Evaluate on test set
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).ravel()

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)

    print(f"Test Accuracy:      {accuracy:.4f}\n")
    print("─── Confusion Matrix ───")
    print(cm)
    print()

    print("─── Classification Report ───")
    print(report)

    # 7. Plot training curves
    plot_training_curves(history, OUTPUT_PLOT)


if __name__ == "__main__":
    main()
