"""
Experiment 2: Logistic Regression
Goal: Binary classification using Logistic Regression
Dataset: sklearn Breast Cancer dataset (stable, no download needed)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import load_breast_cancer
from pathlib import Path
import sys

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("outputs")
OUTPUT_PLOT = OUTPUT_DIR / "exp02_confusion_matrix.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def setup_directories() -> None:
    """Create outputs/ directory if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], save_path: Path) -> None:
    """Plot and save confusion matrix as a heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix — Logistic Regression (Breast Cancer)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Confusion matrix plot saved to {save_path}")
    plt.close()


def main() -> None:
    # 1. Setup
    setup_directories()

    # 2. Load built-in dataset (no download needed)
    print("[INFO] Dataset loaded.")
    data = load_breast_cancer()
    X = data.data
    y = data.target
    class_names = data.target_names.tolist()  # ['malignant', 'benign']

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

    # 5. Train Logistic Regression
    print("[INFO] Training started...")
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    print("[INFO] Training completed.\n")

    # 6. Predict and evaluate
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)

    print(f"Accuracy:           {accuracy:.4f}\n")
    print("─── Confusion Matrix ───")
    print(cm)
    print()

    print("─── Classification Report ───")
    print(report)

    # 7. Plot confusion matrix
    plot_confusion_matrix(cm, class_names, OUTPUT_PLOT)


if __name__ == "__main__":
    main()
