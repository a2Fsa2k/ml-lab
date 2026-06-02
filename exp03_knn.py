"""
Experiment 3: K-Nearest Neighbours (KNN)
Goal: Classification using K-Nearest Neighbours
Dataset: Iris dataset (sklearn built-in)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import load_iris
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("outputs")
OUTPUT_PLOT = OUTPUT_DIR / "exp03_knn_confusion_matrix.png"

K_NEIGHBOURS = 5
RANDOM_STATE = 42
TEST_SIZE = 0.2


def setup_directories() -> None:
    """Create outputs/ directory if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], save_path: Path) -> None:
    """Plot and save confusion matrix as a heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Oranges",
        xticklabels=classes, yticklabels=classes
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix — KNN (k={K_NEIGHBOURS}) — Iris")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Confusion matrix plot saved to {save_path}")
    plt.close()


def main() -> None:
    # 1. Setup
    setup_directories()

    # 2. Load built-in Iris dataset
    print("[INFO] Dataset loaded.")
    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = iris.target_names.tolist()  # ['setosa', 'versicolor', 'virginica']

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

    # 5. Train KNN classifier
    print("[INFO] Training started...")
    knn = KNeighborsClassifier(n_neighbors=K_NEIGHBOURS)
    knn.fit(X_train, y_train)
    print("[INFO] Training completed.\n")

    # 6. Predict and evaluate
    y_pred = knn.predict(X_test)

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
