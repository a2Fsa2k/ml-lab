"""
Experiment 4: Support Vector Machine (SVM)
Goal: Classification using SVM
Dataset: Iris dataset (sklearn built-in)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import load_iris
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────────────────────

OUTPUT_DIR = Path("outputs")
OUTPUT_PLOT = OUTPUT_DIR / "exp04_svm_results.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def setup_directories() -> None:
    """Create outputs/ directory if it does not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_decision_boundary() -> plt.Figure:
    """
    Plot 2D decision boundary using the first two features (sepal length/width)
    for visualisation, then show the confusion matrix alongside.
    """
    iris = load_iris()
    # Use only the first 2 features for 2D visualisation
    X_2d = iris.data[:, :2]
    y_2d = iris.target
    class_names = iris.target_names

    # Train SVM on 2D data
    X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
        X_2d, y_2d, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_2d
    )
    svm_2d = SVC(kernel="linear", random_state=RANDOM_STATE)
    svm_2d.fit(X_train_2d, y_train_2d)

    # Create mesh grid
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02),
    )
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Build figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ─── Plot 1: Decision boundary ───
    ax1 = axes[0]
    ax1.contourf(xx, yy, Z, alpha=0.3, cmap="Set1")
    scatter = ax1.scatter(
        X_2d[:, 0], X_2d[:, 1], c=y_2d, cmap="Set1", edgecolor="k", s=50
    )
    ax1.set_xlabel(iris.feature_names[0])
    ax1.set_ylabel(iris.feature_names[1])
    ax1.set_title("SVM Decision Boundary (2 features)")
    ax1.legend(
        handles=scatter.legend_elements()[0],
        labels=class_names.tolist(),
        title="Classes",
    )

    # ─── Plot 2: Confusion matrix (full 4-feature model) ───
    ax2 = axes[1]
    # Re-load data for full model
    X_full = iris.data
    y_full = iris.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_full, y_full, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_full
    )
    svm_full = SVC(kernel="linear", random_state=RANDOM_STATE)
    svm_full.fit(X_tr, y_tr)
    y_pred_full = svm_full.predict(X_te)
    cm = confusion_matrix(y_te, y_pred_full)

    im = ax2.imshow(cm, interpolation="nearest", cmap="PuBu")
    ax2.figure.colorbar(im, ax=ax2)
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(class_names)
    ax2.set_yticklabels(class_names)
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    ax2.set_title("Confusion Matrix (4 features)")

    # Annotate cells
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    plt.tight_layout()
    return fig


def main() -> None:
    # 1. Setup
    setup_directories()

    # 2. Load built-in Iris dataset
    print("[INFO] Dataset loaded.")
    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = iris.target_names.tolist()

    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape:  {y.shape}")
    print(f"Classes:              {class_names}\n")

    # 3. Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training samples:   {X_train.shape[0]}")
    print(f"Testing samples:    {X_test.shape[0]}\n")

    # 4. Train SVM (linear kernel)
    print("[INFO] Training started...")
    svm = SVC(kernel="linear", random_state=RANDOM_STATE)
    svm.fit(X_train, y_train)
    print("[INFO] Training completed.\n")

    # 5. Predict and evaluate
    y_pred = svm.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)

    print(f"Accuracy:           {accuracy:.4f}\n")
    print("─── Confusion Matrix ───")
    print(cm)
    print()

    print("─── Classification Report ───")
    print(report)

    # 6. Plot decision boundary + confusion matrix
    fig = plot_decision_boundary()
    fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    print(f"[INFO] Results plot saved to {OUTPUT_PLOT}")
    plt.close(fig)


if __name__ == "__main__":
    main()
