"""
Experiment 1: Linear Regression
Goal: Predict salary using years of experience
Dataset: Salary_Data.csv from GitHub
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path
import urllib.request
import sys

# ─── Configuration ───────────────────────────────────────────────────────────

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "AdiPersonalWorks/Random/master/student_scores%20-%20student_scores.csv"
)
DATASET_FILE = DATA_DIR / "Salary_Data.csv"
OUTPUT_PLOT = OUTPUT_DIR / "exp01_regression_plot.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def setup_directories() -> None:
    """Create data/ and outputs/ directories if they don't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset() -> None:
    """Download Salary_Data.csv if it does not already exist."""
    if DATASET_FILE.exists():
        print("[INFO] Dataset found — reusing existing file.")
        return

    print("[INFO] Dataset downloading...")
    try:
        urllib.request.urlretrieve(DATASET_URL, DATASET_FILE)
        print("[INFO] Dataset downloaded successfully.")
    except Exception as exc:
        print(f"[ERROR] Failed to download dataset: {exc}")
        sys.exit(1)


def load_dataset() -> pd.DataFrame:
    """Load the CSV into a DataFrame."""
    print("[INFO] Dataset loaded.")
    return pd.read_csv(DATASET_FILE)


def main() -> None:
    # 1. Setup
    setup_directories()
    download_dataset()

    # 2. Load data
    df = load_dataset()
    print(df.head(), "\n")

    # The dataset has columns: "Hours" and "Scores".
    # Rename to generic X, y for clarity.
    # (Optional) rename to match "YearsExperience" / "Salary"
    X = df.iloc[:, 0:1].values  # First column: feature
    y = df.iloc[:, 1].values    # Second column: target

    # 3. Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}\n")

    # 4. Train Linear Regression model
    print("[INFO] Training started...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("[INFO] Training completed.\n")

    # 5. Model parameters
    print(f"Coefficient (slope):     {model.coef_[0]:.4f}")
    print(f"Intercept:               {model.intercept_:.4f}")
    print(f"Regression equation:     y = {model.coef_[0]:.4f} * x + {model.intercept_:.4f}\n")

    # 6. Predictions & evaluation
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("─── Test Set Evaluation ───")
    print(f"R² Score:                 {r2:.4f}")
    print(f"Mean Absolute Error:      {mae:.4f}")
    print(f"Root Mean Squared Error:  {rmse:.4f}\n")

    # 7. Show side-by-side predictions
    comparison = pd.DataFrame({"Actual": y_test, "Predicted": y_pred.round(2)})
    print("─── Actual vs Predicted ───")
    print(comparison.to_string(index=False))
    print()

    # 8. Plot regression line
    plt.figure(figsize=(8, 5))
    plt.scatter(X_train, y_train, color="blue", label="Training data", alpha=0.7)
    plt.scatter(X_test, y_test, color="green", label="Test data", alpha=0.7)
    plt.plot(
        X_train, model.predict(X_train),
        color="red", linewidth=2, label="Regression line"
    )
    plt.xlabel("Years of Experience")
    plt.ylabel("Salary")
    plt.title("Linear Regression — Salary vs Experience")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    print(f"[INFO] Plot saved to {OUTPUT_PLOT}")

    # Optionally show on screen (disabled for headless runs)
    # plt.show()
    plt.close()


if __name__ == "__main__":
    main()
