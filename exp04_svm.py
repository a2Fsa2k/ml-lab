import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

Path("outputs").mkdir(exist_ok=True)

iris = load_iris()
X = iris.data
y = iris.target
print("[INFO] Dataset loaded")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("[INFO] Training started...")
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)
print("[INFO] Training completed")

y_pred = svm_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

ConfusionMatrixDisplay.from_estimator(svm_model, X_test, y_test)
plt.title("Confusion Matrix - SVM")
plt.savefig("outputs/exp04_svm_results.png", dpi=150)
plt.close()
print("[INFO] Plot saved to outputs/exp04_svm_results.png")
