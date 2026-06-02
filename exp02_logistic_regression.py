import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import urllib.request

url = "https://raw.githubusercontent.com/Avik-Jain/100-Days-Of-ML-Code/master/datasets/Social_Network_Ads.csv"
Path("data").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

if not Path("data/userdata.csv").exists():
    print("[INFO] Dataset downloading...")
    urllib.request.urlretrieve(url, "data/userdata.csv")
else:
    print("[INFO] Dataset found")

dataset = pd.read_csv("data/userdata.csv")
print("[INFO] Dataset loaded")

X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, 4].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

from sklearn.linear_model import LogisticRegression
print("[INFO] Training started...")
classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, y_train)
print("[INFO] Training completed")

y_pred = classifier.predict(X_test)
print("Predictions:", y_pred)

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

ConfusionMatrixDisplay.from_estimator(classifier, X_test, y_test)
plt.title("Confusion Matrix - Logistic Regression")
plt.savefig("outputs/exp02_confusion_matrix.png", dpi=150)
plt.close()
print("[INFO] Plot saved to outputs/exp02_confusion_matrix.png")
