import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import urllib.request

url = "https://raw.githubusercontent.com/AdiPersonalWorks/Random/master/student_scores%20-%20student_scores.csv"
Path("data").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

if not Path("data/Salary_Data.csv").exists():
    print("[INFO] Dataset downloading...")
    urllib.request.urlretrieve(url, "data/Salary_Data.csv")
else:
    print("[INFO] Dataset found")

dataset = pd.read_csv("data/Salary_Data.csv")
print("[INFO] Dataset loaded")

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 1].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1/3, random_state=0)

from sklearn.linear_model import LinearRegression
print("[INFO] Training started...")
regressor = LinearRegression()
regressor.fit(X_train, y_train)
print("[INFO] Training completed")

y_pred = regressor.predict(X_test)

print("Coefficient:", regressor.coef_[0])
print("Intercept:", regressor.intercept_)

from sklearn.metrics import r2_score
print("R² Score:", r2_score(y_test, y_pred))

plt.scatter(X_train, y_train, color='green', label='Training')
plt.scatter(X_test, y_test, color='blue', label='Test')
plt.plot(X_train, regressor.predict(X_train), color='red', label='Regression line')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.savefig("outputs/exp01_regression_plot.png", dpi=150)
plt.close()

print("[INFO] Plot saved to outputs/exp01_regression_plot.png")
