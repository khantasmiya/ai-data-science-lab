"""Polynomial regression: underfitting versus overfitting on synthetic data."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
X = np.linspace(-3, 3, 100).reshape(-1, 1)
y = X.ravel()**3 - X.ravel()**2 + np.random.normal(0, 3, 100)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_plot = np.linspace(-3, 3, 300).reshape(-1, 1)

plt.figure(figsize=(12, 5))
print("Degree | Train RMSE | Test RMSE | MAE | R2")
for i, degree in enumerate([1, 3, 15], start=1):
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(X_train, y_train)
    pred = model.predict(X_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{degree:6} | {train_rmse:10.2f} | {test_rmse:9.2f} | "
          f"{mean_absolute_error(y_test, pred):.2f} | {r2_score(y_test, pred):.3f}")
    plt.subplot(1, 3, i)
    plt.scatter(X_train, y_train, s=15)
    plt.plot(X_plot, model.predict(X_plot), color="red")
    plt.title(f"Degree {degree}")
plt.tight_layout()
plt.show()
