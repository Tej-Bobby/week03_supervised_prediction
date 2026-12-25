"""Reproduce the local walkthrough using its included synthetic CSV input."""
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "synthetic_regression.csv")
X, y = data[["input_x"]], data["numeric_target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
for name, model in [("linear", LinearRegression()), ("polynomial_degree_2", make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()))]:
    model.fit(X_train, y_train); p = model.predict(X_test)
    print(f"{name}: MAE={mean_absolute_error(y_test,p):.3f}, RMSE={mean_squared_error(y_test,p)**0.5:.3f}")
print("Input rows:", len(data), "| feature: input_x | target: numeric_target")
