"""Week 03 supervised prediction comparison practical assignment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.compose import TransformedTargetRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

# CLASSIFICATION: scikit-learn's built-in, labeled Wine recognition dataset.
wine = load_wine(as_frame=True)
Xc, yc = wine.data, wine.target
Xc_dev, Xc_test, yc_dev, yc_test = train_test_split(
    Xc, yc, test_size=0.20, random_state=RANDOM_STATE, stratify=yc
)
Xc_train, Xc_val, yc_train, yc_val = train_test_split(
    Xc_dev, yc_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=yc_dev
)
classifiers = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
    "KNN_k5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
}
validation_rows = []
for name, model in classifiers.items():
    model.fit(Xc_train, yc_train)
    pred = model.predict(Xc_val)
    validation_rows.append({"model": name, "validation_accuracy": accuracy_score(yc_val, pred)})
validation = pd.DataFrame(validation_rows).sort_values(
    ["validation_accuracy", "model"], ascending=[False, True]
).reset_index(drop=True)
selected_name = validation.loc[0, "model"]
selected = classifiers[selected_name]
# Refit selected pipeline on all development data; test data remains untouched until now.
selected.fit(Xc_dev, yc_dev)
test_pred = selected.predict(Xc_test)
class_report = classification_report(yc_test, test_pred, target_names=wine.target_names, output_dict=True, zero_division=0)
class_examples = pd.DataFrame({"actual_class": wine.target_names[yc_test.to_numpy()],
                               "predicted_class": wine.target_names[test_pred]})
validation.to_csv(OUT / "classification_validation.csv", index=False)
class_examples.to_csv(OUT / "classification_heldout_predictions.csv", index=False)
with open(OUT / "classification_report.json", "w", encoding="utf-8") as f:
    json.dump({"selected_model": selected_name, "heldout_accuracy": accuracy_score(yc_test, test_pred),
               "classification_report": class_report}, f, indent=2)

# REGRESSION: reproducible small synthetic numeric dataset with a curved signal.
rng = np.random.default_rng(RANDOM_STATE)
x = np.linspace(-3.0, 3.0, 120)
y = 4.0 + 2.5*x + 1.8*(x**2) + rng.normal(0, 1.8, size=x.size)
Xr = pd.DataFrame({"input_x": x})
yr = pd.Series(y, name="numeric_target")
reg_data = Xr.copy(); reg_data["numeric_target"] = yr
reg_data.to_csv(ROOT / "walkthrough" / "data" / "synthetic_regression.csv", index=False)
Xr_dev, Xr_test, yr_dev, yr_test = train_test_split(Xr, yr, test_size=0.20, random_state=RANDOM_STATE)
regressors = {
    "DummyRegressor_mean": DummyRegressor(strategy="mean"),
    "LinearRegression": LinearRegression(),
    "PolynomialRegression_degree2": make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression()),
}
reg_rows = []
reg_predictions = {}
for name, model in regressors.items():
    model.fit(Xr_dev, yr_dev)
    pred = model.predict(Xr_test)
    reg_predictions[name] = pred
    reg_rows.append({"model": name, "MAE": mean_absolute_error(yr_test, pred),
                     "RMSE": float(np.sqrt(mean_squared_error(yr_test, pred))), "R2": r2_score(yr_test, pred)})
reg_results = pd.DataFrame(reg_rows).sort_values("RMSE").reset_index(drop=True)
reg_results.to_csv(OUT / "regression_comparison.csv", index=False)
reg_pred_frame = pd.DataFrame({"actual_numeric_target": yr_test.to_numpy(), **reg_predictions})
reg_pred_frame.to_csv(OUT / "regression_heldout_predictions.csv", index=False)

# Actual, compact run log for easy review/submission.
lines = ["WEEK 03 — SUPERVISED PREDICTION COMPARISON", "="*48,
         f"Wine dataset: {len(Xc)} rows, {Xc.shape[1]} numeric features, 3 wine classes.",
         f"Classification split: development={len(Xc_dev)}, held-out test={len(Xc_test)}; validation={len(Xc_val)}.",
         "Validation accuracy:"]
lines += [f"  {r.model}: {r.validation_accuracy:.4f}" for r in validation.itertuples()]
lines += [f"Selected on validation: {selected_name}", f"Held-out test accuracy: {accuracy_score(yc_test, test_pred):.4f}",
          "", f"Synthetic regression: {len(Xr)} rows; target = 4 + 2.5*x + 1.8*x^2 + Gaussian noise (seed={RANDOM_STATE}).",
          f"Regression development={len(Xr_dev)}, held-out test={len(Xr_test)}.", "Regression results (sorted by RMSE):"]
lines += [f"  {r.model}: MAE={r.MAE:.3f}, RMSE={r.RMSE:.3f}, R2={r.R2:.3f}" for r in reg_results.itertuples()]
lines += ["", "Observation: the degree-2 polynomial model can represent the curved x-squared signal; compare its test RMSE/R2 with the straight-line model.",
          "Scope: teaching datasets only; these scores do not establish performance on a real deployment."]
(OUT / "run_output.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("\n".join(lines))
