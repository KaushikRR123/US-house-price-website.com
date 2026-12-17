
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# Chronological sorting
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]
df = df.sort_values("sale_period").reset_index(drop=True)

# Same train, validation and test split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
test = df.iloc[val_end:]

X_test = test.drop(columns=["price", "sale_period"])
y_test = test["price"]

# Load models
linear_model = joblib.load("house_price_model.pkl")
forest_model = joblib.load("random_forest_model.pkl")

# Predictions
baseline_predictions = [train["price"].median()] * len(y_test)
linear_predictions = linear_model.predict(X_test)
forest_predictions = forest_model.predict(X_test)

# Evaluation
models = {
    "Median Baseline": baseline_predictions,
    "Linear Regression": linear_predictions,
    "Random Forest": forest_predictions
}

results = []

for name, predictions in models.items():
    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2 Score": r2_score(y_test, predictions)
    })

# Create comparison table
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.to_string(index=False))

# Identify best model based on MAE
best_model = results_df.loc[results_df["MAE"].idxmin(), "Model"]

print("\nBest model based on MAE:", best_model)

# Save report
results_df.to_csv("model_comparison.csv", index=False)

print("\nComparison report saved!")
