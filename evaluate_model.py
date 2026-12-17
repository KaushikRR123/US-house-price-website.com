
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)

# Load dataset and trained model
df = pd.read_csv("data/cleaned_house_data.csv")
model = joblib.load("house_price_model.pkl")

# Recreate chronological test split
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]
df = df.sort_values("sale_period").reset_index(drop=True)

test_start = int(len(df) * 0.85)
test = df.iloc[test_start:]

X_test = test.drop(columns=["price", "sale_period"])
y_test = test["price"]

# Predict house prices
predictions = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
median_error = median_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Percentage error (avoid division by zero)
percentage_error = (
    abs(y_test - predictions) / y_test
).mean() * 100

print("MODEL EVALUATION")
print("-------------------------")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"Median Absolute Error: ${median_error:,.2f}")
print(f"Mean Absolute Percentage Error: {percentage_error:.2f}%")
print(f"R2 Score: {r2:.4f}")

# Compare actual and predicted prices
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

results["Absolute Error"] = abs(
    results["Actual Price"] - results["Predicted Price"]
)

print("\nSAMPLE PREDICTIONS")
print(results.head(10))

print("\nLARGEST PREDICTION ERRORS")
print(results.nlargest(5, "Absolute Error"))

# Save evaluation results
results.to_csv("data/prediction_results.csv", index=False)

print("\nEvaluation completed!")
