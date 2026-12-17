
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# Chronological sorting
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]
df = df.sort_values("sale_period").reset_index(drop=True)

# Recreate chronological split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
test = df.iloc[val_end:]

X_test = test.drop(columns=["price", "sale_period"])
y_test = test["price"]

# Load trained Linear Regression model
model = joblib.load("house_price_model.pkl")

# Model predictions
ml_predictions = model.predict(X_test)

# Baseline: predict training median for every test house
baseline_value = train["price"].median()
baseline_predictions = [baseline_value] * len(y_test)

# Evaluation function
def evaluate_model(name, actual, predicted):
    print(f"\n{name}")
    print("MAE:", mean_absolute_error(actual, predicted))
    print("RMSE:", mean_squared_error(actual, predicted) ** 0.5)
    print("R2 Score:", r2_score(actual, predicted))

# Compare
evaluate_model("BASELINE MODEL", y_test, baseline_predictions)
evaluate_model("LINEAR REGRESSION", y_test, ml_predictions)

print("\nBASELINE VALUE:", baseline_value)
print("\nMODEL COMPARISON COMPLETED!")
