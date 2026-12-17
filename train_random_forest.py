
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# Sort by sale date
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]
df = df.sort_values("sale_period").reset_index(drop=True)

# Chronological split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
validation = df.iloc[train_end:val_end]
test = df.iloc[val_end:]

# Features and target
X_train = train.drop(columns=["price", "sale_period"])
y_train = train["price"]

X_val = validation.drop(columns=["price", "sale_period"])
y_val = validation["price"]

X_test = test.drop(columns=["price", "sale_period"])
y_test = test["price"]

# Feature types
categorical_features = ["zipcode"]
numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

# Preprocessing
preprocessor = ColumnTransformer([
    (
        "numeric",
        SimpleImputer(strategy="median"),
        numeric_features
    ),
    (
        "zipcode",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical_features
    )
])

# Random Forest pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Train
print("Training Random Forest...")
model.fit(X_train, y_train)

# Validation
val_predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("MAE:", mean_absolute_error(y_val, val_predictions))
print("RMSE:", mean_squared_error(y_val, val_predictions) ** 0.5)
print("R2:", r2_score(y_val, val_predictions))

# Final test
test_predictions = model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("MAE:", mean_absolute_error(y_test, test_predictions))
print("RMSE:", mean_squared_error(y_test, test_predictions) ** 0.5)
print("R2:", r2_score(y_test, test_predictions))

# Save model
joblib.dump(model, "random_forest_model.pkl")

print("\nRandom Forest model saved successfully!")
