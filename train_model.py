
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load cleaned dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# Create chronological key
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]
df = df.sort_values("sale_period").reset_index(drop=True)

# Split data chronologically
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
validation = df.iloc[train_end:val_end]
test = df.iloc[val_end:]

# Separate inputs and target
X_train = train.drop(columns=["price", "sale_period"])
y_train = train["price"]

X_val = validation.drop(columns=["price", "sale_period"])
y_val = validation["price"]

X_test = test.drop(columns=["price", "sale_period"])
y_test = test["price"]

# Identify ZIP code as a categorical feature
categorical_features = ["zipcode"]

numeric_features = [
    column for column in X_train.columns
    if column not in categorical_features
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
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
    ]
)

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Train model
model.fit(X_train, y_train)

# Validation prediction
val_predictions = model.predict(X_val)

print("VALIDATION RESULTS")
print("MAE:", mean_absolute_error(y_val, val_predictions))
print("RMSE:", mean_squared_error(y_val, val_predictions) ** 0.5)
print("R2 Score:", r2_score(y_val, val_predictions))

# Final test prediction
test_predictions = model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("MAE:", mean_absolute_error(y_test, test_predictions))
print("RMSE:", mean_squared_error(y_test, test_predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, test_predictions))

# Save trained model
joblib.dump(model, "house_price_model.pkl")

print("\nModel saved successfully!")
