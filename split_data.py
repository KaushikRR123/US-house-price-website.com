
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# Create a chronological key: year + month
df["sale_period"] = df["sale_year"] * 100 + df["sale_month"]

# Sort older sales first
df = df.sort_values("sale_period").reset_index(drop=True)

# Calculate split positions
total_rows = len(df)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

# Split chronologically
train_data = df.iloc[:train_end]
validation_data = df.iloc[train_end:validation_end]
test_data = df.iloc[validation_end:]

# Separate features and target
X_train = train_data.drop(columns=["price", "sale_period"])
y_train = train_data["price"]

X_val = validation_data.drop(columns=["price", "sale_period"])
y_val = validation_data["price"]

X_test = test_data.drop(columns=["price", "sale_period"])
y_test = test_data["price"]

# Display results
print("TRAINING DATA:", X_train.shape)
print("VALIDATION DATA:", X_val.shape)
print("TESTING DATA:", X_test.shape)

print("\nTRAINING PERIOD:")
print(train_data[["sale_year", "sale_month"]].agg(["min", "max"]))

print("\nVALIDATION PERIOD:")
print(validation_data[["sale_year", "sale_month"]].agg(["min", "max"]))

print("\nTESTING PERIOD:")
print(test_data[["sale_year", "sale_month"]].agg(["min", "max"]))

print("\nChronological splitting completed!")
