
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_house_data.csv")

# X = Input features
X = df.drop(columns=["price"])

# y = Target value
y = df["price"]

print("FEATURES (X)")
print(X.head())

print("\nTARGET (y)")
print(y.head())

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

# Confirm price is not inside X
assert "price" not in X.columns

print("\nFeature preparation completed!")
