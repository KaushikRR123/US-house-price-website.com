
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("data/kc_house_data.csv")

print("Original Shape:", df.shape)

# STEP 1: Remove duplicate records
df = df.drop_duplicates()

# STEP 2: Convert sale date into datetime
df["date"] = pd.to_datetime(df["date"])

# STEP 3: Create new date features
df["sale_year"] = df["date"].dt.year
df["sale_month"] = df["date"].dt.month

# STEP 4: Create house age
df["house_age"] = df["sale_year"] - df["yr_built"]

# STEP 5: Create renovation indicator
df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)

# STEP 6: Calculate basement availability
df["has_basement"] = (df["sqft_basement"] > 0).astype(int)

# STEP 7: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 8: Check invalid values
print("\nInvalid Values:")

print("Invalid prices:", (df["price"] <= 0).sum())
print("Invalid living area:", (df["sqft_living"] <= 0).sum())
print("Invalid bedrooms:", (df["bedrooms"] < 0).sum())
print("Invalid bathrooms:", (df["bathrooms"] < 0).sum())

# STEP 9: Remove clearly invalid records
df = df[
    (df["price"] > 0) &
    (df["sqft_living"] > 0) &
    (df["bedrooms"] >= 0) &
    (df["bathrooms"] >= 0)
].copy()

# STEP 10: Remove unnecessary columns
df = df.drop(columns=["id", "date"])

# STEP 11: Save cleaned dataset
df.to_csv("data/cleaned_house_data.csv", index=False)

print("\nFinal Shape:", df.shape)
print("\nCleaned Dataset Saved Successfully!")
print(df.head())
