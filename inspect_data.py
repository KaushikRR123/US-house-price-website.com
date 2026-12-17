
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/kc_house_data.csv")

# 1. Display first 5 rows
print("\nFIRST 5 ROWS")
print(df.head())

# 2. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 3. Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# 4. Dataset information
print("\nDATASET INFORMATION")
df.info()

# 5. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 6. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())
