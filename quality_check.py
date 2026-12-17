
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_house_data.csv")

print("Dataset Shape:", df.shape)

# Features to investigate
features = [
    "price",
    "sqft_living",
    "sqft_lot",
    "bedrooms",
    "bathrooms"
]

# STEP 1: Statistical analysis
print("\nSTATISTICAL SUMMARY")

for column in features:
    print(f"\n{column}")
    print(df[column].describe())

# STEP 2: IQR outlier detection
print("\nOUTLIER DETECTION")

for column in features:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(f"\nFeature: {column}")
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Outlier Count:", len(outliers))

# STEP 3: Visualize outliers
for column in features:

    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[column])

    plt.title(f"Outlier Analysis - {column}")

    plt.show()

# STEP 4: Inspect extreme records
print("\nTOP 10 MOST EXPENSIVE HOUSES")

print(
    df.nlargest(10, "price")[
        ["price", "bedrooms", "bathrooms", "sqft_living"]
    ]
)

print("\nTOP BEDROOM COUNTS")

print(
    df.nlargest(10, "bedrooms")[
        ["price", "bedrooms", "bathrooms", "sqft_living"]
    ]
)

print("\nQUALITY CHECK COMPLETED")
