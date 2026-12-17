
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/kc_house_data.csv")

# Set chart style
sns.set_theme(style="whitegrid")

# 1. House price distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["price"], bins=50, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("House Price ($)")
plt.ylabel("Number of Houses")
plt.show()

# 2. Average price by bedrooms
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="bedrooms", y="price")
plt.title("Average House Price by Bedrooms")
plt.show()

# 3. Living area vs house price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="sqft_living", y="price")
plt.title("Living Area vs House Price")
plt.xlabel("Living Area (sqft)")
plt.ylabel("House Price ($)")
plt.show()

# 4. Correlation with house price
correlation = df.select_dtypes(include="number").corr()

print("\nCORRELATION WITH HOUSE PRICE")
print(correlation["price"].sort_values(ascending=False))

plt.figure(figsize=(12, 8))
sns.heatmap(correlation, cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()

# 5. Check unusual house prices
print("\nHOUSE PRICE SUMMARY")
print(df["price"].describe())

print("\nEDA COMPLETED")
