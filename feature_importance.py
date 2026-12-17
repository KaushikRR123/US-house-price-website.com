
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load trained Random Forest pipeline
model = joblib.load("random_forest_model.pkl")

# Get preprocessing and Random Forest components
preprocessor = model.named_steps["preprocessor"]
random_forest = model.named_steps["regressor"]

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Get importance values
importance_values = random_forest.feature_importances_

# Create importance dataframe
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort from highest to lowest
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()

# Save report
importance_df.to_csv("feature_importance.csv", index=False)

print("\nFeature importance report saved!")
