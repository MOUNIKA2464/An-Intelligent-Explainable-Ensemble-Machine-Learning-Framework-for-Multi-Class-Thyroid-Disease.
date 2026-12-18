import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

print("=" * 65)
print("THYROID DISEASE CLASSIFICATION - FEATURE IMPORTANCE")
print("=" * 65)

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs("results/plots", exist_ok=True)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading training data...")

X_train = pd.read_csv(
    "data/processed/X_train_original.csv"
)

print("Training data loaded successfully!")
print("Number of features:", X_train.shape[1])


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading LightGBM model...")

model = joblib.load(
    "models/lightgbm_tuned.pkl"
)

print("Model loaded successfully!")


# ============================================================
# EXTRACT FEATURE IMPORTANCE
# ============================================================

print("\nExtracting feature importance...")

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

# Sort features
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES:")
print(feature_importance.head(15))


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

feature_importance.to_csv(
    "results/feature_importance.csv",
    index=False
)


# ============================================================
# VISUALIZE TOP 15 FEATURES
# ============================================================

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance Score")
plt.ylabel("Features")

plt.title(
    "Top 15 Important Features for Thyroid Disease Classification"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "results/plots/feature_importance.png",
    dpi=300
)

plt.show()


print("\n" + "=" * 65)
print("FEATURE IMPORTANCE ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nFiles generated:")
print("results/feature_importance.csv")
print("results/plots/feature_importance.png")