import pandas as pd
from imblearn.over_sampling import SMOTENC

print("=" * 70)
print("THYROID DISEASE - TRAINING DATA BALANCING")
print("=" * 70)


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

X_train = pd.read_csv("data/processed/X_train_original.csv")
y_train = pd.read_csv("data/processed/y_train_original.csv")

# Convert target dataframe to series
y_train = y_train.iloc[:, 0]

print("\nTraining data loaded successfully!")

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# ============================================================
# 2. ORIGINAL CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL TRAINING CLASS DISTRIBUTION")
print("=" * 70)

print(y_train.value_counts())


# ============================================================
# 3. IDENTIFY CATEGORICAL FEATURES
# ============================================================

# These are the categorical columns from preprocessing
categorical_columns = [
    'sex',
    'on_thyroxine',
    'query_on_thyroxine',
    'on_antithyroid_meds',
    'sick',
    'pregnant',
    'thyroid_surgery',
    'I131_treatment',
    'query_hypothyroid',
    'query_hyperthyroid',
    'lithium',
    'goitre',
    'tumor',
    'hypopituitary',
    'psych',
    'TSH_measured',
    'T3_measured',
    'TT4_measured',
    'T4U_measured',
    'FTI_measured',
    'TBG_measured',
    'referral_source'
]


# Get column indexes for SMOTENC
categorical_indices = [
    X_train.columns.get_loc(column)
    for column in categorical_columns
    if column in X_train.columns
]

print("\nCategorical feature indices:")
print(categorical_indices)

print("\nNumber of categorical features:", len(categorical_indices))


# ============================================================
# 4. APPLY SMOTENC
# ============================================================

print("\n" + "=" * 70)
print("APPLYING SMOTENC")
print("=" * 70)


smote_nc = SMOTENC(
    categorical_features=categorical_indices,
    sampling_strategy="not majority",
    random_state=42,
    k_neighbors=5
)


X_train_balanced, y_train_balanced = smote_nc.fit_resample(
    X_train,
    y_train
)


# ============================================================
# 5. BALANCED CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("BALANCED TRAINING CLASS DISTRIBUTION")
print("=" * 70)

print(y_train_balanced.value_counts())


print("\nOriginal training samples:", len(X_train))
print("Balanced training samples:", len(X_train_balanced))


# ============================================================
# 6. SAVE BALANCED DATA
# ============================================================

X_train_balanced.to_csv(
    "data/processed/X_train_balanced.csv",
    index=False
)

pd.DataFrame(y_train_balanced).to_csv(
    "data/processed/y_train_balanced.csv",
    index=False
)


print("\n" + "=" * 70)
print("TRAINING DATA BALANCING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFiles saved:")

print("data/processed/X_train_balanced.csv")
print("data/processed/y_train_balanced.csv")

# ============================================================
# 7. CREATE COMPLETE COMBINED BALANCED DATASET
# ============================================================

print("\nCreating complete combined dataset...")

# Create a copy of balanced features
combined_dataset = X_train_balanced.copy()

# Add target column
combined_dataset["target"] = y_train_balanced.values


# Save complete dataset
combined_dataset.to_csv(
    "data/processed/combined_balanced_dataset.csv",
    index=False
)


print("\nCombined dataset created successfully!")

print("Combined dataset shape:", combined_dataset.shape)

print("\nCombined class distribution:")
print(combined_dataset["target"].value_counts())

print(
    "\nFile saved:"
)

print(
    "data/processed/combined_balanced_dataset.csv"
)
# ============================================================
# 7. IMPORTANT NOTE
# ============================================================

print("\nIMPORTANT:")
print("Only training data was balanced.")
print("Testing data remains unchanged for fair evaluation.")