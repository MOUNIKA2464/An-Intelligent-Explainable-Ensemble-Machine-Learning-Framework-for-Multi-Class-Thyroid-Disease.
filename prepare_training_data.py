import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
import joblib


print("=" * 70)
print("THYROID DISEASE - TRAINING DATA PREPARATION")
print("=" * 70)


# ============================================================
# 1. LOAD CLEAN ORIGINAL DATASET
# ============================================================

file_path = "data/processed/thyroid_clean_original.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("target_4class", axis=1)
y = df["target_4class"]

print("\nNumber of features:", X.shape[1])

print("\nOriginal Class Distribution:")
print(y.value_counts())


# ============================================================
# 3. ENCODE TARGET
# ============================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nTarget Class Mapping:")

for i, class_name in enumerate(label_encoder.classes_):
    print(f"{class_name} -> {i}")


# ============================================================
# 4. ENCODE CATEGORICAL FEATURES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)


ordinal_encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

X_encoded = X.copy()

X_encoded[categorical_columns] = ordinal_encoder.fit_transform(
    X[categorical_columns]
)


print("\nCategorical feature encoding completed!")


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


print("\n" + "=" * 70)
print("TRAIN-TEST SPLIT COMPLETED")
print("=" * 70)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ============================================================
# 6. DISPLAY CLASS DISTRIBUTION
# ============================================================

print("\nTraining Class Distribution:")

train_distribution = pd.Series(
    y_train
).value_counts().sort_index()

for class_id, count in train_distribution.items():
    class_name = label_encoder.inverse_transform([class_id])[0]
    print(f"{class_name}: {count}")


print("\nTesting Class Distribution:")

test_distribution = pd.Series(
    y_test
).value_counts().sort_index()

for class_id, count in test_distribution.items():
    class_name = label_encoder.inverse_transform([class_id])[0]
    print(f"{class_name}: {count}")


# ============================================================
# 7. SAVE PREPARED DATA
# ============================================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)


# Reset indexes before saving
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)

pd.DataFrame({
    "target": y_train
}).reset_index(drop=True).to_csv(
    "data/processed/y_train_original.csv",
    index=False
)

pd.DataFrame({
    "target": y_test
}).reset_index(drop=True).to_csv(
    "data/processed/y_test_original.csv",
    index=False
)

X_train.to_csv(
    "data/processed/X_train_original.csv",
    index=False
)

X_test.to_csv(
    "data/processed/X_test_original.csv",
    index=False
)


# ============================================================
# 8. SAVE ENCODERS
# ============================================================

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

joblib.dump(
    ordinal_encoder,
    "models/ordinal_encoder.pkl"
)


print("\n" + "=" * 70)
print("TRAINING DATA PREPARATION COMPLETED")
print("=" * 70)

print("\nFiles saved:")

print("data/processed/X_train_original.csv")
print("data/processed/X_test_original.csv")
print("data/processed/y_train_original.csv")
print("data/processed/y_test_original.csv")

print("\nEncoders saved:")
print("models/label_encoder.pkl")
print("models/ordinal_encoder.pkl")