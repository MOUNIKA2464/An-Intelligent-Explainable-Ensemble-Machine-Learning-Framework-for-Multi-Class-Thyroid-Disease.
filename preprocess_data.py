import pandas as pd
import numpy as np
import os

print("=" * 70)
print("THYROID DISEASE - DATA PREPROCESSING")
print("=" * 70)


# ============================================================
# 1. LOAD ORIGINAL DATASET
# ============================================================

file_path = "data/raw/thyroidDF.csv"

df = pd.read_csv(file_path)

print("\nOriginal Dataset Shape:", df.shape)


# ============================================================
# 2. REMOVE UNNECESSARY COLUMN
# ============================================================

if "patient_id" in df.columns:
    df = df.drop(columns=["patient_id"])
    print("Removed patient_id column.")


# ============================================================
# 3. CREATE 4 TARGET CLASSES
# ============================================================

hyperthyroidism = [
    'A', 'AK', 'B', 'C', 'CI', 'D', 'DR'
]

hypothyroidism = [
    'E', 'F', 'FK', 'G', 'GI', 'GK',
    'H', 'HK'
]

other_thyroid = [
    'I', 'J', 'K', 'KJ', 'L', 'LJ',
    'M', 'MI', 'MK', 'N', 'O',
    'OI', 'P', 'Q', 'R', 'S'
]


def map_target(value):

    if value == '-':
        return 'Normal'

    elif value in hyperthyroidism:
        return 'Hyperthyroidism'

    elif value in hypothyroidism:
        return 'Hypothyroidism'

    elif value in other_thyroid:
        return 'Other_Thyroid_Condition'

    else:
        return np.nan


df["target_4class"] = df["target"].apply(map_target)


# Remove original target
df = df.drop(columns=["target"])


# Remove unmapped rows if any
before_rows = len(df)

df = df.dropna(subset=["target_4class"])

after_rows = len(df)

print(f"\nRows before target mapping cleanup: {before_rows}")
print(f"Rows after target mapping cleanup: {after_rows}")


# ============================================================
# 4. DISPLAY NEW CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("4-CLASS TARGET DISTRIBUTION")
print("=" * 70)

print(df["target_4class"].value_counts())


# ============================================================
# 5. REMOVE TBG COLUMN
# ============================================================

# TBG has excessive missing values
if "TBG" in df.columns:
    df = df.drop(columns=["TBG"])
    print("\nRemoved TBG column due to excessive missing values.")


# ============================================================
# 6. HANDLE NUMERICAL MISSING VALUES
# ============================================================

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns


for column in numerical_columns:

    missing_count = df[column].isnull().sum()

    if missing_count > 0:

        median_value = df[column].median()

        df[column] = df[column].fillna(median_value)

        print(
            f"Filled {missing_count} missing values "
            f"in {column} using median."
        )


# ============================================================
# 7. HANDLE CATEGORICAL MISSING VALUES
# ============================================================

categorical_columns = df.select_dtypes(
    include=["object"]
).columns


for column in categorical_columns:

    if column != "target_4class":

        missing_count = df[column].isnull().sum()

        if missing_count > 0:

            mode_value = df[column].mode()[0]

            df[column] = df[column].fillna(mode_value)

            print(
                f"Filled {missing_count} missing values "
                f"in {column} using mode."
            )


# ============================================================
# 8. FINAL MISSING VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("FINAL MISSING VALUE CHECK")
print("=" * 70)

missing_values = df.isnull().sum()
remaining = missing_values[missing_values > 0]

if len(remaining) == 0:
    print("SUCCESS: No missing values remaining!")
else:
    print(remaining)


# ============================================================
# 9. SAVE CLEAN DATASET
# ============================================================

os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/thyroid_clean_original.csv"

df.to_csv(output_path, index=False)


print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFinal Dataset Shape:", df.shape)
print("Saved at:", output_path)