import pandas as pd

print("=" * 70)
print("ORIGINAL THYROID DATASET VERIFICATION")
print("=" * 70)

# Load dataset
file_path = "data/raw/thyroidDF.csv"

df = pd.read_csv(file_path)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nTarget Distribution:")
print(df["target"].value_counts())

print("\nMissing Values:")
missing = df.isnull().sum()
print(missing[missing > 0])

print("\nData Types:")
print(df.dtypes)

print("\n" + "=" * 70)
print("DATASET VERIFICATION COMPLETED")
print("=" * 70)