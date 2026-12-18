import pandas as pd
import joblib

X_test = pd.read_csv("data/processed/X_test_original.csv")
y_test = pd.read_csv("data/processed/y_test_original.csv").iloc[:, 0]

label_encoder = joblib.load("models/label_encoder.pkl")

# Select one sample
index = 0

patient = X_test.iloc[index]
actual_class = y_test.iloc[index]

print("=" * 70)
print("REAL TEST-SET PATIENT")
print("=" * 70)

print("\nActual class:")
print(f"{actual_class} -> {label_encoder.inverse_transform([actual_class])[0]}")

print("\nPatient values:")
for feature, value in patient.items():
    print(f"{feature}: {value}")