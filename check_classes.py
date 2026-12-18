import joblib

label_encoder = joblib.load("models/label_encoder.pkl")

print("=" * 50)
print("THYROID DISEASE CLASS MAPPING")
print("=" * 50)

for index, class_name in enumerate(label_encoder.classes_):
    print(f"{index} -> {class_name}")