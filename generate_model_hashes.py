import hashlib
import json
import os

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models"
)

MODEL_FILES = [
    "xgboost_tuned.pkl",
    "catboost_tuned.pkl",
    "lightgbm_tuned.pkl"
]

hashes = {}

for model_file in MODEL_FILES:
    file_path = os.path.join(MODEL_DIR, model_file)

    if not os.path.exists(file_path):
        print(f"ERROR: {model_file} not found.")
        continue

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            sha256.update(block)

    hashes[model_file] = sha256.hexdigest()

    print(f"{model_file}")
    print(f"SHA-256: {hashes[model_file]}")
    print()

hash_file = os.path.join(MODEL_DIR, "model_hashes.json")

with open(hash_file, "w") as f:
    json.dump(hashes, f, indent=4)

print("Model hashes saved successfully.")
print(f"File: {hash_file}")