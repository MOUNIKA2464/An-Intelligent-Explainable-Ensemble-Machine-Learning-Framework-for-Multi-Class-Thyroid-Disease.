import os
import json
import hashlib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
HASH_FILE = os.path.join(MODEL_DIR, "model_hashes.json")

MODEL_FILE = "xgboost_tuned.pkl"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


print("\n" + "=" * 65)
print("MODEL TAMPERING DETECTION TEST")
print("=" * 65)

# Read the trusted hash
with open(HASH_FILE, "r") as f:
    trusted_hashes = json.load(f)

trusted_hash = trusted_hashes[MODEL_FILE]

print(f"\nModel: {MODEL_FILE}")
print(f"Trusted SHA-256: {trusted_hash}")

# Calculate current hash
current_hash = calculate_sha256(MODEL_PATH)

print(f"Current SHA-256:  {current_hash}")

print("\nChecking integrity...")

if current_hash == trusted_hash:
    print("✓ MODEL INTEGRITY PASSED")
    print("No modification detected.")
else:
    print("✗ MODEL INTEGRITY FAILED")
    print("WARNING: Model file may have been modified!")

print("=" * 65)