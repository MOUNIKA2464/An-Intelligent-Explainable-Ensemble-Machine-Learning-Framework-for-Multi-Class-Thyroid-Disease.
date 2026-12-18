import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from security import verify_model_integrity


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
HASH_FILE = os.path.join(MODEL_DIR, "model_hashes.json")


print("\n" + "=" * 60)
print("MODEL INTEGRITY SECURITY TEST")
print("=" * 60)

success, message = verify_model_integrity(
    MODEL_DIR,
    HASH_FILE
)

if success:
    print("\n✓ MODEL INTEGRITY CHECK PASSED")
    print(message)
else:
    print("\n✗ MODEL INTEGRITY CHECK FAILED")
    print(message)

print("=" * 60)