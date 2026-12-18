import hashlib
import os
import re


# ============================================================
# 1. AGE VALIDATION
# ============================================================

def validate_age(age):
    """Validate patient age."""

    try:
        age = float(age)
    except (ValueError, TypeError):
        return False, "Age must be numeric."

    if age < 1 or age > 100:
        return False, "Age must be between 1 and 100."

    return True, "Valid"


# ============================================================
# 2. NUMERIC VALUE VALIDATION
# ============================================================

def validate_numeric(value, name, min_value=None, max_value=None):
    """Validate numerical thyroid measurements."""

    try:
        value = float(value)
    except (ValueError, TypeError):
        return False, f"{name} must be numeric."

    if min_value is not None and value < min_value:
        return False, f"{name} cannot be less than {min_value}."

    if max_value is not None and value > max_value:
        return False, f"{name} cannot be greater than {max_value}."

    return True, "Valid"


# ============================================================
# 3. BINARY INPUT VALIDATION
# ============================================================

def validate_binary(value, name):
    """Validate true/false input."""

    value = str(value).lower().strip()

    if value not in ["t", "f"]:
        return False, f"{name} must be 't' or 'f'."

    return True, "Valid"


# ============================================================
# 4. SEX VALIDATION
# ============================================================

def validate_sex(value):
    """Validate sex input."""

    value = str(value).upper().strip()

    if value not in ["M", "F"]:
        return False, "Sex must be M or F."

    return True, "Valid"


# ============================================================
# 5. REFERRAL SOURCE VALIDATION
# ============================================================

def validate_referral_source(value, valid_sources):
    """Validate referral source against trained encoder categories."""

    value = str(value).strip()

    if value not in valid_sources:
        return False, (
            "Invalid referral source. "
            f"Allowed values: {', '.join(valid_sources)}"
        )

    return True, "Valid"


# ============================================================
# 6. FILE HASH GENERATION
# ============================================================

def calculate_file_hash(file_path):
    """
    Calculate SHA-256 hash of a file.
    Used for model-file integrity verification.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(4096),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# ============================================================
# 7. FILE INTEGRITY VERIFICATION
# ============================================================

def verify_file_integrity(file_path, expected_hash):
    """Verify SHA-256 integrity of a file."""

    if not os.path.exists(file_path):
        return False, "File does not exist."

    current_hash = calculate_file_hash(file_path)

    if current_hash == expected_hash:
        return True, "File integrity verified."

    return False, "WARNING: File integrity verification failed."


# ============================================================
# 8. TEXT SANITIZATION
# ============================================================

def sanitize_text(value):
    """Remove unexpected characters from text input."""

    if value is None:
        return ""

    value = str(value).strip()

    value = re.sub(
        r"[^a-zA-Z0-9_\- ]",
        "",
        value
    )

    return value
def verify_model_integrity(model_dir, hash_file):
    """
    Verify the integrity of trained model files using SHA-256 hashes.
    """

    import json

    if not os.path.exists(hash_file):
        return False, "Model hash file not found."

    try:
        with open(hash_file, "r") as f:
            expected_hashes = json.load(f)
    except Exception as e:
        return False, f"Unable to read model hash file: {e}"

    for model_file, expected_hash in expected_hashes.items():

        model_path = os.path.join(model_dir, model_file)

        if not os.path.exists(model_path):
            return False, f"Model file missing: {model_file}"

        current_hash = calculate_file_hash(model_path)

        if current_hash != expected_hash:
            return False, (
                f"Model integrity verification failed: {model_file}"
            )

        print(f"✓ {model_file} integrity verified")

    return True, "All model files passed integrity verification."