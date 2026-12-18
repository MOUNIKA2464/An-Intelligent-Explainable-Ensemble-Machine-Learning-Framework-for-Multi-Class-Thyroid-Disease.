from security import (
    validate_age,
    validate_numeric,
    validate_binary,
    validate_sex,
    validate_referral_source,
    sanitize_text
)


print("=" * 60)
print("SECURITY MODULE TEST")
print("=" * 60)


# ============================================================
# 1. AGE VALIDATION
# ============================================================

print("\n1. AGE VALIDATION")

print("Valid age:")
print(validate_age(32))

print("Invalid age:")
print(validate_age(150))


# ============================================================
# 2. NUMERIC VALIDATION
# ============================================================

print("\n2. NUMERIC VALIDATION")

print("Valid TSH:")
print(validate_numeric(7.1, "TSH", 0, 100000))

print("Invalid TSH:")
print(validate_numeric("abc", "TSH", 0, 100000))


# ============================================================
# 3. BINARY VALIDATION
# ============================================================

print("\n3. BINARY VALIDATION")

print("Valid binary value:")
print(validate_binary("t", "sick"))

print("Invalid binary value:")
print(validate_binary("x", "sick"))


# ============================================================
# 4. SEX VALIDATION
# ============================================================

print("\n4. SEX VALIDATION")

print("Valid sex:")
print(validate_sex("F"))

print("Invalid sex:")
print(validate_sex("X"))


# ============================================================
# 5. REFERRAL SOURCE VALIDATION
# ============================================================

print("\n5. REFERRAL SOURCE VALIDATION")

valid_sources = [
    "STMW",
    "SVHC",
    "SVHD",
    "SVI",
    "WEST",
    "other"
]

print("Valid referral source:")
print(validate_referral_source("SVHC", valid_sources))

print("Invalid referral source:")
print(validate_referral_source("INVALID", valid_sources))


# ============================================================
# 6. TEXT SANITIZATION
# ============================================================

print("\n6. TEXT SANITIZATION")

print("Normal text:")
print(sanitize_text("SVHC"))

print("Unsafe text:")
print(sanitize_text("<script>alert('test')</script>"))


print("\n" + "=" * 60)
print("SECURITY TEST COMPLETED")
print("=" * 60)