import pandas as pd
import numpy as np
import joblib

print("=" * 70)
print("REAL TEST PATIENT - ENSEMBLE VALIDATION")
print("=" * 70)

# ------------------------------------------------------------
# Load test data
# ------------------------------------------------------------

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_original.csv"
).iloc[:, 0]

# ------------------------------------------------------------
# Load preprocessing and models
# ------------------------------------------------------------

scaler = joblib.load(
    "models/feature_scaler.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

xgb_model = joblib.load(
    "models/xgboost_tuned.pkl"
)

catboost_model = joblib.load(
    "models/catboost_tuned.pkl"
)

lightgbm_model = joblib.load(
    "models/lightgbm_tuned.pkl"
)

# ------------------------------------------------------------
# Select the same real test patient
# ------------------------------------------------------------

index = 0

X_patient = X_test.iloc[[index]]
actual_class = y_test.iloc[index]

# ------------------------------------------------------------
# Scale exactly as during prediction
# ------------------------------------------------------------

X_patient_scaled = pd.DataFrame(
    scaler.transform(X_patient),
    columns=X_patient.columns
)

# ------------------------------------------------------------
# Individual model predictions
# ------------------------------------------------------------

xgb_prob = xgb_model.predict_proba(
    X_patient_scaled
)

cat_prob = catboost_model.predict_proba(
    X_patient_scaled
)

lgb_prob = lightgbm_model.predict_proba(
    X_patient_scaled
)

# ------------------------------------------------------------
# Soft voting
# ------------------------------------------------------------

ensemble_prob = (
    xgb_prob +
    cat_prob +
    lgb_prob
) / 3

predicted_class = np.argmax(
    ensemble_prob,
    axis=1
)[0]

confidence = (
    np.max(ensemble_prob) * 100
)

actual_disease = label_encoder.inverse_transform(
    [actual_class]
)[0]

predicted_disease = label_encoder.inverse_transform(
    [predicted_class]
)[0]

# ------------------------------------------------------------
# Display actual class
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("ACTUAL TEST PATIENT")
print("=" * 70)

print(
    f"\nActual class: "
    f"{actual_class} -> {actual_disease}"
)

# ------------------------------------------------------------
# Display individual model probabilities
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("XGBOOST PROBABILITIES")
print("=" * 70)

for disease, probability in zip(
    label_encoder.classes_,
    xgb_prob[0]
):
    print(
        f"{disease}: {probability * 100:.2f}%"
    )


print("\n" + "=" * 70)
print("CATBOOST PROBABILITIES")
print("=" * 70)

for disease, probability in zip(
    label_encoder.classes_,
    cat_prob[0]
):
    print(
        f"{disease}: {probability * 100:.2f}%"
    )


print("\n" + "=" * 70)
print("LIGHTGBM PROBABILITIES")
print("=" * 70)

for disease, probability in zip(
    label_encoder.classes_,
    lgb_prob[0]
):
    print(
        f"{disease}: {probability * 100:.2f}%"
    )


print("\n" + "=" * 70)
print("FINAL ENSEMBLE PROBABILITIES")
print("=" * 70)

for disease, probability in zip(
    label_encoder.classes_,
    ensemble_prob[0]
):
    print(
        f"{disease}: {probability * 100:.2f}%"
    )

# ------------------------------------------------------------
# Final result
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL RESULT")
print("=" * 70)

print(
    f"\nActual Disease: {actual_disease}"
)

print(
    f"Predicted Disease: {predicted_disease}"
)

print(
    f"Confidence: {confidence:.2f}%"
)

print(
    f"\nCorrect Prediction: "
    f"{predicted_class == actual_class}"
)

print("\n" + "=" * 70)
print("TEST COMPLETED")
print("=" * 70)