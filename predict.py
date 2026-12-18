import pandas as pd
import numpy as np
import joblib

print("=" * 65)
print("THYROID DISEASE CLASSIFICATION - PREDICTION SYSTEM")
print("=" * 65)


# ============================================================
# LOAD TEST DATA
# ============================================================

X_test = pd.read_csv("data/processed/X_test_original.csv")
y_test = pd.read_csv("data/processed/y_test_original.csv")

print("\nTest data loaded successfully!")
print("Available test samples:", len(X_test))


# ============================================================
# LOAD FEATURE SCALER
# ============================================================

scaler = joblib.load("models/feature_scaler.pkl")

print("Feature scaler loaded successfully!")


# ============================================================
# LOAD TUNED MODELS
# ============================================================

xgb_model = joblib.load("models/xgboost_tuned.pkl")
cat_model = joblib.load("models/catboost_tuned.pkl")
lgb_model = joblib.load("models/lightgbm_tuned.pkl")

print("Tuned XGBoost loaded!")
print("Tuned CatBoost loaded!")
print("Tuned LightGBM loaded!")


# ============================================================
# SELECT A PATIENT SAMPLE
# ============================================================

sample_index = 0

patient_data = X_test.iloc[[sample_index]]

print("\nSelected Patient Index:", sample_index)


# ============================================================
# SCALE INPUT
# ============================================================

patient_scaled = scaler.transform(patient_data)


# ============================================================
# GENERATE PREDICTION PROBABILITIES
# ============================================================

xgb_prob = xgb_model.predict_proba(patient_scaled)

cat_prob = cat_model.predict_proba(patient_scaled)

lgb_prob = lgb_model.predict_proba(patient_scaled)


# ============================================================
# SOFT VOTING ENSEMBLE
# ============================================================

ensemble_prob = (
    xgb_prob +
    cat_prob +
    lgb_prob
) / 3


prediction = np.argmax(ensemble_prob, axis=1)[0]


# ============================================================
# CLASS LABELS
# ============================================================

class_names = {
    0: "Hyperthyroidism",
    1: "Hypothyroidism",
    2: "Normal",
    3: "Other Thyroid Condition"
}


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("PREDICTION RESULT")
print("=" * 65)

print("\nPredicted Class:", prediction)
print("Predicted Disease:", class_names[prediction])


print("\nPrediction Probabilities:")

for i in range(4):
    print(
        f"{class_names[i]}: "
        f"{ensemble_prob[0][i] * 100:.2f}%"
    )


# ============================================================
# ACTUAL RESULT
# ============================================================

actual_class = y_test.iloc[sample_index, 0]

print("\nActual Class:", actual_class)
print("Actual Condition:", class_names[actual_class])


# ============================================================
# CORRECTNESS CHECK
# ============================================================

print("\n" + "=" * 65)

if prediction == actual_class:
    print("RESULT: CORRECT PREDICTION ✓")
else:
    print("RESULT: INCORRECT PREDICTION ✗")

print("=" * 65)