import pandas as pd
import numpy as np
import joblib

# =========================
# LOAD DATA
# =========================

X_test = pd.read_csv("data/processed/X_test_original.csv")
y_test = pd.read_csv("data/processed/y_test_original.csv")

# =========================
# LOAD MODELS
# =========================

xgb_model = joblib.load("models/xgboost_tuned.pkl")
cat_model = joblib.load("models/catboost_tuned.pkl")
lgb_model = joblib.load("models/lightgbm_tuned.pkl")

scaler = joblib.load("models/feature_scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# =========================
# SCALE TEST DATA
# =========================

X_scaled = scaler.transform(X_test)

# Convert y_test to 1D
if isinstance(y_test, pd.DataFrame):
    y_test = y_test.iloc[:, 0].values
else:
    y_test = y_test.values

# =========================
# TEST 10 RECORDS
# =========================

start = 20
end = 40

for i in range(start, end):

    # Get one individual record
    X_record = X_scaled[i].reshape(1, -1)

    # Actual class
    actual_class_number = int(y_test[i])
    actual_class = label_encoder.inverse_transform(
        [actual_class_number]
    )[0]

    # -------------------------
    # XGBoost
    # -------------------------

    xgb_prob = xgb_model.predict_proba(X_record)[0]
    xgb_prediction_number = np.argmax(xgb_prob)

    xgb_prediction = label_encoder.inverse_transform(
        [xgb_prediction_number]
    )[0]

    # -------------------------
    # CatBoost
    # -------------------------

    cat_prob = cat_model.predict_proba(X_record)[0]
    cat_prediction_number = np.argmax(cat_prob)

    cat_prediction = label_encoder.inverse_transform(
        [cat_prediction_number]
    )[0]

    # -------------------------
    # LightGBM
    # -------------------------

    lgb_prob = lgb_model.predict_proba(X_record)[0]
    lgb_prediction_number = np.argmax(lgb_prob)

    lgb_prediction = label_encoder.inverse_transform(
        [lgb_prediction_number]
    )[0]

    # -------------------------
    # ENSEMBLE
    # -------------------------

    ensemble_prob = (
        xgb_prob +
        cat_prob +
        lgb_prob
    ) / 3

    ensemble_prediction_number = np.argmax(ensemble_prob)

    ensemble_prediction = label_encoder.inverse_transform(
        [ensemble_prediction_number]
    )[0]

    confidence = ensemble_prob[ensemble_prediction_number] * 100

    # =========================
    # DISPLAY ONE RECORD
    # =========================

    print("\n" + "=" * 65)
    print(f"RECORD {i + 1}")
    print("=" * 65)

    print(f"Actual Class       : {actual_class}")
    print(f"XGBoost Prediction : {xgb_prediction}")
    print(f"CatBoost Prediction: {cat_prediction}")
    print(f"LightGBM Prediction: {lgb_prediction}")
    print(f"Ensemble Prediction: {ensemble_prediction}")
    print(f"Confidence         : {confidence:.2f}%")

    if ensemble_prediction == actual_class:
        print("Correct            : YES")
    else:
        print("Correct            : NO")

print("\n" + "=" * 65)
print("FIRST 10 INDIVIDUAL TEST RECORDS COMPLETED")
print("=" * 65)