import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ============================================================
# THYROID DISEASE CLASSIFICATION - ENSEMBLE MODEL
# ============================================================

print("=" * 70)
print("THYROID DISEASE CLASSIFICATION - ENSEMBLE LEARNING")
print("=" * 70)


# ============================================================
# 1. LOAD TEST DATA
# ============================================================

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_original.csv"
).values.ravel()


print("\nTEST DATA LOADED SUCCESSFULLY")

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# ============================================================
# 2. LOAD TRAINED MODELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED MODELS")
print("=" * 70)


random_forest = joblib.load(
    "models/random_forest_balanced.pkl"
)

xgboost = joblib.load(
    "models/xgboost_balanced.pkl"
)

catboost = joblib.load(
    "models/catboost_balanced.pkl"
)

lightgbm = joblib.load(
    "models/lightgbm_balanced.pkl"
)


print("\nRandom Forest loaded successfully!")
print("XGBoost loaded successfully!")
print("CatBoost loaded successfully!")
print("LightGBM loaded successfully!")


# ============================================================
# 3. GET PREDICTION PROBABILITIES
# ============================================================

print("\n" + "=" * 70)
print("GENERATING MODEL PREDICTIONS")
print("=" * 70)


rf_prob = random_forest.predict_proba(X_test)

xgb_prob = xgboost.predict_proba(X_test)

cat_prob = catboost.predict_proba(X_test)

lgb_prob = lightgbm.predict_proba(X_test)


print("\nPrediction probabilities generated successfully!")


# ============================================================
# 4. SOFT VOTING ENSEMBLE
# ============================================================

print("\n" + "=" * 70)
print("CREATING SOFT VOTING ENSEMBLE")
print("=" * 70)


ensemble_prob = (
    rf_prob +
    xgb_prob +
    cat_prob +
    lgb_prob
) / 4


ensemble_predictions = np.argmax(
    ensemble_prob,
    axis=1
)


# ============================================================
# 5. EVALUATE ENSEMBLE
# ============================================================

print("\n" + "=" * 70)
print("SOFT VOTING ENSEMBLE RESULTS")
print("=" * 70)


accuracy = accuracy_score(
    y_test,
    ensemble_predictions
)

weighted_precision = precision_score(
    y_test,
    ensemble_predictions,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_test,
    ensemble_predictions,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    ensemble_predictions,
    average="weighted",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    ensemble_predictions,
    average="macro",
    zero_division=0
)


print(f"\nAccuracy: {accuracy:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall: {weighted_recall:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")


# ============================================================
# 6. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        ensemble_predictions,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# 7. COMPARE WITH INDIVIDUAL MODELS
# ============================================================

print("\n" + "=" * 70)
print("ENSEMBLE MODEL SUMMARY")
print("=" * 70)


ensemble_results = pd.DataFrame({
    "Model": ["Soft Voting Ensemble"],
    "Accuracy": [accuracy],
    "Weighted_Precision": [weighted_precision],
    "Weighted_Recall": [weighted_recall],
    "Weighted_F1": [weighted_f1],
    "Macro_F1": [macro_f1]
})


print("\n")
print(ensemble_results.to_string(index=False))


# ============================================================
# 8. SAVE ENSEMBLE RESULTS
# ============================================================

ensemble_results.to_csv(
    "results/ensemble_results.csv",
    index=False
)


print("\n" + "=" * 70)
print("ENSEMBLE LEARNING COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nResults saved at:")
print("results/ensemble_results.csv")