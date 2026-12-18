import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import os


# ============================================================
# FINAL ENSEMBLE MODEL - TUNED MODELS
# ============================================================

print("=" * 70)
print("THYROID DISEASE CLASSIFICATION - FINAL TUNED ENSEMBLE")
print("=" * 70)


# ============================================================
# 1. LOAD TEST DATA
# ============================================================
X_test = pd.read_csv("data/processed/X_test_original.csv")
y_test = pd.read_csv("data/processed/y_test_original.csv").values.ravel()

print("\nTest data loaded successfully!")
print("Test data shape:", X_test.shape)


# ============================================================
# 2. LOAD TUNED MODELS
# ============================================================

print("\nLoading tuned models...")

xgb_model = joblib.load("models/xgboost_tuned.pkl")
catboost_model = joblib.load("models/catboost_tuned.pkl")
lightgbm_model = joblib.load("models/lightgbm_tuned.pkl")

print("✓ Tuned XGBoost loaded")
print("✓ Tuned CatBoost loaded")
print("✓ Tuned LightGBM loaded")


# ============================================================
# 3. GENERATE PREDICTION PROBABILITIES
# ============================================================

print("\nGenerating prediction probabilities...")

xgb_probs = xgb_model.predict_proba(X_test)
catboost_probs = catboost_model.predict_proba(X_test)
lightgbm_probs = lightgbm_model.predict_proba(X_test)

print("Prediction probabilities generated successfully!")


# ============================================================
# 4. CREATE SOFT VOTING ENSEMBLE
# ============================================================

print("\n" + "=" * 70)
print("CREATING FINAL SOFT VOTING ENSEMBLE")
print("=" * 70)

# Equal-weight soft voting
ensemble_probs = (
    xgb_probs +
    catboost_probs +
    lightgbm_probs
) / 3

ensemble_predictions = np.argmax(ensemble_probs, axis=1)


# ============================================================
# 5. EVALUATE FINAL ENSEMBLE
# ============================================================

accuracy = accuracy_score(y_test, ensemble_predictions)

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


print("\n" + "=" * 70)
print("FINAL TUNED ENSEMBLE RESULTS")
print("=" * 70)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall: {weighted_recall:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        ensemble_predictions,
        zero_division=0
    )
)


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    ensemble_predictions
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

os.makedirs("results", exist_ok=True)

results = pd.DataFrame([{
    "Model": "Final Tuned Soft Voting Ensemble",
    "Accuracy": accuracy,
    "Weighted_Precision": weighted_precision,
    "Weighted_Recall": weighted_recall,
    "Weighted_F1": weighted_f1,
    "Macro_F1": macro_f1
}])

results.to_csv(
    "results/final_ensemble_results.csv",
    index=False
)

pd.DataFrame(
    cm
).to_csv(
    "results/final_ensemble_confusion_matrix.csv",
    index=False
)


print("\n" + "=" * 70)
print("FINAL ENSEMBLE COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nResults saved:")
print("results/final_ensemble_results.csv")
print("results/final_ensemble_confusion_matrix.csv")