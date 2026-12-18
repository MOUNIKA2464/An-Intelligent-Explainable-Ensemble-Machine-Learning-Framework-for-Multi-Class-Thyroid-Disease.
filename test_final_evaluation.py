import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


print("=" * 70)
print("FINAL FOUR-CLASS ENSEMBLE MODEL EVALUATION")
print("=" * 70)


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

required_files = [
    "models/xgboost_tuned.pkl",
    "models/catboost_tuned.pkl",
    "models/lightgbm_tuned.pkl",
    "models/label_encoder.pkl",
    "data/processed/X_test_original.csv",
    "data/processed/y_test_original.csv"
]

for file_path in required_files:
    if not os.path.exists(file_path):
        print(f"ERROR: Missing file: {file_path}")
        exit()

print("\n✓ All required files found")


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading trained models...")

xgb_model = joblib.load(
    "models/xgboost_tuned.pkl"
)

catboost_model = joblib.load(
    "models/catboost_tuned.pkl"
)

lightgbm_model = joblib.load(
    "models/lightgbm_tuned.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

print("✓ XGBoost loaded")
print("✓ CatBoost loaded")
print("✓ LightGBM loaded")
print("✓ Label encoder loaded")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading untouched test dataset...")

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_original.csv"
)

print(f"✓ X_test loaded: {X_test.shape}")
print(f"✓ y_test loaded: {y_test.shape}")

print(
    f"✓ Test records available: {len(X_test)}"
)


# ============================================================
# PREPARE TARGET
# ============================================================

if isinstance(y_test, pd.DataFrame):

    if "target" in y_test.columns:
        y_test = y_test["target"]

    else:
        y_test = y_test.iloc[:, 0]


y_test = y_test.astype(int).values


# ============================================================
# ENSURE FEATURE ORDER
# ============================================================

feature_order = [
    "age",
    "sex",
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_meds",
    "sick",
    "pregnant",
    "thyroid_surgery",
    "I131_treatment",
    "query_hypothyroid",
    "query_hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "TSH_measured",
    "TSH",
    "T3_measured",
    "T3",
    "TT4_measured",
    "TT4",
    "T4U_measured",
    "T4U",
    "FTI_measured",
    "FTI",
    "TBG_measured",
    "referral_source"
]


X_test = X_test[feature_order]


print("\n✓ Feature order verified")
print(f"✓ Number of features: {X_test.shape[1]}")


# ============================================================
# IMPORTANT
# ============================================================
#
# DO NOT APPLY ORDINAL ENCODING HERE.
#
# DO NOT APPLY SCALING HERE.
#
# The X_test_original.csv used by the existing final ensemble
# is already in the representation expected by the trained models.
#
# Applying ordinal_encoder.transform() again would double-encode
# categorical features and produce incorrect predictions.
#
# ============================================================


print("\nUsing test data directly for model evaluation...")
print("✓ No additional categorical encoding applied")
print("✓ No additional feature scaling applied")


# ============================================================
# GENERATE MODEL PREDICTIONS
# ============================================================

print("\nGenerating predictions...")
print("This may take a little time for all 1,830 records.")


xgb_prob = xgb_model.predict_proba(X_test)

print("✓ XGBoost predictions completed")


cat_prob = catboost_model.predict_proba(X_test)

print("✓ CatBoost predictions completed")


lgb_prob = lightgbm_model.predict_proba(X_test)

print("✓ LightGBM predictions completed")


# ============================================================
# SOFT VOTING ENSEMBLE
# ============================================================

ensemble_prob = (
    xgb_prob +
    cat_prob +
    lgb_prob
) / 3.0


ensemble_pred = np.argmax(
    ensemble_prob,
    axis=1
)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

xgb_pred = np.argmax(
    xgb_prob,
    axis=1
)

cat_pred = np.argmax(
    cat_prob,
    axis=1
)

lgb_pred = np.argmax(
    lgb_prob,
    axis=1
)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)


def print_model_metrics(
    model_name,
    y_true,
    y_pred
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(f"\n{model_name}")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")
    print(f"Macro F1  : {macro_f1 * 100:.2f}%")

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Weighted_F1": f1,
        "Macro_F1": macro_f1
    }


results = []

results.append(
    print_model_metrics(
        "XGBoost",
        y_test,
        xgb_pred
    )
)

results.append(
    print_model_metrics(
        "CatBoost",
        y_test,
        cat_pred
    )
)

results.append(
    print_model_metrics(
        "LightGBM",
        y_test,
        lgb_pred
    )
)

results.append(
    print_model_metrics(
        "Ensemble",
        y_test,
        ensemble_pred
    )
)


# ============================================================
# FINAL ENSEMBLE SUMMARY
# ============================================================

ensemble_accuracy = accuracy_score(
    y_test,
    ensemble_pred
)

ensemble_precision = precision_score(
    y_test,
    ensemble_pred,
    average="weighted",
    zero_division=0
)

ensemble_recall = recall_score(
    y_test,
    ensemble_pred,
    average="weighted",
    zero_division=0
)

ensemble_f1 = f1_score(
    y_test,
    ensemble_pred,
    average="weighted",
    zero_division=0
)

ensemble_macro_f1 = f1_score(
    y_test,
    ensemble_pred,
    average="macro",
    zero_division=0
)


print("\n" + "=" * 70)
print("FINAL ENSEMBLE SUMMARY")
print("=" * 70)

print(
    f"Test Records : {len(y_test)}"
)

print(
    f"Accuracy     : {ensemble_accuracy * 100:.2f}%"
)

print(
    f"Precision    : {ensemble_precision * 100:.2f}%"
)

print(
    f"Recall       : {ensemble_recall * 100:.2f}%"
)

print(
    f"Weighted F1  : {ensemble_f1 * 100:.2f}%"
)

print(
    f"Macro F1     : {ensemble_macro_f1 * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL ENSEMBLE CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_test,
        ensemble_pred,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    ensemble_pred
)

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ============================================================
# SAVE MODEL COMPARISON
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)

comparison_df = pd.DataFrame(
    results
)

comparison_df.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

print(
    "\n✓ Model comparison saved:"
)

print(
    "results/final_model_comparison.csv"
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    ensemble_pred,
    target_names=label_encoder.classes_,
    digits=4,
    zero_division=0
)

with open(
    "results/final_classification_report.txt",
    "w"
) as file:

    file.write(report)


print(
    "✓ Classification report saved:"
)

print(
    "results/final_classification_report.txt"
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=label_encoder.classes_,
    columns=label_encoder.classes_
)

cm_df.to_csv(
    "results/final_confusion_matrix.csv"
)

print(
    "✓ Confusion matrix saved:"
)

print(
    "results/final_confusion_matrix.csv"
)


# ============================================================
# SAVE RECORD-LEVEL RESULTS
# ============================================================

record_results = pd.DataFrame({
    "Actual_Class": label_encoder.inverse_transform(
        y_test
    ),
    "Predicted_Class": label_encoder.inverse_transform(
        ensemble_pred
    ),
    "Correct": (
        y_test == ensemble_pred
    ),
    "Confidence": (
        np.max(
            ensemble_prob,
            axis=1
        ) * 100
    )
})

record_results.to_csv(
    "results/final_record_level_results.csv",
    index=False
)

print(
    "✓ Record-level results saved:"
)

print(
    "results/final_record_level_results.csv"
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 70)