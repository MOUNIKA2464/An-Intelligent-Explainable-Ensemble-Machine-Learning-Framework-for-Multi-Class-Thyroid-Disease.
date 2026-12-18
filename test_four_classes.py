import os
import sys
import numpy as np
import pandas as pd
import joblib


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 70)
print("FOUR-CLASS ENSEMBLE VALIDATION TEST")
print("=" * 70)


# ============================================================
# LOAD MODELS
# ============================================================

xgb_model = joblib.load(
    os.path.join(MODEL_DIR, "xgboost_tuned.pkl")
)

cat_model = joblib.load(
    os.path.join(MODEL_DIR, "catboost_tuned.pkl")
)

lgb_model = joblib.load(
    os.path.join(MODEL_DIR, "lightgbm_tuned.pkl")
)

scaler = joblib.load(
    os.path.join(MODEL_DIR, "feature_scaler.pkl")
)

ordinal_encoder = joblib.load(
    os.path.join(MODEL_DIR, "ordinal_encoder.pkl")
)

label_encoder = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

print("\n✓ All models and preprocessing objects loaded")


# ============================================================
# LOAD ORIGINAL TEST DATA
# ============================================================

X_test_path = os.path.join(
    DATA_DIR,
    "X_test_original.csv"
)

y_test_path = os.path.join(
    DATA_DIR,
    "y_test_original.csv"
)

if not os.path.exists(X_test_path):
    print("\nERROR: X_test_original.csv not found.")
    sys.exit()

if not os.path.exists(y_test_path):
    print("\nERROR: y_test_original.csv not found.")
    sys.exit()


X = pd.read_csv(X_test_path)
y = pd.read_csv(y_test_path)


# Convert target dataframe to Series
if "target" in y.columns:
    y = y["target"]
else:
    y = y.iloc[:, 0]


print(f"\n✓ X_test loaded: {X.shape}")
print(f"✓ y_test loaded: {y.shape}")
print(f"✓ Test records available: {len(X)}")


# ============================================================
# FEATURE ORDER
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

X = X[feature_order]


# ============================================================
# CATEGORICAL FEATURES
# ============================================================

categorical_columns = [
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
    "T3_measured",
    "TT4_measured",
    "T4U_measured",
    "FTI_measured",
    "TBG_measured",
    "referral_source"
]


# ============================================================
# PREPROCESSING
# ============================================================

X_processed = X.copy()

# Match the categorical representation expected by
# the fitted OrdinalEncoder.
for column in categorical_columns:
    X_processed[column] = X_processed[column].astype(str)


X_processed[categorical_columns] = ordinal_encoder.transform(
    X_processed[categorical_columns]
)


print("✓ Categorical encoding completed")


# ============================================================
# SCALING
# ============================================================

X_scaled = scaler.transform(X_processed)

print("✓ Feature scaling completed")


# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING ENSEMBLE PREDICTIONS")
print("=" * 70)


xgb_prob = xgb_model.predict_proba(X_scaled)
cat_prob = cat_model.predict_proba(X_scaled)
lgb_prob = lgb_model.predict_proba(
    pd.DataFrame(
        X_scaled,
        columns=feature_order
    )
)


# Soft-voting ensemble
ensemble_prob = (
    xgb_prob +
    cat_prob +
    lgb_prob
) / 3


predicted_classes = np.argmax(
    ensemble_prob,
    axis=1
)

confidence = (
    np.max(
        ensemble_prob,
        axis=1
    ) * 100
)


# ============================================================
# CLASS NAMES
# ============================================================

class_names = {
    0: "Hyperthyroidism",
    1: "Hypothyroidism",
    2: "Normal",
    3: "Other_Thyroid_Condition"
}


# ============================================================
# SELECT ONE TEST RECORD PER CLASS
# ============================================================

selected_indices = []

for class_id in range(4):

    matching_indices = np.where(
        y.to_numpy() == class_id
    )[0]

    if len(matching_indices) == 0:
        print(
            f"WARNING: No test record found for class {class_id}"
        )
    else:
        selected_indices.append(
            matching_indices[0]
        )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FOUR-CLASS TEST RESULTS")
print("=" * 70)


results = []


for index in selected_indices:

    actual_class = int(y.iloc[index])

    predicted_class = int(
        predicted_classes[index]
    )

    actual_name = class_names.get(
        actual_class,
        str(actual_class)
    )

    predicted_name = class_names.get(
        predicted_class,
        str(predicted_class)
    )

    prediction_confidence = confidence[index]

    result = (
        "CORRECT"
        if actual_class == predicted_class
        else "INCORRECT"
    )

    print(f"\nTest Record: {index}")
    print(f"Actual Class:    {actual_name}")
    print(f"Predicted Class: {predicted_name}")
    print(
        f"Confidence:      {prediction_confidence:.2f}%"
    )
    print(f"Result:          {result}")


    results.append({
        "test_record": index,
        "actual_class": actual_name,
        "predicted_class": predicted_name,
        "confidence": round(
            prediction_confidence,
            2
        ),
        "result": result
    })


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

results_df = pd.DataFrame(results)

results_path = os.path.join(
    RESULTS_DIR,
    "four_class_validation_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("FOUR-CLASS VALIDATION COMPLETED")
print("=" * 70)

print("\nResults saved to:")
print(results_path)

print("\n✓ Four-class validation test completed successfully.")