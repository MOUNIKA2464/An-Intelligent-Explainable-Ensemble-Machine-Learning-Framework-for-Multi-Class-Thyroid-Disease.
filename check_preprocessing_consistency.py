import pandas as pd
import numpy as np
import joblib
import os

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

X_TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "X_test_original.csv"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "ordinal_encoder.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "feature_scaler.pkl"
)

# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("CHECKING PREPROCESSING CONSISTENCY")
print("=" * 70)

X_test = pd.read_csv(X_TEST_PATH)

print(f"\nTest dataset shape: {X_test.shape}")

# ============================================================
# FIND FIRST HYPERTHYROIDISM RECORD
# ============================================================

# Class 0 = Hyperthyroidism
y_test = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "data",
        "processed",
        "y_test_original.csv"
    )
)

hyper_indices = y_test.index[
    y_test.iloc[:, 0] == 0
].tolist()

test_index = hyper_indices[0]

print(f"\nHyperthyroidism test record index: {test_index}")

original_row = X_test.iloc[test_index]

print("\nOriginal test-set row:")
print(original_row.to_string())

# ============================================================
# LOAD PREPROCESSING OBJECTS
# ============================================================

ordinal_encoder = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)

print("\n✓ Ordinal encoder loaded")
print("✓ Feature scaler loaded")

# ============================================================
# IDENTIFY CATEGORICAL FEATURES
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

feature_order = list(X_test.columns)

# ============================================================
# RECONSTRUCT THE RAW USER INPUT
# FROM THE TEST RECORD
# ============================================================

raw_row = original_row.copy()

# Convert categorical numeric codes back to their
# original categorical values using encoder categories.

for i, column in enumerate(categorical_columns):

    if column not in raw_row.index:
        continue

    value = int(float(raw_row[column]))

    categories = ordinal_encoder.categories_[i]

    if value >= 0 and value < len(categories):
        raw_row[column] = categories[value]

# ============================================================
# CREATE DATAFRAME LIKE STREAMLIT APP
# ============================================================

input_df = pd.DataFrame(
    [raw_row],
    columns=feature_order
)

print("\n" + "=" * 70)
print("RECONSTRUCTED RAW INPUT")
print("=" * 70)

print(input_df.to_string(index=False))

# ============================================================
# APPLY SAME ENCODING AS STREAMLIT
# ============================================================

encoded_df = input_df.copy()

encoded_df[categorical_columns] = ordinal_encoder.transform(
    encoded_df[categorical_columns]
)

# ============================================================
# APPLY SAME SCALING AS STREAMLIT
# ============================================================

scaled_df = pd.DataFrame(
    scaler.transform(encoded_df),
    columns=feature_order
)

# ============================================================
# COMPARE WITH ORIGINAL TEST DATA
# ============================================================

original_numeric = original_row.astype(float).values
streamlit_numeric = scaled_df.iloc[0].astype(float).values

difference = np.abs(
    original_numeric - streamlit_numeric
)

max_difference = difference.max()

print("\n" + "=" * 70)
print("PREPROCESSING COMPARISON")
print("=" * 70)

print(f"\nMaximum difference: {max_difference}")

if np.allclose(
    original_numeric,
    streamlit_numeric,
    atol=1e-6
):
    print("\n✓ PREPROCESSING MATCHES")
    print(
        "The Streamlit preprocessing produces the same "
        "features as the test dataset."
    )
else:
    print("\n✗ PREPROCESSING DOES NOT MATCH")

    print(
        "\nFeatures with differences:"
    )

    for i, feature in enumerate(feature_order):

        if difference[i] > 1e-6:

            print(
                f"{feature:25s} "
                f"test={original_numeric[i]:12.6f} "
                f"streamlit={streamlit_numeric[i]:12.6f} "
                f"difference={difference[i]:12.6f}"
            )

# ============================================================
# COMPARE MODEL PROBABILITIES
# ============================================================

XGB_PATH = os.path.join(
    BASE_DIR,
    "models",
    "xgboost_tuned.pkl"
)

CAT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "catboost_tuned.pkl"
)

LGB_PATH = os.path.join(
    BASE_DIR,
    "models",
    "lightgbm_tuned.pkl"
)

xgb_model = joblib.load(XGB_PATH)
cat_model = joblib.load(CAT_PATH)
lgb_model = joblib.load(LGB_PATH)

# Test-set version
test_input = pd.DataFrame(
    [original_numeric],
    columns=feature_order
)

# Streamlit version
streamlit_input = scaled_df

test_xgb = xgb_model.predict_proba(test_input)
test_cat = cat_model.predict_proba(test_input)
test_lgb = lgb_model.predict_proba(test_input)

stream_xgb = xgb_model.predict_proba(streamlit_input)
stream_cat = cat_model.predict_proba(streamlit_input)
stream_lgb = lgb_model.predict_proba(streamlit_input)

test_ensemble = (
    test_xgb +
    test_cat +
    test_lgb
) / 3

stream_ensemble = (
    stream_xgb +
    stream_cat +
    stream_lgb
) / 3

print("\n" + "=" * 70)
print("MODEL PROBABILITY COMPARISON")
print("=" * 70)

classes = [
    "Hyperthyroidism",
    "Hypothyroidism",
    "Normal",
    "Other_Thyroid_Condition"
]

for i, class_name in enumerate(classes):

    print(
        f"\n{class_name}"
    )

    print(
        f"Test pipeline      : "
        f"{test_ensemble[0][i] * 100:.2f}%"
    )

    print(
        f"Streamlit pipeline : "
        f"{stream_ensemble[0][i] * 100:.2f}%"
    )

# ============================================================
# FINAL PREDICTIONS
# ============================================================

test_prediction = np.argmax(test_ensemble[0])
stream_prediction = np.argmax(stream_ensemble[0])

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

print(
    f"\nTest-data prediction      : "
    f"{classes[test_prediction]}"
)

print(
    f"Streamlit prediction      : "
    f"{classes[stream_prediction]}"
)

print(
    f"\nActual class              : "
    f"Hyperthyroidism"
)

print("\n" + "=" * 70)
print("CHECK COMPLETED")
print("=" * 70)