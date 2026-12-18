import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os


# ============================================================
# SECURITY FUNCTIONS
# ============================================================

from security import (
    validate_age,
    validate_numeric,
    validate_binary,
    validate_sex,
    validate_referral_source,
    verify_model_integrity,
    sanitize_text
)


# ============================================================
# TITLE
# ============================================================

print("=" * 70)
print("THYROID DISEASE CLASSIFICATION - AI PREDICTION SYSTEM")
print("=" * 70)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs("results/plots", exist_ok=True)

# ============================================================
# MODEL INTEGRITY VERIFICATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
HASH_FILE = os.path.join(MODEL_DIR, "model_hashes.json")

print("\nVerifying trained model integrity...")

integrity_ok, integrity_message = verify_model_integrity(
    MODEL_DIR,
    HASH_FILE
)

if not integrity_ok:
    print("\n" + "=" * 60)
    print("SECURITY ALERT")
    print("=" * 60)
    print(integrity_message)
    print("Prediction has been stopped for security reasons.")
    print("=" * 60)
    exit()

print("✓ All trained models passed SHA-256 integrity verification")


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

xgb_model = joblib.load(
    os.path.join(BASE_DIR, "models", "xgboost_tuned.pkl")
)

cat_model = joblib.load(
    os.path.join(BASE_DIR, "models", "catboost_tuned.pkl")
)

lgb_model = joblib.load(
    os.path.join(BASE_DIR, "models", "lightgbm_tuned.pkl")
)

# ============================================================
# LOAD MODELS AND PREPROCESSING OBJECTS
# ============================================================

print("\nLoading trained models and preprocessing objects...")

xgb_model = joblib.load(
    "models/xgboost_tuned.pkl"
)

catboost_model = joblib.load(
    "models/catboost_tuned.pkl"
)

lightgbm_model = joblib.load(
    "models/lightgbm_tuned.pkl"
)

scaler = joblib.load(
    "models/feature_scaler.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

ordinal_encoder = joblib.load(
    "models/ordinal_encoder.pkl"
)

print("XGBoost model loaded successfully!")
print("CatBoost model loaded successfully!")
print("LightGBM model loaded successfully!")
print("Preprocessing objects loaded successfully!")


# ============================================================
# FEATURE INFORMATION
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


# ============================================================
# GET USER INPUT
# ============================================================

print("\n" + "=" * 70)
print("ENTER PATIENT DETAILS")
print("=" * 70)

patient_data = {}


# ============================================================
# AGE
# ============================================================

while True:

    try:

        age = float(
            input("\nEnter Age: ")
        )

        if age >= 1 and age <= 100:

            patient_data["age"] = age
            break

        else:

            print(
                "Please enter an age between 1 and 100."
            )

    except ValueError:

        print(
            "Please enter a valid numeric value."
        )


# ============================================================
# SEX
# ============================================================

while True:

    sex = input(
        "Enter Sex (M/F): "
    ).strip().upper()

    if sex in ["M", "F"]:

        patient_data["sex"] = sex
        break

    print(
        "Please enter M or F."
    )


# ============================================================
# BINARY FEATURES
# ============================================================

binary_features = [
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
    "TBG_measured"
]

print("\nEnter t = True / f = False\n")

for feature in binary_features:

    while True:

        value = input(
            f"{feature} (t/f): "
        ).strip().lower()

        if value in ["t", "f"]:

            patient_data[feature] = value
            break

        print(
            "Please enter only t or f."
        )


# ============================================================
# REFERRAL SOURCE
# ============================================================

print("\nReferral Source options may include:")

referral_index = list(
    ordinal_encoder.feature_names_in_
).index(
    "referral_source"
)

valid_referral_sources = list(
    ordinal_encoder.categories_[referral_index]
)

print(
    ", ".join(
        str(x)
        for x in valid_referral_sources
    )
)

while True:

    referral = input(
        "Enter referral_source: "
    ).strip()

    if referral in valid_referral_sources:

        patient_data["referral_source"] = referral
        break

    print(
        "Please enter a valid referral source."
    )


# ============================================================
# THYROID TEST VALUES
# ============================================================

print("\nEnter Thyroid Test Values:")

for feature in [
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI"
]:

    while True:

        try:

            value = float(
                input(f"{feature}: ")
            )

            if value < 0:

                print(
                    "Please enter a non-negative value."
                )

                continue

            patient_data[feature] = value
            break

        except ValueError:

            print(
                "Please enter a valid numeric value."
            )


# ============================================================
# SECURITY VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("SECURITY VALIDATION")
print("=" * 60)


# ------------------------------------------------------------
# AGE VALIDATION
# ------------------------------------------------------------

valid, message = validate_age(
    patient_data["age"]
)

if not valid:

    print(
        f"\n[SECURITY ERROR] {message}"
    )

    raise SystemExit


# ------------------------------------------------------------
# SEX VALIDATION
# ------------------------------------------------------------

patient_data["sex"] = sanitize_text(
    patient_data["sex"]
).upper()

valid, message = validate_sex(
    patient_data["sex"]
)

if not valid:

    print(
        f"\n[SECURITY ERROR] {message}"
    )

    raise SystemExit


# ------------------------------------------------------------
# BINARY / T-F FIELD VALIDATION
# ------------------------------------------------------------

for field_name in binary_features:

    field_value = sanitize_text(
        patient_data[field_name]
    ).lower()

    valid, message = validate_binary(
        field_value,
        field_name
    )

    if not valid:

        print(
            f"\n[SECURITY ERROR] {message}"
        )

        raise SystemExit

    patient_data[field_name] = field_value


# ------------------------------------------------------------
# REFERRAL SOURCE VALIDATION
# ------------------------------------------------------------

patient_data["referral_source"] = sanitize_text(
    patient_data["referral_source"]
)

valid_sources = list(
    ordinal_encoder.categories_[
        referral_index
    ]
)

valid, message = validate_referral_source(
    patient_data["referral_source"],
    valid_sources
)

if not valid:

    print(
        f"\n[SECURITY ERROR] {message}"
    )

    raise SystemExit


# ------------------------------------------------------------
# NUMERICAL THYROID MEASUREMENTS
# ------------------------------------------------------------

for field_name in [
    "TSH",
    "T3",
    "TT4",
    "T4U",
    "FTI"
]:

    valid, message = validate_numeric(
        patient_data[field_name],
        field_name,
        0,
        100000
    )

    if not valid:

        print(
            f"\n[SECURITY ERROR] {message}"
        )

        raise SystemExit


# ------------------------------------------------------------
# SECURITY SUCCESS
# ------------------------------------------------------------

print("\n✓ Age validation passed")
print("✓ Sex validation passed")
print("✓ Binary input validation passed")
print("✓ Referral source validation passed")
print("✓ Numerical input validation passed")

print(
    "\n✓ Input validation successful"
)

print(
    "✓ All patient inputs passed security checks"
)

print("=" * 60)


# ============================================================
# CREATE DATAFRAME
# ============================================================

input_df = pd.DataFrame(
    [patient_data]
)


# ============================================================
# ENSURE FEATURE ORDER
# ============================================================

input_df = input_df[
    feature_order
]


# ============================================================
# ENCODE CATEGORICAL FEATURES
# ============================================================

print(
    "\nEncoding categorical features..."
)

input_df[
    categorical_columns
] = ordinal_encoder.transform(
    input_df[categorical_columns]
)

print(
    "Categorical encoding completed!"
)


# ============================================================
# FEATURE SCALING
# ============================================================

print(
    "Scaling features..."
)

input_scaled = pd.DataFrame(
    scaler.transform(input_df),
    columns=feature_order
)

print(
    "Feature scaling completed!"
)


# ============================================================
# GENERATE ENSEMBLE PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING ENSEMBLE PREDICTION")
print("=" * 70)


# ============================================================
# INDIVIDUAL MODEL PREDICTIONS
# ============================================================

xgb_prob = xgb_model.predict_proba(
    input_scaled
)

cat_prob = catboost_model.predict_proba(
    input_scaled
)

lgb_prob = lightgbm_model.predict_proba(
    input_scaled
)


# ============================================================
# DISPLAY INDIVIDUAL MODEL PROBABILITIES
# ============================================================

print("\n" + "=" * 70)
print("INDIVIDUAL MODEL PREDICTIONS")
print("=" * 70)

print("\nClass order:")

for index, disease in enumerate(
    label_encoder.classes_
):

    print(
        f"{index} -> {disease}"
    )


print("\nXGBoost Probabilities:")

for disease, probability in zip(
    label_encoder.classes_,
    xgb_prob[0]
):

    print(
        f"{disease}: "
        f"{probability * 100:.2f}%"
    )


print("\nCatBoost Probabilities:")

for disease, probability in zip(
    label_encoder.classes_,
    cat_prob[0]
):

    print(
        f"{disease}: "
        f"{probability * 100:.2f}%"
    )


print("\nLightGBM Probabilities:")

for disease, probability in zip(
    label_encoder.classes_,
    lgb_prob[0]
):

    print(
        f"{disease}: "
        f"{probability * 100:.2f}%"
    )


# ============================================================
# SOFT VOTING ENSEMBLE
# ============================================================

final_probabilities = (
    xgb_prob +
    cat_prob +
    lgb_prob
) / 3


# ============================================================
# DISPLAY FINAL ENSEMBLE PROBABILITIES
# ============================================================

print("\n" + "=" * 70)
print("FINAL ENSEMBLE PROBABILITIES")
print("=" * 70)

for disease, probability in zip(
    label_encoder.classes_,
    final_probabilities[0]
):

    print(
        f"{disease}: "
        f"{probability * 100:.2f}%"
    )


# ============================================================
# GET PREDICTED CLASS
# ============================================================

predicted_class = np.argmax(
    final_probabilities,
    axis=1
)[0]


# ============================================================
# GET CONFIDENCE
# ============================================================

confidence = (
    np.max(
        final_probabilities
    ) * 100
)


# ============================================================
# DECODE PREDICTION
# ============================================================

predicted_disease = (
    label_encoder.inverse_transform(
        [predicted_class]
    )[0]
)


# ============================================================
# DISPLAY FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("FINAL PREDICTION RESULT")
print("=" * 70)

print(
    f"\nPredicted Thyroid Class: "
    f"{predicted_disease}"
)

print(
    f"Prediction Confidence: "
    f"{confidence:.2f}%"
)


# ============================================================
# ENSEMBLE SHAP EXPLANATION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING ENSEMBLE AI EXPLANATION")
print("=" * 70)


# ============================================================
# MODEL-AGNOSTIC ENSEMBLE PREDICTION FUNCTION
# ============================================================

def ensemble_predict_proba(X):

    """
    Returns probability predictions from the
    XGBoost + CatBoost + LightGBM soft-voting ensemble.
    """

    if not isinstance(
        X,
        pd.DataFrame
    ):

        X = pd.DataFrame(
            X,
            columns=feature_order
        )

    xgb_probability = (
        xgb_model.predict_proba(X)
    )

    cat_probability = (
        catboost_model.predict_proba(X)
    )

    lgb_probability = (
        lightgbm_model.predict_proba(X)
    )

    ensemble_probability = (
        xgb_probability +
        cat_probability +
        lgb_probability
    ) / 3.0

    return ensemble_probability


# ============================================================
# CREATE REPRESENTATIVE SHAP BACKGROUND
# ============================================================

print(
    "\nPreparing model-agnostic SHAP background..."
)

try:

    # --------------------------------------------------------
    # Load original training data
    # --------------------------------------------------------

    X_train_original = pd.read_csv(
        "data/processed/X_train_original.csv"
    )


    # --------------------------------------------------------
    # Make sure feature order matches training
    # --------------------------------------------------------

    X_train_original = X_train_original[
        feature_order
    ]


    # --------------------------------------------------------
    # Apply SAME scaler used during training
    # --------------------------------------------------------

    X_train_scaled = scaler.transform(
        X_train_original
    )

    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=feature_order
    )


    # --------------------------------------------------------
    # Select representative background
    # --------------------------------------------------------

    background = X_train_scaled.sample(
        n=min(
            50,
            len(X_train_scaled)
        ),
        random_state=42
    )


    print(
        "SHAP background prepared successfully "
        f"using {len(background)} training samples!"
    )


except Exception as e:

    print(
        "\nWarning: Could not load training "
        "background."
    )

    print(
        "Reason:",
        str(e)
    )

    print(
        "\nPrediction was generated successfully, "
        "but SHAP explanation could not be calculated."
    )

    raise SystemExit


# ============================================================
# CREATE MODEL-AGNOSTIC SHAP EXPLAINER
# ============================================================

print(
    "\nCalculating ensemble SHAP values..."
)

try:

    ensemble_explainer = shap.Explainer(
        ensemble_predict_proba,
        background,
        algorithm="permutation"
    )


    shap_result = ensemble_explainer(
        input_scaled,
        max_evals=2 * len(feature_order) + 1
    )


    print(
        "Ensemble SHAP calculation completed successfully!"
    )


except Exception as e:

    print(
        "\nWarning: Ensemble SHAP calculation failed."
    )

    print(
        "Reason:",
        str(e)
    )

    print(
        "\nPrediction was generated successfully, "
        "but the SHAP explanation could not be calculated."
    )

    raise SystemExit


# ============================================================
# EXTRACT SHAP VALUES
# ============================================================

shap_array = np.asarray(
    shap_result.values
)

print(
    "\nSHAP value shape:",
    shap_array.shape
)


# ============================================================
# SELECT SHAP VALUES FOR PREDICTED CLASS
# ============================================================

try:

    if len(shap_array.shape) == 3:

        # Shape:
        # samples, features, classes

        patient_shap_values = (
            shap_array[
                0,
                :,
                predicted_class
            ]
        )

    elif len(shap_array.shape) == 2:

        # Shape:
        # samples, features

        patient_shap_values = (
            shap_array[0]
        )

    else:

        patient_shap_values = (
            shap_array.flatten()
        )


    patient_shap_values = np.asarray(
        patient_shap_values,
        dtype=float
    )


except Exception as e:

    print(
        "\nWarning: Could not extract SHAP values."
    )

    print(
        "Reason:",
        str(e)
    )

    raise SystemExit


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if len(patient_shap_values) != len(
    feature_order
):

    print(
        "\nWarning: SHAP feature count "
        "does not match input features."
    )

    print(
        "Expected:",
        len(feature_order)
    )

    print(
        "Received:",
        len(patient_shap_values)
    )

    raise SystemExit


# ============================================================
# CREATE FEATURE IMPORTANCE DATAFRAME
# ============================================================

shap_importance = pd.DataFrame({

    "Feature": feature_order,

    "SHAP_Value": patient_shap_values,

    "Absolute_Impact": np.abs(
        patient_shap_values
    )

})


# ============================================================
# SORT FEATURES BY IMPORTANCE
# ============================================================

shap_importance = shap_importance.sort_values(

    by="Absolute_Impact",

    ascending=False

)


# ============================================================
# WHY DID THE MODEL PREDICT THIS CLASS?
# ============================================================

print("\n" + "=" * 70)
print("WHY DID THE MODEL PREDICT THIS CLASS?")
print("=" * 70)

print(
    f"\nThe ensemble AI system predicted "
    f"'{predicted_disease}' with a confidence "
    f"of {confidence:.2f}%."
)


# ============================================================
# TOP 5 FEATURES
# ============================================================

top_features = (
    shap_importance.head(5)
)


supporting_features = (
    top_features[
        top_features["SHAP_Value"] > 0
    ]
)


opposing_features = (
    top_features[
        top_features["SHAP_Value"] < 0
    ]
)


# ============================================================
# SUPPORTING FEATURES
# ============================================================

if len(supporting_features) > 0:

    print(
        f"\nThe main factors that supported the "
        f"'{predicted_disease}' prediction were:"
    )

    for _, row in (
        supporting_features.iterrows()
    ):

        feature = row["Feature"]

        impact_strength = (
            row["Absolute_Impact"]
        )

        if impact_strength > 1:

            strength = "strongly"

        elif impact_strength > 0.3:

            strength = "noticeably"

        else:

            strength = "slightly"

        print(
            f"• {feature} {strength} influenced "
            f"the prediction toward "
            f"'{predicted_disease}'."
        )


# ============================================================
# OPPOSING FEATURES
# ============================================================

if len(opposing_features) > 0:

    print(
        "\nSome factors provided evidence "
        "against this prediction:"
    )

    for _, row in (
        opposing_features.iterrows()
    ):

        feature = row["Feature"]

        impact_strength = (
            row["Absolute_Impact"]
        )

        if impact_strength > 1:

            strength = "strongly"

        elif impact_strength > 0.3:

            strength = "noticeably"

        else:

            strength = "slightly"

        print(
            f"• {feature} {strength} reduced "
            f"the likelihood of "
            f"'{predicted_disease}'."
        )


# ============================================================
# OVERALL AI INTERPRETATION
# ============================================================

print("\nAI INTERPRETATION:")
print("-" * 70)


if confidence >= 80:

    confidence_text = (
        "The ensemble model shows strong confidence "
        "in this prediction."
    )

elif confidence >= 60:

    confidence_text = (
        "The ensemble model shows moderate confidence "
        "in this prediction."
    )

else:

    confidence_text = (
        "The prediction has lower confidence, which "
        "means some characteristics may also support "
        "other thyroid classes."
    )


top_feature_names = ", ".join(

    shap_importance.head(3)[
        "Feature"
    ].tolist()

)


print(
    f"The prediction was mainly influenced by "
    f"{top_feature_names}. "
    f"The three machine learning models were combined "
    f"using soft voting, and SHAP was applied to the "
    f"complete ensemble prediction function. "
    f"{confidence_text}"
)


# ============================================================
# DISPLAY TOP SHAP CONTRIBUTIONS
# ============================================================

print("\n" + "=" * 70)
print("TOP ENSEMBLE SHAP FEATURE CONTRIBUTIONS")
print("=" * 70)


for _, row in (
    shap_importance.head(10).iterrows()
):

    if row["SHAP_Value"] > 0:

        direction = (
            "Supports prediction"
        )

    else:

        direction = (
            "Opposes prediction"
        )

    print(
        f"{row['Feature']:<25} "
        f"{direction:<20} "
        f"Impact: "
        f"{row['SHAP_Value']:.4f}"
    )


# ============================================================
# GENERATE PATIENT-SPECIFIC SHAP PLOT
# ============================================================

print(
    "\nGenerating patient-specific ensemble SHAP plot..."
)


plot_data = (
    shap_importance.head(10)
    .sort_values(
        by="SHAP_Value"
    )
)


plt.figure(
    figsize=(10, 7)
)


plt.barh(

    plot_data["Feature"],

    plot_data["SHAP_Value"]

)


plt.axvline(

    x=0,

    linewidth=1

)


plt.title(

    "Ensemble SHAP Explanation for "
    f"Predicted Class: {predicted_disease}"

)


plt.xlabel(
    "Ensemble SHAP Impact Value"
)


plt.ylabel(
    "Patient Features"
)


plt.tight_layout()


plt.savefig(

    "results/plots/"
    "patient_ensemble_shap_explanation.png",

    dpi=300,

    bbox_inches="tight"

)


# IMPORTANT:
# Do not use plt.show().
# Close the figure after saving.

plt.close()


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 70)

print(
    "ENSEMBLE AI EXPLANATION COMPLETED SUCCESSFULLY!"
)

print("=" * 70)


print(
    "\nPatient-specific explanation plot saved at:"
)


print(
    "results/plots/"
    "patient_ensemble_shap_explanation.png"
)