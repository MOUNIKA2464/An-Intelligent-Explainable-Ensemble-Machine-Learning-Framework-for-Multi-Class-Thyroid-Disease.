import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os


print("=" * 65)
print("THYROID DISEASE CLASSIFICATION - ENSEMBLE SHAP ANALYSIS")
print("=" * 65)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs("results/plots", exist_ok=True)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

print("Test data loaded successfully!")
print("Test data shape:", X_test.shape)


# ============================================================
# SELECT SAMPLE FOR SHAP ANALYSIS
# ============================================================

print("\nSelecting SHAP sample...")

X_sample = X_test.sample(
    n=min(100, len(X_test)),
    random_state=42
)

print("SHAP sample selected!")
print("Sample size:", X_sample.shape)


# ============================================================
# LOAD ENSEMBLE MODELS
# ============================================================

print("\nLoading tuned ensemble models...")

xgb_model = joblib.load(
    "models/xgboost_tuned.pkl"
)

catboost_model = joblib.load(
    "models/catboost_tuned.pkl"
)

lightgbm_model = joblib.load(
    "models/lightgbm_tuned.pkl"
)

print("XGBoost model loaded successfully!")
print("CatBoost model loaded successfully!")
print("LightGBM model loaded successfully!")


# ============================================================
# LOAD LABEL ENCODER
# ============================================================

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

class_names = list(label_encoder.classes_)

print("\nDisease classes:")
for i, disease in enumerate(class_names):
    print(f"{i}: {disease}")


# ============================================================
# ENSEMBLE PREDICTION FUNCTION
# ============================================================

def ensemble_predict_proba(data):

    """
    Returns average probability from
    XGBoost + CatBoost + LightGBM.
    """

    # Convert numpy array back to DataFrame if necessary
    if isinstance(data, np.ndarray):

        data = pd.DataFrame(
            data,
            columns=X_sample.columns
        )

    # Get probabilities from each model
    xgb_prob = xgb_model.predict_proba(data)

    cat_prob = catboost_model.predict_proba(data)

    lgb_prob = lightgbm_model.predict_proba(data)

    # Soft Voting Ensemble
    ensemble_probabilities = (
        xgb_prob +
        cat_prob +
        lgb_prob
    ) / 3

    return ensemble_probabilities


# ============================================================
# TEST ENSEMBLE FUNCTION
# ============================================================

print("\nTesting ensemble prediction...")

test_prediction = ensemble_predict_proba(
    X_sample.iloc[:5]
)

print("Ensemble prediction function working successfully!")
print("Prediction output shape:", test_prediction.shape)


# ============================================================
# CREATE BACKGROUND DATA
# ============================================================

print("\nPreparing background data for SHAP...")

background = shap.sample(
    X_sample,
    min(30, len(X_sample)),
    random_state=42
)

print("Background data prepared!")
print("Background size:", background.shape)


# ============================================================
# CREATE MODEL-AGNOSTIC ENSEMBLE SHAP EXPLAINER
# ============================================================

print("\nCreating Ensemble SHAP explainer...")

explainer = shap.Explainer(
    ensemble_predict_proba,
    background,
    algorithm="permutation"
)

print("Ensemble SHAP explainer created successfully!")


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating Ensemble SHAP values...")
print("This may take some time...")

shap_values = explainer(
    X_sample,
    max_evals=(2 * X_sample.shape[1] + 1)
)

print("Ensemble SHAP values calculated successfully!")

print("\nSHAP values shape:")
print(shap_values.values.shape)


# ============================================================
# CALCULATE GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global ensemble feature importance...")

shap_array = shap_values.values


# Handle multiclass SHAP output
if len(shap_array.shape) == 3:

    # Shape:
    # samples × features × classes

    feature_importance = np.mean(
        np.abs(shap_array),
        axis=(0, 2)
    )

elif len(shap_array.shape) == 2:

    # Binary / single output case

    feature_importance = np.mean(
        np.abs(shap_array),
        axis=0
    )

else:

    raise ValueError(
        "Unexpected SHAP value dimensions."
    )


# ============================================================
# CREATE FEATURE IMPORTANCE DATAFRAME
# ============================================================

importance_df = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean_Absolute_SHAP": feature_importance
})


importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)


# ============================================================
# DISPLAY TOP FEATURES
# ============================================================

print("\n" + "=" * 65)
print("TOP 15 IMPORTANT FEATURES - ENSEMBLE SHAP")
print("=" * 65)

for index, row in importance_df.head(15).iterrows():

    print(
        f"{row['Feature']:<25} "
        f"{row['Mean_Absolute_SHAP']:.6f}"
    )


# ============================================================
# SAVE FEATURE IMPORTANCE CSV
# ============================================================

importance_df.to_csv(
    "results/ensemble_shap_feature_importance.csv",
    index=False
)

print(
    "\nFeature importance CSV saved successfully!"
)


# ============================================================
# CREATE GLOBAL ENSEMBLE SHAP BAR PLOT
# ============================================================

print("\nGenerating Ensemble SHAP feature importance plot...")

top_features = importance_df.head(15)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Mean_Absolute_SHAP"][::-1]
)

plt.xlabel(
    "Mean Absolute SHAP Value"
)

plt.ylabel(
    "Features"
)

plt.title(
    "Top 15 Important Features - Ensemble SHAP Analysis"
)

plt.tight_layout()

plt.savefig(
    "results/plots/ensemble_shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Ensemble SHAP feature importance plot saved!"
)


# ============================================================
# CLASS-WISE FEATURE IMPORTANCE
# ============================================================

print("\nGenerating class-wise SHAP importance...")

if len(shap_array.shape) == 3:

    for class_index, class_name in enumerate(class_names):

        # Calculate mean absolute SHAP
        # for this particular class

        class_importance = np.mean(
            np.abs(
                shap_array[:, :, class_index]
            ),
            axis=0
        )


        class_df = pd.DataFrame({
            "Feature": X_sample.columns,
            "Mean_Absolute_SHAP": class_importance
        })


        class_df = class_df.sort_values(
            by="Mean_Absolute_SHAP",
            ascending=False
        )


        # Save class-wise CSV

        safe_name = (
            str(class_name)
            .replace(" ", "_")
            .replace("/", "_")
        )


        class_df.to_csv(
            f"results/{safe_name}_shap_importance.csv",
            index=False
        )


        # Create class-wise plot

        top_class_features = class_df.head(10)


        plt.figure(figsize=(10, 7))

        plt.barh(
            top_class_features["Feature"][::-1],
            top_class_features["Mean_Absolute_SHAP"][::-1]
        )


        plt.xlabel(
            "Mean Absolute SHAP Value"
        )

        plt.ylabel(
            "Features"
        )

        plt.title(
            f"SHAP Feature Importance - {class_name}"
        )

        plt.tight_layout()


        plt.savefig(
            f"results/plots/{safe_name}_shap_importance.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


        print(
            f"Class-wise SHAP analysis completed: "
            f"{class_name}"
        )


# ============================================================
# FINAL COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 65)
print("ENSEMBLE SHAP ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated files:")

print(
    "1. results/ensemble_shap_feature_importance.csv"
)

print(
    "2. results/plots/ensemble_shap_feature_importance.png"
)

print("\nClass-wise SHAP plots:")

for class_name in class_names:

    safe_name = (
        str(class_name)
        .replace(" ", "_")
        .replace("/", "_")
    )

    print(
        f"results/plots/{safe_name}_shap_importance.png"
    )