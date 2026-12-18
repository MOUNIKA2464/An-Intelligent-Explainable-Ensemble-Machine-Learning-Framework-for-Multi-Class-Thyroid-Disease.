import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

X_test_path = os.path.join(
    DATA_DIR,
    "X_test_original.csv"
)

y_test_path = os.path.join(
    DATA_DIR,
    "y_test_original.csv"
)

X_test = pd.read_csv(X_test_path)
y_test = pd.read_csv(y_test_path).values.ravel()

print("\n" + "=" * 70)
print("INDIVIDUAL MODEL EVALUATION")
print("=" * 70)

print("\nTest data shape:")
print(X_test.shape)

print("\nTest class distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    "Hyperthyroidism",
    "Hypothyroidism",
    "Normal",
    "Other_Thyroid_Condition"
]


# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression":
        "logistic_regression_balanced.pkl",

    "Random Forest":
        "random_forest_balanced.pkl",

    "XGBoost":
        "xgboost_tuned.pkl",

    "CatBoost":
        "catboost_tuned.pkl",

    "LightGBM":
        "lightgbm_tuned.pkl"
}


# ============================================================
# STORE RESULTS
# ============================================================

all_results = []


# ============================================================
# EVALUATE EACH MODEL
# ============================================================

for model_name, model_file in models.items():

    print("\n\n")
    print("=" * 70)
    print(model_name.upper())
    print("=" * 70)

    model_path = os.path.join(
        MODEL_DIR,
        model_file
    )

    print("\nLoading model:")
    print(model_file)

    model = joblib.load(model_path)

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    y_pred = model.predict(X_test)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # DISPLAY PERFORMANCE
    # --------------------------------------------------------

    print("\nPERFORMANCE METRICS")
    print("-" * 50)

    print(
        f"Accuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1-score  : {f1 * 100:.2f}%"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT")
    print("-" * 50)

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=class_names,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2, 3]
    )

    print("CONFUSION MATRIX")
    print("-" * 50)
    print(cm)

    # --------------------------------------------------------
    # DISPLAY CONFUSION MATRIX
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        xticks_rotation=45
    )

    ax.set_title(
        f"{model_name} - Confusion Matrix"
    )

    plt.tight_layout()

    plt.show()

    # --------------------------------------------------------
    # STORE RESULT
    # --------------------------------------------------------

    all_results.append({

        "Model": model_name,

        "Accuracy":
            accuracy * 100,

        "Precision":
            precision * 100,

        "Recall":
            recall * 100,

        "F1-score":
            f1 * 100
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    all_results
)

print("\n\n")
print("=" * 70)
print("INDIVIDUAL MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(
    results_df.round(2).to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_path = os.path.join(
    RESULTS_DIR,
    "individual_model_comparison.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nResults saved to:")
print(output_path)

print("\n" + "=" * 70)
print("INDIVIDUAL MODEL EVALUATION COMPLETED")
print("=" * 70)