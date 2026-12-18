import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ============================================================
# THYROID DISEASE CLASSIFICATION - BALANCED MODEL TRAINING
# ============================================================

print("=" * 70)
print("THYROID DISEASE CLASSIFICATION - BALANCED MODEL TRAINING")
print("=" * 70)


# ============================================================
# 1. LOAD BALANCED TRAINING DATA
# ============================================================

X_train = pd.read_csv(
    "data/processed/X_train_balanced.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train_balanced.csv"
).iloc[:, 0]


# ============================================================
# 2. LOAD ORIGINAL TEST DATA
# ============================================================

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_original.csv"
).iloc[:, 0]


print("\nDATA LOADED SUCCESSFULLY")

print("\nBalanced Training Shape:", X_train.shape)
print("Original Testing Shape:", X_test.shape)


# ============================================================
# 3. CHECK CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("BALANCED TRAINING CLASS DISTRIBUTION")
print("=" * 70)

print(y_train.value_counts().sort_index())


print("\n" + "=" * 70)
print("ORIGINAL TEST CLASS DISTRIBUTION")
print("=" * 70)

print(y_test.value_counts().sort_index())


# ============================================================
# 4. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")


# ============================================================
# 5. CREATE MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        random_state=42,
        eval_metric="mlogloss"
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=8,
        learning_rate=0.05,
        random_state=42,
        verbose=0
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=300,
        max_depth=-1,
        learning_rate=0.05,
        random_state=42,
        verbosity=-1
    )
}


# ============================================================
# 6. CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = []


for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(f"TRAINING: {model_name}")
    print("=" * 70)


    # Logistic Regression requires scaled features
    if model_name == "Logistic Regression":

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_test_scaled
        )

    else:

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )


    # ========================================================
    # PERFORMANCE METRICS
    # ========================================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    weighted_precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(f"\nAccuracy: {accuracy:.4f}")

    print(
        f"Weighted Precision: "
        f"{weighted_precision:.4f}"
    )

    print(
        f"Weighted Recall: "
        f"{weighted_recall:.4f}"
    )

    print(
        f"Weighted F1 Score: "
        f"{weighted_f1:.4f}"
    )

    print(
        f"Macro F1 Score: "
        f"{macro_f1:.4f}"
    )


    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Weighted_Precision": weighted_precision,

        "Weighted_Recall": weighted_recall,

        "Weighted_F1": weighted_f1,

        "Macro_F1": macro_f1

    })


    # ========================================================
    # SAVE MODEL
    # ========================================================

    file_name = (
        model_name
        .lower()
        .replace(" ", "_")
        + "_balanced.pkl"
    )


    joblib.dump(
        model,
        f"models/{file_name}"
    )


    print(
        f"\nModel saved: "
        f"models/{file_name}"
    )


# ============================================================
# 8. FINAL MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)


results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)


print("\n" + "=" * 70)
print("FINAL BALANCED MODEL COMPARISON")
print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/balanced_model_comparison.csv",
    index=False
)


# ============================================================
# 10. SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    "models/feature_scaler.pkl"
)


print("\n" + "=" * 70)
print("BALANCED MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 70)


print("\nResults saved at:")
print(
    "results/balanced_model_comparison.csv"
)

print("\nScaler saved at:")
print(
    "models/feature_scaler.pkl"
)