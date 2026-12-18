import pandas as pd
import numpy as np

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

import joblib
import os


# ============================================================
# THYROID DISEASE CLASSIFICATION - HYPERPARAMETER TUNING
# ============================================================

print("=" * 70)
print("THYROID DISEASE - HYPERPARAMETER TUNING")
print("=" * 70)


# ============================================================
# 1. LOAD BALANCED TRAINING DATA
# ============================================================

X_train = pd.read_csv(
    "data/processed/X_train_balanced.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train_balanced.csv"
).values.ravel()


print("\nBALANCED TRAINING DATA LOADED")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# ============================================================
# 2. LOAD ORIGINAL TEST DATA
# ============================================================

X_test = pd.read_csv(
    "data/processed/X_test_original.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_original.csv"
).values.ravel()


print("\nORIGINAL TEST DATA LOADED")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# ============================================================
# 3. CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# ============================================================
# 4. XGBOOST TUNING
# ============================================================

print("\n" + "=" * 70)
print("TUNING XGBOOST")
print("=" * 70)


xgb = XGBClassifier(
    random_state=42,
    eval_metric="mlogloss",
    n_jobs=-1
)


xgb_params = {
    "n_estimators": [200, 300, 400],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0]
}


xgb_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=xgb_params,
    n_iter=10,
    scoring="f1_macro",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)


xgb_search.fit(X_train, y_train)

best_xgb = xgb_search.best_estimator_

print("\nBest XGBoost Parameters:")
print(xgb_search.best_params_)

print("Best Cross Validation Macro F1:")
print(xgb_search.best_score_)


# ============================================================
# 5. CATBOOST TUNING
# ============================================================

print("\n" + "=" * 70)
print("TUNING CATBOOST")
print("=" * 70)


catboost = CatBoostClassifier(
    random_state=42,
    verbose=0
)


cat_params = {
    "iterations": [200, 300, 400],
    "depth": [4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7]
}


cat_search = RandomizedSearchCV(
    estimator=catboost,
    param_distributions=cat_params,
    n_iter=10,
    scoring="f1_macro",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)


cat_search.fit(X_train, y_train)

best_catboost = cat_search.best_estimator_

print("\nBest CatBoost Parameters:")
print(cat_search.best_params_)

print("Best Cross Validation Macro F1:")
print(cat_search.best_score_)


# ============================================================
# 6. LIGHTGBM TUNING
# ============================================================

print("\n" + "=" * 70)
print("TUNING LIGHTGBM")
print("=" * 70)


lightgbm = LGBMClassifier(
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)


lgb_params = {
    "n_estimators": [200, 300, 400],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "max_depth": [-1, 5, 10],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0]
}


lgb_search = RandomizedSearchCV(
    estimator=lightgbm,
    param_distributions=lgb_params,
    n_iter=10,
    scoring="f1_macro",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)


lgb_search.fit(X_train, y_train)

best_lightgbm = lgb_search.best_estimator_

print("\nBest LightGBM Parameters:")
print(lgb_search.best_params_)

print("Best Cross Validation Macro F1:")
print(lgb_search.best_score_)


# ============================================================
# 7. FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TUNED MODEL EVALUATION")
print("=" * 70)


models = {
    "Tuned XGBoost": best_xgb,
    "Tuned CatBoost": best_catboost,
    "Tuned LightGBM": best_lightgbm
}


results = []


for name, model in models.items():

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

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

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Weighted_F1": weighted_f1,
        "Macro_F1": macro_f1
    })


# ============================================================
# 8. SAVE TUNED MODELS
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


joblib.dump(
    best_xgb,
    "models/xgboost_tuned.pkl"
)

joblib.dump(
    best_catboost,
    "models/catboost_tuned.pkl"
)

joblib.dump(
    best_lightgbm,
    "models/lightgbm_tuned.pkl"
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

print("\n" + "=" * 70)
print("FINAL TUNED MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


results_df.to_csv(
    "results/tuned_model_comparison.csv",
    index=False
)


print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nSaved models:")
print("- models/xgboost_tuned.pkl")
print("- models/catboost_tuned.pkl")
print("- models/lightgbm_tuned.pkl")

print("\nResults:")
print("- results/tuned_model_comparison.csv")