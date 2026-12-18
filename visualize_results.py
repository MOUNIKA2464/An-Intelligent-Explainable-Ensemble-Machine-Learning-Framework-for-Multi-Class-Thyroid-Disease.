import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Create plots directory
os.makedirs("results/plots", exist_ok=True)

print("=" * 65)
print("THYROID DISEASE CLASSIFICATION - RESULTS VISUALIZATION")
print("=" * 65)


# ============================================================
# 1. LOAD MODEL COMPARISON RESULTS
# ============================================================

print("\nLoading model comparison results...")

balanced_results = pd.read_csv(
    "results/balanced_model_comparison.csv"
)

tuned_results = pd.read_csv(
    "results/tuned_model_comparison.csv"
)

ensemble_results = pd.read_csv(
    "results/final_ensemble_results.csv"
)

print("Results loaded successfully!")


# ============================================================
# 2. PREPARE DATA FOR FINAL COMPARISON
# ============================================================

print("\nPreparing final model comparison...")

# Select important columns from balanced models
balanced_subset = balanced_results[
    ["Model", "Accuracy", "Weighted_F1", "Macro_F1"]
]

# Select tuned models
tuned_subset = tuned_results[
    ["Model", "Accuracy", "Weighted_F1", "Macro_F1"]
]

# Select ensemble result
ensemble_subset = ensemble_results[
    ["Model", "Accuracy", "Weighted_F1", "Macro_F1"]
]

# Combine all results
final_results = pd.concat(
    [balanced_subset, tuned_subset, ensemble_subset],
    ignore_index=True
)

print("\nFinal Model Results:")
print(final_results)


# ============================================================
# 3. MODEL ACCURACY COMPARISON
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    final_results["Model"],
    final_results["Accuracy"]
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.xticks(rotation=45)

plt.ylim(0.6, 1.0)

plt.tight_layout()

plt.savefig(
    "results/plots/model_accuracy_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 4. WEIGHTED F1 SCORE COMPARISON
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    final_results["Model"],
    final_results["Weighted_F1"]
)

plt.title("Weighted F1 Score Comparison")
plt.xlabel("Models")
plt.ylabel("Weighted F1 Score")

plt.xticks(rotation=45)

plt.ylim(0.6, 1.0)

plt.tight_layout()

plt.savefig(
    "results/plots/model_weighted_f1_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 5. MACRO F1 SCORE COMPARISON
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    final_results["Model"],
    final_results["Macro_F1"]
)

plt.title("Model Macro F1 Score Comparison")
plt.xlabel("Models")
plt.ylabel("Macro F1 Score")

plt.xticks(rotation=45)

plt.ylim(0.5, 1.0)

plt.tight_layout()

plt.savefig(
    "results/plots/model_macro_f1_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 6. CONFUSION MATRIX VISUALIZATION
# ============================================================

print("\nLoading confusion matrix...")

confusion_matrix = pd.read_csv(
    "results/final_ensemble_confusion_matrix.csv",
    header=None
)

print("\nConfusion Matrix:")
print(confusion_matrix)


plt.figure(figsize=(8, 6))

plt.imshow(confusion_matrix, interpolation="nearest")

plt.title("Final Ensemble Confusion Matrix")

plt.colorbar()

classes = [
    "Hyperthyroidism",
    "Hypothyroidism",
    "Normal",
    "Other Thyroid Condition"
]

tick_marks = np.arange(len(classes))

plt.xticks(
    tick_marks,
    classes,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    classes
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Add numbers inside matrix
for i in range(confusion_matrix.shape[0]):
    for j in range(confusion_matrix.shape[1]):
        plt.text(
            j,
            i,
            str(confusion_matrix.iloc[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "results/plots/final_ensemble_confusion_matrix.png",
    dpi=300
)

plt.show()


# ============================================================
# 7. SAVE FINAL COMPARISON
# ============================================================

final_results.to_csv(
    "results/final_model_comparison.csv",
    index=False
)


print("\n" + "=" * 65)
print("VISUALIZATION COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated plots:")

print("1. model_accuracy_comparison.png")
print("2. model_weighted_f1_comparison.png")
print("3. model_macro_f1_comparison.png")
print("4. final_ensemble_confusion_matrix.png")

print("\nPlots saved in:")
print("results/plots/")

print("\nFinal comparison saved at:")
print("results/final_model_comparison.csv")