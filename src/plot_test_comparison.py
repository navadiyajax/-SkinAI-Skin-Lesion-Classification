
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# SETTINGS
RESULTS_DIR = "results"
OUTPUT_DIR = "results/plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# LOAD EXPERIMENT RESULTS
files = {
    "Original Model": "results/final_test_metrics.csv",
    "Experiment 1 (Fine-tuning)": "results/finetuned_final_test_metrics.csv",
    "Experiment 2 (Augmentation)": "results/augmented_final_test_metrics.csv"
}

data = {}

for name, path in files.items():
    df = pd.read_csv(path)
    data[name] = df.iloc[0]

# METRICS
metrics = {
    "Accuracy": "test_accuracy",
    "Macro Precision": "test_precision_macro",
    "Macro Recall": "test_recall_macro",
    "Macro F1-score": "test_macro_f1",
    "Weighted F1-score": "test_weighted_f1",
    "ROC-AUC": "test_roc_auc_macro_ovr"
}

labels = list(data.keys())


# GRAPH 1: OVERALL PERFORMANCE COMPARISON
values = {
    metric: [data[name][column] * 100 for name in labels]
    for metric, column in metrics.items()
}

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(13, 7))

for i, name in enumerate(labels):
    scores = [values[metric][i] for metric in metrics]

    bars = ax.bar(
        x + (i - 1) * width,
        scores,
        width,
        label=name
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        fontsize=8,
        padding=2
    )

ax.set_title("Test Performance Comparison of Three Experiments")
ax.set_ylabel("Performance (%)")
ax.set_xticks(x)
ax.set_xticklabels(list(metrics.keys()), rotation=20, ha="right")
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "test_performance_comparison.png"),
    dpi=300
)
plt.close()


# GRAPH 2: ACCURACY COMPARISON
accuracy_values = [
    data[name]["test_accuracy"] * 100
    for name in labels
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(labels, accuracy_values)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_title("Test Accuracy Comparison")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=12)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "test_accuracy_comparison.png"),
    dpi=300
)
plt.close()


# GRAPH 3: MACRO F1 COMPARISON
macro_f1_values = [
    data[name]["test_macro_f1"] * 100
    for name in labels
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(labels, macro_f1_values)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

ax.set_title("Test Macro-F1 Comparison")
ax.set_ylabel("Macro-F1 (%)")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=12)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "test_macro_f1_comparison.png"),
    dpi=300
)
plt.close()


# SAVE COMPARISON TABLE
comparison_df = pd.DataFrame(
    {
        name: [
            data[name][column] * 100
            for column in metrics.values()
        ]
        for name in labels
    },
    index=list(metrics.keys())
)

comparison_df.index.name = "Metric"

comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "test_experiment_comparison.csv")
)

print("\nTEST COMPARISON COMPLETED")
print(comparison_df.round(2))

print("\nGenerated files:")
print("1. test_performance_comparison.png")
print("2. test_accuracy_comparison.png")
print("3. test_macro_f1_comparison.png")
print("4. test_experiment_comparison.csv")

print("\nOutput folder:", OUTPUT_DIR)
