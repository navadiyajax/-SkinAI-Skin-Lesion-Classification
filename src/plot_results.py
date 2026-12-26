
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
RESULTS_DIR = "results"
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

os.makedirs(PLOT_DIR, exist_ok=True)

# Load experiment logs
experiments = {
    "Original Model": "training_log.csv",
    "Experiment 1 - Fine-tuning": "finetuning_log.csv",
    "Experiment 2 - Augmentation": "augmentation_log.csv"
}

data = {}

for name, filename in experiments.items():
    path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)
    data[name] = df

    print(f"{name}: {len(df)} epochs loaded")


# Plot configurations
plots = [
    ("train_loss", "Training Loss", "Loss",
     "comparison_training_loss.png"),

    ("val_loss", "Validation Loss", "Loss",
     "comparison_validation_loss.png"),

    ("val_accuracy", "Validation Accuracy", "Accuracy",
     "comparison_validation_accuracy.png"),

    ("val_f1_macro", "Validation Macro-F1", "Macro-F1",
     "comparison_validation_macro_f1.png")
]


# Generate comparative graphs
for metric, title, ylabel, filename in plots:

    plt.figure(figsize=(10, 6))

    for name, df in data.items():

        if metric not in df.columns:
            raise ValueError(f"Missing column: {metric}")

        plt.plot(
            df["epoch"],
            df[metric],
            marker="o",
            linewidth=2,
            label=name
        )

    plt.title(title, fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)

    plt.xticks(range(1, max(
        df["epoch"].max() for df in data.values()
    ) + 1))

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(PLOT_DIR, filename)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output_path)


print("\nALL COMPARISON GRAPHS GENERATED SUCCESSFULLY!")
