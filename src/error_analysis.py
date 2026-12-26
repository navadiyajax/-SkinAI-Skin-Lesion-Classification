
import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from dataset import SkinLesionDataset
from model import ResNetTransformer


# SETTINGS
torch.set_num_threads(8)

CSV_FILE = "data/processed/final_dataset.csv"
MODEL_PATH = "models/finetuned_best_model.pth"

BATCH_SIZE = 4
NUM_CLASSES = 7

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

DEVICE = torch.device("cpu")

OUTPUT_DIR = "results/error_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("ERROR ANALYSIS - EXPERIMENT 1")
print("Device:", DEVICE)


# LOAD TEST DATASET
test_dataset = SkinLesionDataset(
    CSV_FILE,
    split="test",
    augment=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))


# LOAD MODEL
model = ResNetTransformer(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print(
    "Validation Macro-F1:",
    checkpoint["validation_macro_f1"]
)


# LOAD IMAGE INFORMATION
df = pd.read_csv(CSV_FILE)

test_df = df[df["split"] == "test"].reset_index(drop=True)

if len(test_df) != len(test_dataset):
    raise ValueError(
        "Test CSV rows and test dataset size do not match."
    )


# PREDICTIONS
all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for batch_index, (images, labels) in enumerate(test_loader):

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(probabilities.cpu().numpy())

        if (batch_index + 1) % 100 == 0:
            print(
                f"Processed batch {batch_index + 1}/{len(test_loader)}"
            )


y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)


# CREATE PREDICTION TABLE
results_df = test_df.copy()

results_df["actual_label"] = [
    CLASS_NAMES[int(i)] for i in y_true
]

results_df["predicted_label"] = [
    CLASS_NAMES[int(i)] for i in y_pred
]

results_df["confidence"] = np.max(y_prob, axis=1)

results_df["correct_prediction"] = (
    y_true == y_pred
)

results_df["error_type"] = np.where(
    y_true == y_pred,
    "Correct",
    "Misclassified"
)


# SAVE ALL PREDICTIONS
results_df.to_csv(
    os.path.join(OUTPUT_DIR, "all_test_predictions.csv"),
    index=False
)


# SAVE MISCLASSIFIED SAMPLES
errors_df = results_df[
    results_df["correct_prediction"] == False
].copy()

errors_df.to_csv(
    os.path.join(OUTPUT_DIR, "misclassified_samples.csv"),
    index=False
)


# CLASS-WISE ERROR ANALYSIS
class_summary = []

for class_index, class_name in enumerate(CLASS_NAMES):

    class_mask = (y_true == class_index)

    total = int(np.sum(class_mask))

    correct = int(
        np.sum((y_true == class_index) & (y_pred == class_index))
    )

    incorrect = total - correct

    error_rate = (
        incorrect / total * 100
        if total > 0 else 0
    )

    class_summary.append({
        "class": class_name,
        "total_test_images": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "error_rate_percent": error_rate
    })


class_summary_df = pd.DataFrame(class_summary)

class_summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "classwise_error_summary.csv"),
    index=False
)


# CONFUSION MATRIX
confusion = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):
    confusion[int(actual), int(predicted)] += 1

pd.DataFrame(
    confusion,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    os.path.join(OUTPUT_DIR, "error_analysis_confusion_matrix.csv")
)


# OVERALL ERROR SUMMARY
total_images = len(y_true)
total_correct = int(np.sum(y_true == y_pred))
total_errors = int(np.sum(y_true != y_pred))

accuracy = (
    total_correct / total_images * 100
    if total_images > 0 else 0
)

error_rate = (
    total_errors / total_images * 100
    if total_images > 0 else 0
)

overall_summary = pd.DataFrame([{
    "total_test_images": total_images,
    "correct_predictions": total_correct,
    "misclassified_predictions": total_errors,
    "accuracy_percent": accuracy,
    "error_rate_percent": error_rate,
    "checkpoint_epoch": checkpoint["epoch"],
    "validation_macro_f1": checkpoint["validation_macro_f1"]
}])

overall_summary.to_csv(
    os.path.join(OUTPUT_DIR, "overall_error_summary.csv"),
    index=False
)


# DISPLAY RESULTS
print("\nOVERALL ERROR ANALYSIS")
print("----------------------")
print("Total test images:", total_images)
print("Correct predictions:", total_correct)
print("Misclassified predictions:", total_errors)
print("Accuracy:", round(accuracy, 2), "%")
print("Error rate:", round(error_rate, 2), "%")

print("\nCLASS-WISE ERROR SUMMARY")
print(class_summary_df.to_string(index=False))

print("\nERROR ANALYSIS COMPLETED")
print("Output folder:", OUTPUT_DIR)
print("Misclassified samples: misclassified_samples.csv")
print("Class-wise summary: classwise_error_summary.csv")
print("Confusion matrix: error_analysis_confusion_matrix.csv")
