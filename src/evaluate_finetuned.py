
import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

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

os.makedirs("results", exist_ok=True)

print("EXPERIMENT 2 - FINAL TEST EVALUATION")
print("Device:", DEVICE)


# TEST DATASET - NO AUGMENTATION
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


# LOAD EXPERIMENT 2 BEST MODEL
model = ResNetTransformer(
    num_classes=NUM_CLASSES,
    pretrained=False
).to(DEVICE)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print(
    "Best validation Macro-F1:",
    checkpoint["validation_macro_f1"]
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
                f"Test batch {batch_index + 1}/{len(test_loader)}"
            )


y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)


# METRICS
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true, y_pred,
    average="weighted",
    zero_division=0
)

try:
    roc_auc = roc_auc_score(
        y_true,
        y_prob,
        labels=list(range(NUM_CLASSES)),
        multi_class="ovr",
        average="macro"
    )
except ValueError as error:
    roc_auc = None
    print("ROC-AUC could not be calculated:", error)


# DISPLAY RESULTS
print("\nEXPERIMENT 2 - FINAL TEST RESULTS")
print("----------------------------------")

print("Accuracy:", round(accuracy, 4))
print("Precision (macro):", round(precision, 4))
print("Recall (macro):", round(recall, 4))
print("Macro-F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

if roc_auc is not None:
    print("ROC-AUC (macro OVR):", round(roc_auc, 4))


# CLASSIFICATION REPORT
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    "results/finetuned_test_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# CONFUSION MATRIX
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    "results/finetuned_test_confusion_matrix.csv"
)


# SAVE SUMMARY
summary = pd.DataFrame([{
    "test_accuracy": accuracy,
    "test_precision_macro": precision,
    "test_recall_macro": recall,
    "test_macro_f1": macro_f1,
    "test_weighted_f1": weighted_f1,
    "test_roc_auc_macro_ovr": roc_auc,
    "checkpoint_epoch": checkpoint["epoch"],
    "validation_macro_f1": checkpoint["validation_macro_f1"]
}])

summary.to_csv(
    "results/finetuned_final_test_metrics.csv",
    index=False
)


# SAVE INDIVIDUAL PREDICTIONS
pd.DataFrame({
    "actual_label": [CLASS_NAMES[i] for i in y_true],
    "predicted_label": [CLASS_NAMES[i] for i in y_pred]
}).to_csv(
    "results/finetuned_test_predictions.csv",
    index=False
)

print("\nEXPERIMENT 2 TEST EVALUATION COMPLETED")
print("Metrics: results/finetuned_final_test_metrics.csv")
print("Confusion matrix: results/finetuned_test_confusion_matrix.csv")
print("Classification report: results/finetuned_test_classification_report.txt")
print("Predictions: results/finetuned_test_predictions.csv")
