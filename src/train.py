import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from dataset import SkinLesionDataset
from model import ResNetTransformer


# SETTINGS
torch.set_num_threads(8)

CSV_FILE = "data/processed/final_dataset.csv"

SOURCE_PATH = "models/best_model.pth"

BEST_PATH = "models/augmented_best_model.pth"
LAST_PATH = "models/augmented_last_checkpoint.pth"
LOG_PATH = "results/augmentation_log.csv"
CM_PATH = "results/augmentation_validation_confusion_matrix.csv"

BATCH_SIZE = 4
EPOCHS = 12
PATIENCE = 4
NUM_CLASSES = 7

CNN_LEARNING_RATE = 0.00001
HEAD_LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
LABEL_SMOOTHING = 0.05

DEVICE = torch.device("cpu")

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("EXPERIMENT 2: DATA AUGMENTATION + REGULARIZATION")
print("------------------------------------------------")
print("Device:", DEVICE)
print("Maximum epochs:", EPOCHS)


# DATASETS
train_dataset = SkinLesionDataset(
    CSV_FILE,
    split="train",
    augment=True
)

val_dataset = SkinLesionDataset(
    CSV_FILE,
    split="validation",
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Training augmentation: Enabled")
print("Validation augmentation: Disabled")


# CLASS WEIGHTS
train_labels = train_dataset.data["label"].astype(int).values
class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

class_weights = len(train_labels) / (
    NUM_CLASSES * np.maximum(class_counts, 1)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("Class counts:", class_counts.tolist())


# CREATE MODEL
model = ResNetTransformer(
    num_classes=NUM_CLASSES,
    pretrained=True
).to(DEVICE)


# LOAD ORIGINAL BEST CHECKPOINT
if not os.path.exists(SOURCE_PATH):
    raise FileNotFoundError("Original best checkpoint not found.")

checkpoint = torch.load(SOURCE_PATH, map_location=DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nOriginal best checkpoint loaded.")
print("Source epoch:", checkpoint["epoch"])
print(
    "Previous validation Macro-F1:",
    round(checkpoint["validation_macro_f1"], 4)
)


# OPTIMIZER
cnn_parameters = [
    p for p in model.cnn[7].parameters() if p.requires_grad
]

other_parameters = [
    p for name, p in model.named_parameters()
    if not name.startswith("cnn.") and p.requires_grad
]

optimizer = torch.optim.AdamW(
    [
        {
            "params": cnn_parameters,
            "lr": CNN_LEARNING_RATE
        },
        {
            "params": other_parameters,
            "lr": HEAD_LEARNING_RATE
        }
    ],
    weight_decay=WEIGHT_DECAY
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=LABEL_SMOOTHING
)

print("\nCNN learning rate:", CNN_LEARNING_RATE)
print("Transformer/head learning rate:", HEAD_LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Label smoothing:", LABEL_SMOOTHING)


# EARLY STOPPING AND HISTORY
best_val_f1 = -1.0
epochs_without_improvement = 0
history = []

start_epoch = 1


# TRAINING
for epoch in range(start_epoch, EPOCHS + 1):

    epoch_start = time.time()

    model.train()

    # Keep CNN BatchNorm running statistics fixed.
    model.cnn.eval()

    running_loss = 0.0
    train_labels_all = []
    train_predictions_all = []

    print(f"\nEpoch {epoch}/{EPOCHS} - Training")

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_labels_all.extend(labels.cpu().numpy())
        train_predictions_all.extend(predictions.detach().cpu().numpy())

        if (batch_index + 1) % 100 == 0:
            print(
                f"Training batch {batch_index + 1}/{len(train_loader)}"
            )

    train_loss = running_loss / len(train_loader)

    train_accuracy = accuracy_score(
        train_labels_all,
        train_predictions_all
    )


    # VALIDATION
    model.eval()

    val_loss_total = 0.0
    val_labels_all = []
    val_predictions_all = []

    print("Validation started...")

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(val_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_total += loss.item()

            predictions = outputs.argmax(dim=1)

            val_labels_all.extend(labels.cpu().numpy())
            val_predictions_all.extend(predictions.cpu().numpy())

    val_loss = val_loss_total / len(val_loader)

    val_accuracy = accuracy_score(
        val_labels_all,
        val_predictions_all
    )

    val_precision = precision_score(
        val_labels_all,
        val_predictions_all,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        val_labels_all,
        val_predictions_all,
        average="macro",
        zero_division=0
    )

    val_f1 = f1_score(
        val_labels_all,
        val_predictions_all,
        average="macro",
        zero_division=0
    )

    elapsed = time.time() - epoch_start

    print("\nEPOCH RESULTS")
    print("------------------------------")
    print("Training loss:", round(train_loss, 4))
    print("Training accuracy:", round(train_accuracy, 4))
    print("Validation loss:", round(val_loss, 4))
    print("Validation accuracy:", round(val_accuracy, 4))
    print("Validation precision:", round(val_precision, 4))
    print("Validation recall:", round(val_recall, 4))
    print("Validation Macro-F1:", round(val_f1, 4))
    print("Time (minutes):", round(elapsed / 60, 2))


    # SAVE TRAINING HISTORY
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_precision_macro": val_precision,
        "val_recall_macro": val_recall,
        "val_f1_macro": val_f1,
        "time_minutes": elapsed / 60
    })

    pd.DataFrame(history).to_csv(LOG_PATH, index=False)


    # SAVE BEST MODEL USING VALIDATION MACRO-F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "validation_macro_f1": val_f1,
            "validation_accuracy": val_accuracy,
            "class_weights": class_weights.cpu()
        }, BEST_PATH)

        print("Best augmented model saved.")

    else:

        epochs_without_improvement += 1

        print(
            "No improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )


    # SAVE LATEST CHECKPOINT
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "best_validation_macro_f1": best_val_f1,
        "epochs_without_improvement": epochs_without_improvement
    }, LAST_PATH)


    # CLASSIFICATION REPORT
    print("\nValidation classification report:")

    print(classification_report(
        val_labels_all,
        val_predictions_all,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    cm = confusion_matrix(
        val_labels_all,
        val_predictions_all,
        labels=list(range(NUM_CLASSES))
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(CM_PATH)


    # EARLY STOPPING
    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


print("\nEXPERIMENT 2 COMPLETED")
print("------------------------------")
print("Best validation Macro-F1:", round(best_val_f1, 4))
print("Best model:", BEST_PATH)
print("Latest checkpoint:", LAST_PATH)
print("Training history:", LOG_PATH)
