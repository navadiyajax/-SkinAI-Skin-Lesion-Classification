
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader

from dataset import SkinLesionDataset, CLASS_NAMES
from model import ResNetTransformer


# SETTINGS
torch.set_num_threads(8)

CSV_FILE = "data/processed/final_dataset.csv"
MODEL_PATH = "models/finetuned_best_model.pth"
OUTPUT_DIR = "results/gradcam_classwise"

BATCH_SIZE = 4
NUM_CLASSES = 7
DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("CLASS-WISE GRAD-CAM ANALYSIS")
print("Device:", DEVICE)


# LOAD TEST DATASET
dataset = SkinLesionDataset(
    CSV_FILE,
    split="test",
    augment=False
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(dataset))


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

print("Model loaded. Checkpoint epoch:", checkpoint["epoch"])


# STEP 1: FIND CORRECT AND INCORRECT EXAMPLES
selected = {
    class_id: {
        "correct": None,
        "incorrect": None
    }
    for class_id in range(NUM_CLASSES)
}

index_offset = 0

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        predictions = outputs.argmax(dim=1)

        for i in range(len(labels)):

            actual = int(labels[i].item())
            predicted = int(predictions[i].item())
            confidence = float(probabilities[i, predicted].item())

            if actual == predicted:
                key = "correct"
            else:
                key = "incorrect"

            if selected[actual][key] is None:
                selected[actual][key] = {
                    "index": index_offset + i,
                    "actual": actual,
                    "predicted": predicted,
                    "confidence": confidence
                }

        index_offset += len(labels)

print("\nSELECTED TEST EXAMPLES")

for class_id in range(NUM_CLASSES):

    print("\nClass:", CLASS_NAMES[class_id])

    for key in ["correct", "incorrect"]:

        item = selected[class_id][key]

        if item is None:
            print(key, ": Not available")
        else:
            print(
                key,
                ": Index", item["index"],
                "| Predicted:", CLASS_NAMES[item["predicted"]],
                "| Confidence:", round(item["confidence"] * 100, 2), "%"
            )


# STEP 2: REGISTER GRAD-CAM HOOKS
target_layer = model.cnn[7][2].conv3

activations = None
gradients = None


def forward_hook(module, inputs, output):
    global activations
    activations = output


def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]


forward_handle = target_layer.register_forward_hook(
    forward_hook
)

backward_handle = target_layer.register_full_backward_hook(
    backward_hook
)


# STEP 3: GENERATE GRAD-CAM
def generate_gradcam(image_tensor, class_index):

    global activations, gradients

    model.zero_grad(set_to_none=True)

    output = model(image_tensor)

    score = output[0, class_index]
    score.backward()

    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (weights * activations).sum(dim=1)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().detach().cpu().numpy()

    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    return cam


# STEP 4: SAVE VISUALIZATIONS
summary_rows = []

for class_id in range(NUM_CLASSES):

    class_name = CLASS_NAMES[class_id]

    for prediction_type in ["correct", "incorrect"]:

        item = selected[class_id][prediction_type]

        if item is None:
            continue

        image_index = item["index"]

        image_tensor, actual_label = dataset[image_index]

        image_batch = image_tensor.unsqueeze(0).to(DEVICE)

        predicted_label = item["predicted"]

        # Explain the model's predicted class
        cam = generate_gradcam(
            image_batch,
            predicted_label
        )

        row = dataset.data.iloc[image_index]

        original_image = Image.open(
            row["image_path"]
        ).convert("RGB").resize((224, 224))

        original_array = np.array(original_image)

        # CREATE FIGURE
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(original_array)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(cam, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        axes[2].imshow(original_array)
        axes[2].imshow(cam, cmap="jet", alpha=0.4)
        axes[2].set_title("Grad-CAM Overlay")
        axes[2].axis("off")

        confidence = item["confidence"] * 100

        fig.suptitle(
            f"Actual: {class_name} | "
            f"Predicted: {CLASS_NAMES[predicted_label]} | "
            f"Confidence: {confidence:.2f}% | "
            f"{prediction_type.upper()}"
        )

        plt.tight_layout()

        filename = (
            f"{class_name}_{prediction_type}.png"
        )

        save_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        plt.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        summary_rows.append({
            "actual_class": class_name,
            "prediction_type": prediction_type,
            "predicted_class": CLASS_NAMES[predicted_label],
            "confidence_percent": round(confidence, 2),
            "test_dataset_index": image_index,
            "gradcam_file": filename
        })

        print("Saved:", save_path)


# STEP 5: SAVE SUMMARY CSV
pd.DataFrame(summary_rows).to_csv(
    os.path.join(OUTPUT_DIR, "classwise_gradcam_summary.csv"),
    index=False
)

forward_handle.remove()
backward_handle.remove()

print("\nCLASS-WISE GRAD-CAM COMPLETED!")
print("Results folder:", OUTPUT_DIR)
print("Summary CSV: classwise_gradcam_summary.csv")
