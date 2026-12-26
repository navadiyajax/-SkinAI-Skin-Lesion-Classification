import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from model import ResNetTransformer
from dataset import SkinLesionDataset

torch.set_num_threads(8)

DEVICE = torch.device("cpu")
CSV_FILE = "data/processed/final_dataset.csv"

CHECKPOINTS = {
    "Original Model": "models/best_model.pth",
    "Experiment 1": "models/finetuned_best_model.pth",
    "Experiment 2": "models/augmented_best_model.pth"
}

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

print("FINAL MODEL VERIFICATION")
print("Device:", DEVICE)

dataset = SkinLesionDataset(
    CSV_FILE,
    split="test",
    augment=False
)

image, label = dataset[0]
image = image.unsqueeze(0).to(DEVICE)

print("Test dataset:", len(dataset))
print("Input shape:", tuple(image.shape))
print("Actual class:", CLASS_NAMES[int(label)])

for name, path in CHECKPOINTS.items():

    print("\nChecking:", name)

    model = ResNetTransformer(
        num_classes=7,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = int(torch.argmax(probabilities, dim=1).item())
        confidence = float(probabilities[0, predicted_class].item())

    print("Checkpoint loaded: SUCCESS")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Output shape:", tuple(output.shape))
    print("Predicted class:", CLASS_NAMES[predicted_class])
    print("Confidence:", round(confidence * 100, 2), "%")

    del model
    del checkpoint

print("\nALL THREE CHECKPOINTS VERIFIED SUCCESSFULLY")
