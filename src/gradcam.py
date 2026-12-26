
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader

from dataset import SkinLesionDataset, CLASS_NAMES
from model import ResNetTransformer


# SETTINGS
torch.set_num_threads(8)

CSV_FILE = "data/processed/final_dataset.csv"
MODEL_PATH = "models/finetuned_best_model.pth"

OUTPUT_DIR = "results/gradcam"
NUM_IMAGES = 10

DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# IMAGE PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# LOAD MODEL
model = ResNetTransformer(
    num_classes=7,
    pretrained=False
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])


# GRAD-CAM TARGET LAYER
target_layer = model.cnn[7][2].conv3

activations = None
gradients = None


def forward_hook(module, input, output):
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


def generate_gradcam(image_tensor, class_index=None):

    model.zero_grad(set_to_none=True)

    output = model(image_tensor)

    probabilities = torch.softmax(output, dim=1)

    if class_index is None:
        class_index = output.argmax(dim=1).item()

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

    return cam, probabilities.detach().cpu().numpy()[0], class_index


# TEST DATASET
dataset = SkinLesionDataset(
    CSV_FILE,
    split="test",
    augment=False
)

print("Test dataset size:", len(dataset))


# SAVE GRAD-CAM RESULTS
for index in range(min(NUM_IMAGES, len(dataset))):

    image_tensor, actual_label = dataset[index]

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    cam, probabilities, predicted_label = generate_gradcam(
        image_tensor
    )

    # Load original image
    row = dataset.data.iloc[index]

    original_image = Image.open(
        row["image_path"]
    ).convert("RGB").resize((224, 224))

    original_array = np.array(original_image)

    # Visualization
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original_array)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(cam, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(original_array)
    plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.title("Grad-CAM Overlay")
    plt.axis("off")

    actual_name = CLASS_NAMES[actual_label.item()]
    predicted_name = CLASS_NAMES[predicted_label]
    confidence = probabilities[predicted_label] * 100

    plt.suptitle(
        f"Actual: {actual_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.2f}%"
    )

    plt.tight_layout()

    save_path = os.path.join(
        OUTPUT_DIR,
        f"gradcam_{index + 1}.png"
    )

    plt.savefig(save_path, dpi=200)
    plt.close()

    print(
        f"Saved {index + 1}/{min(NUM_IMAGES, len(dataset))}: "
        f"{save_path}"
    )


forward_handle.remove()
backward_handle.remove()

print("\nGRAD-CAM GENERATION COMPLETED!")
print("Output folder:", OUTPUT_DIR)
