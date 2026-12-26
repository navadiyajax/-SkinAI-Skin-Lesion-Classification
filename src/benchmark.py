import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SkinLesionDataset
from model import ResNetTransformer

# CPU configuration
torch.set_num_threads(8)
device = torch.device("cpu")
BATCH_SIZE = 4

print("Loading training dataset...")
dataset = SkinLesionDataset(
    "data/processed/final_dataset.csv",
    "train"
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print("Creating model...")
model = ResNetTransformer(num_classes=7, pretrained=True)
model = model.to(device)
model.train()

criterion = nn.CrossEntropyLoss()

# Only trainable parameters are passed to optimizer.
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0001
)

print("\nStarting one-batch benchmark...")
images, labels = next(iter(loader))

start = time.time()

images = images.to(device)
labels = labels.to(device)

optimizer.zero_grad()
outputs = model(images)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()

elapsed = time.time() - start

print("\nBENCHMARK COMPLETED")
print("Batch size:", BATCH_SIZE)
print("Images processed:", images.shape[0])
print("Image shape:", tuple(images.shape))
print("Output shape:", tuple(outputs.shape))
print("Loss:", round(loss.item(), 4))
print("One training batch time:", round(elapsed, 2), "seconds")
print("Device:", device)
print("Trainable parameters:",
      sum(p.numel() for p in model.parameters() if p.requires_grad))
print("Total parameters:",
      sum(p.numel() for p in model.parameters()))
