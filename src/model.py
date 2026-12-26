
import torch
import torch.nn as nn
from torchvision import models


class ResNetTransformer(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Retain ResNet50 spatial feature extractor.
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])

        # Freeze all CNN parameters initially.
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        # Unfreeze only the final ResNet50 block (layer4).
        for parameter in self.cnn[7].parameters():
            parameter.requires_grad = True

        # Project 2048 CNN channels to 256 dimensions.
        self.projection = nn.Conv2d(2048, 256, kernel_size=1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.cnn(x)
        features = self.projection(features)

        tokens = features.flatten(2).transpose(1, 2)

        transformed = self.transformer(tokens)

        combined_features = transformed.mean(dim=1)

        return self.classifier(combined_features)


if __name__ == "__main__":
    device = torch.device("cpu")

    model = ResNetTransformer(num_classes=7, pretrained=True).to(device)
    model.eval()

    sample = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        output = model(sample)

    print("Model created successfully!")
    print("Output shape:", output.shape)
    print("Output classes:", output.shape[1])

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total = sum(p.numel() for p in model.parameters())

    print("Trainable parameters:", trainable)
    print("Total parameters:", total)
