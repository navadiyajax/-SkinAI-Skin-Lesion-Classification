import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

class SkinLesionDataset(Dataset):
    def __init__(self, csv_file, split, augment=False):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data["split"] == split].reset_index(drop=True)

        if augment and split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(
                    brightness=0.10,
                    contrast=0.10,
                    saturation=0.10
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = row["image_path"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        return image, label


if __name__ == "__main__":
    csv_file = "data/processed/final_dataset.csv"

    for split in ["train", "validation", "test"]:
        dataset = SkinLesionDataset(
            csv_file,
            split,
            augment=(split == "train")
        )

        image, label = dataset[0]

        print(f"\n{split.upper()} dataset")
        print("Number of images:", len(dataset))
        print("Image tensor shape:", image.shape)
        print("Label:", label.item())
        print("Class:", CLASS_NAMES[label.item()])
