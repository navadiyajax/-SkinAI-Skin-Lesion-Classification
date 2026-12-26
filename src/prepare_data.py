import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
IMAGE_DIR = "data/raw/images"
META_DIR = "data/raw/metadata"

labels = pd.read_csv(f"{META_DIR}/ISIC2018_Task3_Training_GroundTruth.csv")
groups = pd.read_csv(f"{META_DIR}/ISIC2018_Task3_Training_LesionGroupings.csv")

df = labels.merge(groups, on="image", validate="one_to_one")

classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

group_labels = df.groupby("lesion_id")[classes].sum()
if not (group_labels.gt(0).sum(axis=1) == 1).all():
    raise ValueError("Missing or conflicting lesion labels.")

df["label"] = df[classes].values.argmax(axis=1)
df["image_path"] = df["image"].apply(lambda x: os.path.join(IMAGE_DIR, x + ".jpg"))

missing = df.loc[~df["image_path"].map(os.path.isfile), "image"]
if len(missing):
    raise FileNotFoundError(f"{len(missing)} images are missing.")

outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
trainval_idx, test_idx = next(outer.split(df, df["label"], groups=df["lesion_id"]))

trainval = df.iloc[trainval_idx].copy()
test = df.iloc[test_idx].copy()

inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
train_idx, val_idx = next(inner.split(trainval, trainval["label"], groups=trainval["lesion_id"]))

train = trainval.iloc[train_idx].copy()
val = trainval.iloc[val_idx].copy()

train["split"] = "train"
val["split"] = "validation"
test["split"] = "test"

result = pd.concat([train, val, test], ignore_index=True)
result = result[["image", "image_path", "lesion_id", "label", "diagnosis_confirm_type", "split"]]

os.makedirs("data/processed", exist_ok=True)
result.to_csv("data/processed/splits.csv", index=False)

assert result.groupby("lesion_id")["split"].nunique().max() == 1

print("\nSplit counts:")
print(result["split"].value_counts())

print("\nClass distribution:")
print(pd.crosstab(result["split"], result["label"]))

print("\nUnique lesions:")
print(result.groupby("split")["lesion_id"].nunique())

print("\nTotal rows:", len(result))
print("Lesion leakage: NONE")
print("Saved: data/processed/splits.csv")
