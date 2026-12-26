import os
import pandas as pd

SPLIT_FILE = "data/processed/splits.csv"
HAM_FILE = "data/raw/ham10000/metadata/HAM10000_metadata.csv"
OUTPUT_FILE = "data/processed/final_dataset.csv"

classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

# Load existing split and HAM10000 metadata
splits = pd.read_csv(SPLIT_FILE)
ham = pd.read_csv(HAM_FILE)

# Match image IDs
df = splits.merge(
    ham,
    left_on="image",
    right_on="image_id",
    how="inner",
    validate="one_to_one"
)

# Verify all images matched
if len(df) != len(splits) or len(df) != 10015:
    raise ValueError("Image matching failed. Check the dataset files.")

# Verify lesion IDs
if not (df["lesion_id_x"] == df["lesion_id_y"]).all():
    raise ValueError("Lesion ID mismatch detected.")

# Verify diagnosis against numeric class labels
diagnosis_to_label = {
    "mel": 0,
    "nv": 1,
    "bcc": 2,
    "akiec": 3,
    "bkl": 4,
    "df": 5,
    "vasc": 6
}

df["diagnosis"] = df["dx"].str.lower()
df["verified_label"] = df["diagnosis"].map(diagnosis_to_label)

if df["verified_label"].isna().any():
    raise ValueError("Unknown diagnosis found.")

if not (df["label"] == df["verified_label"]).all():
    raise ValueError("Diagnosis and numeric labels do not match.")

# Create final dataset
final = pd.DataFrame({
    "image_id": df["image"],
    "image_path": df["image_path"],
    "lesion_id": df["lesion_id_x"],
    "diagnosis": df["diagnosis"],
    "label": df["verified_label"].astype(int),
    "split": df["split"],
    "age": df["age"],
    "sex": df["sex"],
    "localization": df["localization"]
})

os.makedirs("data/processed", exist_ok=True)
final.to_csv(OUTPUT_FILE, index=False)

# Final verification
assert len(final) == 10015
assert final["image_id"].is_unique
assert final.groupby("lesion_id")["split"].nunique().max() == 1

print("FINAL DATASET CREATED SUCCESSFULLY")
print("\nTotal images:", len(final))
print("Unique lesions:", final["lesion_id"].nunique())
print("\nSplit counts:")
print(final["split"].value_counts())
print("\nDiagnosis counts:")
print(final["diagnosis"].value_counts())
print("\nMissing values:")
print(final.isnull().sum())
print("\nLesion leakage: NONE")
print("Saved:", OUTPUT_FILE)
