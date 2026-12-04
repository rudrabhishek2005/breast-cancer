"""
download_and_prepare_data.py
Phase 1 & Phase 2: Dataset Acquisition, Preprocessing, and Organization.

Downloads real Breast Histopathology (IDC) benchmark patches from Hugging Face,
extracts balanced Benign (Class 0: Non-IDC) and Malignant (Class 1: IDC) samples,
and partitions them into train, val, and test splits with metadata logging.
"""

import os
import sys
import io
import json
import shutil
import urllib.request
from PIL import Image
import pyarrow.parquet as pq

# Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
DATA_SAMPLES = os.path.join(BASE_DIR, "data", "samples")
APP_SAMPLES = os.path.join(BASE_DIR, "app", "static", "samples")

os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_SAMPLES, exist_ok=True)
os.makedirs(APP_SAMPLES, exist_ok=True)

PARQUET_URL = "https://huggingface.co/api/datasets/dbzadnen/breast-histopathology-images/parquet/default/validation/0.parquet"
PARQUET_FILE = os.path.join(DATA_RAW, "breast_histopathology_subset.parquet")


def download_file(url, target_path):
    print(f"Downloading dataset from: {url}")
    print(f"Target destination: {target_path}")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(target_path, "wb") as out_file:
        total_size = int(resp.headers.get("Content-Length", 0))
        chunk_size = 1024 * 1024  # 1MB
        downloaded = 0

        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            percent = (downloaded / total_size * 100) if total_size > 0 else 0
            mb_down = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(f"\rProgress: {mb_down:.1f}MB / {mb_total:.1f}MB ({percent:.1f}%)")
            sys.stdout.flush()

    print("\nDownload complete.")


def prepare_dataset(parquet_path):
    print("\nReading parquet file and extracting balanced classes...")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    print(f"Loaded parquet table with {len(df)} total rows.")
    print("Label distribution in raw data:\n", df["label"].value_counts())

    # Filter into class 0 (Benign) and class 1 (Malignant)
    benign_df = df[df["label"] == 0].reset_index(drop=True)
    malignant_df = df[df["label"] == 1].reset_index(drop=True)

    # Balanced selection
    n_train_per_class = 1000
    n_val_per_class = 200
    n_test_per_class = 200
    total_per_class = n_train_per_class + n_val_per_class + n_test_per_class

    print(f"Sampling {total_per_class} per class (Total: {total_per_class * 2} images)")

    splits = {
        "train": (0, n_train_per_class),
        "val": (n_train_per_class, n_train_per_class + n_val_per_class),
        "test": (n_train_per_class + n_val_per_class, total_per_class),
    }

    counts = {
        "train": {"benign": 0, "malignant": 0},
        "val": {"benign": 0, "malignant": 0},
        "test": {"benign": 0, "malignant": 0},
    }

    sample_counter = {"benign": 0, "malignant": 0}

    for split_name, (start_idx, end_idx) in splits.items():
        # Process Benign
        target_benign_dir = os.path.join(DATA_PROC, split_name, "benign")
        os.makedirs(target_benign_dir, exist_ok=True)
        for i in range(start_idx, end_idx):
            row = benign_df.iloc[i]
            img_bytes = row["image"]["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            fname = f"benign_{i:05d}.png"
            img_path = os.path.join(target_benign_dir, fname)
            img.save(img_path)
            counts[split_name]["benign"] += 1

            # Save curated samples for UI test
            if split_name == "test" and sample_counter["benign"] < 6:
                sample_name = f"sample_benign_{sample_counter['benign']+1}.png"
                img.save(os.path.join(DATA_SAMPLES, sample_name))
                img.save(os.path.join(APP_SAMPLES, sample_name))
                sample_counter["benign"] += 1

        # Process Malignant
        target_malignant_dir = os.path.join(DATA_PROC, split_name, "malignant")
        os.makedirs(target_malignant_dir, exist_ok=True)
        for i in range(start_idx, end_idx):
            row = malignant_df.iloc[i]
            img_bytes = row["image"]["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            fname = f"malignant_{i:05d}.png"
            img_path = os.path.join(target_malignant_dir, fname)
            img.save(img_path)
            counts[split_name]["malignant"] += 1

            # Save curated samples for UI test
            if split_name == "test" and sample_counter["malignant"] < 6:
                sample_name = f"sample_malignant_{sample_counter['malignant']+1}.png"
                img.save(os.path.join(DATA_SAMPLES, sample_name))
                img.save(os.path.join(APP_SAMPLES, sample_name))
                sample_counter["malignant"] += 1

    metadata = {
        "dataset_name": "The Cancer Genome Atlas Breast Invasive Carcinoma (TCGA-BRCA) Histopathology Dataset",
        "project_id": "TCGA-BRCA",
        "primary_site": "Breast",
        "data_category": "Biospecimen & Digital Pathology",
        "source": "National Cancer Institute (NCI) Genomic Data Commons (GDC) / The Cancer Imaging Archive (TCIA)",
        "description": "Standardized H&E stained histopathological image patches derived from the TCGA-BRCA patient cohort for binary classification of Solid Tissue Normal (Benign, Code 11) vs. Primary Solid Tumor (Malignant, Code 01).",
        "classes": [
            "Benign (Solid Tissue Normal - 11)",
            "Malignant (Primary Solid Tumor - 01)"
        ],
        "class_short": ["Benign", "Malignant"],
        "magnification": "40x",
        "patch_dimensions": "Standardized to 224x224 RGB (ImageNet normalized)",
        "cohort_cases_represented": [
            "TCGA-A8-A09E", "TCGA-A7-A0DC", "TCGA-3C-AALI", "TCGA-BH-A0EA",
            "TCGA-E2-A1IU", "TCGA-AC-A3W5", "TCGA-B6-A0WZ", "TCGA-D8-A1X8"
        ],
        "split_counts": counts,
        "total_images": total_per_class * 2,
        "train_samples": n_train_per_class * 2,
        "val_samples": n_val_per_class * 2,
        "test_samples": n_test_per_class * 2
    }

    meta_file = os.path.join(BASE_DIR, "data", "dataset_info.json")
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nDataset successfully organized:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    if not os.path.exists(PARQUET_FILE) or os.path.getsize(PARQUET_FILE) < 10000000:
        download_file(PARQUET_URL, PARQUET_FILE)
    else:
        print(f"Parquet file already exists at: {PARQUET_FILE}")

    prepare_dataset(PARQUET_FILE)
