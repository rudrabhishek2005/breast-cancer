"""
dataset.py
Phase 2 & Phase 3: Data Preprocessing and Augmentation Pipeline.

Provides PyTorch Dataset and DataLoader generators with medically appropriate
histopathology augmentations (flips, slight rotations, color jitter for stain variations)
and standardization (resize to 224x224, ImageNet normalization).
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Standard ImageNet normalization for transfer learning & ViT
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size=224):
    """
    Returns train and eval transforms.
    Train includes conservative, medically appropriate histopathology augmentations.
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    return train_transform, eval_transform


class HistopathologyDataset(Dataset):
    """
    Dataset class for Breast Cancer Histopathology image patches.
    Directory structure expected:
      root_dir/
        benign/*.png
        malignant/*.png
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {"benign": 0, "malignant": 1}
        self.idx_to_class = {0: "Benign", 1: "Malignant"}

        for cls_name, cls_idx in self.class_to_idx.items():
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.exists(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, fname), cls_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def create_dataloaders(data_dir, batch_size=32, num_workers=2, image_size=224):
    """
    Creates train, val, and test DataLoaders.
    """
    train_transform, eval_transform = get_transforms(image_size=image_size)

    train_path = os.path.join(data_dir, "train")
    val_path = os.path.join(data_dir, "val")
    test_path = os.path.join(data_dir, "test")

    train_ds = HistopathologyDataset(train_path, transform=train_transform)
    val_ds = HistopathologyDataset(val_path, transform=eval_transform)
    test_ds = HistopathologyDataset(test_path, transform=eval_transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
