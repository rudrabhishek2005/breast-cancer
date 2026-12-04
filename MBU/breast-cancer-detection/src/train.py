"""
train.py
Phases 4, 5, 6: Model Training Pipeline for CNN, ResNet50, and Vision Transformer.

Trains all 3 architectures on breast cancer histopathology images with validation tracking,
best checkpoint saving, learning rate scheduling, and metric logging.
"""

import os
import sys
import json
import time
import copy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add parent directory to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.dataset import create_dataloaders
from src.models.cnn import build_baseline_cnn
from src.models.resnet import build_resnet50
from src.models.vit import build_vit

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_single_model(model, model_name, train_loader, val_loader, device, epochs=5, lr=1e-3, weight_decay=1e-4):
    print(f"\n{'='*20} Training {model_name} on {device} ({epochs} epochs) {'='*20}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    if "ViT" in model_name:
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-2)
    elif "ResNet" in model_name:
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "epoch_times": []
    }

    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total

        # Validation phase
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss_sum += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total
        epoch_dur = time.time() - epoch_start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_times"].append(epoch_dur)

        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_dur:.1f}s] - Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    total_time = time.time() - total_start
    print(f"--> {model_name} Completed in {total_time:.1f}s. Best Val Acc: {best_val_acc*100:.2f}%")

    # Load best weights
    model.load_state_dict(best_weights)
    return model, history, total_time


def plot_training_curves(all_histories):
    """Generates comparative Loss and Accuracy curves across all models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"Baseline CNN": "#3B82F6", "ResNet-50": "#10B981", "Vision Transformer (ViT)": "#8B5CF6"}

    # Accuracy Plot
    ax1 = axes[0]
    for model_name, hist in all_histories.items():
        c = colors.get(model_name, "#000000")
        epochs = range(1, len(hist["train_acc"]) + 1)
        ax1.plot(epochs, hist["train_acc"], label=f"{model_name} (Train)", linestyle="--", color=c, alpha=0.6)
        ax1.plot(epochs, hist["val_acc"], label=f"{model_name} (Val)", linestyle="-", color=c, linewidth=2)
    ax1.set_title("Training and Validation Accuracy", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Loss Plot
    ax2 = axes[1]
    for model_name, hist in all_histories.items():
        c = colors.get(model_name, "#000000")
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax2.plot(epochs, hist["train_loss"], label=f"{model_name} (Train)", linestyle="--", color=c, alpha=0.6)
        ax2.plot(epochs, hist["val_loss"], label=f"{model_name} (Val)", linestyle="-", color=c, linewidth=2)
    ax2.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross Entropy Loss")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "loss_accuracy_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved training curves plot to: {plot_path}")


def run_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for training: {device}")
    if torch.cuda.is_available():
        print(f"GPU device name: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader, _, _, _ = create_dataloaders(DATA_DIR, batch_size=32, num_workers=2)

    all_histories = {}
    training_summary = {}

    # 1. Baseline CNN
    cnn_model = build_baseline_cnn(num_classes=2)
    cnn_model, cnn_hist, cnn_time = train_single_model(
        cnn_model, "Baseline CNN", train_loader, val_loader, device, epochs=5, lr=1e-3
    )
    cnn_save_path = os.path.join(MODELS_DIR, "baseline_cnn.pth")
    torch.save(cnn_model.state_dict(), cnn_save_path)
    all_histories["Baseline CNN"] = cnn_hist
    training_summary["Baseline CNN"] = {"training_time_sec": cnn_time, "checkpoint": cnn_save_path}

    # 2. ResNet50 Transfer Learning
    resnet_model = build_resnet50(num_classes=2, freeze_backbone=True)
    resnet_model, resnet_hist, resnet_time = train_single_model(
        resnet_model, "ResNet-50", train_loader, val_loader, device, epochs=5, lr=3e-4
    )
    resnet_save_path = os.path.join(MODELS_DIR, "resnet50.pth")
    torch.save(resnet_model.state_dict(), resnet_save_path)
    all_histories["ResNet-50"] = resnet_hist
    training_summary["ResNet-50"] = {"training_time_sec": resnet_time, "checkpoint": resnet_save_path}

    # 3. Vision Transformer (ViT-B/16)
    vit_model = build_vit(num_classes=2, pretrained=True, freeze_blocks=8)
    vit_model, vit_hist, vit_time = train_single_model(
        vit_model, "Vision Transformer (ViT)", train_loader, val_loader, device, epochs=5, lr=1e-4
    )
    vit_save_path = os.path.join(MODELS_DIR, "vit.pth")
    torch.save(vit_model.state_dict(), vit_save_path)
    all_histories["Vision Transformer (ViT)"] = vit_hist
    training_summary["Vision Transformer (ViT)"] = {"training_time_sec": vit_time, "checkpoint": vit_save_path}

    # Save histories
    hist_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(all_histories, f, indent=2)

    sum_path = os.path.join(RESULTS_DIR, "training_summary.json")
    with open(sum_path, "w") as f:
        json.dump(training_summary, f, indent=2)

    # Plot curves
    plot_training_curves(all_histories)
    print("\nTraining completed successfully for all 3 models!")


if __name__ == "__main__":
    run_training()
