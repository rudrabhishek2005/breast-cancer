"""
evaluate.py
Phase 7 & Section 9: Comprehensive Model Evaluation, Comparison, and Visualization.

Evaluates Baseline CNN, ResNet50, and Vision Transformer on the held-out test split (400 images).
Calculates Accuracy, Precision, Recall, F1-score, Specificity, ROC-AUC, and inference latency.
Generates confusion matrices, ROC curves, metric comparison charts, and explainability figures.
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.dataset import create_dataloaders, get_transforms, NORM_MEAN, NORM_STD
from src.models.cnn import build_baseline_cnn
from src.models.resnet import build_resnet50
from src.models.vit import build_vit
from src.explainability import generate_explanation

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SAMPLES_DIR = os.path.join(BASE_DIR, "data", "samples")

os.makedirs(RESULTS_DIR, exist_ok=True)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def evaluate_model(model, test_loader, device):
    model.eval()
    y_true = []
    y_pred = []
    y_scores = []
    latencies = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            start_t = time.time()
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            batch_dur = (time.time() - start_t) / images.size(0)

            latencies.extend([batch_dur * 1000] * images.size(0))  # ms per sample
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.extend(probs[:, 1].cpu().numpy())  # Probability of Malignant (class 1)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)

    # Specificity = TN / (TN + FP)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    avg_latency = np.mean(latencies)

    fpr, tpr, _ = roc_curve(y_true, y_scores)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "specificity": float(spec),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "avg_latency_ms": float(avg_latency),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_scores": y_scores.tolist(),
    }


def plot_confusion_matrices(eval_results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    class_labels = ["Benign", "Malignant"]
    models = list(eval_results.keys())

    for idx, name in enumerate(models):
        ax = axes[idx]
        cm = np.array(eval_results[name]["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=class_labels, yticklabels=class_labels,
            ax=ax, annot_kws={"size": 14, "weight": "bold"}
        )
        ax.set_title(f"{name}\nAcc: {eval_results[name]['accuracy']*100:.1f}% | F1: {eval_results[name]['f1_score']:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontweight="semibold")
        ax.set_ylabel("True Label", fontweight="semibold")

    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices to: {cm_path}")


def plot_roc_curves(eval_results):
    plt.figure(figsize=(7, 6))
    colors = {"Baseline CNN": "#3B82F6", "ResNet-50": "#10B981", "Vision Transformer (ViT)": "#8B5CF6"}

    for name, res in eval_results.items():
        fpr = res["fpr"]
        tpr = res["tpr"]
        auc = res["roc_auc"]
        c = colors.get(name, "#000000")
        plt.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="semibold")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="semibold")
    plt.title("Receiver Operating Characteristic (ROC) Comparison", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":", alpha=0.6)

    roc_path = os.path.join(RESULTS_DIR, "roc_curves.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves to: {roc_path}")


def plot_metrics_bar_chart(df_metrics):
    plt.figure(figsize=(10, 5))
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    
    # Melt dataframe for seaborn barplot
    df_melted = df_metrics.melt(id_vars=["Model"], value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

    palette = ["#3B82F6", "#10B981", "#8B5CF6"]
    ax = sns.barplot(data=df_melted, x="Metric", y="Score", hue="Model", palette=palette)
    plt.title("Performance Comparison Across Architectures", fontsize=13, fontweight="bold")
    plt.ylim(0, 1.08)
    plt.ylabel("Metric Score", fontsize=11, fontweight="semibold")
    plt.xlabel("")
    plt.legend(title="Architecture", loc="lower right")
    plt.grid(axis="y", linestyle=":", alpha=0.6)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.2f}",
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=8, color='black',
                        xytext=(0, 2), textcoords='offset points')

    plt.tight_layout()
    chart_path = os.path.join(RESULTS_DIR, "metrics_bar_chart.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Saved metrics bar chart to: {chart_path}")


def generate_explainability_demonstrations(models_dict, device):
    """
    Generates explainability heatmaps (Grad-CAM and ViT Attention) for sample images.
    """
    print("\nGenerating sample Explainable AI visualizations...")
    _, eval_transform = get_transforms(image_size=224)
    
    # Pick a sample malignant and benign image
    sample_files = [
        ("Malignant Sample", os.path.join(SAMPLES_DIR, "sample_malignant_1.png")),
        ("Benign Sample", os.path.join(SAMPLES_DIR, "sample_benign_1.png"))
    ]

    for title, img_path in sample_files:
        if not os.path.exists(img_path):
            continue
        
        orig_pil = Image.open(img_path).convert("RGB").resize((224, 224))
        orig_np = np.array(orig_pil)
        input_tensor = eval_transform(orig_pil).unsqueeze(0).to(device)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(orig_np)
        axes[0].set_title(f"Input Histology\n({title})", fontweight="bold")
        axes[0].axis("off")

        model_types = [
            ("Baseline CNN", "cnn", axes[1]),
            ("ResNet-50", "resnet50", axes[2]),
            ("Vision Transformer", "vit", axes[3])
        ]

        for m_name, m_type, ax in model_types:
            m = models_dict[m_name]
            heatmap, overlay, method_str = generate_explanation(m, m_type, input_tensor, orig_np)
            ax.imshow(overlay)
            ax.set_title(f"{m_name}\n({method_str.split('(')[0].strip()})", fontsize=10, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        prefix = "malignant" if "Malignant" in title else "benign"
        save_path = os.path.join(RESULTS_DIR, f"explainability_{prefix}_comparison.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved explainability comparison to: {save_path}")


def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    _, _, test_loader, _, _, _ = create_dataloaders(DATA_DIR, batch_size=32, num_workers=2)

    # Load trained models
    cnn = build_baseline_cnn(num_classes=2).to(device)
    cnn.load_state_dict(torch.load(os.path.join(MODELS_DIR, "baseline_cnn.pth"), map_location=device))

    resnet = build_resnet50(num_classes=2, freeze_backbone=False).to(device)
    resnet.load_state_dict(torch.load(os.path.join(MODELS_DIR, "resnet50.pth"), map_location=device))

    vit = build_vit(num_classes=2, pretrained=False, freeze_blocks=0).to(device)
    vit.load_state_dict(torch.load(os.path.join(MODELS_DIR, "vit.pth"), map_location=device))

    models_dict = {
        "Baseline CNN": cnn,
        "ResNet-50": resnet,
        "Vision Transformer (ViT)": vit
    }

    eval_results = {}
    table_rows = []

    for name, model in models_dict.items():
        print(f"Evaluating {name}...")
        metrics = evaluate_model(model, test_loader, device)
        total_p, train_p = count_parameters(model)
        metrics["total_parameters"] = total_p
        metrics["trainable_parameters"] = train_p

        eval_results[name] = metrics
        table_rows.append({
            "Model": name,
            "Accuracy": round(metrics["accuracy"], 4),
            "Precision": round(metrics["precision"], 4),
            "Recall": round(metrics["recall"], 4),
            "Specificity": round(metrics["specificity"], 4),
            "F1-Score": round(metrics["f1_score"], 4),
            "ROC-AUC": round(metrics["roc_auc"], 4),
            "Latency (ms)": round(metrics["avg_latency_ms"], 2),
            "Total Params": f"{total_p:,}",
            "Trainable Params": f"{train_p:,}",
        })

    df_metrics = pd.DataFrame(table_rows)
    print("\n" + "="*50)
    print("FINAL MODEL COMPARISON TABLE (TEST SPLIT, 400 SAMPLES)")
    print("="*50)
    print(df_metrics.to_string(index=False))

    # Save comparison files
    df_metrics.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
    
    # Save detailed JSON metrics
    with open(os.path.join(RESULTS_DIR, "evaluation_details.json"), "w") as f:
        # Exclude big raw array entries from simple json
        simple_res = {
            m: {k: v for k, v in data.items() if k not in ["y_true", "y_pred", "y_scores", "fpr", "tpr"]}
            for m, data in eval_results.items()
        }
        json.dump(simple_res, f, indent=2)

    # Plot visual evaluations
    plot_confusion_matrices(eval_results)
    plot_roc_curves(eval_results)
    plot_metrics_bar_chart(df_metrics)

    # Generate explainability visualizations
    models_vis_dict = {
        "Baseline CNN": cnn,
        "ResNet-50": resnet,
        "Vision Transformer": vit
    }
    generate_explainability_demonstrations(models_vis_dict, device)

    print("\nAll evaluations and visualizations generated successfully in 'results/'!")


if __name__ == "__main__":
    run_evaluation()
