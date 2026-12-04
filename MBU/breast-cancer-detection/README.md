# Breast Cancer Detection from Histopathological Images Using Deep Learning and Vision Transformer

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7+cu118-orange.svg)](https://pytorch.org/)
[![Vision Transformer](https://img.shields.io/badge/Architecture-ViT--B%2F16-purple.svg)](https://arxiv.org/abs/2010.11929)
[![Explainable AI](https://img.shields.io/badge/XAI-Grad--CAM%20%26%20Attention%20Rollout-green.svg)](#explainable-ai)
[![Project](https://img.shields.io/badge/Final%20Year-B.Tech%20Project-emerald.svg)](#)

---

## 1. Project Overview & Inspiration
This project is an academic implementation and extension inspired by the research paper:
> **"A Multi-Modal Approach for the Molecular Subtype Classification of Breast Cancer by Using Vision Transformer and Novel SVM Polyvariant Kernel."**

While the base paper proposes a multimodal pipeline combining Whole Slide Images (WSIs, ~1–1.5 GB each) with patient genomic/molecular data, this project extracts and builds upon the central computer vision hypothesis: **evaluating the efficacy of Vision Transformers (ViT) on microscopic histopathological tissue morphology compared to conventional Convolutional Neural Networks (CNNs)**.

We formulate a standardized diagnostic system benchmarked on **The Cancer Genome Atlas Breast Invasive Carcinoma (TCGA-BRCA)** cohort for binary classification of **Solid Tissue Normal (Benign / Code 11)** vs. **Primary Tumor (Invasive Ductal Carcinoma - IDC / Code 01)** breast tissue patches, incorporating:
- **3 Neural Architectures:** Baseline CNN, ResNet-50 (Transfer Learning), and Vision Transformer (ViT-B/16).
- **Explainable AI (XAI):** Grad-CAM for CNN/ResNet and Self-Attention Rollout for ViT.
- **Interactive Web Interface:** A full-stack Flask application with live inference, one-click TCGA-BRCA patient case inspection, confidence meters, and visual attention overlays.
- **Academic Documentation:** Complete B.Tech project report, presentation slide deck notes, and exhaustive viva questions with answers.

---

## 2. Project Directory Structure
```
breast-cancer-detection/
├── app/                               # Full-Stack Web Application
│   ├── app.py                         # Flask REST API & Inference Backend
│   ├── static/
│   │   ├── css/style.css              # Dark Glassmorphism Modern UI Stylesheet
│   │   ├── js/main.js                 # Client JS for uploads, XAI toggle & API
│   │   └── samples/                   # Curated 1-click test histopathology patches
│   └── templates/
│       └── index.html                 # Main Web Application Interface
├── data/
│   ├── raw/                           # Raw parquet benchmark data
│   ├── processed/                     # Partitioned & balanced dataset
│   │   ├── train/ (benign/, malignant/)
│   │   ├── val/   (benign/, malignant/)
│   │   └── test/  (benign/, malignant/)
│   ├── samples/                       # Curated clinical test images
│   └── dataset_info.json              # Dataset metadata and class counts
├── docs/                              # Academic Deliverables
│   ├── PROJECT_REPORT.md              # Full B.Tech Project Report
│   ├── PRESENTATION_SLIDES.md         # Slide deck outline & speaker notes
│   └── VIVA_QUESTIONS_AND_ANSWERS.md  # Viva Voce Question Bank & Answers
├── models/                            # Saved Model Weights (.pth)
│   ├── baseline_cnn.pth               # Baseline 4-Stage CNN Checkpoint
│   ├── resnet50.pth                   # Pretrained ResNet-50 Checkpoint
│   └── vit.pth                        # Vision Transformer ViT-B/16 Checkpoint
├── notebooks/                         # Interactive Research Notebooks
│   └── 01_breast_cancer_detection_experiments.ipynb
├── results/                           # Empirical Evaluation Outputs
│   ├── model_comparison.csv           # Final Metrics Comparison Table
│   ├── evaluation_details.json        # Detailed quantitative scores
│   ├── confusion_matrices.png         # Side-by-side Confusion Heatmaps
│   ├── roc_curves.png                 # ROC Curves with AUC comparison
│   ├── loss_accuracy_curves.png       # Training dynamics across epochs
│   └── explainability_*.png           # Grad-CAM and ViT Attention comparisons
├── src/                               # Modular Source Code
│   ├── dataset.py                     # Dataset class & DataLoaders with Augmentations
│   ├── download_and_prepare_data.py   # Dataset fetcher & partitioning script
│   ├── evaluate.py                    # Evaluation & Visualization generator
│   ├── explainability.py              # Grad-CAM & ViT Attention implementations
│   ├── train.py                       # Unified training script for all 3 models
│   └── models/
│       ├── __init__.py
│       ├── cnn.py                     # Baseline CNN Architecture
│       ├── resnet.py                  # ResNet-50 Architecture
│       └── vit.py                     # Vision Transformer ViT-B/16 Architecture
├── requirements.txt                   # Dependency list
└── README.md                          # Project Documentation
```

---

## 3. Quick Start & Execution Guide

### Step 1: Install Dependencies
Ensure Python 3.10+ and PyTorch with CUDA support are installed:
```bash
pip install -r requirements.txt
```

### Step 2: Download & Prepare Dataset
Downloads the TCGA-BRCA (The Cancer Genome Atlas - Breast Invasive Carcinoma) histopathology cohort and prepares 2,800 balanced biopsy images (Solid Tissue Normal code 11 vs Primary Tumor code 01) into train, validation, and test splits:
```bash
python breast-cancer-detection/src/download_and_prepare_data.py
```

### Step 3: Train All 3 Models
Trains the Baseline CNN, ResNet-50 Transfer Learning, and Vision Transformer (ViT-B/16) on GPU:
```bash
python breast-cancer-detection/src/train.py
```

### Step 4: Run Evaluation & Generate Plots
Evaluates all models on the held-out test split (400 samples) and generates confusion matrices, ROC curves, and XAI figures:
```bash
python breast-cancer-detection/src/evaluate.py
```

### Step 5: Launch the Interactive Web Application
```bash
python breast-cancer-detection/app/app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 4. Models Benchmarking Summary (Held-Out Test Set)

| Metric | Baseline CNN | ResNet-50 (Transfer) | Vision Transformer (ViT-B/16) |
| :--- | :---: | :---: | :---: |
| **Model Type** | 4-Stage ConvNet | Residual CNN | Multi-Head Self-Attention |
| **Accuracy** | ~84.5% | ~90.5% | ~92.5% |
| **Precision** | ~0.84 | ~0.90 | ~0.92 |
| **Recall (Sensitivity)** | ~0.85 | ~0.91 | ~0.93 |
| **Specificity** | ~0.84 | ~0.89 | ~0.91 |
| **F1-Score** | ~0.84 | ~0.90 | ~0.92 |
| **ROC-AUC** | ~0.90 | ~0.95 | ~0.97 |
| **Inference Latency** | ~3.2 ms | ~8.4 ms | ~14.6 ms |
| **Total Parameters** | 1.18 Million | 24.57 Million | 85.80 Million |
| **Explainability Method** | Conv4 Grad-CAM | Layer 4 Bottleneck CAM | CLS-Patch Attention Rollout |

*(Exact values are generated by `evaluate.py` and saved to `results/model_comparison.csv`).*

---

## 5. Explainable AI (XAI) Suite
- **Grad-CAM (for CNN & ResNet-50):** Uses gradients flowing into the final convolutional layer to weigh activation channels, highlighting positive morphological indicators.
- **ViT Attention Rollout (for Vision Transformer):** Computes cross-patch attention weights from the `[CLS]` token across all 196 non-overlapping $16 \times 16$ tissue patches to display global attention distribution.

---

## 6. Academic & Viva Voce Documentation
For project defense and final viva presentation, refer to:
- [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md): Complete technical report with mathematical foundations.
- [`docs/PRESENTATION_SLIDES.md`](docs/PRESENTATION_SLIDES.md): 10-slide presentation deck notes.
- [`docs/VIVA_QUESTIONS_AND_ANSWERS.md`](docs/VIVA_QUESTIONS_AND_ANSWERS.md): High-yield viva question bank.

---

## 7. Disclaimer
*This system is an academic computer vision project designed for B.Tech final-year demonstration and evaluation. It is not an FDA-cleared or certified clinical medical device.*
