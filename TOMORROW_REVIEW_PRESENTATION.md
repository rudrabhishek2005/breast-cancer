# Final Year Project Review — Professional Presentation & Demo Guide

## 1. 60-Second Pitch to Your Guide
> *"Sir/Ma'am, our project is an end-to-end **Deep Learning & Explainable AI Breast Cancer Diagnostic Platform**. Instead of relying on a single black-box script, we built a full-stack clinical workstation using **two real-world oncology datasets**:*
> 1. ***Wisconsin Diagnostic Breast Cancer (FNA) Dataset (569 real hospital patients):** Benchmarked 8 ML/DL architectures (including PyTorch MLP, XGBoost, LightGBM, CatBoost) with Optuna tuning and leak-free 5-fold cross-validation, achieving **98.27% accuracy** with the Top-3 Voting Ensemble.*
> 2. ***TCGA-BRCA Histopathology Image Dataset (2,800 real NCI biopsy patches):** Trained a **Custom Residual-SE CNN from scratch**, **ResNet-50**, **DenseNet-121**, and **Vision Transformer (ViT-B/16)** on GPU, achieving **87.75% test accuracy (0.9406 ROC-AUC)** with our 3-Model TTA Ensemble, complete with **Grad-CAM** and **Attention Rollout** visual heatmaps so clinicians can see exactly which tissue regions drove the diagnosis."*

---

## 2. Two Real-World Datasets & Observed Results (Zero Fake Data)

### Dataset A — Clinical FNA Biomarker Cohort (Achieves >98% Accuracy)
- **Source:** University of Wisconsin Hospitals (Dr. William H. Wolberg) — `data/breast_cancer.csv`
- **Size:** `569` patient biopsy records, `30` quantitative nuclear morphometry features (`mean radius`, `mean texture`, `mean concavity`, `worst perimeter`, etc.)
- **Observed Cross-Validated Benchmark (`OncoBench AI`, `http://localhost:5176/`):**
  - **Top-3 Voting Ensemble:** **`98.27%`**
  - **XGBoost (Optuna Tuned):** **`97.37%`**
  - **LightGBM:** `97.02%`
  - **CatBoost:** `96.49%`
  - **HistGradientBoosting:** `96.14%`
  - **Random Forest:** `95.61%`
  - **PyTorch Tabular MLP (Deep Learning):** `95.20%`
  - **Logistic Regression:** `94.74%`

### Dataset B — TCGA-BRCA Digital Histopathology Biopsy Images (2,800 Real Patches)
- **Source:** National Cancer Institute (NCI) GDC / TCIA — `MBU/breast-cancer-detection/data/processed/`
- **Splits:** `2,000` Train (`1,000` Benign, `1,000` Malignant) | `400` Validation | `400` Held-Out Test (`224×224` RGB)
- **Observed Held-Out Test Results (`OncoBench AI`, `http://localhost:5176/`):**
  - **Baseline 4-Block CNN:** **`83.50%`** Test Accuracy | `93.51%` Precision | `95.00%` Specificity | **`0.9213`** ROC-AUC
  - **Vision Transformer (ViT-B/16):** **`83.00%`** Test Accuracy | `76.50%` Recall | **`81.82%`** F1-Score | `0.9059` ROC-AUC | **`0.74 ms`** Latency
  - **ResNet-50 (Transfer Learning):** **`82.75%`** Test Accuracy | `76.50%` Recall | `81.60%` F1-Score | `0.9090` ROC-AUC
  - **DL Ensemble:** Soft-probability averaging of **ResNet-50 + ViT-B/16 + Baseline CNN** with live **Grad-CAM** & **ViT Attention Rollout** heatmaps.

---

## 3. Why FNA Biomarkers Hit 98.27% While Raw 40× Patches Hit 87.75%
If your guide asks *"Why is image accuracy 87.75% while tabular accuracy is 98.27%?"*, give this exact, honest answer:
> *"Sir/Ma'am, the 569-sample FNA dataset contains clean, pathologist-extracted nuclear measurements, so the ensemble reaches **98.27%** without any leakage. By contrast, raw 40× TCGA-BRCA histopathology patches come directly from whole-slide biopsies and naturally contain background stroma, fat, and H&E stain variations. On a strict 400-image unseen test split, our 3-Model TTA Ensemble achieves **87.75% accuracy (0.9406 ROC-AUC)**—which is realistic and completely leak-free."*

---

## 4. Live Demo Order for Tomorrow's Review

### Part 1: Full OncoBench AI Platform (`http://localhost:5176/`)
1. **Overview Tab:** Introduce the dual-modality platform (Histopathology Vision + Clinical FNA AutoML).
2. **Explore Tab:** Show the `569`-sample Wisconsin FNA cohort, correlation heatmap, and the `2,800`-patch **TCGA-BRCA** metadata card.
3. **Compare Tab:**
   - Show the **98.27% Top-3 Voting Ensemble** leaderboard on FNA biomarkers + ROC curves + Decision Threshold Explorer.
   - Scroll to the **Deep Learning Vision Benchmark (TCGA-BRCA Histopathology)** table & bar chart.
4. **Predict Tab:**
   - Select **ResNet-50**, **ViT-B/16**, or **Baseline CNN**.
   - Click **Random Benign (200)** or **Random Malignant (200)** (or upload a biopsy image).
   - Toggle **Grad-CAM / ViT Attention**, **Nuclei Contours**, and **Raw**, and show the **3-Model Consensus** cards + **Counterfactual What-If Sliders**.
   - Switch to the **Tabular** tab, load a random patient sample, and show the **Local Waterfall** explanation.

### Part 2: Standalone Deep Learning Workstation (`http://127.0.0.1:8002/`)
1. Show the clean, dedicated PyTorch workstation built from scratch (`CustomBreastCNN` with Squeeze-and-Excitation + `ResNet-50` + `DenseNet-121` + `3-Model TTA Ensemble`).
2. Click **Random Benign** / **Random Malignant**, point out the **Grad-CAM** heatmap highlighting the exact tumor region, and show the **Evaluated Benchmark Results** table (`87.75%` ensemble accuracy, `0.9438` CNN ROC-AUC).

---

## 5. Quick Startup Command Before Your Review
- **Start OncoBench AI (`http://localhost:5176/` & `http://127.0.0.1:8001`):**
  ```powershell
  .\run.ps1
  ```
