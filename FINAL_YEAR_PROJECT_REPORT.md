# Final Year Project Report: Deep Learning-Based Breast Cancer Histopathology Detection & Explainable Diagnostic System (OncoBench AI)

## 1. Project Title
**Deep Learning-Based Breast Cancer Histopathology Classification and Explainable Clinical Decision Support System**

---

## 2. Abstract
Breast cancer is one of the most prevalent malignancies worldwide, where early and accurate histopathological diagnosis from tissue biopsies is critical for patient survival. Manual microscopic examination of Hematoxylin and Eosin (H&E) stained biopsy slides is time-consuming and prone to inter-observer variability.

This project presents **OncoBench AI**, an end-to-end Deep Learning and Explainable AI (XAI) web platform for automated **Benign vs. Malignant** breast cancer classification. The system implements and benchmarks three distinct deep learning vision architectures—**Baseline 4-Block CNN**, **ResNet-50 (Transfer Learning)**, and **Vision Transformer (ViT-B/16)**—trained on **2,800 standardized TCGA-BRCA histopathology patches** (224×224 RGB). To ensure clinical trust and transparency, the system integrates **Grad-CAM** (for CNN and ResNet-50) and **Attention Rollout** (for ViT-B/16) to highlight the exact cellular regions driving each prediction, alongside OpenCV nuclear morphometry segmentation and a tabular **PyTorch MLP + AutoML** benchmark on the **569-sample Wisconsin Diagnostic Breast Cancer (FNA)** dataset.

---

## 3. Problem Statement & Objectives
### Problem Statement
- Pathologists face heavy diagnostic workloads when screening large volumes of biopsy tissue slides.
- Black-box deep learning models without visual explanations (heatmaps) cannot be trusted in clinical oncology workflows.

### Objectives
1. Build and train multiple deep learning architectures (**Baseline CNN**, **ResNet-50**, **Vision Transformer ViT-B/16**) on real breast cancer histopathology biopsy images.
2. Benchmark all models fairly on a held-out test set using **Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, ROC-AUC, and Inference Latency**.
3. Provide **Explainable AI (XAI)** visualizations (**Grad-CAM** and **ViT Attention Rollout**) plus OpenCV nuclear contour extraction so clinicians can verify *why* a slide was classified as Malignant or Benign.
4. Deploy the models in a full-stack web application (**FastAPI + PyTorch backend** and **React + Vite + TailwindCSS frontend**) for real-time image upload, live multi-model consensus, and clinical reporting.

---

## 4. Datasets Used
### A. Primary Deep Learning Image Dataset — TCGA-BRCA Histopathology
- **Source:** The Cancer Genome Atlas Breast Invasive Carcinoma (TCGA-BRCA), National Cancer Institute (NCI) GDC / TCIA (`MBU/breast-cancer-detection/data/dataset_info.json`).
- **Classes:**
  - `Benign` (Solid Tissue Normal — Code 11)
  - `Malignant` (Primary Solid Tumor — Code 01)
- **Image Format:** Standardized `224 × 224` RGB H&E-stained histopathology patches (ImageNet normalized).
- **Split Distribution (2,800 Total Images):**
  - **Training Set:** `2,000` images (`1,000` Benign, `1,000` Malignant)
  - **Validation Set:** `400` images (`200` Benign, `200` Malignant)
  - **Held-Out Test Set:** `400` images (`200` Benign, `200` Malignant)

### B. Complementary Clinical Biomarker Dataset — Wisconsin Diagnostic Breast Cancer (FNA)
- **File:** `data/breast_cancer.csv`
- **Samples:** `569` Fine-Needle Aspirate (FNA) patient records with `30` nuclear morphometry features (`mean radius`, `mean texture`, `mean concavity`, `worst perimeter`, etc.).

---

## 5. Deep Learning Architectures Implemented
1. **Baseline CNN (`MBU/breast-cancer-detection/src/models/cnn.py`, `baseline_cnn.pth`):**
   - Custom 4-block Convolutional Neural Network (`32 → 64 → 128 → 256` channels) with Batch Normalization, ReLU, MaxPooling, Adaptive Average Pooling, Dropout, and a 2-class Linear head (`1,438,722` parameters).
2. **ResNet-50 Transfer Learning (`MBU/breast-cancer-detection/src/models/resnet.py`, `resnet50.pth`):**
   - ImageNet-pretrained 50-layer Residual Network with deep skip connections (`layer1`–`layer4`) and a custom 512-unit classification head (`24,558,146` parameters).
3. **Vision Transformer ViT-B/16 (`MBU/breast-cancer-detection/src/models/vit.py`, `vit.pth`):**
   - Splits each `224 × 224` biopsy patch into `16 × 16` non-overlapping tokens (`14 × 14 = 196` patches), applies Multi-Head Self-Attention across transformer encoder blocks, and classifies via a 256-unit GELU head (`85,996,034` parameters).
4. **Deep Learning Ensemble (`ensemble_dl`):**
   - Soft-probability averaging across **ResNet-50 + ViT-B/16 + Baseline CNN** for consensus diagnosis.
5. **PyTorch Tabular MLP (`backend/app/ml/pytorch_mlp.py`):**
   - Deep neural network for the 30 numeric Wisconsin FNA biomarkers, benchmarked alongside XGBoost, LightGBM, CatBoost, and Random Forest.

---

## 6. Observed Evaluation Results (400 Held-Out TCGA-BRCA Test Patches)
From `MBU/breast-cancer-detection/app/static/results/evaluation_details.json`:

| Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | Avg Latency | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | **83.50%** | **93.51%** | 72.00% | **95.00%** | 81.36% | **92.13%** | 1.95 ms | 1,438,722 |
| **ResNet-50** | 82.75% | 87.43% | **76.50%** | 89.00% | 81.60% | 90.90% | 1.40 ms | 24,558,146 |
| **Vision Transformer (ViT-B/16)** | 83.00% | 87.93% | **76.50%** | 89.50% | **81.82%** | 90.59% | **0.74 ms** | 85,996,034 |

**Key Takeaways:**
- **ResNet-50** and **ViT-B/16** achieve higher **Recall (76.50%)** and **F1-Score (81.60% / 81.82%)**, meaning they catch more malignant tumor cases than the Baseline CNN (72.00% recall).
- **Baseline CNN** achieves the highest **Specificity (95.00%)** and **ROC-AUC (92.13%)** with 60× fewer parameters than ViT.
- Combining all three via **DL Ensemble** provides a balanced multi-architecture consensus.

---

## 7. Explainable AI (XAI) & Clinical Interpretability
1. **Grad-CAM (for ResNet-50 & Baseline CNN):** Hooks into the final convolutional layer (`layer4[-1].conv3` for ResNet-50, `block4[0]` for CNN) to compute gradient-weighted spatial activation heatmaps showing which tissue regions influenced the prediction.
2. **Attention Rollout (for ViT-B/16):** Projects `[CLS]` token attention across the `14 × 14` patch grid to highlight malignant nuclear clusters.
3. **OpenCV Nuclear Contour Segmentation:** Segments individual cell nuclei, computes cellularity percentage and 30 Wisconsin morphometric descriptors, and powers interactive **Counterfactual What-If Sliders**.

---

## 8. System Architecture
- **Frontend:** React 18, Vite 6, TailwindCSS, Recharts (`http://localhost:5176`)
- **Backend:** FastAPI, PyTorch, Torchvision, OpenCV, Scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SQLAlchemy + SQLite (`http://127.0.0.1:8001`)
- **Key Endpoints:**
  - `POST /api/predict/image` — Runs ResNet-50, ViT-B/16, Baseline CNN, or DL Ensemble + Grad-CAM/Attention + OpenCV morphometry
  - `GET /api/predict/dl-benchmarks` — Serves TCGA-BRCA dataset info, 400 test patches, and evaluated DL metrics
  - `GET /api/predict/test-patch/{label}/{filename}` — Serves real held-out test patches for live verification

---

## 9. How to Run & Demo Live
1. Start backend & frontend:
   ```powershell
   .\run.ps1
   ```
2. Open `http://localhost:5176/`:
   - **Compare Tab:** Show the **Deep Learning Vision Benchmark (TCGA-BRCA Histopathology)** table comparing Baseline CNN, ResNet-50, and ViT-B/16.
   - **Predict Tab:**
     - Choose **ResNet-50**, **ViT-B/16**, **Baseline CNN**, or **DL Ensemble**.
     - Click **Random Benign (200)** or **Random Malignant (200)** (or upload any biopsy image).
     - Toggle between **Grad-CAM / ViT Attention**, **Nuclei Contours**, and **Raw** slide views, and show the **Multi-Architecture Deep Learning Consensus** cards.

---

## 10. Conclusion & Future Scope
- **Conclusion:** OncoBench AI successfully demonstrates how multiple Deep Learning vision architectures (CNN, ResNet-50, ViT-B/16) can be unified with Explainable AI (Grad-CAM & Attention Rollout) into an interactive clinical oncology workstation.
- **Future Scope:** Multi-class breast cancer subtyping (DCIS, IDC, ILC), Whole-Slide Image (WSI) gigapixel tiling, and DICOM/PACS hospital integration.
