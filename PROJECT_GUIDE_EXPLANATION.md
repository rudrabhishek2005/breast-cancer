# OncoBench AI — Project Explanation & Guide Presentation Document

## 1. Project Overview
**OncoBench AI** is an end-to-end **Breast Cancer Diagnostic & AutoML Benchmarking Platform** built for clinical oncology decision support and machine learning evaluation.

It combines two complementary diagnostic workflows in one unified web workstation:
1. **Histopathology Biopsy Image Analysis (Computer Vision + ML):** Accepts a digitized biopsy/FNA image, segments cell nuclei using OpenCV, extracts quantitative nuclear morphometry (radius, concavity, compactness, texture, cellularity), classifies **Malignant vs. Benign**, and generates a structured clinical pathology report with visual nuclear segmentation overlays and interactive counterfactual ("what-if") simulation.
2. **Tabular AutoML & Model Benchmarking:** Automatically preprocesses clinical FNA datasets (starting with the 569-sample Wisconsin Diagnostic Breast Cancer cohort, plus custom uploaded CSVs), tunes 8 ML/DL architectures using **Optuna Bayesian TPE optimization** with leak-free Stratified K-Fold cross-validation, and compares them on Accuracy, F1, ROC-AUC, Calibration, Statistical Significance, and Local/Global Explainability.

---

## 2. Problem Statement & Motivation
- **Clinical Challenge:** Manual microscopic evaluation of breast tissue biopsies is time-consuming and subject to inter-observer variability.
- **ML Challenge:** Many academic ML projects only train a single static notebook model without leak-free preprocessing, hyperparameter tuning, explainability, or an interactive clinical UI.
- **Solution:** OncoBench AI provides a full-stack diagnostic platform where clinicians and researchers can explore cohorts, train and tune multiple models live, inspect why a model made a prediction (explainability), and test both biopsy images and tabular biomarker vectors in real time.

---

## 3. System Architecture & Tech Stack

### Frontend (`frontend/`)
- **Framework:** React 18 + Vite 6
- **Styling:** TailwindCSS (Clinical Green & Dark Slate theme)
- **Visualization:** Recharts (ROC curves, optimization history, parameter importance, waterfall plots, radar charts, correlation heatmaps)
- **Key Pages:**
  - `LandingPage.jsx` — Executive overview & quick navigation
  - `DatasetExplorer.jsx` — Automatic EDA, feature statistics, correlation matrix, data drift analysis, and custom CSV upload
  - `TrainingPage.jsx` — Live AutoML training launcher with Optuna trial count & model selection
  - `ComparisonDashboard.jsx` — Multi-model leaderboard, statistical significance matrix, ROC curves, and threshold explorer
  - `ModelDetailPage.jsx` — Per-model deep dive, hyperparameters, Optuna history, and Python code/model export
  - `PredictPage.jsx` — Biopsy Image Analyzer + Tabular Biomarker Predictor + Counterfactual What-If Simulator
  - `MethodologyPage.jsx` — Mathematical & clinical methodology reference
  - `ExportReportPage.jsx` — Printable/exportable benchmark summary report

### Backend (`backend/`)
- **API Framework:** FastAPI + Uvicorn (`http://127.0.0.1:8001`)
- **Database:** SQLite (`hyperbench.db`) via SQLAlchemy ORM (`datasets`, `experiments`, `model_runs`, `optuna_trials`)
- **ML & Optimization Stack:**
  - Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `VotingClassifier`)
  - Gradient Boosting (`XGBoost`, `LightGBM`, `CatBoost`)
  - Deep Learning (`PyTorch` Tabular MLP)
  - Hyperparameter Tuning (`Optuna` TPE Sampler)
  - Computer Vision (`OpenCV` + `PIL` + `NumPy` in `backend/app/ml/image_analyzer.py`)

```
┌───────────────────────────┐        HTTP /api/*         ┌──────────────────────────────┐
│   React + Vite Frontend   │ ─────────────────────────► │     FastAPI Backend          │
│   http://localhost:5176   │ ◄───────────────────────── │     http://127.0.0.1:8001    │
└───────────────────────────┘        JSON / PNG b64      └──────────────┬───────────────┘
                                                                        │
                        ┌───────────────────────────────────────────────┼───────────────────────────────────┐
                        ▼                                               ▼                                   ▼
         ┌─────────────────────────────┐                 ┌──────────────────────────────┐    ┌──────────────────────────────┐
         │   SQLite (hyperbench.db)    │                 │   AutoML Engine (Optuna +    │    │   BiopsyImageAnalyzer        │
         │   Datasets, Experiments,    │                 │   CV + 8 ML/DL Models +      │    │   OpenCV Nuclear Segmentation│
         │   Runs, Optuna Trials       │                 │   SHAP / Drift / Stat Tests) │    │   -> 30 Morphometry Features │
         └─────────────────────────────┘                 └──────────────────────────────┘    └──────────────────────────────┘
```

---

## 4. How Biopsy Image Prediction Works (`BiopsyImageAnalyzer`)
When a user uploads a biopsy image or selects one of the 6 clinical reference slides on the **Predict** page (`POST /api/predict/image`):

1. **Image Preprocessing & Optical Density:** Converts the image to RGB, resizes large slides cleanly (`max_dim <= 800`), and computes green-channel Hematoxylin nuclear absorption (`255 - G`).
2. **Nuclear Segmentation (OpenCV):** Applies Gaussian blur, Otsu adaptive thresholding, and morphological opening (`cv2.morphologyEx`) to isolate cell nuclei contours (`valid_contours`).
3. **Cytometric Feature Extraction:** For each detected nucleus, computes:
   - **Concavity** (convex hull area vs. contour area — captures nuclear membrane notchings)
   - **Compactness** (perimeter² / 4π·area — captures irregular pleomorphic shapes)
   - **Radius, Texture, & Tissue Cellularity %**
4. **Wisconsin 30-Feature Mapping:** Maps the extracted physical cytometrics into the 30 standardized Wisconsin Diagnostic Breast Cancer features (`mean radius`, `mean texture`, `mean concavity`, `worst perimeter`, etc.).
5. **Model Inference:** Feeds the 30-feature vector into the trained Breast Cancer `XGBoost` / `Voting Ensemble` model (strictly validated so only `breast_cancer` models are accepted).
6. **Clinical Report & Visual Overlay:** Returns:
   - Predicted class (**Malignant** vs. **Benign**) & calibrated probabilities
   - Annotated biopsy image with detected nuclear contours and targeting reticle
   - BI-RADS category, Nottingham histologic grade estimate, and detailed pathology narrative
   - Interactive **Counterfactual Simulator** sliders to see how changes in `mean radius`, `mean concavity`, or `mean texture` shift malignancy probability in real time.

---

## 5. AutoML Training & Leak-Free Validation Pipeline
1. **Leak-Free Preprocessing (`backend/app/ml/preprocessor.py`):** Numeric median imputation + `StandardScaler`, and categorical mode imputation + `OneHotEncoder`, fitted strictly inside the training/CV pipeline so test folds never leak into scaling or imputation statistics.
2. **Stratified K-Fold Cross-Validation:** Preserves the Malignant/Benign class ratio across every fold.
3. **Bayesian Hyperparameter Tuning (`backend/app/ml/tuner.py`):** Uses Optuna's Tree-structured Parzen Estimator (TPE) to search each model's hyperparameter space efficiently.
4. **Top-3 Voting Ensemble (`backend/app/ml/ensemble.py`):** Combines the top 3 performing tuned models into a soft-voting ensemble.
5. **Model Persistence & Export:** Saves trained bundles (`preprocessor` + `model`) as `.joblib` files in `models/`, and allows downloading both the `.joblib` artifact and ready-to-run Python inference code.

---

## 6. Step-by-Step Live Demo Script for Your Guide
Follow this order when presenting to your project guide:

1. **Overview (`#landing`):**
   - Show the platform title (**OncoBench AI**), active cohort (**Breast Cancer (Biopsy & Histology)**), and key capabilities.
2. **Explore (`#eda`):**
   - Point out the 569-sample, 32-column Wisconsin FNA cohort, missing-value check, feature summary statistics, correlation heatmap, and the option to upload a custom biopsy CSV.
3. **Train (`#training`):**
   - Show how you can select models (XGBoost, LightGBM, CatBoost, Random Forest, PyTorch MLP, etc.), configure Optuna trials and CV folds, and launch live training.
4. **Compare (`#comparison`):**
   - Open the leaderboard for the Breast Cancer experiment to show side-by-side Accuracy, F1, ROC-AUC, training latency, ROC curves, confusion matrices, and the interactive Decision Threshold Explorer.
5. **Predict (`#predict`):**
   - **Biopsy Image Tab:** Click a Malignant reference slide (e.g., *Case M-1: Infiltrating Carcinoma*) → show the segmented nuclei overlay, Malignant probability, BI-RADS / Nottingham report, and test a Benign slide (*Case B-1: Quiescent Fibroadenoma*) to demonstrate dynamic, image-driven predictions.
   - **Counterfactual Simulator:** Drag the `mean radius` or `mean concavity` slider to demonstrate explainability.
   - **Tabular Vector Tab:** Load a random patient sample and run real-time feature inference with local attribution waterfall chart.
6. **Methodology (`#methodology`) & Export (`#report`):**
   - Show the documented mathematical methodology and the exportable summary report.

---

## 7. Common Guide / Viva Questions & Answers

**Q1: Why did you include 8 different models instead of just one?**
> No single algorithm is optimal across all feature distributions and clinical datasets. Benchmarking linear models, tree ensembles (RF, XGBoost, LightGBM, CatBoost), and neural networks (PyTorch MLP) under identical Stratified K-Fold splits and Optuna tuning lets us objectively select the highest-performing, best-calibrated model and combine the top 3 into a Voting Ensemble.

**Q2: How do you prevent data leakage during preprocessing and tuning?**
> All imputation, scaling, and encoding live inside `TabularPreprocessor` and are fitted only on training folds during cross-validation, never on the held-out test set.

**Q3: How does the Biopsy Image Analyzer work without a CNN?**
> It uses OpenCV computer-vision segmentation (Hematoxylin optical density, Otsu thresholding, morphological filtering, and contour geometry) to extract physical nuclear morphometry (radius, concavity, compactness, cellularity), maps those measurements to the 30 Wisconsin Diagnostic biomarkers, and classifies them with the trained tabular ML model—making every prediction interpretable in terms of clinical nuclear features.

**Q4: How do you explain individual predictions to a clinician?**
> For tabular predictions, we compute local perturbation-based feature attributions (waterfall plot) showing which biomarkers pushed the prediction toward Malignant or Benign. For biopsy images, we render the segmented nuclear contour overlay, report the exact extracted cytometric measurements, and provide a real-time counterfactual simulator.

**Q5: How is the application deployed or run locally?**
> The FastAPI backend serves REST endpoints on port `8001` backed by SQLite (`hyperbench.db`) and `.joblib` model artifacts, while the React + Vite frontend runs on port `5176` (proxying `/api` to `8001`). Both can be started with a single command (`.\setup_and_run.ps1` or `.\run.ps1`).
