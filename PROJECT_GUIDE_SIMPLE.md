# OncoBench AI — Detailed Simple Explanation for Project Guide

## 1. Introduction: What is our project in simple words?
Sir/Ma'am, our project name is **OncoBench AI**. It is a **Breast Cancer Detection & Smart Analysis Website**.

Normally in hospitals, when a patient has a breast lump, doctors take a small tissue sample (called a **biopsy** or **FNA — Fine Needle Aspirate**). Then a pathologist looks at that tissue slide under a microscope and checks hundreds of cells one by one to decide whether it is **Benign (normal / safe)** or **Malignant (cancerous)**.

The problem with manual checking is:
- It takes a lot of time when many patients are waiting.
- Different doctors can sometimes judge borderline cases differently.
- Normal college ML projects only write one small Python script in a notebook and show one accuracy number. Doctors cannot use a notebook!

So we built a **complete, real-time web application** where:
1. A doctor or user can **upload a biopsy tissue image** and get an instant, visual **Benign / Malignant** report with cell markings and clear reasons.
2. A user can also **explore patient data, train 8 different ML models automatically, compare them on charts, and test individual patients**—all in one clean website.

---

## 2. How the Website is Organized (Page by Page Explanation)

When you open `http://localhost:5176/`, you see 7 main sections on the top bar:

### Page 1: Overview (Home Page)
- This is the welcome dashboard.
- It shows what cohort is selected (**Breast Cancer (Biopsy & Histology)**) and gives one-click cards to jump straight into Exploring Data, Training Models, Comparing Results, or Predicting.

### Page 2: Explore (Data Checking & Upload)
- Here we loaded the standard **Wisconsin Breast Cancer Dataset (569 patient records, 32 columns)**.
- Instead of opening Excel, the website automatically calculates and shows:
  - Total patients, how many are **Benign** vs **Malignant**
  - Average, minimum, and maximum values of each cell measurement (like cell radius, smoothness, texture)
  - **Correlation Heatmap:** Shows which measurements move together (for example, if cell radius increases, cell area and perimeter also increase).
  - **Data Drift View:** Checks if newly uploaded data looks different from old training data.
- **Custom CSV Upload:** If a hospital has its own new CSV file of patient test results, they can upload it right here and the whole website works on that new file too.

### Page 3: Train (Teaching the Computer Models)
- Normally, programmers manually try one model at a time. Here, the user can pick any combination of **8 different models**:
  1. **Logistic Regression** (simple mathematical boundary)
  2. **Random Forest** (many decision trees voting together)
  3. **HistGradientBoosting** (fast tree-based learner)
  4. **XGBoost** (one of the strongest tabular ML models)
  5. **LightGBM** (very fast, accurate tree model)
  6. **CatBoost** (handles complex patterns cleanly)
  7. **PyTorch MLP** (a Deep Learning Neural Network)
  8. **Voting Ensemble (Top 3)** (automatically takes the best 3 models and combines their answers!)
- **Smart Settings Tuning (Optuna):** You can choose how many trials to run. The system automatically tries different model settings, learns from previous trials, and picks the best settings without manual guessing.
- **Fair Testing (K-Fold Cross-Validation):** Instead of testing on the same data it studied, the system splits the data into 5 parts—trains on 4 parts, tests on 1 part, and repeats 5 times. That way there is zero cheating or memorizing.

### Page 4: Compare (Scoreboard & Charts)
Once training finishes, this page shows a full comparison of all models:
- **Leaderboard Table:** Ranks models from best to worst using Accuracy, F1-Score, ROC-AUC, and prediction speed.
- **Confusion Matrix:** A simple 2×2 box showing:
  - How many Benign cases were correctly called Benign
  - How many Malignant cases were correctly called Malignant
  - Any mistakes (False Positives or False Negatives)
- **ROC Curve:** Shows how well each model separates cancer vs. non-cancer across all confidence levels (closer to the top-left corner = better).
- **Decision Threshold Slider:** In cancer detection, missing a real cancer case is very risky. Using this slider, a doctor can lower the threshold (for example, from 50% to 35%) so the system flags even slightly suspicious cases for extra checking.

### Page 5: Model Detail (Inside Look + Download)
- Clicking any model on the leaderboard opens its full report card:
  - Which hyperparameters worked best
  - Optuna trial-by-trial improvement graph
  - **Download Model (.joblib)** & **Export Python Code** so the trained model can be reused anywhere.

### Page 6: Predict (The Main Live Demo Page!)
This page has **two modes**:

#### Mode A — Biopsy Image Analysis (Photo Upload)
1. You can **upload any breast tissue photo** (`.png`, `.jpg`) or click one of the **6 sample clinical slides** (3 Malignant cases, 3 Benign cases).
2. **Step-by-step what happens in the background:**
   - **Step 1 (Reading the image):** Our backend opens the photo using Python (`PIL` and `OpenCV`) and looks at the green-channel light absorption—because in pathology slides (H&E staining), cell nuclei absorb more stain and look darker.
   - **Step 2 (Finding the cells):** Using blur + Otsu automatic thresholding + contour detection, OpenCV draws outlines around every cell nucleus in the image and counts how many cells are visible and how crowded the tissue is (**Cellularity %**).
   - **Step 3 (Measuring each cell):** For every detected cell, it calculates:
     - **Size (Radius, Perimeter, Area):** Cancer cells are usually larger.
     - **Shape Irregularity (Compactness & Concavity):** Normal cells are smooth and round; cancer cells have uneven, notched, irregular borders.
     - **Texture & Darkness:** Cancer nuclei have uneven, dark chromatin clumps.
   - **Step 4 (Converting to 30 Biomarkers & Predicting):** It maps those physical measurements into the 30 standard Wisconsin diagnostic numbers and passes them to our trained **Breast Cancer XGBoost model**.
   - **Step 5 (Showing the Result):**
     - Displays **MALIGNANT NEOPLASM** or **BENIGN MAMMARY TISSUE** with exact confidence percentage.
     - Shows the **Annotated Image** with green/red outlines drawn around the detected cells.
     - Generates a full **Clinical Pathology Report** (Risk Tier, BI-RADS Category, Nottingham Grade, and plain-English findings).
3. **Interactive "What-If" Simulator (Counterfactual Sliders):**
   - Below the report, you get 3 sliders: **Mean Radius**, **Mean Concavity**, and **Mean Texture**.
   - If the slide is Malignant, you can drag the sliders down (or click **"Simulate Benign Target"**) and watch the cancer probability drop live! This proves to the guide that the model is genuinely using cell size and shape, not giving static numbers.

#### Mode B — Tabular Patient Numbers
- Loads the 30 numeric measurements of a patient (you can click **Load Random Sample**).
- Runs the selected trained model and shows:
  - Predicted class + probabilities
  - **Local Waterfall Chart:** Shows which exact measurements pushed the prediction up toward Malignant or down toward Benign.

### Page 7: Methodology & Export Report
- **Methodology:** Explains the math, cross-validation, and clinical metrics cleanly.
- **Export Report:** Generates a clean, printable summary report of the experiment.

---

## 3. How the Whole System Connects Together
- **Frontend (`frontend/`):** Built with **React + Vite + Tailwind CSS**. Runs on `http://localhost:5176`. Sends requests to `/api/...`.
- **Backend (`backend/`):** Built with **Python + FastAPI**. Runs on `http://127.0.0.1:8001`. Handles data loading, EDA, Optuna training, OpenCV image analysis, and predictions.
- **Database (`hyperbench.db`):** SQLite database storing the Breast Cancer cohort, training experiments, model scores, and Optuna trials.
- **Saved Models (`models/`):** Stores trained `.joblib` model files so predictions happen in milliseconds without retraining every time.

---

## 4. More Guide / Viva Questions & Easy Answers

**Q1: What dataset did you use?**
> *"Sir/Ma'am, we used the standard Wisconsin Diagnostic Breast Cancer dataset (569 biopsy samples, 30 nuclear measurements like radius, texture, perimeter, area, smoothness, and concavity), plus sample histopathology biopsy images for the image analyzer. Users can also upload their own CSV or image."*

**Q2: How is your project better than a normal ML notebook?**
> *"In a normal notebook, you only see code and one accuracy score. Here we built a full hospital-style web dashboard: live data exploration, 8-model automatic comparison, statistical validation, explainability charts, and a real-time biopsy image analyzer with cell outline visualization."*

**Q3: Why did you choose Recall / F1 / ROC-AUC along with Accuracy?**
> *"In medical cancer diagnosis, accuracy alone can be misleading. If a model misses a cancer patient (False Negative), it is very dangerous. So we also check Recall (how many real cancer cases we caught), Precision, F1-Score, and ROC-AUC, and we even added a Decision Threshold slider so doctors can adjust sensitivity."*

**Q4: What happens if someone uploads a completely different image?**
> *"Our backend does not look at the filename at all. It actually reads the pixel values using OpenCV, finds the cell contours, calculates the real concavity, compactness, and cell density from those pixels, and runs the trained XGBoost model on those measurements."*

**Q5: How do you prevent overfitting / data leakage?**
> *"All data cleaning, missing-value filling, and scaling happen inside each cross-validation fold, never on the whole dataset at once. So the test data stays completely unseen until evaluation."*

**Q6: How do we run it on any laptop?**
> *"On Windows, we just run `.\setup_and_run.ps1` the first time (which installs Python and Node packages), and `.\run.ps1` anytime after that. It starts the FastAPI backend on port 8001 and the React frontend on port 5176."*
