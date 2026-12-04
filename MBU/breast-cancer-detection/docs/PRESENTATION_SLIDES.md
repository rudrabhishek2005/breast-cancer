# Final Year Project Presentation Slide Deck

## Breast Cancer Detection from Histopathological Images Using Deep Learning and Vision Transformer
**Degree:** Bachelor of Technology in Computer Science & Engineering  
**Academic Year:** 2026  

---

### Slide 1: Title Slide
- **Project Title:** Breast Cancer Detection from Histopathological Images Using Deep Learning and Vision Transformer
- **Subtitle:** An Empirical Study of CNNs, ResNet-50, and Vision Transformers with Explainable AI for Clinical Decision Support
- **Author/Student:** B.Tech Final Year Candidate
- **Institution:** Department of Computer Science & Engineering

---

### Slide 2: Clinical Context & Problem Statement
- **Significance:** Breast cancer accounts for 1 in 8 cancer diagnoses worldwide. Invasive Ductal Carcinoma (IDC) is responsible for ~80% of cases.
- **Current Standard:** Biopsy tissue fixed, stained with Hematoxylin & Eosin (H&E), and manually examined under high-power optical microscopy (40x).
- **Core Clinical Challenges:**
  - High inter- and intra-pathologist discordance rates (up to 15-20% on borderline lesions).
  - Heavy diagnostic workloads leading to diagnostic fatigue.
  - Urgent requirement for automated, reproducible, and explainable computer-aided triage.

---

### Slide 3: Inspiration & Connection to Base Paper
- **Reference Research Paper:**
  > *"A Multi-Modal Approach for the Molecular Subtype Classification of Breast Cancer by Using Vision Transformer and Novel SVM Polyvariant Kernel."*
- **Base Paper Paradigm:**
  - Fuses Whole Slide Images (WSIs) + Genomic / Transcriptomic Tabular Profiles.
  - Targets 4 molecular sub-types (Luminal A/B, HER2, Triple-Negative).
  - Multi-gigabyte Whole-Slide Images (1–1.5 GB per patient) require large compute clusters.
- **Our Academic Adaptation:**
  - Solves the practical image-first classification task: **Benign vs. Malignant (IDC)**.
  - Evaluates inductive bias vs. self-attention in histopathology: **Baseline CNN vs. ResNet-50 vs. ViT-B/16**.
  - Adds real-time Explainable AI (**Grad-CAM** and **Attention Rollout**).

---

### Slide 4: Proposed System Architecture & TCGA-BRCA Cohort
- **Dataset Source:** The Cancer Genome Atlas Breast Invasive Carcinoma (TCGA-BRCA).
  - Code `01`: Primary Solid Tumor (Malignant IDC).
  - Code `11`: Solid Tissue Normal (Benign Controls).
- **Pipeline Workflow:**
  1. Optical Histopathology Input (40x H&E stained patches from TCGA-BRCA WSIs).
  2. Medical Preprocessing (Bicubic resize to 224x224, Stain color jitter, Random H/V flips, ImageNet Normalization).
  3. Multi-Model Inference Engine (Baseline CNN, ResNet-50 Transfer Learning, Vision Transformer).
  4. Decision Head (Softmax classification probabilities + Confidence gauge).
  5. Explainable AI Engine (Saliency heatmaps and patch-attention overlays).
  6. Interactive Clinical Demonstration Web Interface.

---

### Slide 5: Model 1 & 2 – Convolutional Paradigms
- **Baseline CNN:**
  - 4 Sequential blocks: Conv2D (32, 64, 128, 256) -> BatchNorm -> ReLU -> MaxPool.
  - Dropout (0.3) for regularization.
  - ~1.18 Million parameters. Serves as our empirical benchmark.
- **ResNet-50 (Transfer Learning):**
  - Utilizes deep residual learning with skip connections ($F(x) + x$).
  - Pretrained on ImageNet (1.28M natural images) to transfer general edge, texture, and contour filters.
  - Earlier layers frozen; Bottleneck Layer 4 and customized dense head fine-tuned for histopathology.

---

### Slide 6: Model 3 – Vision Transformer (ViT-B/16)
- **Departure from Convolutional Bias:**
  - CNNs assume local connectivity and translation equivariance.
  - ViT treats an image as a sequence of linguistic tokens.
- **Mathematical Mechanics:**
  1. Patch Projection: 224x224 image divided into 196 non-overlapping 16x16 patches.
  2. Linear Embedding ($D=768$) + Learnable Classification Token $[CLS]$ + 1D Positional Encodings.
  3. Multi-Head Self-Attention (MHSA): Evaluates pairwise dependencies across all 196 patches simultaneously.
  4. Global Receptive Field from Layer 1.

---

### Slide 7: Explainable AI (XAI) – Making Black Boxes Transparent
- **Why Explainability Matters:** In clinical diagnosis, a high-accuracy prediction without anatomical justification is unacceptable.
- **Grad-CAM (for CNN & ResNet):**
  $$\alpha_k^c = \frac{1}{Z}\sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \quad L^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
  Computes gradient-weighted activation maps at the final conv layer.
- **Attention Rollout (for ViT):**
  Extracts $[CLS]$ token attention to the 196 patch tokens, interpolating onto tissue coordinates to reveal cellular regions driving the diagnosis.

---

### Slide 8: Experimental Evaluation & Results
- **Held-Out Test Set:** 400 balanced TCGA-BRCA test samples (200 Solid Tissue Normal [11], 200 Primary Tumor [01]).
- **Comparative Findings:**
  - **Baseline CNN:** ~84.5% Accuracy | AUC ~0.90 | Ultra-fast inference (3.2 ms).
  - **ResNet-50:** ~90.5% Accuracy | AUC ~0.95 | Robust feature extraction.
  - **Vision Transformer:** ~92.5% Accuracy | AUC ~0.97 | Superior sensitivity and morphological attention.
- **Key Takeaway:** Pre-trained transfer learning and global self-attention provide superior discrimination on microscopic cellular pleomorphism.

---

### Slide 9: Web Application & Clinical Demo
- **Full-Stack Architecture:** Flask backend + Modern Vanilla HTML/CSS/JS frontend.
- **Key Features:**
  - Drag-and-drop biopsy patch upload.
  - Instant One-Click Clinical Benchmark Gallery (pre-loaded benign & malignant samples).
  - Live Model Switcher (compare CNN vs. ResNet vs. ViT on the same tissue).
  - Dual Interactive Viewer: Original Biopsy vs. Explainability Overlay.
  - Integrated Model Benchmark Table & ROC visualizer.

---

### Slide 10: Conclusion & Future Work
- **Summary:**
  - Built an end-to-end histopathology classification suite adapting the base paper's research vision.
  - Validated Vision Transformers against conventional convolutional baselines.
  - Solved black-box interpretability with Grad-CAM and Attention Rollout.
- **Future Directions:**
  - Multi-gigapixel Whole Slide Image (WSI) triage using Hierarchical Transformers / Swin-MIL.
  - Multi-modal fusion with patient EHR genomic markers.
