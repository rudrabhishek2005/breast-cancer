# Final Year Project Viva Voce Preparation Guide

## Breast Cancer Detection from Histopathological Images Using Deep Learning and Vision Transformer
**Curated Questions & Detailed Technical Answers for Project Defense**

---

### Q1: How do you summarize your project in two minutes (Elevator Pitch)?
**Answer:**
"Our project is an academic adaptation inspired by a recent research paper titled *'A Multi-Modal Approach for the Molecular Subtype Classification of Breast Cancer by Using Vision Transformer and Novel SVM Polyvariant Kernel'*. While the base paper explores multi-gigabyte Whole Slide Images combined with genomic data, we focused on the core computer vision problem: **binary histopathological image classification into Benign and Malignant (Invasive Ductal Carcinoma)**.
We developed and evaluated three distinct neural architectures: a custom **Baseline CNN**, an ImageNet-pretrained **ResNet-50** transfer learning model, and a **Vision Transformer (ViT-B/16)**. We addressed the medical 'black box' problem by implementing **Grad-CAM** for the CNN models and **Attention Rollout** for the Vision Transformer to visualize salient morphological regions. Finally, we deployed the models into a modern web application for interactive clinical demonstration."

---

### Q2: Why did you adapt the base paper rather than directly reproducing it?
**Answer:**
1. **Computational Feasibility:** The base paper uses gigapixel Whole Slide Images (WSIs) where each image is 1.0 to 1.5 GB in size. Processing a cohort of hundreds of WSIs requires high-performance institutional multi-GPU clusters.
2. **Genomic Data Availability:** Molecular subtyping requires patient-matched genomic/transcriptomic microarray datasets that are not available in standard clinical imaging workflows.
3. **Core Contribution:** The most crucial technological leap in the paper is applying **Vision Transformers** to tissue morphology. We extracted this core concept and built a transparent, verifiable, and demonstrable student implementation benchmarking CNNs against Transformers.

---

### Q3: What is the biological difference between Benign and Malignant breast tissue?
**Answer:**
- **Benign Tissue:** Retains organized glandular architecture. Breast ducts have intact basement membranes and a dual-cell layer (luminal epithelial cells and outer myoepithelial cells). Nuclei are small, round, and uniform in size with minimal mitotic activity.
- **Malignant Tissue (Invasive Ductal Carcinoma):** Characterized by cellular pleomorphism (variation in cell size and shape), hyperchromasia (darkly stained enlarged nuclei), prominent nucleoli, high mitotic count, and loss of glandular architecture. Malignant epithelial cells breach the basement membrane and infiltrate the surrounding stromal and adipose matrix.

---

### Q4: How does a Vision Transformer (ViT) differ fundamentally from a Convolutional Neural Network (CNN)?
**Answer:**
The difference lies in **Inductive Bias** and **Receptive Field**:
- **CNNs have strong local inductive bias:**
  1. *Locality:* Adjacent pixels are strongly correlated. Convolutions only examine small local neighborhoods (e.g., 3x3).
  2. *Translation Equivariance:* Shifting an object in the input shifts the feature map identically.
  - The receptive field grows gradually layer-by-layer.
- **Vision Transformers have minimal inductive bias:**
  - ViT makes no prior assumptions about 2D spatial locality. An image is treated as a 1D sequence of non-overlapping patch tokens.
  - Through Multi-Head Self-Attention, **every patch attends to every other patch across the entire image starting from Layer 1**.
  - This allows ViT to capture global tissue architectural relationships (e.g., widespread ductal disruption) better than small local convolutions.

---

### Q5: Explain the step-by-step mechanism of ViT-B/16.
**Answer:**
1. **Patch Extraction:** The $224 \times 224$ image with 3 channels is divided into $16 \times 16$ patches. Number of patches $N = (224/16)^2 = 14 \times 14 = 196$.
2. **Linear Projection (Patch Embedding):** Each patch ($16 \times 16 \times 3 = 768$ values) is multiplied by a learnable projection matrix $E \in \mathbb{R}^{768 \times 768}$ to produce a $D=768$ dimensional vector.
3. **[CLS] Token:** A learnable classification token vector is prepended to the 196 patch tokens, making the sequence length $197$.
4. **Positional Encoding:** Since self-attention is permutation-invariant, learnable 1D position embeddings $E_{pos} \in \mathbb{R}^{197 \times 768}$ are added element-wise so the network knows the spatial coordinates of each patch.
5. **Transformer Encoder:** 12 stacked transformer blocks, each consisting of:
   - LayerNorm -> Multi-Head Self-Attention (12 heads, each dimension $64$) -> Residual Skip Connection
   - LayerNorm -> MLP (Expansion to $4 \times 768 = 3072$ followed by GELU and reduction back to $768$) -> Residual Skip Connection
6. **MLP Head:** The output corresponding to the $[CLS]$ token is passed through a dense layer with Softmax to predict class probabilities (Benign vs Malignant).

---

### Q6: What is the formula for Multi-Head Self-Attention?
**Answer:**
Given input tokens $X$, we compute Query ($Q$), Key ($K$), and Value ($V$) projections:
$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$
Scaled Dot-Product Attention:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
where $\sqrt{d_k}$ is the scaling factor ($d_k = 64$) preventing the dot products from growing excessively large, which would push the Softmax into regions with tiny gradients.
Multi-Head Attention runs $h=12$ attention heads in parallel and concatenates their outputs:
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$

---

### Q7: Explain Grad-CAM mathematically and conceptually.
**Answer:**
**Grad-CAM** (Gradient-weighted Class Activation Mapping) produces a visual explanation for any CNN decision:
1. Pass image forward and compute the raw logit $y^c$ for target class $c$.
2. Compute gradients of $y^c$ with respect to feature activation maps $A^k$ of the final convolutional layer: $\frac{\partial y^c}{\partial A^k}$.
3. Global Average Pool the gradients to compute importance weight $\alpha_k^c$ for each channel $k$:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{ij}^k}$$
4. Take a weighted linear sum of the activation maps and apply ReLU:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
- **Why ReLU?** Because we only care about features that *positively* contribute to class $c$. Features that decrease the class score (negative influence) are zeroed out.

---

### Q8: How does ViT Explainability differ from CNN Grad-CAM?
**Answer:**
- CNNs produce feature maps through localized convolutional kernels, where gradients directly map to spatial feature locations.
- Vision Transformers, however, use sequence-based self-attention. For ViT, we extract the **Self-Attention weights** of the $[CLS]$ token to all $196$ patch tokens in the final encoder layer.
- By reshaping the $196$ attention values back into a $14 \times 14$ grid and interpolating to $224 \times 224$, we obtain an **Attention Map** highlighting exactly which physical histological patches the model attended to when classifying the tissue.

---

### Q9: Why is Accuracy insufficient in medical image classification? What metrics did you use?
**Answer:**
In medical diagnosis, false negatives and false positives have vastly different clinical consequences:
- A **False Negative** (diagnosing a malignant tumor as benign) delays cancer treatment, which can be fatal.
- A **False Positive** (diagnosing benign tissue as malignant) causes severe psychological distress and leads to unnecessary invasive re-biopsies.

Therefore, we evaluated:
1. **Accuracy:** Overall correctness: $\frac{TP + TN}{TP + TN + FP + FN}$
2. **Sensitivity / Recall:** Proportion of actual cancers detected: $\frac{TP}{TP + FN}$ (Critical for minimizing missed cancers).
3. **Specificity:** Proportion of benign cases correctly cleared: $\frac{TN}{TN + FP}$
4. **Precision:** Probability that a predicted cancer is truly cancer: $\frac{TP}{TP + FP}$
5. **F1-Score:** Harmonic mean of Precision and Recall: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
6. **ROC-AUC:** Area under Receiver Operating Characteristic curve; measures diagnostic separability independent of decision threshold.

---

### Q10: What data augmentations did you use and why are they medically appropriate?
**Answer:**
We applied:
- **Random Horizontal and Vertical Flips:** In histology, biopsy tissue slices on a glass slide have no natural 'up' or 'down' orientation. A flipped tissue sample is 100% biologically valid.
- **Random Slight Rotations (15 degrees):** Tissues can be placed on slides at arbitrary angles.
- **Subtle Color Jitter (10% brightness/contrast):** Simulates slight laboratory variations in Hematoxylin (stains nuclei purple) and Eosin (stains cytoplasm pink) staining protocols across different medical centers.
- **Avoided destructive augmentations:** We avoided heavy geometric shearing, blurring, or arbitrary color inversion, as that would distort nuclear morphology and chromatin texture.

---

### Q11: What are the key limitations of your system?
**Answer:**
1. **Patch-level classification:** The system classifies optical patches. Whole-Slide Images (WSIs) contain thousands of patches; aggregating them across full slides requires Multiple Instance Learning (MIL).
2. **Binary scope:** The model classifies Benign vs Malignant IDC, but does not differentiate benign subtypes (fibroadenoma, adenosis) or rare invasive types (lobular, mucinous).
3. **Academic disclaimer:** The system is an assistive triage tool for educational demonstration, not a standalone clinical diagnostic device.

---

### Q12: What is the TCGA-BRCA dataset, and how are patient samples structured?
**Answer:**
**TCGA-BRCA** (The Cancer Genome Atlas - Breast Invasive Carcinoma) is a premier clinical cancer pathology and multi-omics repository developed by the National Cancer Institute (NCI) and National Human Genome Research Institute (NHGRI).
- **Tissue Types & Barcodes:**
  In TCGA barcode terminology (e.g., `TCGA-XX-XXXX-01` vs `TCGA-XX-XXXX-11`):
  - Sample Type Code **`01`**: **Primary Solid Tumor** (Malignant Invasive Ductal Carcinoma).
  - Sample Type Code **`11`**: **Solid Tissue Normal** (Benign breast parenchyma / normal controls).
- **Histopathological Tiling:**
  High-resolution Whole Slide Images (WSIs) scanned at 40x magnification are tiled into standardized spatial crops. This enables deep neural networks and Vision Transformers to analyze nuclear pleomorphism, chromatin distribution, and glandular disruption without requiring multi-gigabyte memory footprints for full-slide rasterization.

