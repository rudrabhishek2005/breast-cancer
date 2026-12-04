"""
app.py
Phase 9 & Section 11: Web Application Backend.

Provides a Flask REST API and web application serving:
- Real-time histopathology image classification (Benign vs Malignant)
- Multi-architecture selection: Baseline CNN, ResNet-50, Vision Transformer (ViT)
- Real-time Explainable AI: Grad-CAM for CNN/ResNet, Attention Rollout for ViT
- Model comparison and benchmark analytics
"""

import os
import sys
import io
import base64
import json
from PIL import Image
import numpy as np

import torch
import torch.nn.functional as F

from flask import Flask, render_template, request, jsonify, send_from_directory

# Path configurations
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(APP_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.dataset import get_transforms
from src.models.cnn import build_baseline_cnn
from src.models.resnet import build_resnet50
from src.models.vit import build_vit
from src.explainability import generate_explanation

app = Flask(
    __name__,
    template_folder=os.path.join(APP_DIR, "templates"),
    static_folder=os.path.join(APP_DIR, "static")
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Web application backend running on: {DEVICE}")

# Global models registry
MODELS = {}
_, EVAL_TRANSFORM = get_transforms(image_size=224)


def load_model_safely(model_builder, filename, kwargs=None):
    if kwargs is None:
        kwargs = {}
    path = os.path.join(PROJECT_DIR, "models", filename)
    model = model_builder(num_classes=2, **kwargs)
    if os.path.exists(path):
        state = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state)
        print(f"Loaded weights for {filename}")
    else:
        print(f"Warning: {filename} not yet found. Initialized with architecture defaults.")
    model.to(DEVICE)
    model.eval()
    return model


def initialize_models():
    global MODELS
    print("Initializing deep learning and Vision Transformer models...")
    MODELS["cnn"] = load_model_safely(build_baseline_cnn, "baseline_cnn.pth")
    MODELS["resnet50"] = load_model_safely(build_resnet50, "resnet50.pth", kwargs={"freeze_backbone": False})
    MODELS["vit"] = load_model_safely(build_vit, "vit.pth", kwargs={"pretrained": False, "freeze_blocks": 0})
    print("All models initialized and ready for inference.")


def pil_to_base64(pil_img, format="PNG"):
    buffer = io.BytesIO()
    pil_img.save(buffer, format=format)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")


def np_to_base64(np_img):
    pil_img = Image.fromarray(np_img)
    return pil_to_base64(pil_img)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Returns available sample histopathology images labeled with TCGA-BRCA cases."""
    samples_dir = os.path.join(APP_DIR, "static", "samples")
    if not os.path.exists(samples_dir):
        return jsonify({"samples": []})

    tcga_case_map = {
        "sample_benign_1.png": ("TCGA-A7-A0DC", "Normal Tissue (Benign)"),
        "sample_benign_2.png": ("TCGA-BH-A0EA", "Normal Tissue (Benign)"),
        "sample_benign_3.png": ("TCGA-AC-A3W5", "Normal Tissue (Benign)"),
        "sample_benign_4.png": ("TCGA-D8-A1X8", "Normal Tissue (Benign)"),
        "sample_benign_5.png": ("TCGA-AO-A03U", "Normal Tissue (Benign)"),
        "sample_benign_6.png": ("TCGA-GM-A3NW", "Normal Tissue (Benign)"),
        "sample_malignant_1.png": ("TCGA-A8-A09E", "Primary Tumor (IDC)"),
        "sample_malignant_2.png": ("TCGA-3C-AALI", "Primary Tumor (IDC)"),
        "sample_malignant_3.png": ("TCGA-E2-A1IU", "Primary Tumor (IDC)"),
        "sample_malignant_4.png": ("TCGA-B6-A0WZ", "Primary Tumor (IDC)"),
        "sample_malignant_5.png": ("TCGA-AR-A1AY", "Primary Tumor (IDC)"),
        "sample_malignant_6.png": ("TCGA-LL-A6FR", "Primary Tumor (IDC)")
    }

    samples = []
    for fname in sorted(os.listdir(samples_dir)):
        if fname.lower().endswith((".png", ".jpg")):
            is_mal = "malignant" in fname.lower()
            tcga_id, sub = tcga_case_map.get(fname, ("TCGA-BRCA", "Biopsy Patch"))
            samples.append({
                "filename": fname,
                "tcga_case": tcga_id,
                "label": f"{tcga_id} ({'Tumor' if is_mal else 'Normal'})",
                "sublabel": sub,
                "type": "malignant" if is_mal else "benign",
                "url": f"/static/samples/{fname}"
            })
    return jsonify({"samples": samples})


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Returns benchmark comparison metrics across the three models."""
    metrics_path = os.path.join(PROJECT_DIR, "results", "model_comparison.csv")
    eval_json_path = os.path.join(PROJECT_DIR, "results", "evaluation_details.json")

    results = {}
    if os.path.exists(eval_json_path):
        with open(eval_json_path, "r") as f:
            results = json.load(f)

    return jsonify({"metrics": results, "dataset": "TCGA-BRCA"})


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.
    Accepts:
    - image file (multipart/form-data) OR sample_name parameter
    - model_choice: 'cnn', 'resnet50', or 'vit' (defaults to 'vit')
    """
    try:
        model_key = request.form.get("model_choice", "vit").lower()
        if model_key not in MODELS:
            model_key = "vit"

        # Check image input
        pil_img = None
        sample_name = request.form.get("sample_name", "").strip()

        if sample_name:
            # Load from static samples
            sample_path = os.path.join(APP_DIR, "static", "samples", os.path.basename(sample_name))
            if os.path.exists(sample_path):
                pil_img = Image.open(sample_path).convert("RGB")
            else:
                return jsonify({"error": f"Sample image {sample_name} not found"}), 404
        elif "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "No image selected"}), 400
            pil_img = Image.open(file.stream).convert("RGB")
        else:
            return jsonify({"error": "No image or sample provided"}), 400

        # Resize to 224x224 for display and model input
        display_img = pil_img.resize((224, 224), Image.Resampling.BICUBIC)
        display_np = np.array(display_img)

        # Prepare tensor
        tensor_img = EVAL_TRANSFORM(display_img).unsqueeze(0).to(DEVICE)

        model = MODELS[model_key]
        model.eval()

        # Inference
        with torch.no_grad():
            logits = model(tensor_img)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        prob_benign = float(probs[0] * 100)
        prob_malignant = float(probs[1] * 100)

        predicted_idx = int(np.argmax(probs))
        class_names = ["Benign (TCGA-BRCA Normal)", "Malignant (TCGA-BRCA Tumor)"]
        predicted_class = class_names[predicted_idx]
        confidence = float(probs[predicted_idx] * 100)

        # Generate Explainability visualization (Grad-CAM or ViT Attention)
        heatmap, overlay_img, method_name = generate_explanation(
            model, model_key, tensor_img, display_np, target_class=predicted_idx
        )

        orig_b64 = pil_to_base64(display_img)
        overlay_b64 = np_to_base64(overlay_img)

        model_names_map = {
            "cnn": "Baseline Convolutional Neural Network (CNN)",
            "resnet50": "ResNet-50 Transfer Learning",
            "vit": "Vision Transformer (ViT-B/16)"
        }

        response = {
            "predicted_class": predicted_class,
            "raw_class": "Malignant" if predicted_idx == 1 else "Benign",
            "dataset": "The Cancer Genome Atlas Breast Invasive Carcinoma (TCGA-BRCA)",
            "tcga_cohort": "TCGA-BRCA",
            "confidence": round(confidence, 2),
            "probabilities": {
                "Benign": round(prob_benign, 2),
                "Malignant": round(prob_malignant, 2)
            },
            "model_used": model_names_map.get(model_key, model_key),
            "model_key": model_key,
            "explanation_method": method_name,
            "original_image": orig_b64,
            "explanation_image": overlay_b64,
            "medical_disclaimer": "Diagnostic demonstration tool trained on TCGA-BRCA (The Cancer Genome Atlas - Breast Invasive Carcinoma) histopathological cohort."
        }

        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    initialize_models()
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
