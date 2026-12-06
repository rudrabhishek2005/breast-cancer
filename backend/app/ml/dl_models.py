"""
Deep Learning Histopathology Inference Engine for OncoBench AI.
Loads and runs the trained PyTorch architectures (ResNet-50, Vision Transformer ViT-B/16,
and Baseline CNN) along with Grad-CAM / Attention Rollout explainability.
"""
import io
import sys
import time
import base64
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

from app.config import settings

# Locate MBU/breast-cancer-detection relative to project root
_mbu_candidate = settings.BASE_DIR / "MBU" / "breast-cancer-detection"
if not _mbu_candidate.exists():
    _mbu_candidate = settings.BASE_DIR.parent / "MBU" / "breast-cancer-detection"
MBU_DIR = _mbu_candidate
MODELS_DIR = MBU_DIR / "models"

if str(MBU_DIR) not in sys.path:
    sys.path.insert(0, str(MBU_DIR))

from src.dataset import get_transforms  # noqa: E402
from src.models.cnn import build_baseline_cnn  # noqa: E402
from src.models.resnet import build_resnet50  # noqa: E402
from src.models.vit import build_vit  # noqa: E402
from src.explainability import generate_explanation  # noqa: E402


DL_MODEL_META = {
    "resnet50": {
        "name": "ResNet-50 (Transfer Learning)",
        "weights": "resnet50.pth",
    },
    "vit": {
        "name": "Vision Transformer (ViT-B/16)",
        "weights": "vit.pth",
    },
    "cnn": {
        "name": "Baseline CNN (4-Block)",
        "weights": "baseline_cnn.pth",
    },
}


class DeepLearningHistopathologyEngine:
    """Singleton manager for PyTorch ResNet-50, ViT-B/16, and Baseline CNN inference."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, self.eval_transform = get_transforms(image_size=224)
        self._models: Dict[str, torch.nn.Module] = {}

    def _get_model(self, key: str) -> Optional[torch.nn.Module]:
        if key in self._models:
            return self._models[key]

        meta = DL_MODEL_META.get(key)
        if not meta:
            return None

        weights_path = MODELS_DIR / meta["weights"]
        if not weights_path.exists():
            return None

        if key == "cnn":
            model = build_baseline_cnn(num_classes=2)
        elif key == "resnet50":
            model = build_resnet50(num_classes=2, freeze_backbone=False)
        elif key == "vit":
            model = build_vit(num_classes=2, pretrained=False, freeze_blocks=0)
        else:
            return None

        state = torch.load(str(weights_path), map_location=self.device)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self._models[key] = model
        return model

    def available_models(self) -> List[Dict[str, Any]]:
        out = []
        for key, meta in DL_MODEL_META.items():
            w_path = MODELS_DIR / meta["weights"]
            out.append({
                "key": key,
                "name": meta["name"],
                "available": w_path.exists(),
            })
        return out

    def predict_image(self, pil_img: Image.Image, selected_arch: str = "resnet50") -> Dict[str, Any]:
        """
        Runs real PyTorch inference across ResNet-50, ViT-B/16, and Baseline CNN,
        and generates a Grad-CAM or ViT Attention Rollout overlay for the selected model.
        """
        t0 = time.perf_counter()
        display_img = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        display_np = np.array(display_img)
        tensor_img = self.eval_transform(display_img).unsqueeze(0).to(self.device)

        all_preds: List[Dict[str, Any]] = []
        probs_by_key: Dict[str, tuple] = {}

        for key, meta in DL_MODEL_META.items():
            model = self._get_model(key)
            if model is None:
                continue
            with torch.no_grad():
                logits = model(tensor_img)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            prob_ben = float(probs[0])
            prob_mal = float(probs[1])
            probs_by_key[key] = (prob_ben, prob_mal)
            diag = "Malignant" if prob_mal >= 0.5 else "Benign"
            all_preds.append({
                "key": key,
                "name": meta["name"],
                "diagnosis": diag,
                "malignant_prob": round(prob_mal, 4),
                "benign_prob": round(prob_ben, 4),
                "confidence": round(max(prob_mal, prob_ben) * 100, 2),
            })

        if not probs_by_key:
            raise RuntimeError("No trained PyTorch (.pth) models found in MBU/breast-cancer-detection/models/")

        arch = selected_arch.lower()
        if arch == "ensemble_dl":
            prob_ben = float(np.mean([v[0] for v in probs_by_key.values()]))
            prob_mal = float(np.mean([v[1] for v in probs_by_key.values()]))
            model_name = "Deep Learning Ensemble (ResNet-50 + ViT-B/16 + CNN)"
            xai_key = "resnet50" if "resnet50" in self._models else next(iter(self._models.keys()))
        else:
            if arch not in probs_by_key:
                arch = "resnet50" if "resnet50" in probs_by_key else next(iter(probs_by_key.keys()))
            prob_ben, prob_mal = probs_by_key[arch]
            model_name = DL_MODEL_META[arch]["name"]
            xai_key = arch

        diag_str = "Malignant" if prob_mal >= 0.5 else "Benign"
        target_idx = 1 if diag_str == "Malignant" else 0

        # Real Grad-CAM or ViT Attention Rollout
        xai_model = self._get_model(xai_key)
        explanation_method = "Grad-CAM"
        heatmap_b64 = None
        if xai_model is not None:
            try:
                _, overlay_np, explanation_method = generate_explanation(
                    xai_model, xai_key, tensor_img, display_np, target_class=target_idx
                )
                buf = io.BytesIO()
                Image.fromarray(overlay_np).save(buf, format="PNG")
                heatmap_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
            except Exception:
                heatmap_b64 = None

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "diagnosis": diag_str,
            "probabilities": {
                "Malignant": round(prob_mal, 4),
                "Benign": round(prob_ben, 4),
            },
            "malignancy_probability": round(prob_mal, 4),
            "model_name": model_name,
            "dl_arch": arch,
            "latency_ms": latency_ms,
            "explanation_method": explanation_method,
            "gradcam_overlay_b64": heatmap_b64,
            "all_model_predictions": all_preds,
        }


_dl_engine: Optional[DeepLearningHistopathologyEngine] = None


def get_dl_engine() -> DeepLearningHistopathologyEngine:
    global _dl_engine
    if _dl_engine is None:
        _dl_engine = DeepLearningHistopathologyEngine()
    return _dl_engine
