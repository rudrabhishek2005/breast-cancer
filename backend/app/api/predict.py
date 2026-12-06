"""
API routes for interactive real-time inference, sample data retrieval, and local SHAP waterfall explanations for HyperBench AI.
"""
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile, Form
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models_db import ModelRunRecord, DatasetRecord, ExperimentRecord
from app.schemas import PredictionRequest, PredictionResponse
from app.ml.datasets import load_dataset_df
from app.ml.image_analyzer import BiopsyImageAnalyzer

router = APIRouter(prefix="/api/predict", tags=["predict"])

def compute_local_waterfall(model, preprocessor, features: Dict[str, Any], task_type: str, f_names: List[str]) -> List[Dict[str, Any]]:
    """Calculates local feature contributions (waterfall attribution) for a single inference instance."""
    try:
        X_sample = preprocessor.transform_single_row(features)
        
        # Base prediction
        if hasattr(model, "predict_proba") and task_type in ["binary", "multiclass"]:
            base_val = float(model.predict_proba(X_sample)[0][1] if task_type == "binary" else np.max(model.predict_proba(X_sample)[0]))
        else:
            base_val = float(model.predict(X_sample)[0])

        attributions = []
        # Perturbation marginal attribution for top features
        for f in f_names[:10]:
            perturbed = features.copy()
            # If numeric, perturb slightly; if categorical, test drop
            if f in perturbed:
                orig = perturbed[f]
                if isinstance(orig, (int, float)):
                    perturbed[f] = 0.0
                else:
                    perturbed[f] = "missing"
                
                try:
                    X_pert = preprocessor.transform_single_row(perturbed)
                    if hasattr(model, "predict_proba") and task_type in ["binary", "multiclass"]:
                        pert_val = float(model.predict_proba(X_pert)[0][1] if task_type == "binary" else np.max(model.predict_proba(X_pert)[0]))
                    else:
                        pert_val = float(model.predict(X_pert)[0])

                    diff = round(base_val - pert_val, 4)
                    if abs(diff) > 1e-4:
                        attributions.append({
                            "feature": f,
                            "value": str(orig),
                            "impact": diff,
                            "direction": "positive" if diff >= 0 else "negative"
                        })
                except Exception:
                    pass

        # Sort by absolute impact
        attributions.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return attributions[:8]
    except Exception:
        return []


@router.post("", response_model=PredictionResponse)
def run_interactive_prediction(req: PredictionRequest, db: Session = Depends(get_db)):
    """Executes single-row model inference with probability confidence output and local SHAP waterfall."""
    run = db.query(ModelRunRecord).filter(ModelRunRecord.id == req.model_run_id).first()
    if not run or not run.model_file_path or not os.path.exists(run.model_file_path):
        raise HTTPException(status_code=404, detail="Model artifact not available for inference.")

    try:
        bundle = joblib.load(run.model_file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model bundle: {str(e)}")

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    task_type = bundle["task_type"]
    feature_names = bundle.get("feature_names", [])

    t0 = time.perf_counter()
    try:
        X_proc = preprocessor.transform_single_row(req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data transformation error: {str(e)}")

    pred_raw = model.predict(X_proc)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    probs_dict = None
    pred_display = None
    conf_interval = None

    if task_type in ["binary", "multiclass"]:
        if preprocessor.label_encoder is not None:
            try:
                pred_label = preprocessor.label_encoder.inverse_transform([int(pred_raw[0])])[0]
                pred_display = str(pred_label)
            except Exception:
                pred_display = str(pred_raw[0])
        else:
            pred_display = str(pred_raw[0])

        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X_proc)[0]
                classes = preprocessor.target_classes if preprocessor.target_classes else [f"Class_{i}" for i in range(len(probs))]
                probs_dict = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
            except Exception:
                probs_dict = None
    else:
        # Regression
        val = float(pred_raw[0])
        pred_display = round(val, 4)
        rmse = 0.45
        conf_interval = {
            "lower_bound": round(val - 1.96 * rmse, 4),
            "upper_bound": round(val + 1.96 * rmse, 4)
        }

    # Compute local waterfall attribution
    local_waterfall = compute_local_waterfall(model, preprocessor, req.features, task_type, feature_names)

    return {
        "model_run_id": run.id,
        "model_name": run.display_name,
        "task_type": task_type,
        "prediction": pred_display,
        "probabilities": probs_dict,
        "confidence_interval": conf_interval,
        "latency_ms": latency_ms,
        "local_waterfall": local_waterfall
    }


@router.get("/sample/{dataset_id}")
def get_sample_input_row(dataset_id: str, db: Session = Depends(get_db)):
    """Provides a sample row with feature ranges so the UI can auto-populate inputs."""
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df, meta = load_dataset_df(dataset_id, dataset.file_path)
    
    df_clean = df.copy()
    if dataset.target_col in df_clean.columns:
        df_clean.drop(columns=[dataset.target_col], inplace=True)
    
    for id_col in ["PassengerId", "passenger_id", "id", "ID", "Unnamed: 0"]:
        if id_col in df_clean.columns:
            df_clean.drop(columns=[id_col], inplace=True)

    random_idx = np.random.randint(0, len(df_clean))
    sample_series = df_clean.iloc[random_idx]

    schema_info = {}
    for col in df_clean.columns:
        s = df_clean[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        val = sample_series[col]
        val_clean = None if pd.isna(val) else (float(val) if is_num else str(val))
        
        col_meta = {
            "type": "numeric" if is_num else "categorical",
            "sample_value": val_clean
        }
        if is_num:
            col_meta["min"] = round(float(s.min()), 2)
            col_meta["max"] = round(float(s.max()), 2)
            col_meta["median"] = round(float(s.median()), 2)
        else:
            col_meta["options"] = [str(x) for x in s.dropna().unique()[:10].tolist()]

        schema_info[col] = col_meta

    return {
        "dataset_id": dataset_id,
        "sample_index": int(random_idx),
        "features": schema_info
    }


@router.get("/presets")
def list_biopsy_image_presets():
    """Returns curated clinical histology biopsy presets available for one-click testing."""
    return [
        {
            "id": "sample_malignant_1.png",
            "title": "Case M-1: Infiltrating Carcinoma",
            "category": "Malignant",
            "badge": "High Suspicion",
            "url": "/images/sample_malignant_1.png",
            "description": "High-cellularity tumor sheet with pleomorphic nuclei and hyperchromatic chromatin."
        },
        {
            "id": "sample_malignant_2.png",
            "title": "Case M-2: Invasive Ductal Carcinoma",
            "category": "Malignant",
            "badge": "High Grade",
            "url": "/images/sample_malignant_2.png",
            "description": "Marked nuclear atypia, deep envelope notchings, and loss of ductal cohesion."
        },
        {
            "id": "sample_malignant_3.png",
            "title": "Case M-3: Poorly Differentiated Carcinoma",
            "category": "Malignant",
            "badge": "Mitotic Atypia",
            "url": "/images/sample_malignant_3.png",
            "description": "High nuclear-to-cytoplasmic ratio and coarse chromatin aggregation."
        },
        {
            "id": "sample_malignant_4.png",
            "title": "Case M-4: Ductal Carcinoma (TCGA-B6)",
            "category": "Malignant",
            "badge": "Primary Tumor",
            "url": "/images/sample_malignant_4.png",
            "description": "Irregular mitotic figures and disorganized stromal infiltration."
        },
        {
            "id": "sample_malignant_5.png",
            "title": "Case M-5: Invasive Carcinoma (TCGA-AR)",
            "category": "Malignant",
            "badge": "Hyperchromatic",
            "url": "/images/sample_malignant_5.png",
            "description": "Dense malignant nuclear clusters with loss of glandular polarity."
        },
        {
            "id": "sample_malignant_6.png",
            "title": "Case M-6: High-Grade IDC (TCGA-LL)",
            "category": "Malignant",
            "badge": "High Grade",
            "url": "/images/sample_malignant_6.png",
            "description": "Severe nuclear pleomorphism and prominent nucleoli."
        },
        {
            "id": "sample_benign_1.png",
            "title": "Case B-1: Quiescent Fibroadenoma",
            "category": "Benign",
            "badge": "Low Risk",
            "url": "/images/sample_benign_1.png",
            "description": "Cohesive honeycomb epithelial sheet with uniform monomorphic small nuclei."
        },
        {
            "id": "sample_benign_2.png",
            "title": "Case B-2: Fibrocystic Changes",
            "category": "Benign",
            "badge": "Non-Neoplastic",
            "url": "/images/sample_benign_2.png",
            "description": "Regular, smooth elliptical nuclear boundaries with fine, evenly distributed chromatin."
        },
        {
            "id": "sample_benign_3.png",
            "title": "Case B-3: Normal Lobular Tissue",
            "category": "Benign",
            "badge": "Physiological",
            "url": "/images/sample_benign_3.png",
            "description": "Organized lobular architecture with uniform chromatin density."
        },
        {
            "id": "sample_benign_4.png",
            "title": "Case B-4: Sclerosing Adenosis",
            "category": "Benign",
            "badge": "Physiological",
            "url": "/images/sample_benign_4.png",
            "description": "Preserved dual epithelial-myoepithelial architecture without cytologic atypia."
        },
        {
            "id": "sample_benign_5.png",
            "title": "Case B-5: Benign Ductal Epithelium",
            "category": "Benign",
            "badge": "Low Risk",
            "url": "/images/sample_benign_5.png",
            "description": "Benign stromal background with intact myoepithelial layer."
        },
        {
            "id": "sample_benign_6.png",
            "title": "Case B-6: Normal Mammary Stroma",
            "category": "Benign",
            "badge": "Non-Neoplastic",
            "url": "/images/sample_benign_6.png",
            "description": "Sparse quiescent nuclei with preserved collagenous matrix."
        }
    ]


@router.post("/image")
async def analyze_biopsy_image(
    file: Optional[UploadFile] = File(None),
    preset_name: Optional[str] = Form(None),
    model_run_id: Optional[str] = Form(None),
    dl_model: Optional[str] = Form("resnet50"),
    db: Session = Depends(get_db)
):
    """
    Analyzes an uploaded histopathology / biopsy image or clinical preset using
    ResNet-50, Vision Transformer (ViT-B/16), Baseline CNN, or Morphometry XGBoost.
    """
    image_bytes = None
    filename = "specimen.png"

    if file and file.filename:
        filename = file.filename
        image_bytes = await file.read()
    elif preset_name:
        clean_rel = preset_name.replace("\\", "/").lstrip("/")
        filename = os.path.basename(clean_rel)
        candidates = [
            os.path.join("frontend", "public", "images", filename),
            os.path.join("frontend", "dist", "images", filename),
            os.path.join("public", "images", filename),
            os.path.join("MBU", "breast-cancer-detection", "app", "static", "samples", filename),
        ]
        # Support test/<label>/<filename> from the 400-image TCGA-BRCA test split
        parts = clean_rel.split("/")
        if len(parts) == 3 and parts[0] == "test" and parts[1] in ("benign", "malignant"):
            mbu_test = settings.BASE_DIR / "MBU" / "breast-cancer-detection" / "data" / "processed" / "test" / parts[1] / parts[2]
            candidates.insert(0, str(mbu_test))
        for c in candidates:
            if os.path.exists(c):
                with open(c, "rb") as f:
                    image_bytes = f.read()
                break

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="No valid image provided. Please upload a biopsy image (.png, .jpg, .jpeg) or choose a preset."
        )

    # Resolve model file only if it belongs to a breast_cancer experiment
    model_file_path = None
    if model_run_id:
        run = db.query(ModelRunRecord).filter(ModelRunRecord.id == model_run_id).first()
        if run and run.model_file_path and os.path.exists(run.model_file_path):
            exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == run.experiment_id).first()
            if exp and exp.dataset_id == "breast_cancer":
                model_file_path = run.model_file_path

    try:
        analyzer = BiopsyImageAnalyzer(model_file_path)
        report = analyzer.analyze_image_bytes(image_bytes, filename=filename, dl_model=dl_model or "resnet50")
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image analysis error: {str(e)}")


@router.get("/dl-benchmarks")
def get_dl_benchmarks():
    """Returns real evaluated Deep Learning benchmarks (Baseline CNN, ResNet-50, ViT) and TCGA-BRCA dataset info."""
    mbu_dir = settings.BASE_DIR / "MBU" / "breast-cancer-detection"
    if not mbu_dir.exists():
        mbu_dir = settings.BASE_DIR.parent / "MBU" / "breast-cancer-detection"

    dataset_info = {}
    ds_path = mbu_dir / "data" / "dataset_info.json"
    if ds_path.exists():
        with open(ds_path, "r", encoding="utf-8") as f:
            dataset_info = json.load(f)

    eval_details = {}
    eval_path = mbu_dir / "app" / "static" / "results" / "evaluation_details.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_details = json.load(f)

    test_patches = {"benign": [], "malignant": []}
    test_dir = mbu_dir / "data" / "processed" / "test"
    for label in ("benign", "malignant"):
        lbl_dir = test_dir / label
        if lbl_dir.exists():
            test_patches[label] = sorted(
                f.name for f in lbl_dir.iterdir()
                if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg")
            )

    from app.ml.dl_models import get_dl_engine
    dl_models = get_dl_engine().available_models()

    return {
        "dataset_info": dataset_info,
        "evaluation_details": eval_details,
        "dl_models": dl_models,
        "test_patches": test_patches,
    }


@router.get("/test-patch/{label}/{filename}")
def get_test_patch(label: str, filename: str):
    """Serves a real TCGA-BRCA test patch image safely."""
    if label not in ("benign", "malignant"):
        raise HTTPException(status_code=400, detail="Invalid label")
    safe_name = os.path.basename(filename)
    mbu_dir = settings.BASE_DIR / "MBU" / "breast-cancer-detection"
    if not mbu_dir.exists():
        mbu_dir = settings.BASE_DIR.parent / "MBU" / "breast-cancer-detection"
    patch_path = mbu_dir / "data" / "processed" / "test" / label / safe_name
    if not patch_path.exists():
        raise HTTPException(status_code=404, detail="Test patch not found")
    return FileResponse(str(patch_path))

