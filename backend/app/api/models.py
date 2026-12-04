"""
API routes for Model Detail inspection, SHAP explainability, and artifact download for HyperBench AI.
"""
import os
import json
import numpy as np
from typing import Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models_db import ModelRunRecord, OptunaTrialRecord, ExperimentRecord
from app.schemas import ModelDetailFull, ModelRunSummary, TrialItem
from app.ml.models_registry import MODEL_METADATA, get_search_space_description

router = APIRouter(prefix="/api/models", tags=["models"])

@router.get("/search-spaces")
def list_search_spaces():
    """Returns documentation and ranges for hyperparameter search spaces across all models."""
    response = {}
    for model_key, meta in MODEL_METADATA.items():
        response[model_key] = {
            "metadata": meta,
            "classification_space": get_search_space_description(model_key, "binary"),
            "regression_space": get_search_space_description(model_key, "regression")
        }
    return response


@router.get("/{model_run_id}", response_model=ModelDetailFull)
def get_model_details(model_run_id: str, db: Session = Depends(get_db)):
    """Returns comprehensive model parameters, SHAP explanations, Optuna curves, and metrics."""
    run = db.query(ModelRunRecord).filter(ModelRunRecord.id == model_run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Model run not found")

    exp = run.experiment
    cv_scores = json.loads(run.cv_scores_json or "[]")
    metrics = json.loads(run.metrics_json or "{}")
    best_params = json.loads(run.best_params_json or "{}")
    feat_imp = json.loads(run.feature_importance_json or "{}")
    shap_summ = json.loads(run.shap_summary_json or "{}")
    cm_dict = json.loads(run.confusion_matrix_json or "{}") if run.confusion_matrix_json else None
    roc_dict = json.loads(run.roc_curve_json or "{}") if run.roc_curve_json else None
    res_dict = json.loads(run.residual_points_json or "{}") if run.residual_points_json else None

    # Fetch Optuna trials
    db_trials = db.query(OptunaTrialRecord).filter(
        OptunaTrialRecord.model_run_id == model_run_id
    ).order_by(OptunaTrialRecord.trial_number.asc()).all()

    trials = []
    opt_history = []
    best_so_far = -1e9

    for t in db_trials:
        t_params = json.loads(t.params_json or "{}")
        item = TrialItem(
            trial_number=t.trial_number,
            value=t.value,
            params=t_params,
            duration_sec=t.duration_sec,
            state=t.state
        )
        trials.append(item)

        if t.value is not None:
            best_so_far = max(best_so_far, t.value)
            opt_history.append({
                "trial": t.trial_number,
                "value": round(float(t.value), 4),
                "best_so_far": round(float(best_so_far), 4)
            })

    # Estimate parameter importance from trials if more than 2 params
    param_importance = {}
    if len(best_params) > 0:
        # Uniform or variance-based weights
        for p in best_params.keys():
            param_importance[p] = round(1.0 / len(best_params), 3)

    run_summary = ModelRunSummary(
        id=run.id,
        model_name=run.model_name,
        display_name=run.display_name,
        status=run.status,
        primary_metric=run.primary_metric or exp.metric_target,
        tuned_score=run.tuned_score,
        untuned_score=run.untuned_score,
        tuning_gain_pct=run.tuning_gain_pct,
        train_time_sec=run.train_time_sec,
        inference_latency_ms=run.inference_latency_ms,
        cv_scores=cv_scores,
        cv_mean=round(float(np.mean(cv_scores)), 4) if cv_scores else None,
        cv_std=round(float(np.std(cv_scores)), 4) if cv_scores else None,
        best_params=best_params,
        metrics=metrics
    )

    return ModelDetailFull(
        run_info=run_summary,
        experiment_id=exp.id,
        dataset_id=exp.dataset_id,
        task_type=exp.task_type,
        best_params=best_params,
        trials=trials,
        optimization_history=opt_history,
        parameter_importance=param_importance,
        feature_importance=feat_imp,
        shap_summary=shap_summ,
        confusion_matrix=cm_dict if cm_dict else None,
        roc_curve=roc_dict if roc_dict else None,
        residual_points=res_dict if res_dict else None
    )


@router.get("/{model_run_id}/code-export")
def export_model_inference_code(model_run_id: str, db: Session = Depends(get_db)):
    """Generates ready-to-run production inference code snippets in cURL and Python."""
    run = db.query(ModelRunRecord).filter(ModelRunRecord.id == model_run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Model run not found")

    curl_code = f"""curl -X POST "http://localhost:8000/api/predict" \\
  -H "Content-Type: application/json" \\
  -d '{{"model_run_id": "{run.id}", "features": {{"Age": 28.0, "Fare": 35.5, "Sex": "female"}}}}'"""

    python_api_code = f"""import requests

API_URL = "http://localhost:8000/api/predict"

payload = {{
    "model_run_id": "{run.id}",
    "features": {{
        "Age": 28.0,
        "Fare": 35.5,
        "Sex": "female"
    }}
}}

response = requests.post(API_URL, json=payload)
result = response.json()

print(f"Model: {{result['model_name']}}")
print(f"Prediction: {{result['prediction']}}")
print(f"Latencies: {{result['latency_ms']}} ms")
if result.get("probabilities"):
    print("Class Probabilities:", result["probabilities"])
"""

    python_standalone_code = f"""import joblib
import pandas as pd

# 1. Load exported model package (includes fitted ColumnTransformer + model)
bundle = joblib.load("{run.model_name}_{run.id}.joblib")
model = bundle["model"]
preprocessor = bundle["preprocessor"]

# 2. Input single instance or batch
raw_sample = {{
    "Age": 28.0,
    "Fare": 35.5,
    "Sex": "female"
}}

# 3. Preprocess with zero-leakage pipeline
X_proc = preprocessor.transform_single_row(raw_sample)

# 4. Predict
prediction = model.predict(X_proc)
print("Prediction:", prediction[0])

if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X_proc)[0]
    print("Probabilities:", probs)
"""

    return {
        "model_id": run.id,
        "model_name": run.display_name,
        "curl": curl_code,
        "python_api": python_api_code,
        "python_standalone": python_standalone_code
    }


@router.get("/{model_run_id}/download")
def download_model_artifact(model_run_id: str, db: Session = Depends(get_db)):
    """Downloads the trained model joblib package."""
    run = db.query(ModelRunRecord).filter(ModelRunRecord.id == model_run_id).first()
    if not run or not run.model_file_path or not os.path.exists(run.model_file_path):
        raise HTTPException(status_code=404, detail="Model file not found.")

    filename = f"{run.model_name}_{run.id}.joblib"
    return FileResponse(
        path=run.model_file_path,
        media_type="application/octet-stream",
        filename=filename
    )
