"""
API routes for exporting benchmark results to CSV, JSON, and Executive Reports for HyperBench AI.
"""
import io
import json
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models_db import ExperimentRecord, ModelRunRecord

router = APIRouter(prefix="/api/export", tags=["export"])

@router.get("/{experiment_id}/csv")
def export_leaderboard_csv(experiment_id: str, db: Session = Depends(get_db)):
    """Exports benchmark leaderboard table as a downloadable CSV."""
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs = db.query(ModelRunRecord).filter(
        ModelRunRecord.experiment_id == experiment_id,
        ModelRunRecord.status == "completed"
    ).all()

    sorted_runs = sorted(runs, key=lambda x: x.tuned_score or -999.0, reverse=True)
    rows = []
    for rank, r in enumerate(sorted_runs, 1):
        metrics = json.loads(r.metrics_json or "{}")
        row = {
            "Rank": rank,
            "Model": r.display_name,
            "Primary Metric": exp.metric_target,
            "Tuned Score": r.tuned_score,
            "Untuned Score": r.untuned_score,
            "Tuning Gain (%)": r.tuning_gain_pct,
            "Train Time (s)": r.train_time_sec,
            "Inference Latency (ms)": r.inference_latency_ms
        }
        # Flatten other metrics
        for k, v in metrics.items():
            if k not in ["inference_latency_ms"]:
                row[f"Metric_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    stream = io.StringIO()
    df.to_csv(stream, index=False)
    
    filename = f"hyperbench_leaderboard_{experiment_id}.csv"
    return Response(
        content=stream.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@router.get("/{experiment_id}/json")
def export_experiment_json(experiment_id: str, db: Session = Depends(get_db)):
    """Exports complete experiment run history, hyperparameters, and metrics as JSON."""
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs = db.query(ModelRunRecord).filter(ModelRunRecord.experiment_id == experiment_id).all()
    payload = {
        "experiment_id": exp.id,
        "dataset_name": exp.dataset.name if exp.dataset else exp.dataset_id,
        "task_type": exp.task_type,
        "metric_target": exp.metric_target,
        "n_trials": exp.n_trials,
        "cv_folds": exp.cv_folds,
        "best_model_name": exp.best_model_name,
        "best_score": exp.best_score,
        "executive_summary": exp.summary_text,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
        "models": []
    }

    for r in runs:
        payload["models"].append({
            "model_name": r.model_name,
            "display_name": r.display_name,
            "status": r.status,
            "tuned_score": r.tuned_score,
            "untuned_score": r.untuned_score,
            "tuning_gain_pct": r.tuning_gain_pct,
            "train_time_sec": r.train_time_sec,
            "inference_latency_ms": r.inference_latency_ms,
            "best_params": json.loads(r.best_params_json or "{}"),
            "metrics": json.loads(r.metrics_json or "{}"),
            "cv_scores": json.loads(r.cv_scores_json or "[]"),
            "feature_importance": json.loads(r.feature_importance_json or "{}")
        })

    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename=hyperbench_report_{experiment_id}.json"}
    )
