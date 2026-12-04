"""
API routes for Experiment management, leaderboards, and dashboard comparisons.
"""
import json
import numpy as np
from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models_db import ExperimentRecord, ModelRunRecord, DatasetRecord
from app.schemas import ExperimentDetail, ModelRunSummary, ComparisonDashboardData
from app.ml.statistical_tests import compute_pairwise_significance

router = APIRouter(prefix="/api/experiments", tags=["experiments"])

@router.get("", response_model=List[Dict[str, Any]])
def list_experiments(db: Session = Depends(get_db)):
    """Returns all experiments sorted by creation time."""
    records = db.query(ExperimentRecord).order_by(ExperimentRecord.created_at.desc()).all()
    results = []
    for exp in records:
        dataset_name = exp.dataset.name if exp.dataset else exp.dataset_id
        results.append({
            "id": exp.id,
            "dataset_id": exp.dataset_id,
            "dataset_name": dataset_name,
            "name": exp.name,
            "task_type": exp.task_type,
            "metric_target": exp.metric_target,
            "n_trials": exp.n_trials,
            "cv_folds": exp.cv_folds,
            "status": exp.status,
            "best_model_name": exp.best_model_name,
            "best_score": exp.best_score,
            "created_at": exp.created_at,
            "completed_at": exp.completed_at
        })
    return results


@router.get("/{experiment_id}", response_model=ExperimentDetail)
def get_experiment_detail(experiment_id: str, db: Session = Depends(get_db)):
    """Returns detailed metadata and runs for an experiment."""
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs = db.query(ModelRunRecord).filter(ModelRunRecord.experiment_id == experiment_id).all()
    # Sort runs by score descending
    sorted_runs = sorted(runs, key=lambda x: x.tuned_score or -999.0, reverse=True)

    run_summaries = []
    for rank, r in enumerate(sorted_runs, 1):
        cv_scores = json.loads(r.cv_scores_json or "[]")
        metrics = json.loads(r.metrics_json or "{}")
        best_params = json.loads(r.best_params_json or "{}")

        run_summaries.append(ModelRunSummary(
            id=r.id,
            model_name=r.model_name,
            display_name=r.display_name,
            status=r.status,
            primary_metric=r.primary_metric or exp.metric_target,
            tuned_score=r.tuned_score,
            untuned_score=r.untuned_score,
            tuning_gain_pct=r.tuning_gain_pct,
            train_time_sec=r.train_time_sec,
            inference_latency_ms=r.inference_latency_ms,
            cv_scores=cv_scores,
            cv_mean=round(float(np.mean(cv_scores)), 4) if cv_scores else None,
            cv_std=round(float(np.std(cv_scores)), 4) if cv_scores else None,
            best_params=best_params,
            metrics=metrics,
            rank=rank if r.status == "completed" else None
        ))

    return ExperimentDetail(
        id=exp.id,
        dataset_id=exp.dataset_id,
        name=exp.name,
        task_type=exp.task_type,
        metric_target=exp.metric_target,
        n_trials=exp.n_trials,
        cv_folds=exp.cv_folds,
        status=exp.status,
        best_model_name=exp.best_model_name,
        best_score=exp.best_score,
        summary_text=exp.summary_text,
        created_at=exp.created_at,
        completed_at=exp.completed_at,
        model_runs=run_summaries
    )


@router.get("/{experiment_id}/dashboard", response_model=ComparisonDashboardData)
def get_comparison_dashboard(experiment_id: str, db: Session = Depends(get_db)):
    """Builds unified multi-model comparison charts, radar coordinates, significance tests, and cross-dataset matrix."""
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    runs = db.query(ModelRunRecord).filter(
        ModelRunRecord.experiment_id == experiment_id,
        ModelRunRecord.status == "completed"
    ).all()
    if not runs:
        raise HTTPException(status_code=400, detail="Experiment has no completed model runs yet.")

    # Sort leaderboard
    sorted_runs = sorted(runs, key=lambda x: x.tuned_score or -999.0, reverse=True)
    leaderboard = []
    cv_scores_map = {}
    display_names = {}
    roc_curves_combined = {}
    residuals_combined = {}

    for rank, r in enumerate(sorted_runs, 1):
        cv_s = json.loads(r.cv_scores_json or "[]")
        metrics = json.loads(r.metrics_json or "{}")
        best_p = json.loads(r.best_params_json or "{}")
        roc_c = json.loads(r.roc_curve_json or "{}")
        res_p = json.loads(r.residual_points_json or "{}")

        cv_scores_map[r.model_name] = cv_s
        display_names[r.model_name] = r.display_name

        if roc_c and "points" in roc_c:
            roc_curves_combined[r.display_name] = roc_c

        if res_p and "residuals" in res_p:
            residuals_combined[r.display_name] = res_p["residuals"]

        leaderboard.append(ModelRunSummary(
            id=r.id,
            model_name=r.model_name,
            display_name=r.display_name,
            status=r.status,
            primary_metric=r.primary_metric or exp.metric_target,
            tuned_score=r.tuned_score,
            untuned_score=r.untuned_score,
            tuning_gain_pct=r.tuning_gain_pct,
            train_time_sec=r.train_time_sec,
            inference_latency_ms=r.inference_latency_ms,
            cv_scores=cv_s,
            cv_mean=round(float(np.mean(cv_s)), 4) if cv_s else None,
            cv_std=round(float(np.std(cv_s)), 4) if cv_s else None,
            best_params=best_p,
            metrics=metrics,
            rank=rank
        ))

    # 1. Radar Chart Data (5 axes normalized to 0-100)
    # Axes: [Performance, Robustness, Precision/MAE, Speed, TuningGain]
    radar_data = []
    max_score = max([r.tuned_score or 0.0 for r in leaderboard]) or 1.0
    min_lat = min([r.inference_latency_ms or 0.1 for r in leaderboard]) or 0.1

    for r in leaderboard:
        # Latency score: 100 is fastest
        speed_score = min(100.0, max(20.0, round((min_lat / max(0.01, r.inference_latency_ms)) * 100, 1)))
        
        # Stability: 100 - (std * 200)
        cv_std_val = r.cv_std or 0.02
        stability_score = max(20.0, min(100.0, round(100.0 - (cv_std_val * 400.0), 1)))

        # Primary Performance scaled
        perf_score = max(10.0, min(100.0, round((float(r.tuned_score or 0.0) / max(0.01, max_score)) * 100, 1)))
        
        # Tuning Gain scaled
        gain_score = max(10.0, min(100.0, round(50.0 + (float(r.tuning_gain_pct or 0.0) * 5.0), 1)))

        radar_data.append({
            "model": r.display_name,
            "Accuracy_Score": perf_score,
            "Speed": speed_score,
            "Stability": stability_score,
            "Tuning_Gain": gain_score,
            "Efficiency": round((speed_score + stability_score) / 2, 1)
        })

    # 2. Cross-Dataset Performance Matrix (Model × Dataset)
    cross_matrix: Dict[str, Dict[str, float]] = {}
    all_completed_exps = db.query(ExperimentRecord).filter(ExperimentRecord.status == "completed").all()
    for e in all_completed_exps:
        d_name = e.dataset.name if e.dataset else e.dataset_id
        for run in e.model_runs:
            if run.status == "completed" and run.tuned_score is not None:
                if run.display_name not in cross_matrix:
                    cross_matrix[run.display_name] = {}
                cross_matrix[run.display_name][d_name] = round(float(run.tuned_score), 3)

    # 3. Statistical Significance
    sig_results = compute_pairwise_significance(cv_scores_map, display_names)

    return ComparisonDashboardData(
        experiment_id=exp.id,
        dataset_name=exp.dataset.name if exp.dataset else exp.dataset_id,
        task_type=exp.task_type,
        metric_target=exp.metric_target,
        leaderboard=leaderboard,
        radar_data=radar_data,
        cross_dataset_matrix=cross_matrix,
        significance_matrix=sig_results,
        executive_summary=exp.summary_text or "Benchmark completed successfully.",
        roc_curves=roc_curves_combined if roc_curves_combined else None,
        residuals=residuals_combined if residuals_combined else None
    )
