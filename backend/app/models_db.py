"""
SQLAlchemy ORM models for HyperBench AI.
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, ForeignKey, Boolean
)
from sqlalchemy.orm import relationship
from app.database import Base

class DatasetRecord(Base):
    __tablename__ = "datasets"

    id = Column(String(64), primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    task_type = Column(String(32), nullable=False)  # binary, multiclass, regression
    target_col = Column(String(64), nullable=False)
    file_path = Column(String(256), nullable=False)
    n_rows = Column(Integer, default=0)
    n_cols = Column(Integer, default=0)
    description = Column(Text, default="")
    is_custom = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    experiments = relationship("ExperimentRecord", back_populates="dataset", cascade="all, delete-orphan")


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id = Column(String(64), primary_key=True, index=True)
    dataset_id = Column(String(64), ForeignKey("datasets.id"), nullable=False)
    name = Column(String(128), nullable=False)
    task_type = Column(String(32), nullable=False)
    metric_target = Column(String(64), nullable=False)
    n_trials = Column(Integer, default=25)
    cv_folds = Column(Integer, default=5)
    status = Column(String(32), default="pending")  # pending, running, completed, failed
    best_model_name = Column(String(64), nullable=True)
    best_score = Column(Float, nullable=True)
    summary_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

    dataset = relationship("DatasetRecord", back_populates="experiments")
    model_runs = relationship("ModelRunRecord", back_populates="experiment", cascade="all, delete-orphan")


class ModelRunRecord(Base):
    __tablename__ = "model_runs"

    id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(64), ForeignKey("experiments.id"), nullable=False)
    model_name = Column(String(64), nullable=False)  # e.g., 'xgboost', 'random_forest'
    display_name = Column(String(64), nullable=False)
    status = Column(String(32), default="pending")  # pending, running, completed, failed
    
    # Scores
    primary_metric = Column(String(32), default="f1")
    tuned_score = Column(Float, nullable=True)
    untuned_score = Column(Float, nullable=True)
    tuning_gain_pct = Column(Float, nullable=True)
    
    # Timing
    train_time_sec = Column(Float, default=0.0)
    inference_latency_ms = Column(Float, default=0.0)
    
    # JSON payloads
    best_params_json = Column(Text, default="{}")
    metrics_json = Column(Text, default="{}")
    cv_scores_json = Column(Text, default="[]")
    feature_importance_json = Column(Text, default="{}")
    shap_summary_json = Column(Text, default="{}")
    roc_curve_json = Column(Text, default="{}")
    residual_points_json = Column(Text, default="{}")
    confusion_matrix_json = Column(Text, default="{}")
    model_file_path = Column(String(256), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)

    experiment = relationship("ExperimentRecord", back_populates="model_runs")
    trials = relationship("OptunaTrialRecord", back_populates="model_run", cascade="all, delete-orphan")


class OptunaTrialRecord(Base):
    __tablename__ = "optuna_trials"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_run_id = Column(String(64), ForeignKey("model_runs.id"), nullable=False)
    trial_number = Column(Integer, nullable=False)
    value = Column(Float, nullable=True)
    params_json = Column(Text, default="{}")
    duration_sec = Column(Float, default=0.0)
    state = Column(String(32), default="COMPLETE")  # COMPLETE, PRUNED, FAIL
    created_at = Column(DateTime, default=datetime.utcnow)

    model_run = relationship("ModelRunRecord", back_populates="trials")
