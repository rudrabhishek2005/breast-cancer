"""
Pydantic schemas for HyperBench AI API.
"""
from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field

# ----------------- Datasets -----------------
class DatasetInfo(BaseModel):
    id: str
    name: str
    task_type: str  # binary, multiclass, regression
    target_col: str
    n_rows: int
    n_cols: int
    description: str
    is_custom: bool = False
    created_at: Optional[datetime] = None

class FeatureStat(BaseModel):
    column: str
    data_type: str
    non_null_count: int
    missing_count: int
    missing_pct: float
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    q25: Optional[float] = None
    median: Optional[float] = None
    q75: Optional[float] = None
    max: Optional[float] = None
    unique_count: int
    skewness: Optional[float] = None
    distribution_bins: Optional[List[Dict[str, Any]]] = None

class EDAResponse(BaseModel):
    dataset_info: DatasetInfo
    shape: List[int]
    memory_usage_kb: float
    target_distribution: Dict[str, Any]
    feature_statistics: List[FeatureStat]
    correlation_matrix: Dict[str, Dict[str, float]]
    preview_rows: List[Dict[str, Any]]
    columns: List[str]
    numerical_columns: List[str]
    categorical_columns: List[str]

class UploadDatasetRequest(BaseModel):
    name: str
    task_type: str
    target_col: str
    description: Optional[str] = ""

# ----------------- Training & Experiments -----------------
class StartTrainingRequest(BaseModel):
    dataset_id: str
    selected_models: List[str] = Field(
        default=["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost", "hist_gradient_boosting", "pytorch_mlp"]
    )
    n_trials: int = 25
    cv_folds: int = 5
    metric_target: Optional[str] = None  # None -> auto pick f1/roc_auc/r2
    include_ensemble: bool = True

class TrialItem(BaseModel):
    trial_number: int
    value: Optional[float]
    params: Dict[str, Any]
    duration_sec: float
    state: str

class ModelRunSummary(BaseModel):
    id: str
    model_name: str
    display_name: str
    status: str
    primary_metric: str
    tuned_score: Optional[float]
    untuned_score: Optional[float]
    tuning_gain_pct: Optional[float]
    train_time_sec: float
    inference_latency_ms: float
    cv_scores: List[float] = []
    cv_mean: Optional[float] = None
    cv_std: Optional[float] = None
    best_params: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    rank: Optional[int] = None

class ExperimentDetail(BaseModel):
    id: str
    dataset_id: str
    name: str
    task_type: str
    metric_target: str
    n_trials: int
    cv_folds: int
    status: str
    best_model_name: Optional[str]
    best_score: Optional[float]
    summary_text: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]
    model_runs: List[ModelRunSummary] = []

class TrainingProgressEvent(BaseModel):
    experiment_id: str
    current_model: str
    stage: str  # baseline, tuning, final_fit, explainability, complete
    progress_pct: float
    log_message: str
    trial_update: Optional[TrialItem] = None
    model_completed: Optional[ModelRunSummary] = None

# ----------------- Model Details & Explainability -----------------
class ModelDetailFull(BaseModel):
    run_info: ModelRunSummary
    experiment_id: str
    dataset_id: str
    task_type: str
    best_params: Dict[str, Any]
    trials: List[TrialItem]
    optimization_history: List[Dict[str, Any]]
    parameter_importance: Dict[str, float]
    feature_importance: Dict[str, float]
    shap_summary: Dict[str, Any]
    confusion_matrix: Optional[Dict[str, Any]] = None
    roc_curve: Optional[Dict[str, Any]] = None
    residual_points: Optional[Dict[str, Any]] = None

# ----------------- Significance & Comparisons -----------------
class SignificanceTestResult(BaseModel):
    model_a: str
    model_b: str
    t_stat: Optional[float]
    t_p_value: Optional[float]
    wilcoxon_stat: Optional[float]
    wilcoxon_p_value: Optional[float]
    is_significant: bool
    summary: str

class ComparisonDashboardData(BaseModel):
    experiment_id: str
    dataset_name: str
    task_type: str
    metric_target: str
    leaderboard: List[ModelRunSummary]
    radar_data: List[Dict[str, Any]]
    cross_dataset_matrix: Optional[Dict[str, Dict[str, float]]] = None
    significance_matrix: List[SignificanceTestResult]
    executive_summary: str
    roc_curves: Optional[Dict[str, Any]] = None
    residuals: Optional[Dict[str, Any]] = None

# ----------------- Predictions -----------------
class PredictionRequest(BaseModel):
    model_run_id: str
    features: Dict[str, Any]

class PredictionResponse(BaseModel):
    model_run_id: str
    model_name: str
    task_type: str
    prediction: Any
    probabilities: Optional[Dict[str, float]] = None
    confidence_interval: Optional[Dict[str, float]] = None
    latency_ms: float
    local_waterfall: Optional[List[Dict[str, Any]]] = None
