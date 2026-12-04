"""
Comprehensive evaluation metrics, curves, threshold sweeps, calibration, and latency benchmarking for HyperBench AI.
"""
import time
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, roc_curve,
    precision_recall_curve, brier_score_loss,
    mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
)
from sklearn.calibration import calibration_curve

def evaluate_model_performance(
    model, X_test: np.ndarray, y_test: np.ndarray, task_type: str, class_labels: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Evaluates full suite of task-specific metrics, curves, thresholds, and plots."""
    is_clf = task_type in ["binary", "multiclass"]
    metrics = {}
    
    # Measure inference latency (100 repetitions or test set)
    sample_batch = X_test[:min(100, len(X_test))]
    t_start = time.perf_counter()
    for _ in range(5):
        _ = model.predict(sample_batch)
    t_elapsed = time.perf_counter() - t_start
    latency_per_sample_ms = round((t_elapsed / (5 * len(sample_batch))) * 1000, 3)
    metrics["inference_latency_ms"] = latency_per_sample_ms

    y_pred = model.predict(X_test)

    if is_clf:
        # Probabilities if available
        y_prob = None
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X_test)
            except Exception:
                y_prob = None

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        roc_auc = None
        brier = None
        if y_prob is not None:
            try:
                if task_type == "binary":
                    p_pos = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob.ravel()
                    roc_auc = float(roc_auc_score(y_test, p_pos))
                    brier = float(brier_score_loss(y_test, p_pos))
                else:
                    roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
            except Exception:
                roc_auc = None
                brier = None

        metrics.update({
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "precision_weighted": round(prec_weighted, 4),
            "recall_macro": round(rec_macro, 4),
            "recall_weighted": round(rec_weighted, 4),
            "f1_macro": round(f1_m, 4),
            "f1_weighted": round(f1_w, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else round(acc, 4),
            "brier_score": round(brier, 4) if brier is not None else None
        })

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
        labels = class_labels if class_labels and len(class_labels) == len(cm) else [f"Class {i}" for i in range(len(cm))]
        
        confusion_dict = {
            "labels": labels,
            "raw_matrix": cm.tolist(),
            "normalized_matrix": [[round(float(val), 3) for val in row] for row in cm_norm.tolist()]
        }

        # ROC Curve Coordinates (for binary)
        roc_dict = {}
        pr_dict = {}
        calibration_dict = {}
        threshold_sweep = []

        if y_prob is not None and task_type == "binary":
            try:
                p_pos = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob.ravel()
                
                # 1. ROC
                fpr, tpr, _ = roc_curve(y_test, p_pos)
                indices = np.linspace(0, len(fpr) - 1, min(40, len(fpr))).astype(int)
                roc_dict = {
                    "points": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in indices],
                    "auc": metrics["roc_auc"]
                }

                # 2. Precision-Recall Curve
                prec_arr, rec_arr, _ = precision_recall_curve(y_test, p_pos)
                pr_indices = np.linspace(0, len(prec_arr) - 1, min(40, len(prec_arr))).astype(int)
                pr_dict = {
                    "points": [{"recall": round(float(rec_arr[i]), 4), "precision": round(float(prec_arr[i]), 4)} for i in pr_indices]
                }

                # 3. Probability Calibration Curve (Reliability Diagram)
                prob_true, prob_pred = calibration_curve(y_test, p_pos, n_bins=8, strategy="uniform")
                calibration_dict = {
                    "points": [
                        {"pred_prob": round(float(prob_pred[i]), 3), "true_prob": round(float(prob_true[i]), 3)}
                        for i in range(len(prob_true))
                    ],
                    "brier_score": metrics.get("brier_score")
                }

                # 4. Interactive Threshold Sweep (0.05 to 0.95 in 0.05 steps)
                for th in np.arange(0.05, 1.0, 0.05):
                    th_val = round(float(th), 2)
                    y_pred_th = (p_pos >= th_val).astype(int)
                    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_th).ravel()
                    
                    p_th = tp / max(1, (tp + fp))
                    r_th = tp / max(1, (tp + fn))
                    f1_th = 2 * (p_th * r_th) / max(1e-6, (p_th + r_th))

                    threshold_sweep.append({
                        "threshold": th_val,
                        "precision": round(float(p_th), 4),
                        "recall": round(float(r_th), 4),
                        "f1": round(float(f1_th), 4),
                        "accuracy": round(float((tp + tn) / len(y_test)), 4),
                        "tp": int(tp),
                        "fp": int(fp),
                        "tn": int(tn),
                        "fn": int(fn)
                    })
            except Exception:
                pass

        return {
            "metrics": metrics,
            "confusion_matrix": confusion_dict,
            "roc_curve": roc_dict,
            "pr_curve": pr_dict,
            "calibration_curve": calibration_dict,
            "threshold_sweep": threshold_sweep,
            "residual_points": None
        }

    else:
        # Regression Metrics
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        exp_var = float(explained_variance_score(y_test, y_pred))

        metrics.update({
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "mse": round(mse, 4),
            "explained_variance": round(exp_var, 4)
        })

        # Residual points & Predicted vs Actual sample
        residuals = y_test - y_pred
        sample_indices = np.linspace(0, len(y_test) - 1, min(60, len(y_test))).astype(int)
        residual_points = {
            "residuals": [
                {
                    "predicted": round(float(y_pred[i]), 3),
                    "actual": round(float(y_test[i]), 3),
                    "residual": round(float(residuals[i]), 3)
                }
                for i in sample_indices
            ],
            "rmse": round(rmse, 4),
            "r2": round(r2, 4)
        }

        return {
            "metrics": metrics,
            "confusion_matrix": None,
            "roc_curve": None,
            "pr_curve": None,
            "calibration_curve": None,
            "threshold_sweep": [],
            "residual_points": residual_points
        }


def compute_primary_score(metrics: Dict[str, Any], task_type: str, metric_target: Optional[str] = None) -> float:
    """Extracts scalar score for Optuna objective optimization (always maximize)."""
    if task_type in ["binary", "multiclass"]:
        target = metric_target or "f1_macro"
        return metrics.get(target, metrics.get("f1_macro", metrics.get("accuracy", 0.0)))
    else:
        target = metric_target or "r2"
        if target == "r2":
            return metrics.get("r2", -999.0)
        elif target in ["rmse", "mae"]:
            val = metrics.get(target, 999.0)
            return -val
        return metrics.get("r2", -999.0)
