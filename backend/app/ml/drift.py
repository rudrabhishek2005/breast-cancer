"""
Data Drift and Distribution Shift detection engine for HyperBench AI.
Uses Kolmogorov-Smirnov 2-sample tests and Population Stability Index (PSI).
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from scipy.stats import ks_2samp
from app.ml.datasets import load_dataset_df
from app.ml.preprocessor import TabularPreprocessor

def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """Calculates Population Stability Index (PSI) between two distributions."""
    try:
        clean_exp = expected[~np.isnan(expected)]
        clean_act = actual[~np.isnan(actual)]
        if len(clean_exp) == 0 or len(clean_act) == 0:
            return 0.0

        percentiles = np.linspace(0, 100, num_buckets + 1)
        breakpoints = np.percentile(clean_exp, percentiles)
        breakpoints[0] -= 1e-5
        breakpoints[-1] += 1e-5

        exp_counts = np.histogram(clean_exp, bins=breakpoints)[0]
        act_counts = np.histogram(clean_act, bins=breakpoints)[0]

        exp_pct = np.maximum(exp_counts / len(clean_exp), 1e-4)
        act_pct = np.maximum(act_counts / len(clean_act), 1e-4)

        psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
        return float(round(psi, 4))
    except Exception:
        return 0.0


def analyze_dataset_drift(dataset_id: str, custom_path: str = None) -> Dict[str, Any]:
    """Analyzes feature distribution drift between Train and Test splits."""
    df, meta = load_dataset_df(dataset_id, custom_path)
    target_col = meta.get("target_col", df.columns[-1])
    task_type = meta.get("task_type", "binary")

    prep = TabularPreprocessor(target_col, task_type, test_size=0.25, random_state=42)
    X_raw, y_raw = prep.prepare_data(df)

    # Train test split on raw dataframe
    from sklearn.model_selection import train_test_split
    stratify = y_raw if task_type != "regression" else None
    train_df, test_df = train_test_split(X_raw, test_size=0.25, random_state=42, stratify=stratify)

    feature_drifts = []
    drift_detected_count = 0

    num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()

    for col in X_raw.columns:
        s_train = train_df[col].dropna()
        s_test = test_df[col].dropna()

        if col in num_cols:
            train_vals = s_train.to_numpy(dtype=float)
            test_vals = s_test.to_numpy(dtype=float)

            # KS 2-sample test
            ks_res = ks_2samp(train_vals, test_vals)
            ks_stat = round(float(ks_res.statistic), 4)
            p_val = round(float(ks_res.pvalue), 4)
            is_drift = p_val < 0.05
            if is_drift:
                drift_detected_count += 1

            psi_val = calculate_psi(train_vals, test_vals)

            # Distribution histogram coordinates for visual overlay
            min_v = min(train_vals.min(), test_vals.min())
            max_v = max(train_vals.max(), test_vals.max())
            bins = np.linspace(min_v, max_v, 9)
            tr_counts, _ = np.histogram(train_vals, bins=bins)
            te_counts, _ = np.histogram(test_vals, bins=bins)

            hist_data = [
                {
                    "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                    "train_pct": round((tr_counts[i] / len(train_vals)) * 100, 1),
                    "test_pct": round((te_counts[i] / len(test_vals)) * 100, 1),
                }
                for i in range(len(tr_counts))
            ]

            feature_drifts.append({
                "feature": col,
                "type": "numeric",
                "test_name": "Kolmogorov-Smirnov (KS)",
                "statistic": ks_stat,
                "p_value": p_val,
                "psi": psi_val,
                "drift_status": "Drift Detected" if is_drift else "Stable",
                "is_drift": is_drift,
                "train_mean": round(float(train_vals.mean()), 3),
                "test_mean": round(float(test_vals.mean()), 3),
                "histogram": hist_data
            })
        else:
            # Categorical frequency comparison
            tr_vc = s_train.value_counts(normalize=True).to_dict()
            te_vc = s_test.value_counts(normalize=True).to_dict()
            all_cats = list(set(list(tr_vc.keys()) + list(te_vc.keys())))

            hist_data = [
                {
                    "bin": str(c),
                    "train_pct": round(tr_vc.get(c, 0.0) * 100, 1),
                    "test_pct": round(te_vc.get(c, 0.0) * 100, 1)
                }
                for c in all_cats[:6]
            ]

            # Maximum absolute percentage difference
            max_diff = max([abs(tr_vc.get(c, 0.0) - te_vc.get(c, 0.0)) for c in all_cats]) if all_cats else 0.0
            is_drift = max_diff > 0.15
            if is_drift:
                drift_detected_count += 1

            feature_drifts.append({
                "feature": col,
                "type": "categorical",
                "test_name": "Max Frequency Delta",
                "statistic": round(max_diff, 4),
                "p_value": round(1.0 - max_diff, 4),
                "psi": 0.0,
                "drift_status": "Drift Detected" if is_drift else "Stable",
                "is_drift": is_drift,
                "train_mean": None,
                "test_mean": None,
                "histogram": hist_data
            })

    total_features = len(feature_drifts)
    drift_share_pct = round((drift_detected_count / max(1, total_features)) * 100, 1)

    return {
        "dataset_id": dataset_id,
        "dataset_name": meta.get("name", dataset_id),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "drift_detected_features": drift_detected_count,
        "total_features": total_features,
        "drift_share_pct": drift_share_pct,
        "overall_status": "Warning: Drift Detected" if drift_detected_count > 0 else "Optimal: Distributions Stable",
        "features": feature_drifts
    }
