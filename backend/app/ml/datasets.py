"""
Dataset management and Automatic EDA for HyperBench AI.
"""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
from app.config import settings

# Predefined metadata for built-in datasets
BUILTIN_DATASETS = {
    "breast_cancer": {
        "id": "breast_cancer",
        "name": "Breast Cancer (Biopsy & Histology)",
        "task_type": "binary",
        "target_col": "diagnosis",
        "file_path": str(settings.DATA_DIR / "breast_cancer.csv"),
        "description": "Clinical Fine-Needle Aspirate (FNA) nuclear morphometry measurements to classify Malignant vs. Benign breast lesions with 97%+ accuracy.",
        "is_custom": False,
    },
    "titanic": {
        "id": "titanic",
        "name": "Titanic Survival",
        "task_type": "binary",
        "target_col": "Survived",
        "file_path": str(settings.DATA_DIR / "titanic.csv"),
        "description": "Predict passenger survival on the Titanic based on demographic and voyage attributes.",
        "is_custom": False,
    },
    "california_housing": {
        "id": "california_housing",
        "name": "California Housing",
        "task_type": "regression",
        "target_col": "MedHouseVal",
        "file_path": str(settings.DATA_DIR / "california_housing.csv"),
        "description": "Predict median house values for California districts derived from the 1990 U.S. Census.",
        "is_custom": False,
    },
    "wine_quality": {
        "id": "wine_quality",
        "name": "Wine Recognition",
        "task_type": "multiclass",
        "target_col": "cultivar",
        "file_path": str(settings.DATA_DIR / "wine_quality.csv"),
        "description": "Classify wine cultivars using 13 chemical constituents from Italian wine samples.",
        "is_custom": False,
    }
}


def load_dataset_df(dataset_id: str, custom_path: str = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Loads a dataset as a pandas DataFrame alongside its metadata."""
    if custom_path and os.path.exists(custom_path):
        meta = {
            "id": dataset_id,
            "name": dataset_id.replace("_", " ").title(),
            "file_path": custom_path,
            "is_custom": True
        }
        df = pd.read_csv(custom_path)
        return df, meta

    if dataset_id in BUILTIN_DATASETS:
        meta = BUILTIN_DATASETS[dataset_id]
        if not os.path.exists(meta["file_path"]):
            # Generate if missing
            from app.ml.init_data import generate_datasets_if_needed
            generate_datasets_if_needed()
        df = pd.read_csv(meta["file_path"])
        return df, meta

    # Fallback search in data directory
    candidate = settings.DATA_DIR / f"{dataset_id}.csv"
    if candidate.exists():
        df = pd.read_csv(candidate)
        meta = {
            "id": dataset_id,
            "name": dataset_id.replace("_", " ").title(),
            "file_path": str(candidate),
            "is_custom": False
        }
        return df, meta

    raise FileNotFoundError(f"Dataset with ID '{dataset_id}' not found.")


def compute_automatic_eda(df: pd.DataFrame, target_col: str, task_type: str) -> Dict[str, Any]:
    """Computes comprehensive Exploratory Data Analysis metrics."""
    n_rows, n_cols = df.shape
    mem_kb = round(df.memory_usage(deep=True).sum() / 1024, 2)
    
    # Identify column types
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Feature statistics
    feature_stats = []
    for col in df.columns:
        series = df[col]
        non_null = int(series.count())
        missing = int(series.isnull().sum())
        missing_pct = round((missing / n_rows) * 100, 2)
        unique_cnt = int(series.nunique())

        stat = {
            "column": col,
            "data_type": str(series.dtype),
            "non_null_count": non_null,
            "missing_count": missing,
            "missing_pct": missing_pct,
            "unique_count": unique_cnt,
            "mean": None,
            "std": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
            "skewness": None,
            "distribution_bins": []
        }

        if col in num_cols:
            clean_s = series.dropna()
            if len(clean_s) > 0:
                stat["mean"] = round(float(clean_s.mean()), 3)
                stat["std"] = round(float(clean_s.std()), 3)
                stat["min"] = round(float(clean_s.min()), 3)
                stat["q25"] = round(float(clean_s.quantile(0.25)), 3)
                stat["median"] = round(float(clean_s.median()), 3)
                stat["q75"] = round(float(clean_s.quantile(0.75)), 3)
                stat["max"] = round(float(clean_s.max()), 3)
                stat["skewness"] = round(float(clean_s.skew()), 3) if len(clean_s) > 2 else 0.0

                # Compute histogram bins for visual distribution
                try:
                    counts, bin_edges = np.histogram(clean_s, bins=10)
                    bins_list = []
                    for i in range(len(counts)):
                        bins_list.append({
                            "range": f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}",
                            "count": int(counts[i]),
                            "mid": round(float((bin_edges[i] + bin_edges[i+1]) / 2), 2)
                        })
                    stat["distribution_bins"] = bins_list
                except Exception:
                    stat["distribution_bins"] = []
        else:
            # Categorical distribution
            top_vals = series.value_counts(dropna=False).head(10)
            bins_list = [{"range": str(k), "count": int(v), "mid": None} for k, v in top_vals.items()]
            stat["distribution_bins"] = bins_list

        feature_stats.append(stat)

    # Correlation Matrix (Numerical only)
    corr_matrix = {}
    if len(num_cols) > 1:
        corr_df = df[num_cols].corr().fillna(0.0)
        for col_i in num_cols:
            corr_matrix[col_i] = {col_j: round(float(corr_df.loc[col_i, col_j]), 3) for col_j in num_cols}

    # Target distribution
    target_dist = {}
    if target_col in df.columns:
        if task_type in ["binary", "multiclass"]:
            vc = df[target_col].value_counts(dropna=False)
            target_dist = {
                "type": "categorical",
                "counts": {str(k): int(v) for k, v in vc.items()},
                "percentages": {str(k): round((v / n_rows) * 100, 2) for k, v in vc.items()}
            }
        else:
            clean_target = df[target_col].dropna()
            target_dist = {
                "type": "continuous",
                "mean": round(float(clean_target.mean()), 3),
                "std": round(float(clean_target.std()), 3),
                "min": round(float(clean_target.min()), 3),
                "median": round(float(clean_target.median()), 3),
                "max": round(float(clean_target.max()), 3)
            }
            try:
                counts, bin_edges = np.histogram(clean_target, bins=12)
                target_dist["histogram"] = [
                    {"bin": f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}", "count": int(counts[i])}
                    for i in range(len(counts))
                ]
            except Exception:
                target_dist["histogram"] = []

    # Preview rows (convert NaN to None for JSON serialization)
    preview = df.head(10).replace({np.nan: None}).to_dict(orient="records")

    return {
        "shape": [n_rows, n_cols],
        "memory_usage_kb": mem_kb,
        "target_distribution": target_dist,
        "feature_statistics": feature_stats,
        "correlation_matrix": corr_matrix,
        "preview_rows": preview,
        "columns": df.columns.tolist(),
        "numerical_columns": [c for c in num_cols if c != target_col],
        "categorical_columns": [c for c in cat_cols if c != target_col]
    }
