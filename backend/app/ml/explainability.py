"""
Explainability module: Feature Importance and SHAP value generation for HyperBench AI.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import shap
from sklearn.inspection import permutation_importance

def compute_model_explanations(
    model, X_train: np.ndarray, X_test: np.ndarray, feature_names: List[str], task_type: str
) -> Dict[str, Any]:
    """Extracts feature importance and SHAP attributions."""
    n_features = len(feature_names)
    feat_importance_dict = {}

    # 1. Feature Importance (Native or Permutation)
    try:
        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
            feat_importance_dict = {
                name: round(float(imp), 4) for name, imp in zip(feature_names, raw_imp)
            }
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.mean(np.abs(coef), axis=0)
            else:
                coef = np.abs(coef)
            norm_coef = coef / (np.sum(coef) + 1e-9)
            feat_importance_dict = {
                name: round(float(imp), 4) for name, imp in zip(feature_names, norm_coef)
            }
        else:
            # Fallback to permutation importance on 50 samples
            sub_test = X_test[:min(50, len(X_test))]
            perm = permutation_importance(model, sub_test, sub_test[:, 0], n_repeats=2, random_state=42)
            raw_imp = np.maximum(0, perm.importances_mean)
            norm_imp = raw_imp / (np.sum(raw_imp) + 1e-9)
            feat_importance_dict = {
                name: round(float(imp), 4) for name, imp in zip(feature_names, norm_imp)
            }
    except Exception:
        # Default fallback equal weights
        feat_importance_dict = {name: round(1.0 / max(1, n_features), 4) for name in feature_names}

    # Sort feature importance descending
    feat_importance_dict = dict(sorted(feat_importance_dict.items(), key=lambda x: x[1], reverse=True)[:15])

    # 2. SHAP Attributions
    shap_summary = {}
    try:
        # Use a background sample of up to 40 instances
        bg_sample = X_train[:min(40, len(X_train))]
        eval_sample = X_test[:min(30, len(X_test))]

        explainer = None
        shap_values = None

        model_type_str = str(type(model)).lower()
        if "xgb" in model_type_str or "lightgbm" in model_type_str or "catboost" in model_type_str or "randomforest" in model_type_str:
            explainer = shap.TreeExplainer(model, data=bg_sample)
            shap_values = explainer.shap_values(eval_sample, check_additivity=False)
        elif "logistic" in model_type_str or "ridge" in model_type_str:
            explainer = shap.LinearExplainer(model, data=bg_sample)
            shap_values = explainer.shap_values(eval_sample)
        else:
            # Generic explainer
            pred_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            explainer = shap.Explainer(pred_fn, bg_sample)
            shap_obj = explainer(eval_sample)
            shap_values = shap_obj.values

        # If multiclass or list of arrays, aggregate across classes
        if isinstance(shap_values, list):
            # Take positive class for binary, or mean absolute for multiclass
            if len(shap_values) == 2:
                sv_arr = shap_values[1]
            else:
                sv_arr = np.mean(np.array([np.abs(sv) for sv in shap_values]), axis=0)
        elif isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 3:
                sv_arr = np.mean(np.abs(shap_values), axis=-1)
            else:
                sv_arr = shap_values
        else:
            sv_arr = np.array(shap_values)

        # Mean absolute impact per feature
        mean_abs_impact = np.mean(np.abs(sv_arr), axis=0)
        feature_impacts = []
        for name, impact in zip(feature_names, mean_abs_impact):
            feature_impacts.append({
                "feature": name,
                "importance": round(float(impact), 4),
                "direction": "positive" if float(np.mean(sv_arr[:, feature_names.index(name)])) >= 0 else "negative"
            })
        
        feature_impacts.sort(key=lambda x: x["importance"], reverse=True)
        shap_summary = {
            "top_features": feature_impacts[:12],
            "total_evaluated_samples": len(eval_sample)
        }
    except Exception as e:
        # Fallback to feature importance proxy
        shap_summary = {
            "top_features": [
                {"feature": k, "importance": v, "direction": "positive"}
                for k, v in list(feat_importance_dict.items())[:10]
            ],
            "error_note": f"SHAP approximation used ({str(e)[:60]})"
        }

    return {
        "feature_importance": feat_importance_dict,
        "shap_summary": shap_summary
    }
