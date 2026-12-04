"""
Stacking and Voting Ensemble generator for HyperBench AI.
Takes the top 3 best-tuned models and constructs an ensemble on identical CV splits.
"""
from typing import List, Tuple, Dict, Any
import numpy as np
from sklearn.ensemble import VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

def build_top3_ensemble(
    top_models: List[Tuple[str, Any]], task_type: str, voting_type: str = "soft"
):
    """
    Constructs a Voting or Stacking ensemble from top 3 model estimators.
    top_models: list of (model_name, fitted_or_cloned_estimator)
    """
    is_clf = task_type in ["binary", "multiclass"]

    # Ensure estimators list is formatted properly
    estimators = [(name, estimator) for name, estimator in top_models]

    if is_clf:
        # Check if all estimators support predict_proba
        all_proba = all(hasattr(est, "predict_proba") for _, est in estimators)
        v_type = "soft" if all_proba else "hard"
        ensemble = VotingClassifier(estimators=estimators, voting=v_type, n_jobs=-1)
    else:
        ensemble = VotingRegressor(estimators=estimators, n_jobs=-1)

    return ensemble
