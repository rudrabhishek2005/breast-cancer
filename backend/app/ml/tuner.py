"""
Optuna Hyperparameter Tuning Engine with TPE, Pruning, and Tuning Gain for HyperBench AI.
"""
import time
import logging
import numpy as np
import optuna
from typing import Dict, Any, List, Callable, Optional, Tuple
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.base import clone

from app.ml.models_registry import (
    get_default_model, sample_hyperparameters, build_model_with_params
)
from app.ml.evaluator import evaluate_model_performance, compute_primary_score

# Suppress verbose Optuna logging
optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger("hyperbench.tuner")

class ModelTuner:
    """Executes untuned baseline evaluation and Optuna TPE search with 5-fold CV."""

    def __init__(
        self,
        model_name: str,
        task_type: str,
        cv_splitter,
        metric_target: Optional[str] = None,
        n_trials: int = 25,
        random_state: int = 42
    ):
        self.model_name = model_name
        self.task_type = task_type
        self.cv_splitter = cv_splitter
        self.metric_target = metric_target
        self.n_trials = n_trials
        self.random_state = random_state

        self.untuned_score: Optional[float] = None
        self.untuned_cv_scores: List[float] = []
        self.best_params: Dict[str, Any] = {}
        self.best_score: Optional[float] = None
        self.tuning_gain_pct: Optional[float] = None
        self.trials_log: List[Dict[str, Any]] = []
        self.param_importances: Dict[str, float] = {}
        self.optimization_history: List[Dict[str, Any]] = []

    def evaluate_cv(
        self, model, X: np.ndarray, y: np.ndarray, trial: Optional[optuna.Trial] = None
    ) -> Tuple[float, List[float]]:
        """Evaluates model across the 5 pre-split folds, supporting Optuna pruning."""
        fold_scores = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(self.cv_splitter.split(X, y if self.task_type != "regression" else None)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            fold_model = clone(model)
            fold_model.fit(X_tr, y_tr)
            
            eval_res = evaluate_model_performance(fold_model, X_val, y_val, self.task_type)
            score = compute_primary_score(eval_res["metrics"], self.task_type, self.metric_target)
            fold_scores.append(score)

            # Intermediate reporting for Optuna pruning
            if trial is not None:
                trial.report(score, step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return float(np.mean(fold_scores)), fold_scores

    def run_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        on_trial_complete: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Dict[str, Any]:
        """Runs untuned baseline, executes Optuna study, and computes tuning gain."""
        t_start_total = time.perf_counter()

        # 1. Evaluate Untuned Baseline
        default_model = get_default_model(self.model_name, self.task_type, self.random_state)
        self.untuned_score, self.untuned_cv_scores = self.evaluate_cv(default_model, X_train, y_train)

        # 2. Setup Optuna Study with TPE and Median Pruner
        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

        def objective(trial: optuna.Trial) -> float:
            t0 = time.perf_counter()
            params = sample_hyperparameters(self.model_name, self.task_type, trial)
            trial_model = build_model_with_params(self.model_name, self.task_type, params, self.random_state)
            
            try:
                cv_mean, _ = self.evaluate_cv(trial_model, X_train, y_train, trial=trial)
                duration = round(time.perf_counter() - t0, 3)
                
                trial_item = {
                    "trial_number": trial.number,
                    "value": round(float(cv_mean), 4),
                    "params": params,
                    "duration_sec": duration,
                    "state": "COMPLETE"
                }
                self.trials_log.append(trial_item)
                if on_trial_complete:
                    on_trial_complete(trial_item)

                return cv_mean
            except optuna.TrialPruned:
                duration = round(time.perf_counter() - t0, 3)
                trial_item = {
                    "trial_number": trial.number,
                    "value": None,
                    "params": params,
                    "duration_sec": duration,
                    "state": "PRUNED"
                }
                self.trials_log.append(trial_item)
                if on_trial_complete:
                    on_trial_complete(trial_item)
                raise

        study.optimize(objective, n_trials=self.n_trials, timeout=120)

        total_tune_time = round(time.perf_counter() - t_start_total, 3)

        # 3. Extract Best Params & Score
        if len(study.best_trials) > 0:
            self.best_params = study.best_trial.params
            self.best_score = round(float(study.best_value), 4)
        else:
            self.best_params = {}
            self.best_score = self.untuned_score

        # 4. Compute Tuning Gain
        if self.untuned_score is not None and abs(self.untuned_score) > 1e-6:
            gain = ((self.best_score - self.untuned_score) / abs(self.untuned_score)) * 100
            self.tuning_gain_pct = round(gain, 2)
        else:
            self.tuning_gain_pct = 0.0

        # 5. Optimization History Curve (Cumulative Best)
        best_so_far = -1e9
        for t in self.trials_log:
            if t["value"] is not None:
                best_so_far = max(best_so_far, t["value"])
                self.optimization_history.append({
                    "trial": t["trial_number"],
                    "value": t["value"],
                    "best_so_far": round(best_so_far, 4)
                })

        # 6. Optuna Parameter Importance
        try:
            completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if len(completed_trials) >= 3 and len(self.best_params) > 1:
                imp = optuna.importance.get_param_importances(study)
                self.param_importances = {k: round(float(v), 3) for k, v in imp.items()}
            else:
                self.param_importances = {k: 1.0 / max(1, len(self.best_params)) for k in self.best_params.keys()}
        except Exception:
            self.param_importances = {k: 1.0 / max(1, len(self.best_params)) for k in self.best_params.keys()}

        return {
            "best_params": self.best_params,
            "best_score": self.best_score,
            "untuned_score": round(float(self.untuned_score), 4),
            "tuning_gain_pct": self.tuning_gain_pct,
            "total_tune_time_sec": total_tune_time,
            "trials_log": self.trials_log,
            "optimization_history": self.optimization_history,
            "param_importances": self.param_importances
        }
