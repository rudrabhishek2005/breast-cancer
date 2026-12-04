"""
Model registry, hyperparameter search spaces, and factory for HyperBench AI.
"""
from typing import Dict, Any, Tuple
import optuna
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
from app.ml.pytorch_mlp import PyTorchMLPClassifier, PyTorchMLPRegressor

# Catalog of available models
MODEL_METADATA = {
    "logistic_regression": {
        "display_name": "Logistic / Ridge Regression",
        "family": "Linear Baseline",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Standard linear baseline with L2 penalty, fast training and strong baseline interpretability."
    },
    "random_forest": {
        "display_name": "Random Forest",
        "family": "Tree Ensemble Baseline",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Bagged ensemble of decision trees with feature subsampling and high variance reduction."
    },
    "xgboost": {
        "display_name": "XGBoost",
        "family": "Modern Gradient Boosting",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Extreme Gradient Boosting with exact greedy/hist tree splits, L1/L2 regularization, and second-order Taylor expansion."
    },
    "lightgbm": {
        "display_name": "LightGBM",
        "family": "Modern Gradient Boosting",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Fast histogram-based gradient boosting with leaf-wise tree growth (GOSS) and exclusive feature bundling."
    },
    "catboost": {
        "display_name": "CatBoost",
        "family": "Modern Gradient Boosting",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Symmetric decision trees with ordered boosting and native categorical feature handling, resistant to overfitting."
    },
    "hist_gradient_boosting": {
        "display_name": "HistGradientBoosting",
        "family": "Modern Gradient Boosting",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Scikit-learn native histogram-based boosting inspired by LightGBM, supporting native missing value splits."
    },
    "pytorch_mlp": {
        "display_name": "PyTorch Tabular MLP",
        "family": "Deep Learning",
        "supports_classification": True,
        "supports_regression": True,
        "description": "Multi-layer perceptron with Batch Normalization, Dropout, AdamW optimizer, and ReLU activations."
    }
}


def get_default_model(model_name: str, task_type: str, random_state: int = 42):
    """Instantiates a model with untuned default parameters."""
    is_clf = task_type in ["binary", "multiclass"]

    if model_name == "logistic_regression":
        if is_clf:
            return LogisticRegression(max_iter=1000, random_state=random_state)
        else:
            return Ridge(random_state=random_state)

    elif model_name == "random_forest":
        if is_clf:
            return RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
        else:
            return RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)

    elif model_name == "xgboost":
        eval_metric = "logloss" if task_type == "binary" else ("mlogloss" if task_type == "multiclass" else "rmse")
        if is_clf:
            return xgb.XGBClassifier(
                n_estimators=100, eval_metric=eval_metric, random_state=random_state, n_jobs=-1
            )
        else:
            return xgb.XGBRegressor(
                n_estimators=100, eval_metric=eval_metric, random_state=random_state, n_jobs=-1
            )

    elif model_name == "lightgbm":
        if is_clf:
            return lgb.LGBMClassifier(
                n_estimators=100, random_state=random_state, verbose=-1, n_jobs=-1
            )
        else:
            return lgb.LGBMRegressor(
                n_estimators=100, random_state=random_state, verbose=-1, n_jobs=-1
            )

    elif model_name == "catboost":
        if is_clf:
            return CatBoostClassifier(
                iterations=100, random_seed=random_state, verbose=0, thread_count=-1
            )
        else:
            return CatBoostRegressor(
                iterations=100, random_seed=random_state, verbose=0, thread_count=-1
            )

    elif model_name == "hist_gradient_boosting":
        if is_clf:
            return HistGradientBoostingClassifier(max_iter=100, random_state=random_state)
        else:
            return HistGradientBoostingRegressor(max_iter=100, random_state=random_state)

    elif model_name == "pytorch_mlp":
        if is_clf:
            return PyTorchMLPClassifier(epochs=25, random_state=random_state)
        else:
            return PyTorchMLPRegressor(epochs=25, random_state=random_state)

    raise ValueError(f"Unknown model name: {model_name}")


def sample_hyperparameters(model_name: str, task_type: str, trial: optuna.Trial) -> Dict[str, Any]:
    """Defines the Optuna search space per model."""
    is_clf = task_type in ["binary", "multiclass"]
    params = {}

    if model_name == "logistic_regression":
        if is_clf:
            params["C"] = trial.suggest_float("C", 1e-4, 100.0, log=True)
            params["solver"] = trial.suggest_categorical("solver", ["lbfgs", "saga"])
        else:
            params["alpha"] = trial.suggest_float("alpha", 1e-3, 1000.0, log=True)

    elif model_name == "random_forest":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 250, step=25)
        params["max_depth"] = trial.suggest_int("max_depth", 4, 18)
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 12)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 6)

    elif model_name == "xgboost":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 250, step=25)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 9)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.25, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        params["reg_alpha"] = trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True)

    elif model_name == "lightgbm":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 250, step=25)
        params["num_leaves"] = trial.suggest_int("num_leaves", 15, 95)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.25, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 40)

    elif model_name == "catboost":
        params["iterations"] = trial.suggest_int("iterations", 50, 250, step=25)
        params["depth"] = trial.suggest_int("depth", 3, 8)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.25, log=True)
        params["l2_leaf_reg"] = trial.suggest_float("l2_leaf_reg", 1.0, 10.0)

    elif model_name == "hist_gradient_boosting":
        params["max_iter"] = trial.suggest_int("max_iter", 50, 250, step=25)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.25, log=True)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 5, 40)
        params["l2_regularization"] = trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)

    elif model_name == "pytorch_mlp":
        params["hidden_dim1"] = trial.suggest_categorical("hidden_dim1", [32, 64, 128])
        params["hidden_dim2"] = trial.suggest_categorical("hidden_dim2", [16, 32, 64])
        params["dropout"] = trial.suggest_float("dropout", 0.0, 0.4, step=0.1)
        params["lr"] = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        params["batch_size"] = trial.suggest_categorical("batch_size", [16, 32, 64])

    return params


def build_model_with_params(model_name: str, task_type: str, params: Dict[str, Any], random_state: int = 42):
    """Instantiates a model with tuned parameters."""
    is_clf = task_type in ["binary", "multiclass"]

    if model_name == "logistic_regression":
        if is_clf:
            return LogisticRegression(max_iter=1000, random_state=random_state, **params)
        else:
            return Ridge(random_state=random_state, **params)

    elif model_name == "random_forest":
        if is_clf:
            return RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)
        else:
            return RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)

    elif model_name == "xgboost":
        eval_metric = "logloss" if task_type == "binary" else ("mlogloss" if task_type == "multiclass" else "rmse")
        if is_clf:
            return xgb.XGBClassifier(
                eval_metric=eval_metric, random_state=random_state, n_jobs=-1, **params
            )
        else:
            return xgb.XGBRegressor(
                eval_metric=eval_metric, random_state=random_state, n_jobs=-1, **params
            )

    elif model_name == "lightgbm":
        if is_clf:
            return lgb.LGBMClassifier(
                random_state=random_state, verbose=-1, n_jobs=-1, **params
            )
        else:
            return lgb.LGBMRegressor(
                random_state=random_state, verbose=-1, n_jobs=-1, **params
            )

    elif model_name == "catboost":
        if is_clf:
            return CatBoostClassifier(
                random_seed=random_state, verbose=0, thread_count=-1, **params
            )
        else:
            return CatBoostRegressor(
                random_seed=random_state, verbose=0, thread_count=-1, **params
            )

    elif model_name == "hist_gradient_boosting":
        if is_clf:
            return HistGradientBoostingClassifier(random_state=random_state, **params)
        else:
            return HistGradientBoostingRegressor(random_state=random_state, **params)

    elif model_name == "pytorch_mlp":
        if is_clf:
            return PyTorchMLPClassifier(epochs=25, random_state=random_state, **params)
        else:
            return PyTorchMLPRegressor(epochs=25, random_state=random_state, **params)

    raise ValueError(f"Unknown model name: {model_name}")


def get_search_space_description(model_name: str, task_type: str) -> Dict[str, Any]:
    """Returns a readable search space schema for frontend inspection."""
    spaces = {
        "logistic_regression": {
            "C / alpha": {"type": "float", "range": "[1e-4, 100.0] (log scale)", "description": "Inverse of regularization strength"},
            "solver": {"type": "categorical", "choices": ["lbfgs", "saga"], "description": "Optimization algorithm"}
        },
        "random_forest": {
            "n_estimators": {"type": "int", "range": "[50, 250]", "description": "Number of trees in the forest"},
            "max_depth": {"type": "int", "range": "[4, 18]", "description": "Maximum depth of the trees"},
            "min_samples_split": {"type": "int", "range": "[2, 12]", "description": "Minimum samples required to split a node"},
            "min_samples_leaf": {"type": "int", "range": "[1, 6]", "description": "Minimum samples required at each leaf"}
        },
        "xgboost": {
            "n_estimators": {"type": "int", "range": "[50, 250]", "description": "Boosting rounds"},
            "max_depth": {"type": "int", "range": "[3, 9]", "description": "Maximum tree depth"},
            "learning_rate": {"type": "float", "range": "[0.01, 0.25]", "description": "Step size shrinkage / eta"},
            "subsample": {"type": "float", "range": "[0.6, 1.0]", "description": "Subsample ratio of training instances"},
            "colsample_bytree": {"type": "float", "range": "[0.6, 1.0]", "description": "Subsample ratio of columns per tree"},
            "reg_alpha": {"type": "float", "range": "[1e-3, 5.0]", "description": "L1 regularization term on weights"},
            "reg_lambda": {"type": "float", "range": "[1e-3, 5.0]", "description": "L2 regularization term on weights"}
        },
        "lightgbm": {
            "n_estimators": {"type": "int", "range": "[50, 250]", "description": "Number of boosting iterations"},
            "num_leaves": {"type": "int", "range": "[15, 95]", "description": "Max leaves per tree"},
            "max_depth": {"type": "int", "range": "[3, 10]", "description": "Maximum tree depth"},
            "learning_rate": {"type": "float", "range": "[0.01, 0.25]", "description": "Shrinkage rate"},
            "min_child_samples": {"type": "int", "range": "[5, 40]", "description": "Minimum number of data points in a leaf"}
        },
        "catboost": {
            "iterations": {"type": "int", "range": "[50, 250]", "description": "Max number of trees"},
            "depth": {"type": "int", "range": "[3, 8]", "description": "Depth of the trees"},
            "learning_rate": {"type": "float", "range": "[0.01, 0.25]", "description": "Gradient step size"},
            "l2_leaf_reg": {"type": "float", "range": "[1.0, 10.0]", "description": "L2 regularization coefficient"}
        },
        "hist_gradient_boosting": {
            "max_iter": {"type": "int", "range": "[50, 250]", "description": "Max boosting iterations"},
            "max_depth": {"type": "int", "range": "[3, 10]", "description": "Maximum tree depth"},
            "learning_rate": {"type": "float", "range": "[0.01, 0.25]", "description": "Learning rate"},
            "min_samples_leaf": {"type": "int", "range": "[5, 40]", "description": "Minimum samples per leaf"},
            "l2_regularization": {"type": "float", "range": "[1e-3, 10.0]", "description": "L2 regularization parameter"}
        },
        "pytorch_mlp": {
            "hidden_dim1": {"type": "categorical", "choices": [32, 64, 128], "description": "First hidden layer units"},
            "hidden_dim2": {"type": "categorical", "choices": [16, 32, 64], "description": "Second hidden layer units"},
            "dropout": {"type": "float", "range": "[0.0, 0.4]", "description": "Dropout regularization probability"},
            "lr": {"type": "float", "range": "[1e-4, 1e-2]", "description": "AdamW learning rate"},
            "weight_decay": {"type": "float", "range": "[1e-5, 1e-2]", "description": "L2 weight decay"},
            "batch_size": {"type": "categorical", "choices": [16, 32, 64], "description": "Mini-batch size"}
        }
    }
    return spaces.get(model_name, {})
