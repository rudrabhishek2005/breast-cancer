"""
Unit tests for model registry and PyTorch MLP estimators.
"""
import numpy as np
from app.ml.models_registry import get_default_model
from app.ml.pytorch_mlp import PyTorchMLPClassifier, PyTorchMLPRegressor

def test_models_registry_instantiations():
    models = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost", "hist_gradient_boosting", "pytorch_mlp"]
    for m in models:
        clf = get_default_model(m, "binary", 42)
        assert clf is not None
        reg = get_default_model(m, "regression", 42)
        assert reg is not None

def test_pytorch_mlp_classifier():
    np.random.seed(42)
    X = np.random.randn(60, 4).astype(np.float32)
    y = np.random.choice([0, 1], size=60)

    mlp = PyTorchMLPClassifier(hidden_dim1=16, hidden_dim2=8, epochs=5, random_state=42)
    mlp.fit(X, y)
    
    preds = mlp.predict(X[:10])
    probs = mlp.predict_proba(X[:10])
    
    assert len(preds) == 10
    assert probs.shape == (10, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

def test_pytorch_mlp_regressor():
    np.random.seed(42)
    X = np.random.randn(60, 4).astype(np.float32)
    y = (X[:, 0] * 2.5 + np.random.randn(60) * 0.1).astype(np.float32)

    mlp = PyTorchMLPRegressor(hidden_dim1=16, hidden_dim2=8, epochs=5, random_state=42)
    mlp.fit(X, y)
    
    preds = mlp.predict(X[:10])
    assert len(preds) == 10
