"""
Integration tests for FastAPI endpoints.
"""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"

def test_datasets_list():
    res = client.get("/api/datasets")
    assert res.status_code == 200
    datasets = res.json()
    assert len(datasets) >= 1
    ids = [d["id"] for d in datasets]
    assert "breast_cancer" in ids

def test_dataset_eda():
    res = client.get("/api/datasets/breast_cancer/eda")
    assert res.status_code == 200
    eda = res.json()
    assert "shape" in eda
    assert "correlation_matrix" in eda
    assert "feature_statistics" in eda
    assert len(eda["feature_statistics"]) > 0

def test_experiments_list():
    res = client.get("/api/experiments")
    assert res.status_code == 200
    exps = res.json()
    assert isinstance(exps, list)
