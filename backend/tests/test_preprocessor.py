"""
Unit tests for TabularPreprocessor.
"""
import pytest
import pandas as pd
import numpy as np
from app.ml.preprocessor import TabularPreprocessor

def test_preprocessor_binary_classification():
    df = pd.DataFrame({
        "PassengerId": [1, 2, 3, 4, 5, 6],
        "Age": [22.0, np.nan, 38.0, 26.0, 35.0, 54.0],
        "Fare": [7.25, 71.83, 8.05, 53.1, 8.05, 51.86],
        "Sex": ["male", "female", "female", "male", "male", "female"],
        "Survived": [0, 1, 1, 0, 0, 1]
    })

    prep = TabularPreprocessor(target_col="Survived", task_type="binary", test_size=0.33, random_state=42)
    X_raw, y_raw = prep.prepare_data(df)
    
    assert "PassengerId" not in X_raw.columns
    assert "Survived" not in X_raw.columns

    X_tr, X_te, y_tr, y_te, f_names = prep.split_and_fit(X_raw, y_raw)
    
    assert len(X_tr) > 0
    assert len(X_te) > 0
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_te).any()
    assert len(f_names) > 0

    # Single row transform
    single_res = prep.transform_single_row({"Age": 30.0, "Fare": 15.0, "Sex": "male"})
    assert single_res.shape[0] == 1
    assert single_res.shape[1] == X_tr.shape[1]

def test_preprocessor_regression():
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "feat2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "target": [100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
    })

    prep = TabularPreprocessor(target_col="target", task_type="regression", test_size=0.33, random_state=42)
    X_raw, y_raw = prep.prepare_data(df)
    X_tr, X_te, y_tr, y_te, f_names = prep.split_and_fit(X_raw, y_raw)
    
    assert X_tr.shape[1] == 2
    assert not np.isnan(X_tr).any()
