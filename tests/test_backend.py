import pytest
import os
import json
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.sample_generator import generate_sample_datasets
from app.services.data_loader import create_dataset_from_df, get_dataset_df
from app.services.data_cleaner import execute_cleaning_logic
from app.services.hypothesis_tester import run_hypothesis_test
from app.services.model_trainer import train_and_evaluate_model

@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture(scope="session")
def test_dataset():
    generate_sample_datasets()
    df = pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50, 55, 60, 28, 32],
        "salary": [50000.0, 60000.0, 65000.0, 80000.0, 85000.0, 95000.0, 110000.0, 120000.0, 55000.0, 62000.0],
        "department": ["Sales", "Engineering", "Engineering", "Sales", "HR", "Engineering", "HR", "Sales", "HR", "Engineering"],
        "target_promoted": [0, 1, 1, 0, 0, 1, 0, 1, 0, 1]
    })
    res = create_dataset_from_df(
        name="test_staff.csv",
        file_format="csv",
        file_size=1024,
        df=df,
        project_name="Test Project"
    )
    return res

def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"

def test_samples_endpoint(client):
    res = client.get("/api/upload/samples")
    assert res.status_code == 200
    assert len(res.json()["samples"]) >= 3

def test_load_sample_dataset(client):
    res = client.post("/api/upload/load-sample", json={"sample_key": "customer_churn"})
    assert res.status_code == 200
    data = res.json()["data"]
    assert "dataset_id" in data
    assert data["row_count"] > 100

def test_dataset_preview_and_overview(client, test_dataset):
    ds_id = test_dataset["dataset_id"]
    res = client.get(f"/api/datasets/{ds_id}/preview?page=1&page_size=5")
    assert res.status_code == 200
    preview = res.json()
    assert len(preview["rows"]) == 5
    assert len(preview["columns"]) == 4

    res_ov = client.get(f"/api/datasets/{ds_id}/overview")
    assert res_ov.status_code == 200
    assert res_ov.json()["total_rows"] == 10

def test_data_quality(client, test_dataset):
    ds_id = test_dataset["dataset_id"]
    res = client.get(f"/api/datasets/{ds_id}/quality")
    assert res.status_code == 200
    q = res.json()["quality"]
    assert "quality_score" in q
    assert 0 <= q["quality_score"] <= 100

def test_data_cleaning_operations():
    df = pd.DataFrame({
        "num": [10.0, np.nan, 30.0, 40.0],
        "cat": ["A", "B", "A", np.nan]
    })
    df_clean, stats = execute_cleaning_logic(df, "impute_mean", {"columns": ["num"]})
    assert df_clean["num"].isna().sum() == 0
    assert df_clean["num"].iloc[1] == pytest.approx(80.0 / 3.0)

def test_hypothesis_testing(client, test_dataset):
    ds_id = test_dataset["dataset_id"]
    res = client.post(f"/api/hypothesis/{ds_id}/test", json={
        "hypothesis_title": "Salary diff by department",
        "research_question": "Does salary differ between Sales and HR?",
        "h0": "Mean salary is equal",
        "h1": "Mean salary is different",
        "test_method": "Welch's t-test",
        "independent_var": "department",
        "dependent_var": "salary",
        "group_var": "department",
        "significance_level": 0.05
    })
    assert res.status_code == 200
    res_data = res.json()["result"]
    assert "test_statistic" in res_data
    assert "p_value" in res_data
    assert "decision" in res_data
    assert "effect_size" in res_data

def test_ml_training(client, test_dataset):
    ds_id = test_dataset["dataset_id"]
    res = client.post(f"/api/ml/{ds_id}/train", json={
        "target_column": "target_promoted",
        "features": ["age", "salary", "department"],
        "task_type": "classification",
        "algorithm": "random_forest",
        "test_size": 0.2,
        "cv_folds": 2
    })
    assert res.status_code == 200
    train_res = res.json()["result"]
    assert "metrics" in train_res
    assert "f1_score" in train_res["metrics"]
    assert "overfitting_analysis" in train_res
    assert "experiment_id" in train_res

def test_report_generation(client, test_dataset):
    ds_id = test_dataset["dataset_id"]
    res = client.post(f"/api/reports/{ds_id}/generate", json={})
    assert res.status_code == 200
    rep = res.json()["report"]
    assert "report_id" in rep
    assert os.path.exists(rep["file_path"])
