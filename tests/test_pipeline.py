"""Basic tests for data generation, EDA helpers, and model training."""

import numpy as np
import pandas as pd
import pytest

from src.eda import attrition_rate_by, binned_rate, correlations
from src.generate_data import DATA_DICTIONARY, generate_employees
from src.train_model import FEATURES, build_models, train_and_evaluate


@pytest.fixture(scope="module")
def employees() -> pd.DataFrame:
    return generate_employees(n=600, seed=7)


def test_generated_shape_and_columns(employees):
    assert len(employees) == 600
    assert set(employees.columns) == set(DATA_DICTIONARY)
    assert employees["employee_id"].is_unique


def test_no_missing_values(employees):
    assert employees.isna().sum().sum() == 0


def test_target_is_binary_with_both_classes(employees):
    assert set(employees["attrition"].unique()) == {0, 1}
    rate = employees["attrition"].mean()
    assert 0.03 < rate < 0.45  # plausible range for the synthetic setup


def test_generation_is_reproducible():
    a = generate_employees(n=100, seed=123)
    b = generate_employees(n=100, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_value_ranges(employees):
    assert employees["age"].between(22, 60).all()
    assert employees["job_satisfaction"].between(1, 5).all()
    assert employees["overtime_hours_month"].between(0, 80).all()
    assert (employees["monthly_salary_jpy"] > 0).all()


def test_eda_helpers(employees):
    by_dept = attrition_rate_by(employees, "department")
    assert by_dept["employees"].sum() == len(employees)
    assert by_dept["attrition_rate"].between(0, 1).all()

    bins = binned_rate(employees, "overtime_hours_month", [0, 20, 40, 80])
    assert bins["employees"].sum() == len(employees)

    corr = correlations(employees)
    assert corr.abs().max() <= 1.0
    assert "overtime_hours_month" in corr.index


def test_gender_and_id_excluded_from_features():
    assert "gender" not in FEATURES
    assert "employee_id" not in FEATURES


def test_models_train_and_report_metrics(employees):
    metrics, fitted = train_and_evaluate(employees, seed=7)
    assert set(fitted) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    for name, pipeline in fitted.items():
        m = metrics[name]
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            assert 0.0 <= m[key] <= 1.0
        proba = pipeline.predict_proba(employees[FEATURES].head(20))[:, 1]
        assert np.all((proba >= 0) & (proba <= 1))
    # The generator bakes in learnable signal, so models should beat chance.
    assert metrics["random_forest"]["roc_auc"] > 0.6


def test_build_models_returns_unfitted_pipelines():
    models = build_models()
    assert len(models) == 3
    for pipeline in models.values():
        assert "prep" in pipeline.named_steps
        assert "model" in pipeline.named_steps
