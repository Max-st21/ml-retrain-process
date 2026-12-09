"""Общие фикстуры для тестов: синтетические данные и сводка мониторинга."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from src.contracts import ColumnDrift, DriftSummary, FairnessReport, MonitorSummary


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """Мини-аналог credit-g: два числовых, два категориальных признака и таргет."""
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame(
        {
            "age": rng.integers(20, 70, n).astype(float),
            "credit_amount": rng.integers(500, 15000, n).astype(float),
            "sex": rng.choice(["male", "female"], n),
            "purpose": rng.choice(["car", "radio/tv", "business"], n),
            "class": rng.choice(["good", "bad"], n, p=[0.7, 0.3]),
        }
    )


@pytest.fixture()
def drift_summary() -> DriftSummary:
    return DriftSummary(
        scenario="combined",
        drift_share=0.5,
        drifted_columns=2,
        total_columns=4,
        dataset_drift=True,
        threshold=0.3,
        columns=[
            ColumnDrift("age", 0.001, "K-S p_value", True),
            ColumnDrift("sex", 0.9, "Z-test p_value", False),
        ],
        target_score=0.42,
        target_drift=True,
        reference_size=70,
        current_size=30,
    )


@pytest.fixture()
def fairness_report() -> FairnessReport:
    by_group = pd.DataFrame(
        {
            "count": [60, 60],
            "selection_rate": [0.30, 0.50],
            "f1": [0.55, 0.70],
            "precision": [0.50, 0.65],
            "recall": [0.60, 0.75],
            "accuracy": [0.70, 0.80],
            "tpr": [0.60, 0.75],
            "fpr": [0.20, 0.30],
        },
        index=pd.Index(["female", "male"], name="sex"),
    )
    return FairnessReport(
        sensitive="sex",
        by_group=by_group,
        gaps={
            "demographic_parity_difference": 0.20,
            "disparate_impact_ratio": 0.60,
            "equalized_odds_difference": 0.15,
            "equal_opportunity_difference": 0.15,
            "f1_difference": 0.15,
        },
    )


@pytest.fixture()
def monitor_summary(drift_summary: DriftSummary, fairness_report: FairnessReport) -> MonitorSummary:
    quality = {
        "clean": {"f1": 0.68, "roc_auc": 0.79, "precision": 0.55, "recall": 0.88, "accuracy": 0.73},
        "combined": {"f1": 0.52, "roc_auc": 0.63, "precision": 0.41, "recall": 0.72, "accuracy": 0.58},
    }
    return MonitorSummary(
        baseline=quality["clean"],
        live_scenario="combined",
        timestamp=time.time(),
        quality=quality,
        drift={"combined": drift_summary},
        fairness={"combined": fairness_report},
    )
