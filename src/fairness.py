"""Fairness-анализ модели по защищённому признаку (sex).

Используется fairlearn: `MetricFrame` для метрик по группам и стандартные
разрывы (differences):
    * demographic parity difference  — max/min разница доли положительных решений;
    * disparate impact ratio (DIR)   — min/max отношение долей (правило 80%);
    * equalized odds difference      — максимум из разниц TPR и FPR;
    * equal opportunity difference   — разница TPR (recall по классу "bad").
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    equalized_odds_difference,
    equal_opportunity_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from . import config
from .contracts import FairnessReport

logger = logging.getLogger(__name__)

ZERO_DIV_F1 = partial(f1_score, zero_division=0)
ZERO_DIV_PRECISION = partial(precision_score, zero_division=0)
ZERO_DIV_RECALL = partial(recall_score, zero_division=0)

FAIRNESS_METRICS = {
    "count": count,
    "selection_rate": selection_rate,  # доля предсказанных "bad"
    "f1": ZERO_DIV_F1,
    "precision": ZERO_DIV_PRECISION,
    "recall": ZERO_DIV_RECALL,
    "accuracy": accuracy_score,
    "tpr": true_positive_rate,
    "fpr": false_positive_rate,
}


def evaluate_fairness(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive: pd.Series | np.ndarray,
    sensitive_name: str = config.SENSITIVE,
) -> FairnessReport:
    """Считает метрики по группам sex и разрывы между ними."""
    y_true = pd.Series(np.asarray(y_true).astype(int))
    y_pred = pd.Series(np.asarray(y_pred).astype(int))
    sensitive = pd.Series(np.asarray(sensitive).astype(str), name=sensitive_name)

    frame = MetricFrame(
        metrics=FAIRNESS_METRICS,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    by_group = frame.by_group.copy()
    by_group.index.name = sensitive_name

    diffs = frame.difference()
    sel_rate = by_group["selection_rate"]
    dp_difference = float(sel_rate.max() - sel_rate.min())
    ratio = float(sel_rate.min() / sel_rate.max()) if sel_rate.max() > 0 else float("nan")

    gaps = {
        "demographic_parity_difference": dp_difference,
        "disparate_impact_ratio": ratio,
        "equalized_odds_difference": float(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
        ),
        "equal_opportunity_difference": float(
            equal_opportunity_difference(y_true, y_pred, sensitive_features=sensitive)
        ),
        "f1_difference": float(diffs.get("f1", np.nan)),
        "recall_difference": float(diffs.get("recall", np.nan)),
        "accuracy_difference": float(diffs.get("accuracy", np.nan)),
        "tpr_difference": float(diffs.get("tpr", np.nan)),
        "fpr_difference": float(diffs.get("fpr", np.nan)),
    }

    logger.info(
        "Fairness по %s: DPD=%.3f, DIR=%.3f, EOD=%.3f",
        sensitive_name,
        gaps["demographic_parity_difference"],
        gaps["disparate_impact_ratio"],
        gaps["equalized_odds_difference"],
    )
    return FairnessReport(sensitive=sensitive_name, by_group=by_group, gaps=gaps)


def fairness_violations(gaps: dict[str, float]) -> dict[str, bool]:
    """Проверка нарушения порогов fairness (используется для алертов/выводов)."""
    return {
        "demographic_parity": gaps.get("demographic_parity_difference", 0.0) > config.ALERT_DPD_THRESHOLD,
        "disparate_impact": gaps.get("disparate_impact_ratio", 1.0) < config.ALERT_DIR_THRESHOLD,
        "equalized_odds": gaps.get("equalized_odds_difference", 0.0) > config.ALERT_EOD_THRESHOLD,
    }
