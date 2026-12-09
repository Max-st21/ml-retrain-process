"""Поиск дрифта данных и таргета через evidently (0.7.x).

Один и тот же reference-датасет сравнивается с current-окнами:
    * `DataDriftPreset` — тесты по каждому признаку (K-S для числовых,
      Z-test/хи-квадрат для категориальных) + сводка DriftedColumnsCount;
    * `ValueDrift(method="psi")` по таргету — дрифт распределения классов;
    * `ClassificationPreset` — качество модели в HTML-отчёте для наглядности.

Результат раскладывается в `DriftSummary`, который затем уходит в Prometheus.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, DataDriftPreset

from . import config
from .contracts import ColumnDrift, DriftSummary
from .data import Schema

logger = logging.getLogger(__name__)

TARGET_DRIFT_THRESHOLD = 0.1  # PSI-порог дрифта таргета
PROBA_COLUMN = "proba_bad"
PRED_LABEL_COLUMN = "pred_label"


def build_data_definition(schema: Schema) -> DataDefinition:
    """Описание колонок для evidently (признаки + защищённые атрибуты + таргет)."""
    return DataDefinition(
        numerical_columns=[*schema.numerical, PROBA_COLUMN],
        categorical_columns=[*schema.categorical, *schema.protected, schema.target],
        classification=[
            BinaryClassification(
                target=schema.target,
                prediction_labels=PRED_LABEL_COLUMN,
                prediction_probas=PROBA_COLUMN,
                pos_label=schema.positive_label,
            )
        ],
    )


def prepare_evidently_frame(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Добавляет к DataFrame колонки предсказаний, понятные evidently."""
    frame = df.copy()
    if PROBA_COLUMN not in frame.columns:
        raise ValueError(f"Ожидается колонка предсказаний '{PROBA_COLUMN}'")
    frame[PRED_LABEL_COLUMN] = (
        frame[PROBA_COLUMN]
        .ge(0.5)
        .map({True: schema.positive_label, False: schema.negative_label})
        .astype("string")
    )
    return frame


def run_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    schema: Schema,
    html_path: Path | str | None = None,
) -> dict:
    """Считает evidently-отчёт и возвращает его сериализованный вид (dict)."""
    data_definition = build_data_definition(schema)
    metrics = [
        DataDriftPreset(
            columns=schema.analysis_columns,
            drift_share=config.DRIFT_SHARE_THRESHOLD,
            threshold=config.DRIFT_PVALUE_THRESHOLD,
        ),
        ValueDrift(column=schema.target, method="psi", threshold=TARGET_DRIFT_THRESHOLD),
        ClassificationPreset(),
    ]
    report = Report(metrics=metrics)
    snapshot = report.run(
        reference_data=Dataset.from_pandas(prepare_evidently_frame(reference_df, schema), data_definition),
        current_data=Dataset.from_pandas(prepare_evidently_frame(current_df, schema), data_definition),
    )
    if html_path is not None:
        html_path = Path(html_path)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
        logger.info("evidently HTML-отчёт: %s", html_path)
    return snapshot.dict()


# ------------------------------------------------------------------- парсинг
def _metric_type(metric: dict) -> str:
    return str(metric.get("config", {}).get("type", ""))


def _is_drifted(score: float, method: str, threshold: float) -> bool:
    """Направление решающего правила зависит от метода: p-value vs PSI/расстояние."""
    method = method.lower()
    if "p_value" in method or "p-value" in method:
        return score < threshold  # маленький p-value = распределения различаются
    return score >= threshold  # PSI/расстояния: чем больше, тем сильнее дрифт


def parse_drift_result(
    result: dict,
    scenario: str,
    schema: Schema,
    reference_size: int = 0,
    current_size: int = 0,
    report_path: str | None = None,
) -> DriftSummary:
    """Преобразует dict из evidently в DriftSummary."""
    metrics = result.get("metrics", [])
    columns: list[ColumnDrift] = []
    drifted_count: float | None = None
    drift_share: float | None = None
    drift_share_threshold = config.DRIFT_SHARE_THRESHOLD
    target_score: float | None = None
    target_drift: bool | None = None
    target_method = "psi"

    for metric in metrics:
        metric_type = _metric_type(metric)
        metric_config = metric.get("config", {})
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount"):
            if isinstance(value, dict):
                drifted_count = float(value.get("count", 0.0))
                drift_share = float(value.get("share", 0.0))
            drift_share_threshold = float(metric_config.get("drift_share", drift_share_threshold))
            continue

        if not metric_type.endswith("ValueDrift"):
            continue

        column = str(metric_config.get("column", ""))
        method = str(metric_config.get("method", ""))
        threshold = float(metric_config.get("threshold", config.DRIFT_PVALUE_THRESHOLD))
        score = float(value) if isinstance(value, (int, float)) else float("nan")

        if column == schema.target:
            target_score = score
            target_method = method
            target_drift = _is_drifted(score, method, threshold)
        else:
            columns.append(
                ColumnDrift(
                    column=column,
                    score=score,
                    method=method,
                    drift_detected=_is_drifted(score, method, threshold),
                )
            )

    if drift_share is None:
        total = len(columns) or 1
        drifted = sum(1 for column in columns if column.drift_detected)
        drift_share = drifted / total
        drifted_count = float(drifted)

    # сначала дрейфующие (по силе дрифта), затем остальные
    columns.sort(key=lambda column: (not column.drift_detected, -column.score))
    total_columns = len(columns) or len(schema.analysis_columns)
    dataset_drift = drift_share >= drift_share_threshold

    summary = DriftSummary(
        scenario=scenario,
        drift_share=float(drift_share),
        drifted_columns=int(drifted_count or 0),
        total_columns=int(total_columns),
        dataset_drift=bool(dataset_drift),
        threshold=float(drift_share_threshold),
        columns=columns,
        target_score=target_score,
        target_drift=target_drift,
        target_method=target_method,
        reference_size=reference_size,
        current_size=current_size,
        report_path=report_path,
    )
    logger.info(
        "Дрифт [%s]: %d/%d признаков дрейфует (share=%.2f, порог=%.2f), PSI(таргет)=%s",
        scenario,
        summary.drifted_columns,
        summary.total_columns,
        summary.drift_share,
        summary.threshold,
        f"{summary.target_score:.3f}" if summary.target_score is not None else "n/a",
    )
    return summary


def analyse_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    schema: Schema,
    scenario: str,
    html_path: Path | str | None = None,
) -> DriftSummary:
    """Полный цикл: evidently-отчёт + разбор результата."""
    result = run_evidently_report(reference_df, current_df, schema, html_path=html_path)
    return parse_drift_result(
        result,
        scenario=scenario,
        schema=schema,
        reference_size=len(reference_df),
        current_size=len(current_df),
        report_path=str(html_path) if html_path else None,
    )


def drifted_features(summary: DriftSummary) -> list[ColumnDrift]:
    """Только дрейфующие признаки (отсортированы по силе дрифта)."""
    return [column for column in summary.columns if column.drift_detected]
