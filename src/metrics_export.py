"""Экспорт метрик мониторинга в Prometheus.

Поддерживаются три способа доставки:
    1. HTTP-эндпоинт ``/metrics`` (``start_http_server``) — основной вариант;
    2. push в Pushgateway — для batch/cron-запусков;
    3. textfile-коллектор node_exporter (``--textfile``) — если Prometheus
       скребёт файл, а не сервис.

Метрики "live" (без лейбла scenario) относятся к текущему production-окну,
по ним же построены алерты в deploy/alert_rules.yml. Метрики с лейблом
``scenario`` нужны для сравнения смоделированных сценариев дрифта.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    push_to_gateway,
    start_http_server,
    write_to_textfile,
)

from . import config
from .contracts import MonitorSummary

logger = logging.getLogger(__name__)

METRIC_PREFIX = "dz"


class PrometheusPublisher:
    """Публикует MonitorSummary в registry Prometheus."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        def gauge(name: str, help_text: str, labels: tuple[str, ...] = ()) -> Gauge:
            return Gauge(f"{METRIC_PREFIX}_{name}", help_text, labelnames=labels, registry=self.registry)

        # --- качество модели
        self.f1 = gauge("model_f1_score", "F1 for positive class 'bad' in the live window")
        self.roc_auc = gauge("model_roc_auc", "ROC AUC in the live window")
        self.precision = gauge("model_precision", "Precision in the live window")
        self.recall = gauge("model_recall", "Recall in the live window")
        self.accuracy = gauge("model_accuracy", "Accuracy in the live window")
        self.f1_by_group = gauge(
            "model_f1_by_group", "F1 per group of the sensitive attribute", ("sensitive", "group")
        )
        self.selection_rate_by_group = gauge(
            "model_selection_rate_by_group",
            "Share of positive predictions per group",
            ("sensitive", "group"),
        )
        self.baseline_f1 = gauge(
            "baseline_f1_score", "F1 on the clean (non-drifted) current window - reference for alerts"
        )

        # --- дрифт данных
        self.drift_share = gauge("data_drift_share", "Share of drifted columns in the live window")
        self.drifted_columns = gauge("data_drifted_columns", "Number of drifted columns in the live window")
        self.dataset_drift = gauge("dataset_drift_detected", "1 if dataset drift is detected, else 0")
        self.column_drift_score = gauge(
            "column_drift_score", "Per-column drift score (p-value / PSI)", ("column",)
        )
        self.column_drift_detected = gauge(
            "column_drift_detected", "1 if a column is drifted, else 0", ("column",)
        )
        self.target_drift_score = gauge("target_drift_score", "Target drift score (PSI on the target column)")
        self.target_drift = gauge("target_drift_detected", "1 if target drift is detected, else 0")

        # --- fairness
        self.dpd = gauge(
            "fairness_demographic_parity_difference",
            "max-min difference of selection rate across groups",
            ("sensitive",),
        )
        self.dir = gauge(
            "fairness_disparate_impact_ratio",
            "min/max ratio of selection rate across groups (80% rule)",
            ("sensitive",),
        )
        self.eod = gauge(
            "fairness_equalized_odds_difference",
            "Equalized odds difference across groups",
            ("sensitive",),
        )
        self.eopp = gauge(
            "fairness_equal_opportunity_difference",
            "Equal opportunity (TPR) difference across groups",
            ("sensitive",),
        )
        self.violation = gauge(
            "fairness_violation", "1 if a fairness check is violated, else 0", ("sensitive", "check")
        )
        self.f1_gap = gauge("fairness_f1_difference", "max-min F1 difference across groups", ("sensitive",))

        # --- сравнение сценариев
        self.scenario_f1 = gauge("scenario_f1_score", "F1 per drift scenario", ("scenario",))
        self.scenario_auc = gauge("scenario_roc_auc", "ROC AUC per drift scenario", ("scenario",))
        self.scenario_drift_share = gauge(
            "scenario_data_drift_share", "Share of drifted columns per scenario", ("scenario",)
        )
        self.scenario_drift = gauge(
            "scenario_dataset_drift_detected", "1 if dataset drift detected per scenario", ("scenario",)
        )
        self.scenario_dpd = gauge(
            "scenario_fairness_dpd", "Demographic parity difference per scenario", ("scenario", "sensitive")
        )
        self.scenario_dir = gauge(
            "scenario_fairness_dir", "Disparate impact ratio per scenario", ("scenario", "sensitive")
        )

        # --- служебное
        self.last_run = gauge("monitoring_last_run_timestamp_seconds", "Unix time of the last monitoring run")
        self.runs_total = Counter(
            f"{METRIC_PREFIX}_monitoring_runs",
            "Number of completed monitoring runs",
            registry=self.registry,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _f1_gap(gaps: dict[str, float]) -> float:
        """Разрыв F1 между группами (по модулю, NaN-safe)."""
        value = gaps.get("f1_difference", 0.0)
        return abs(float(value)) if value == value else 0.0

    # --------------------------------------------------------------- публикация
    def publish(self, summary: MonitorSummary) -> None:
        """Переносит значения MonitorSummary в Prometheus-гауджи."""
        live_drift = summary.drift.get(summary.live_scenario)
        live_quality = summary.quality.get(summary.live_scenario, {})
        live_fair = summary.fairness.get(summary.live_scenario)

        # --- качество
        self.f1.set(live_quality.get("f1", float("nan")))
        self.roc_auc.set(live_quality.get("roc_auc", float("nan")))
        self.precision.set(live_quality.get("precision", float("nan")))
        self.recall.set(live_quality.get("recall", float("nan")))
        self.accuracy.set(live_quality.get("accuracy", float("nan")))
        self.baseline_f1.set(summary.baseline.get("f1", float("nan")))

        # --- дрифт
        if live_drift is not None:
            self.drift_share.set(live_drift.drift_share)
            self.drifted_columns.set(live_drift.drifted_columns)
            self.dataset_drift.set(1.0 if live_drift.dataset_drift else 0.0)
            for column in live_drift.columns:
                self.column_drift_score.labels(column=column.column).set(column.score)
                self.column_drift_detected.labels(column=column.column).set(
                    1.0 if column.drift_detected else 0.0
                )
            if live_drift.target_score is not None:
                self.target_drift_score.set(live_drift.target_score)
            self.target_drift.set(1.0 if live_drift.target_drift else 0.0)

        # --- fairness
        if live_fair is not None:
            sensitive = live_fair.sensitive
            gaps = live_fair.gaps
            self.dpd.labels(sensitive=sensitive).set(gaps.get("demographic_parity_difference", float("nan")))
            self.dir.labels(sensitive=sensitive).set(gaps.get("disparate_impact_ratio", float("nan")))
            self.eod.labels(sensitive=sensitive).set(gaps.get("equalized_odds_difference", float("nan")))
            self.eopp.labels(sensitive=sensitive).set(gaps.get("equal_opportunity_difference", float("nan")))
            self.f1_gap.labels(sensitive=sensitive).set(self._f1_gap(gaps))

            checks = {
                "demographic_parity": gaps.get("demographic_parity_difference", 0.0) > config.ALERT_DPD_THRESHOLD,
                "disparate_impact": gaps.get("disparate_impact_ratio", 1.0) < config.ALERT_DIR_THRESHOLD,
                "equalized_odds": gaps.get("equalized_odds_difference", 0.0) > config.ALERT_EOD_THRESHOLD,
            }
            for check, violated in checks.items():
                self.violation.labels(sensitive=sensitive, check=check).set(1.0 if violated else 0.0)

            for group, row in live_fair.by_group.iterrows():
                self.f1_by_group.labels(sensitive=sensitive, group=str(group)).set(float(row["f1"]))
                self.selection_rate_by_group.labels(sensitive=sensitive, group=str(group)).set(
                    float(row["selection_rate"])
                )

        # --- сравнение сценариев
        for scenario, quality in summary.quality.items():
            self.scenario_f1.labels(scenario=scenario).set(quality.get("f1", float("nan")))
            self.scenario_auc.labels(scenario=scenario).set(quality.get("roc_auc", float("nan")))
        for scenario, drift in summary.drift.items():
            self.scenario_drift_share.labels(scenario=scenario).set(drift.drift_share)
            self.scenario_drift.labels(scenario=scenario).set(1.0 if drift.dataset_drift else 0.0)
        for scenario, fair in summary.fairness.items():
            self.scenario_dpd.labels(scenario=scenario, sensitive=fair.sensitive).set(
                fair.gaps.get("demographic_parity_difference", float("nan"))
            )
            self.scenario_dir.labels(scenario=scenario, sensitive=fair.sensitive).set(
                fair.gaps.get("disparate_impact_ratio", float("nan"))
            )

        self.last_run.set(time.time())
        self.runs_total.inc()
        logger.info(
            "Метрики опубликованы: F1=%.3f, drift_share=%.2f, target_drift=%s",
            live_quality.get("f1", float("nan")),
            live_drift.drift_share if live_drift else float("nan"),
            live_drift.target_drift if live_drift else None,
        )

    # ------------------------------------------------------------------ доставка
    def serve(self, port: int = config.PROMETHEUS_PORT) -> None:
        """Поднимает HTTP-сервер /metrics на заданном порту."""
        start_http_server(port, registry=self.registry)
        logger.info("Prometheus exporter слушает http://0.0.0.0:%d/metrics", port)

    def write_textfile(self, path: Path | str) -> Path:
        """Сохраняет метрики в формате Prometheus textfile."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_to_textfile(str(path), self.registry)
        logger.info("Textfile-метрики записаны: %s", path)
        return path

    def push(self, gateway: str = config.PUSHGATEWAY_URL, job: str = config.PROMETHEUS_JOB) -> None:
        """Push в Pushgateway (для batch-запусков)."""
        push_to_gateway(gateway, job=job, registry=self.registry)
        logger.info("Метрики отправлены в Pushgateway %s (job=%s)", gateway, job)
