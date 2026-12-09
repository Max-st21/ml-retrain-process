"""Датаклассы-контракты между этапами мониторинга.

Модуль не содержит логики: только структуры, которыми обмениваются
`drift.py`, `fairness.py`, `metrics_export.py` и `pipeline.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ColumnDrift:
    """Результат проверки дрифта для одного признака."""

    column: str
    score: float
    method: str
    drift_detected: bool


@dataclass
class DriftSummary:
    """Итоги проверки дрифта для одного сценария."""

    scenario: str
    drift_share: float
    drifted_columns: int
    total_columns: int
    dataset_drift: bool
    threshold: float
    columns: list[ColumnDrift] = field(default_factory=list)
    target_score: float | None = None
    target_drift: bool | None = None
    target_method: str = "psi"
    reference_size: int = 0
    current_size: int = 0
    report_path: str | None = None


@dataclass
class FairnessReport:
    """Fairness-метрики по защищённому признаку."""

    sensitive: str
    by_group: pd.DataFrame
    gaps: dict[str, float] = field(default_factory=dict)

    def to_records(self) -> list[dict]:
        return self.by_group.reset_index().to_dict(orient="records")


@dataclass
class MonitorSummary:
    """Полный результат одного цикла мониторинга."""

    baseline: dict[str, float]
    live_scenario: str
    timestamp: float
    quality: dict[str, dict[str, float]] = field(default_factory=dict)
    drift: dict[str, DriftSummary] = field(default_factory=dict)
    fairness: dict[str, FairnessReport] = field(default_factory=dict)
    fit_report: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Сериализуемый вид (для JSON-отчёта)."""
        return {
            "baseline": self.baseline,
            "live_scenario": self.live_scenario,
            "timestamp": self.timestamp,
            "quality": self.quality,
            "fit_report": self.fit_report,
            "drift": [
                {
                    "scenario": d.scenario,
                    "drift_share": d.drift_share,
                    "drifted_columns": d.drifted_columns,
                    "total_columns": d.total_columns,
                    "dataset_drift": d.dataset_drift,
                    "threshold": d.threshold,
                    "target_score": d.target_score,
                    "target_drift": d.target_drift,
                    "target_method": d.target_method,
                    "report_path": d.report_path,
                    "columns": {
                        c.column: {
                            "score": c.score,
                            "method": c.method,
                            "drift_detected": c.drift_detected,
                        }
                        for c in d.columns
                    },
                }
                for d in self.drift.values()
            ],
            "fairness": {
                scenario: {
                    "sensitive": rep.sensitive,
                    "gaps": rep.gaps,
                    "by_group": rep.to_records(),
                }
                for scenario, rep in self.fairness.items()
            },
        }
