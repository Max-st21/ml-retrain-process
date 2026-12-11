"""Оркестрация переобучения: drift-триггер -> AutoML -> quality gate -> Staging.

Модуль связывает контур мониторинга с контуром MLOps и не содержит UI:

1. `evaluate_drift_trigger` — решает, нужно ли переобучение (доля дрейфующих
   признаков и/или PSI таргета);
2. `automl.train_model` — обучает и логирует кандидатов в MLflow;
3. `evaluate_quality_gate` — не пускает в реестр заведомо плохую модель
   (абсолютные пороги F1/ROC AUC + допуск просадки относительно baseline);
4. `registry.promote_to_staging` — версия попадает в Staging, откуда её
   забирает A/B-роутер.

Итог прогона сериализуется в `reports/retrain_report.json` и используется
Airflow-таском для ветвления и человеком — для разбора инцидентов.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import automl, config, data, drift, model, registry, scenarios
from .contracts import DriftSummary
from .data import Schema

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ drift-гейт
@dataclass
class DriftTrigger:
    """Решение о необходимости переобучения по результатам drift-отчёта."""

    triggered: bool
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "triggered": self.triggered,
            "reasons": list(self.reasons),
            "details": dict(self.details),
        }


def evaluate_drift_trigger(
    summary: DriftSummary | None,
    share_threshold: float | None = None,
    trigger_on_target: bool | None = None,
    top_n: int = 5,
) -> DriftTrigger:
    """Проверяет, превышен ли порог доли дрейфующих признаков (и PSI таргета)."""
    threshold = config.DRIFT_GATE_SHARE if share_threshold is None else float(share_threshold)
    target_enabled = (
        config.DRIFT_TRIGGER_ON_TARGET if trigger_on_target is None else bool(trigger_on_target)
    )
    if summary is None:
        return DriftTrigger(False, ["drift-отчёт не передан"], {"threshold": threshold})

    reasons: list[str] = []
    if summary.drift_share >= threshold:
        reasons.append(
            f"доля дрейфующих признаков {summary.drift_share:.2f} >= порога {threshold:.2f}"
            f" ({summary.drifted_columns}/{summary.total_columns})"
        )
    elif summary.dataset_drift:
        reasons.append("Evidently зафиксировал дрейф датасета на уровне отчёта")
    if target_enabled and summary.target_drift:
        if summary.target_score is None:
            reasons.append("дрейф таргета")
        else:
            reasons.append(
                f"дрейф таргета ({summary.target_method}={summary.target_score:.3f})"
            )

    drifted = sorted(
        (column for column in summary.columns if column.drift_detected),
        key=lambda column: column.score,
        reverse=True,
    )
    details = {
        "scenario": summary.scenario,
        "drift_share": summary.drift_share,
        "drifted_columns": summary.drifted_columns,
        "total_columns": summary.total_columns,
        "threshold": threshold,
        "dataset_drift": summary.dataset_drift,
        "target_score": summary.target_score,
        "target_drift": summary.target_drift,
        "top_drifted": [
            {"column": column.column, "score": column.score, "method": column.method}
            for column in drifted[:top_n]
        ],
    }
    return DriftTrigger(bool(reasons), reasons, details)


# --------------------------------------------------------------- quality gate
@dataclass
class QualityGate:
    """Результат проверки качества новой модели перед регистрацией."""

    passed: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "reasons": list(self.reasons),
        }


def _check(
    name: str,
    value: float | None,
    threshold: float | None,
    passed: bool,
    note: str = "",
) -> dict[str, Any]:
    return {
        "check": name,
        "value": None if value is None else float(value),
        "threshold": None if threshold is None else float(threshold),
        "passed": bool(passed),
        "note": note,
    }


def evaluate_quality_gate(
    metrics: dict[str, float],
    baseline: dict[str, float] | None = None,
    min_f1: float | None = None,
    min_roc_auc: float | None = None,
    max_f1_drop: float | None = None,
) -> QualityGate:
    """Порог по F1/ROC AUC + допуск просадки F1 относительно baseline-модели."""
    f1_floor = config.MODEL_GATE_MIN_F1 if min_f1 is None else float(min_f1)
    auc_floor = config.MODEL_GATE_MIN_ROC_AUC if min_roc_auc is None else float(min_roc_auc)
    allowed_drop = config.MODEL_GATE_MAX_F1_DROP if max_f1_drop is None else float(max_f1_drop)

    checks: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []

    f1 = metrics.get("f1")
    f1_value = None if f1 is None else float(f1)
    if f1_value is None:
        checks["min_f1"] = _check("min_f1", None, f1_floor, False, "метрика отсутствует")
        reasons.append("F1 не рассчитан")
    else:
        passed = f1_value >= f1_floor
        checks["min_f1"] = _check("min_f1", f1_value, f1_floor, passed)
        if not passed:
            reasons.append(f"F1={f1_value:.3f} ниже порога {f1_floor:.3f}")

    auc = metrics.get("roc_auc")
    auc_value = None if auc is None else float(auc)
    auc_passed = auc_value is not None and auc_value >= auc_floor
    checks["min_roc_auc"] = _check(
        "min_roc_auc",
        auc_value,
        auc_floor,
        auc_passed,
        "" if auc_value is not None else "ROC AUC не рассчитан (один класс в holdout)",
    )
    if auc_value is not None and not auc_passed:
        reasons.append(f"ROC AUC={auc_value:.3f} ниже порога {auc_floor:.3f}")

    baseline_f1 = (baseline or {}).get("f1")
    if baseline_f1 is None:
        checks["f1_vs_baseline"] = _check(
            "f1_vs_baseline", None, allowed_drop, True, "baseline-метрики недоступны"
        )
    else:
        drop = float(baseline_f1) - (f1_value if f1_value is not None else 0.0)
        passed = drop <= allowed_drop
        checks["f1_vs_baseline"] = _check("f1_vs_baseline", drop, allowed_drop, passed)
        if not passed:
            reasons.append(
                f"просадка F1 к baseline {drop:.3f} больше допуска {allowed_drop:.3f}"
            )

    passed = all(check["passed"] for check in checks.values())
    return QualityGate(passed, checks, reasons)


# ------------------------------------------------------------ рабочие окна данных
def load_windows(scenario: str | None = None) -> tuple[Schema, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Возвращает (schema, все данные, reference-окно, live-окно сценария)."""
    frame = data.load_credit_g()
    schema = data.build_schema(frame)
    reference, current = data.split_reference_current(frame)
    windows = scenarios.build_scenarios(current)
    name = scenario or config.LIVE_SCENARIO
    if name not in windows:
        raise ValueError(f"Неизвестный сценарий '{name}'. Доступны: {sorted(windows)}")
    return schema, frame, reference, windows[name]


def _drift_summary_to_dict(summary: DriftSummary) -> dict:
    payload = summary.__dict__.copy()
    payload["columns"] = [
        {
            "column": column.column,
            "score": column.score,
            "method": column.method,
            "drift_detected": column.drift_detected,
        }
        for column in summary.columns
    ]
    return payload


def _scoring_model(reference: pd.DataFrame, schema: Schema) -> model.CreditModel:
    """Текущая модель для скоринга: сохранённая или обученная на reference."""
    if config.MODEL_PATH.exists():
        return model.CreditModel.load()
    logger.info("Артефакт модели не найден — обучаю на reference-окне")
    credit_model = model.CreditModel.fit(reference, schema)
    credit_model.save()
    return credit_model


# ---------------------------------------------------------------- drift-проверка
def run_drift_check(
    scenario: str | None = None,
    build_html: bool = True,
    share_threshold: float | None = None,
    trigger_on_target: bool | None = None,
) -> dict:
    """Airflow-таск `check_drift`: считает дрифт и вердикт «переобучать или нет»."""
    schema, _, reference, live = load_windows(scenario)
    name = scenario or config.LIVE_SCENARIO
    html_path = config.REPORTS_DIR / f"drift_{name}.html" if build_html else None
    # Evidently сравнивает не только признаки, но и предсказания/таргет,
    # поэтому окна скорим текущей моделью (как в pipeline.run_cycle).
    credit_model = _scoring_model(reference, schema)
    reference_scored = credit_model.score(reference).frame.reset_index(drop=True)
    live_scored = credit_model.score(live).frame.reset_index(drop=True)
    summary = drift.analyse_drift(
        reference_df=reference_scored,
        current_df=live_scored,
        schema=schema,
        scenario=name,
        html_path=html_path,
    )
    trigger = evaluate_drift_trigger(summary, share_threshold, trigger_on_target)
    payload = {
        "checked_at": time.time(),
        "scenario": name,
        "trigger": trigger.to_dict(),
        "drift": _drift_summary_to_dict(summary),
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DRIFT_TRIGGER_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Drift-гейт: %s (share=%.2f, порог drift=%.2f) -> %s",
        name,
        summary.drift_share,
        trigger.details.get("threshold", 0.0),
        "переобучаем" if trigger.triggered else "переобучение не требуется",
    )
    return payload


def load_drift_payload(path: Path | str | None = None) -> dict | None:
    """Читает вердикт drift-гейта, если он уже посчитан."""
    target = Path(path) if path else config.DRIFT_TRIGGER_PATH
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Не удалось прочитать %s — считаю, что вердикта нет", target)
        return None


# -------------------------------------------------------------- переобучение
def save_retrain_report(report: dict, path: Path | str | None = None) -> Path:
    """Сохраняет отчёт прогона (его же читают тесты и Airflow)."""
    target = Path(path) if path else config.RETRAIN_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Отчёт о переобучении сохранён: %s", target)
    return target


def _finalize_report(report: dict, started: float) -> dict:
    report["finished_at"] = time.time()
    report["duration_sec"] = round(report["finished_at"] - started, 3)
    save_retrain_report(report)
    return report


def run_retraining(
    force: bool = False,
    scenario: str | None = None,
    drift_payload: dict | None = None,
    backend: str | None = None,
    register: bool = True,
    promote_stage: str | None = config.STAGE_STAGING,
    log_to_mlflow: bool = True,
    train_on: str = "all",
) -> dict:
    """Полный цикл переобучения: drift-гейт -> AutoML -> quality gate -> Registry.

    `force=True` игнорирует drift-гейт (ручной запуск из Airflow/CLI).
    `drift_payload` — результат `run_drift_check`; если не передан, читается
    `reports/drift_trigger.json`, а при его отсутствии считается, что
    переобучение не требуется.
    """
    started = time.time()
    payload = drift_payload if drift_payload is not None else load_drift_payload()
    trigger = dict((payload or {}).get("trigger") or {})
    triggered = bool(trigger.get("triggered")) or bool(force)
    baseline = model.load_baseline()

    report: dict[str, Any] = {
        "started_at": started,
        "scenario": scenario or config.LIVE_SCENARIO,
        "force": bool(force),
        "train_on": train_on,
        "drift": trigger,
        "baseline": baseline,
        "status": "unknown",
        "reasons": [],
    }
    if not triggered:
        report["status"] = "skipped_no_drift"
        report["reasons"] = list(trigger.get("reasons") or []) or ["дрифт ниже порога"]
        logger.info("Переобучение не требуется: %s", "; ".join(report["reasons"]))
        return _finalize_report(report, started)

    if train_on not in {"all", "reference", "current"}:
        raise ValueError("train_on должен быть одним из: all, reference, current")

    schema, frame, reference, current = load_windows(scenario)
    train_frame = {"all": frame, "reference": reference, "current": current}[train_on]
    logger.info(
        "Переобучение: сценарий=%s, окно=%s (%d строк), baseline F1=%s",
        report["scenario"],
        train_on,
        len(train_frame),
        f"{baseline.get('f1'):.3f}" if baseline.get("f1") is not None else "n/a",
    )

    result = automl.train_model(
        train_frame,
        schema,
        backend=backend,
        log_to_mlflow=log_to_mlflow,
        run_name=f"retrain-{report['scenario']}",
    )
    gate = evaluate_quality_gate(result.metrics, baseline)
    report["automl"] = result.to_dict()
    report["quality_gate"] = gate.to_dict()

    if not gate.passed:
        report["status"] = "rejected_quality_gate"
        report["reasons"] = gate.reasons
        logger.warning("Quality gate не пройден: %s", "; ".join(gate.reasons))
        return _finalize_report(report, started)

    if not result.model_uri:
        report["status"] = "trained_only"
        report["reasons"] = ["MLflow недоступен — версия не зарегистрирована"]
        return _finalize_report(report, started)

    if not register:
        report["status"] = "trained_only"
        report["reasons"] = ["регистрация отключена (register=False)"]
        return _finalize_report(report, started)

    version = registry.register_model(
        result.model_uri,
        tags={
            "scenario": report["scenario"],
            "best_model": result.best_model,
            "automl_backend": result.backend,
            "f1": f"{result.metrics.get('f1', float('nan')):.4f}",
        },
        description=f"AutoML ({result.backend}): {result.best_model}",
    )
    if promote_stage:
        version = registry.promote(
            version.version, promote_stage, metrics=result.metrics, archive_existing=True
        )
    report["registry"] = version.to_dict()
    report["status"] = "registered"
    logger.info(
        "Модель зарегистрирована: %s v%s (%s)", version.name, version.version, version.stage
    )
    return _finalize_report(report, started)


def format_report(report: dict) -> str:
    """Человекочитаемая сводка прогона переобучения."""
    lines = [
        f"status       : {report.get('status')}",
        f"scenario     : {report.get('scenario')}",
        f"drift trig.  : {(report.get('drift') or {}).get('triggered')}",
    ]
    for reason in report.get("reasons") or []:
        lines.append(f"  reason     : {reason}")
    automl_block = report.get("automl") or {}
    if automl_block:
        lines.append(f"backend      : {automl_block.get('backend')}")
        lines.append(f"best_model   : {automl_block.get('best_model')}")
        metrics = automl_block.get("metrics") or {}
        for key in ("f1", "roc_auc", "precision", "recall"):
            if key in metrics:
                lines.append(f"  {key:<11}{float(metrics[key]):.4f}")
        lines.append(f"threshold    : {float(automl_block.get('threshold', 0.0)):.3f}")
        lines.append(f"model_uri    : {automl_block.get('model_uri') or '-'}")
    registry_block = report.get("registry") or {}
    if registry_block:
        lines.append(
            f"registry     : {registry_block.get('name')} v{registry_block.get('version')}"
            f" ({registry_block.get('stage')})"
        )
    lines.append(f"duration     : {report.get('duration_sec', 0.0):.1f} c")
    return "\n".join(lines)

