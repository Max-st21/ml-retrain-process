"""Airflow-DAG «дрифт -> переобучение -> Staging».

Граф задач:

    monitor >> check_drift >> should_retrain --(true)--> retrain_model --> verify_model
                                            \\--(false)--> skip_retraining

* `monitor` — пересчитывает дрифт/качество/fairness и baseline-метрики;
* `check_drift` — считает дрифт и пишет вердикт в `reports/drift_trigger.json`
  (файл же читает `src/retraining.py`, если запускать его отдельно);
* `should_retrain` — ветвление по доле дрейфующих признаков;
* `retrain_model` — AutoML + quality gate + регистрация версии в Staging;
* `verify_model` — проверяет, что версия действительно попала в реестр;
* `skip_retraining` — заглушка, чтобы DAG оставался зелёным без переобучения.

DAG импортируется и без установленного Airflow: локально его можно прогнать
напрямую (`python -m dags.retrain_dag --force`), что удобно для отладки.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta

from src import config, registry, retraining

logger = logging.getLogger(__name__)

try:  # Airflow в песочнице может отсутствовать — модуль всё равно импортируем
    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator, PythonOperator

    AIRFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover - зависит от окружения
    DAG = EmptyOperator = BranchPythonOperator = PythonOperator = None  # type: ignore[assignment]
    AIRFLOW_AVAILABLE = False

DAG_ID = config.AIRFLOW_DAG_ID
TASK_MONITOR = "monitor"
TASK_CHECK_DRIFT = "check_drift"
TASK_BRANCH = "should_retrain"
TASK_RETRAIN = "retrain_model"
TASK_VERIFY = "verify_model"
TASK_SKIP = "skip_retraining"


# --------------------------------------------------------------- задачи DAG
def task_monitor() -> dict:
    """Пересчитывает мониторинг и возвращает краткую сводку (XCom)."""
    from src import pipeline

    summary = pipeline.run_cycle(
        retrain=False, live_scenario=config.LIVE_SCENARIO, build_html=True
    )
    payload = {
        "live_scenario": summary.live_scenario,
        "baseline_f1": summary.baseline.get("f1"),
        "live_f1": summary.quality.get(summary.live_scenario, {}).get("f1"),
    }
    logger.info("Мониторинг: %s", json.dumps(payload, ensure_ascii=False))
    return payload


def task_check_drift() -> dict:
    """Считает дрифт и сохраняет вердикт drift-гейта."""
    payload = retraining.run_drift_check(scenario=config.LIVE_SCENARIO, build_html=True)
    trigger = payload["trigger"]
    return {
        "scenario": payload["scenario"],
        "triggered": bool(trigger["triggered"]),
        "reasons": list(trigger["reasons"]),
        "drift_share": payload["drift"].get("drift_share"),
    }


def task_branch(verdict: dict | None = None, **context) -> str:
    """Выбирает ветку по вердикту `check_drift`."""
    if verdict is None:
        ti = context.get("ti")
        verdict = ti.xcom_pull(task_ids=TASK_CHECK_DRIFT) if ti is not None else None
    verdict = verdict or {}
    if verdict.get("triggered"):
        logger.info("Дрифт превышен — переобучаем: %s", verdict.get("reasons"))
        return TASK_RETRAIN
    logger.info("Дрифт в норме — переобучение пропускаем: %s", verdict.get("reasons"))
    return TASK_SKIP


def task_retrain(force: bool = False) -> dict:
    """AutoML + quality gate + регистрация версии в Staging."""
    report = retraining.run_retraining(force=force, scenario=config.LIVE_SCENARIO)
    return {
        "status": report.get("status"),
        "reasons": report.get("reasons"),
        "version": (report.get("registry") or {}).get("version"),
        "stage": (report.get("registry") or {}).get("stage"),
        "f1": (report.get("automl") or {}).get("metrics", {}).get("f1"),
    }


def task_verify() -> dict:
    """Проверяет, что свежая версия видна в реестре (Staging/Production)."""
    info: dict = {}
    for stage in (config.STAGE_STAGING, config.STAGE_PRODUCTION):
        try:
            latest = registry.get_latest_version(stage=stage)
        except (LookupError, RuntimeError) as exc:
            info[stage] = {"error": str(exc)}
            continue
        info[stage] = latest.to_dict() if latest is not None else {"version": None}
    logger.info("Состояние реестра: %s", json.dumps(info, ensure_ascii=False, default=str))
    return info


def task_skip() -> str:
    """Ничего не делает: DAG остаётся зелёным, когда переобучение не нужно."""
    logger.info("Переобучение не требуется — задача %s завершена", TASK_SKIP)
    return "skipped"


# ------------------------------------------------------------- сборка графа
def build_dag(dag_id: str = DAG_ID):
    """Собирает DAG (требует установленного Apache Airflow)."""
    if not AIRFLOW_AVAILABLE:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "Apache Airflow не установлен: `pip install apache-airflow==2.9.3`. "
            "Локально пайплайн можно прогнать командой `python -m dags.retrain_dag --force`."
        )

    default_args = {
        "owner": config.AIRFLOW_OWNER,
        "retries": config.AIRFLOW_RETRIES,
        "retry_delay": timedelta(minutes=config.AIRFLOW_RETRY_DELAY_MIN),
        "depends_on_past": False,
        "email_on_failure": False,
    }
    start_date = datetime.fromisoformat(config.AIRFLOW_START_DATE)

    with DAG(
        dag_id=dag_id,
        description="Drift -> AutoML retrain -> Quality gate -> MLflow Staging",
        schedule=config.AIRFLOW_SCHEDULE,
        start_date=start_date,
        catchup=config.AIRFLOW_CATCHUP,
        max_active_runs=1,
        default_args=default_args,
        tags=list(config.AIRFLOW_TAGS),
    ) as dag:
        monitor = PythonOperator(task_id=TASK_MONITOR, python_callable=task_monitor)
        check_drift = PythonOperator(task_id=TASK_CHECK_DRIFT, python_callable=task_check_drift)
        branch = BranchPythonOperator(task_id=TASK_BRANCH, python_callable=task_branch)
        retrain = PythonOperator(task_id=TASK_RETRAIN, python_callable=task_retrain)
        verify = PythonOperator(task_id=TASK_VERIFY, python_callable=task_verify)
        skip = EmptyOperator(task_id=TASK_SKIP)

        monitor >> check_drift >> branch >> [retrain, skip]
        retrain >> verify

    return dag


if AIRFLOW_AVAILABLE:  # pragma: no branch - в среде без Airflow модуль молчит
    dag = build_dag()
else:  # pragma: no cover - зависит от окружения
    dag = None


# --------------------------------------------------- локальный прогон без Airflow
def run_locally(force: bool = False) -> dict:
    """Последовательный прогон задач без Airflow (smoke-тест / CI)."""
    logger.info("Локальный прогон DAG %s (force=%s)", DAG_ID, force)
    monitoring = task_monitor()
    verdict = task_check_drift()
    next_task = task_branch(verdict=verdict)
    result: dict = {"monitoring": monitoring, "drift": verdict, "branch": next_task}
    if next_task == TASK_RETRAIN or force:
        result["retrain"] = task_retrain(force=force)
        result["verify"] = task_verify()
    else:
        result["retrain"] = task_skip()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "dag_last_run.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dags.retrain_dag",
        description="Локальный прогон DAG переобучения (без Airflow)",
    )
    parser.add_argument("--force", action="store_true", help="переобучить независимо от дрейфа")
    parser.add_argument("--verbose", action="store_true", help="подробный лог")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
        datefmt="%H:%M:%S",
    )
    result = run_locally(force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
