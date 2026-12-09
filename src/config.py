"""Конфигурация проекта: пути, константы, пороги алертов.

Все "магические" числа собраны здесь, чтобы пайплайн, отчёты и правила
Prometheus (deploy/alert_rules.yml) говорили на одном языке.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- пути
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEPLOY_DIR = PROJECT_ROOT / "deploy"

MODEL_PATH = ARTIFACTS_DIR / "lgbm_credit_g.pkl"
SCHEMA_PATH = ARTIFACTS_DIR / "schema.json"
BASELINE_PATH = ARTIFACTS_DIR / "baseline_metrics.json"
MONITORING_JSON_PATH = REPORTS_DIR / "monitoring_summary.json"

# ------------------------------------------------------------------- датасет
OPENML_DATASET = "credit-g"
OPENML_VERSION = 1
TARGET = "class"
POSITIVE_LABEL = "bad"  # "bad" = дефолт заёмщика -> интересующий (positive) класс
NEGATIVE_LABEL = "good"
SENSITIVE = "sex"  # защищённый признак для fairness-анализа (выводится из personal_status)
PROTECTED_COLUMNS = (SENSITIVE,)  # не попадают в признаки модели, но участвуют в дрифт-отчёте

RANDOM_STATE = 42
TEST_SIZE = 0.3  # размер "текущего" (production) окна данных

# --------------------------------------------------------------------- модель
LGBM_PARAMS: dict[str, object] = {
    "objective": "binary",
    "n_estimators": 600,  # верхняя граница: реальное число деревьев выбирает early stopping
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 3.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}
VALIDATION_FRACTION = 0.2  # стратифицированная часть reference-окна для early stopping
EARLY_STOPPING_ROUNDS = 50

# ------------------------------------------------------- сценарии дрифта
AGE_SHIFT_YEARS = 5.0  # сдвиг распределения age: +5 лет
SHIFTED_BAD_SHARE = 0.60  # целевая доля класса "bad" после сдвига (в исходных данных ~0.30)

# --------------------------------------------------------------- пороги
DRIFT_SHARE_THRESHOLD = 0.30  # доля дрейфующих признаков -> "дрифт датасета"
DRIFT_PVALUE_THRESHOLD = 0.05  # порог stat-теста для одного признака (как в evidently)
ALERT_F1_THRESHOLD = 0.50  # "жёсткий минимум" F1 (baseline модели ~0.57)
ALERT_F1_RELATIVE_DROP = 0.10  # падение F1 относительно baseline на 10% и более
ALERT_F1_ABS_DROP = 0.05  # либо абсолютное падение F1 на 0.05
ALERT_DPD_THRESHOLD = 0.10  # demographic parity difference (по модулю)
ALERT_EOD_THRESHOLD = 0.10  # equalized odds difference
ALERT_DIR_THRESHOLD = 0.80  # disparate impact ratio (правило 80%)

# ------------------------------------------------------------ Prometheus
PROMETHEUS_PORT = 8000
PROMETHEUS_JOB = "dz_monitoring"
PUSHGATEWAY_URL = "http://localhost:9091"  # используется только при --push-gateway
