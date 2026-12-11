"""Конфигурация проекта: пути, константы, пороги алертов.

Все "магические" числа собраны здесь, чтобы пайплайн, отчёты и правила
Prometheus (deploy/alert_rules.yml) говорили на одном языке.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv необязателен: без него работают значения по умолчанию
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - зависит от окружения
    load_dotenv = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- пути
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# .env рядом с корнем проекта (не коммитится, шаблон — .env.example)
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)


# ------------------------------------------------------------------ env-хелперы
def _env_str(name: str, default: str) -> str:
    """Строка из окружения; пустое значение трактуется как «не задано»."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y", "t"}


DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEPLOY_DIR = PROJECT_ROOT / "deploy"
LOGS_DIR = PROJECT_ROOT / "logs"
DAGS_DIR = PROJECT_ROOT / "dags"

MODEL_PATH = ARTIFACTS_DIR / "lgbm_credit_g.pkl"
SCHEMA_PATH = ARTIFACTS_DIR / "schema.json"
BASELINE_PATH = ARTIFACTS_DIR / "baseline_metrics.json"
MONITORING_JSON_PATH = REPORTS_DIR / "monitoring_summary.json"
MLFLOW_DB_PATH = ARTIFACTS_DIR / "mlflow.db"
AB_REPORT_PATH = REPORTS_DIR / "ab_report.json"
RETRAIN_REPORT_PATH = REPORTS_DIR / "retrain_report.json"
AB_REQUEST_LOG = LOGS_DIR / "ab_requests.jsonl"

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

# =============================================================================
#              Production-контур: drift -> AutoML -> Registry -> A/B
# =============================================================================
# Всё ниже настраивается через переменные окружения (или .env, см. .env.example),
# значения по умолчанию рассчитаны на локальный запуск без внешней инфраструктуры.

# ------------------------------------------------------------- триггер переобучения
LIVE_SCENARIO = _env_str("DZ_LIVE_SCENARIO", "combined")  # какое окно считается production
DRIFT_TRIGGER_ON_TARGET = _env_bool("DZ_DRIFT_TRIGGER_ON_TARGET", True)
DRIFT_GATE_SHARE = _env_float("DZ_DRIFT_GATE_SHARE", DRIFT_SHARE_THRESHOLD)  # доля дрейфующих колонок
DRIFT_TRIGGER_PATH = REPORTS_DIR / "drift_trigger.json"  # вердикт drift-гейта (XCom между тасками)

# ------------------------------------------------------------------- MLflow
# sqlite-бэкенд — минимальный вариант, который поддерживает Model Registry локально.
MLFLOW_TRACKING_URI = _env_str(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(ARTIFACTS_DIR / 'mlflow.db').as_posix()}"
)
MLFLOW_EXPERIMENT = _env_str("MLFLOW_EXPERIMENT", "dz_credit_g_retraining")
MLFLOW_ARTIFACT_PATH = "model"  # подкаталог артефактов run'а, в нём же serving_meta.json
MLFLOW_REGISTERED_MODEL = _env_str("MLFLOW_REGISTERED_MODEL", "dz_credit_g")
MLFLOW_TRACKING_TIMEOUT = _env_int("MLFLOW_TRACKING_TIMEOUT", 60)  # сек, ожидание регистрации

# Стадии Model Registry (legacy stages) + дублирующие их алиасы для MLflow 3.x
STAGE_STAGING = "Staging"
STAGE_PRODUCTION = "Production"
STAGE_ARCHIVED = "Archived"
ALIAS_STAGING = "staging"
ALIAS_PRODUCTION = "production"

# ------------------------------------------------------ quality gate новой модели
MODEL_GATE_MIN_F1 = _env_float("DZ_MODEL_GATE_MIN_F1", 0.60)
MODEL_GATE_MIN_ROC_AUC = _env_float("DZ_MODEL_GATE_MIN_ROC_AUC", 0.75)
MODEL_GATE_MAX_F1_DROP = _env_float("DZ_MODEL_GATE_MAX_F1_DROP", 0.02)  # допуск просадки к baseline

# ------------------------------------------------------------------ AutoML
AUTOML_BACKEND = _env_str("DZ_AUTOML_BACKEND", "pycaret")  # pycaret | sklearn
AUTOML_TARGET_METRIC = _env_str("DZ_AUTOML_METRIC", "F1")  # F1 | AUC | Recall | Precision
AUTOML_FOLD = _env_int("DZ_AUTOML_FOLD", 5)
AUTOML_TRAIN_SIZE = _env_float("DZ_AUTOML_TRAIN_SIZE", 0.8)  # доля train внутри reference-окна
AUTOML_TUNE_ITER = _env_int("DZ_AUTOML_TUNE_ITER", 10)  # 0 = без tune_model
AUTOML_MAX_CANDIDATES = _env_int("DZ_AUTOML_MAX_CANDIDATES", 6)
AUTOML_LGBM_TREES = _env_int("DZ_AUTOML_LGBM_TREES", 400)  # деревьев в sklearn-фолбэке
# Кандидаты PyCaret (id из pycaret.classification). Отсутствующие библиотеки
# (xgboost/catboost) отфильтровываются автоматически.
AUTOML_PYCARET_CANDIDATES = (
    "lightgbm",
    "xgboost",
    "rf",
    "et",
    "lr",
    "dt",
)
# Кандидаты sklearn-фолбэка (используется, если pycaret не установлен).
AUTOML_SKLEARN_CANDIDATES = (
    "lightgbm",
    "logreg",
    "random_forest",
    "extra_trees",
)

# --------------------------------------------------------------- A/B-роутер
AB_SPLIT_PCT = _env_int("DZ_AB_SPLIT_PCT", 20)  # % трафика на treatment (Staging)
AB_SALT = _env_str("DZ_AB_SALT", "dz-ab-salt")  # соль стабильного бакета для нечисловых id
AB_ROUTER_HOST = _env_str("DZ_AB_HOST", "127.0.0.1")
AB_ROUTER_PORT = _env_int("DZ_AB_PORT", 8080)
AB_CONTROL_STAGE = _env_str("DZ_AB_CONTROL_STAGE", STAGE_PRODUCTION)
AB_TREATMENT_STAGE = _env_str("DZ_AB_TREATMENT_STAGE", STAGE_STAGING)

# ------------------------------------------------------- статистика эксперимента
AB_ALPHA = _env_float("DZ_AB_ALPHA", 0.05)
AB_MIN_SAMPLES = _env_int("DZ_AB_MIN_SAMPLES", 200)  # минимум наблюдений на вариант
AB_MIN_UPLIFT_REL = _env_float("DZ_AB_MIN_UPLIFT_REL", 0.05)  # +5% конверсии к контролю
AB_CONVERSION_VALUE = _env_float("DZ_AB_CONVERSION_VALUE", 100.0)  # ценность конверсии, усл. ед.
AB_ENGAGEMENT_VALUE = _env_float("DZ_AB_ENGAGEMENT_VALUE", 1.0)  # ценность единицы вовлечённости

# ------------------------------------------------------------------ Airflow
AIRFLOW_DAG_ID = _env_str("DZ_DAG_ID", "dz_credit_g_retraining")
AIRFLOW_SCHEDULE = _env_str("DZ_DAG_SCHEDULE", "0 3 * * *")  # ежедневно в 03:00
AIRFLOW_START_DATE = _env_str("DZ_DAG_START_DATE", "2024-01-01")
AIRFLOW_CATCHUP = _env_bool("DZ_DAG_CATCHUP", False)
AIRFLOW_RETRIES = _env_int("DZ_DAG_RETRIES", 2)
AIRFLOW_RETRY_DELAY_MIN = _env_int("DZ_DAG_RETRY_DELAY_MIN", 5)
AIRFLOW_TAGS = ("dz_monitoring", "mlops", "retraining")
AIRFLOW_OWNER = _env_str("DZ_DAG_OWNER", "dz-mlops")
