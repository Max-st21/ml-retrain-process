"""A/B-роутер: детерминированное разбиение трафика между Production и Staging.

Схема эксперимента:

* контроль — модель в стадии `Production` (`DZ_AB_CONTROL_STAGE`);
* лечение — новая модель в `Staging` (`DZ_AB_TREATMENT_STAGE`);
* бакет считается как `sha256(user_id + salt) % 100`, поэтому один и тот же
  пользователь всегда попадает в один и тот же вариант (важно для сравнения
  конверсии), а соль позволяет перезапустить эксперимент с новой разбивкой;
* каждый запрос пишется в JSONL-журнал (`logs/ab_requests.jsonl`): версия модели,
  входные фичи, скор, порог и факт конверсии, — на нём затем считается
  статистика (`src/ab_analysis.py`);
* `POST /admin/split` меняет долю treatment-трафика на лету (70/30, 50/50),
  не перезапуская сервис; соль бакета при этом сохраняется.

Flask-приложение создаётся фабрикой `create_app`, поэтому в тестах роутер можно
подменить моделями-заглушками без MLflow.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import config, registry

logger = logging.getLogger(__name__)

CONTROL = "control"
TREATMENT = "treatment"


# ------------------------------------------------------------------- бакетинг
def bucket_of(user_id: Any, salt: str | None = None, buckets: int = 100) -> int:
    """Стабильный бакет [0, buckets) для пользователя."""
    key = f"{user_id}:{salt if salt is not None else config.AB_SALT}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % buckets


def assign_variant(user_id: Any, split_pct: int | None = None, salt: str | None = None) -> str:
    """Возвращает `treatment`, если бакет попал в долю `split_pct` (в процентах)."""
    share = config.AB_SPLIT_PCT if split_pct is None else int(split_pct)
    if not 0 <= share <= 100:
        raise ValueError("AB_SPLIT_PCT должен быть в интервале [0, 100]")
    return TREATMENT if bucket_of(user_id, salt) < share else CONTROL


def _jsonable_features(values: dict) -> dict:
    """Приводит признаки запроса к JSON-совместимому виду (numpy/NaN -> python)."""
    result: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, (list, tuple, dict)):
            result[str(key)] = value
            continue
        if pd.isna(value):
            result[str(key)] = None
            continue
        result[str(key)] = value.item() if hasattr(value, "item") else value
    return result


# -------------------------------------------------------------- журнал запросов
@dataclass
class RequestLog:
    """Журнал скоринговых запросов (JSONL, по строке на запрос)."""

    path: Path = field(default_factory=lambda: Path(config.AB_REQUEST_LOG))

    def __post_init__(self) -> None:
        # CLI передаёт путь строкой (`--log`) — приводим к Path один раз.
        self.path = Path(self.path)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def read(self) -> list[dict]:
        return load_requests(self.path)

    def reset(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")


def load_requests(path: Path | str | None = None) -> list[dict]:
    """Читает журнал запросов, пропуская битые строки."""
    target = Path(path) if path else Path(config.AB_REQUEST_LOG)
    if not target.exists():
        return []
    records: list[dict] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("Пропускаю битую строку журнала A/B: %s", line[:120])
    return records


def requests_frame(records: list[dict] | None = None) -> pd.DataFrame:
    """Журнал запросов в виде DataFrame (для статистики)."""
    rows = load_requests() if records is None else records
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "user_id", "variant", "proba_bad", "y_pred", "converted"]
        )
    return pd.DataFrame(rows)


def summarize(records: list[dict] | None = None) -> dict:
    """Быстрая сводка по вариантам: число запросов, доля «плохих», конверсия."""
    frame = requests_frame(records)
    if frame.empty:
        return {"total": 0, "by_variant": {}}
    summary: dict[str, Any] = {"total": int(len(frame)), "by_variant": {}}
    for variant, chunk in frame.groupby("variant"):
        converted = None
        if "converted" in chunk:
            converted = pd.to_numeric(chunk["converted"], errors="coerce").dropna()
        summary["by_variant"][str(variant)] = {
            "n": int(len(chunk)),
            "mean_proba": float(chunk["proba_bad"].astype(float).mean()),
            "bad_rate": float(chunk["y_pred"].astype(float).mean()),
            "conversion": (
                None if converted is None or converted.empty else float(converted.mean())
            ),
            "revenue": None if converted is None or converted.empty else float(converted.sum()),
        }
    return summary


# --------------------------------------------------------------------- роутер
class ABRouter:
    """Скорит запрос моделью Production или Staging в зависимости от бакета."""

    def __init__(
        self,
        control_model: registry.ServingModel | None = None,
        treatment_model: registry.ServingModel | None = None,
        split_pct: int | None = None,
        salt: str | None = None,
        control_stage: str | None = None,
        treatment_stage: str | None = None,
        log: RequestLog | None = None,
    ) -> None:
        self.split_pct = config.AB_SPLIT_PCT if split_pct is None else int(split_pct)
        self.salt = salt or config.AB_SALT
        self.control_stage = control_stage or config.AB_CONTROL_STAGE
        self.treatment_stage = treatment_stage or config.AB_TREATMENT_STAGE
        self.log = log or RequestLog()
        # В кэш попадают только реально переданные модели: отсутствие ключа означает
        # "ещё не пытались загрузить" (см. _ensure_model), None — "загрузить не удалось".
        self._models: dict[str, registry.ServingModel | None] = {}
        if control_model is not None:
            self._models[CONTROL] = control_model
        if treatment_model is not None:
            self._models[TREATMENT] = treatment_model

    # ------------------------------------------------------------- модели
    def _load(self, variant: str) -> registry.ServingModel | None:
        stage = self.control_stage if variant == CONTROL else self.treatment_stage
        try:
            return registry.load_serving_model(stage=stage)
        except (LookupError, RuntimeError) as exc:
            logger.warning("Модель для варианта %s (%s) недоступна: %s", variant, stage, exc)
            return None

    def _ensure_model(self, variant: str) -> registry.ServingModel | None:
        """Ленивая загрузка варианта: одна попытка на процесс."""
        if variant not in self._models:
            self._models[variant] = self._load(variant)
        return self._models.get(variant)

    def model_for(self, variant: str) -> tuple[registry.ServingModel, bool]:
        """Возвращает (модель, признак фолбэка на контроль)."""
        model = self._ensure_model(variant)
        if model is not None:
            return model, False

        control = self._ensure_model(CONTROL)
        if control is None:
            raise LookupError("Нет ни одной доступной модели в реестре (ни Production, ни Staging)")
        return control, variant != CONTROL

    def variant_of(self, user_id: Any) -> str:
        return assign_variant(user_id, self.split_pct, self.salt)

    # ------------------------------------------------------------- скоринг
    def score(
        self,
        features: dict | pd.DataFrame,
        user_id: Any = None,
        converted: bool | None = None,
    ) -> dict:
        """Скорит одну заявку и пишет запись в журнал эксперимента."""
        started = time.perf_counter()
        variant = self.variant_of(user_id if user_id is not None else "anonymous")
        model, fallback = self.model_for(variant)
        frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame([features])
        proba = float(model.predict_proba(frame)[0])
        threshold = float(model.threshold)
        record = {
            "timestamp": time.time(),
            "user_id": user_id if user_id is not None else "anonymous",
            "variant": variant,
            "stage": model.stage or (self.control_stage if variant == CONTROL else self.treatment_stage),
            "model_name": model.name,
            "model_version": model.version,
            "threshold": threshold,
            "proba_bad": proba,
            "y_pred": int(proba >= threshold),
            "fallback": bool(fallback),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "converted": None if converted is None else bool(converted),
            # input-фичи запроса (требование этапа 4: журналировать вход модели)
            "features": _jsonable_features(frame.iloc[0].to_dict()),
        }
        self.log.append(record)
        return record

    def describe(self, load: bool = True) -> dict:
        """Состояние вариантов (для /health и /model-info).

        При ``load=True`` недостающие модели подтягиваются из реестра, поэтому
        ``loaded`` отражает реальную доступность стадии, а не только состояние кэша.
        """
        variants: dict[str, dict] = {}
        for variant in (CONTROL, TREATMENT):
            model = self._ensure_model(variant) if load else self._models.get(variant)
            variants[variant] = (
                {"loaded": False}
                if model is None
                else {"loaded": True, **model.describe()}
            )
        return {
            "split_pct": self.split_pct,
            "salt": self.salt,
            "control_stage": self.control_stage,
            "treatment_stage": self.treatment_stage,
            "variants": variants,
        }


# ------------------------------------------------------------------ Flask API
def create_app(router: ABRouter | None = None):
    """Фабрика Flask-приложения A/B-роутера."""
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    app.config["AB_ROUTER"] = router or ABRouter()

    def _router() -> ABRouter:
        return app.config["AB_ROUTER"]

    @app.get("/health")
    def health():
        try:
            payload = _router().describe()
        except (LookupError, RuntimeError) as exc:  # pragma: no cover - защита от падения
            return jsonify({"status": "error", "detail": str(exc)}), 503
        return jsonify({"status": "ok", **payload})

    @app.get("/model-info")
    def model_info():
        return jsonify(_router().describe())

    @app.post("/admin/split")
    def set_split():
        """Меняет долю treatment-трафика на лету (без перезапуска сервиса)."""
        payload = request.get_json(silent=True) or {}
        value = payload.get("split_pct", payload.get("split"))
        if value is None:
            return jsonify({"error": "передайте split_pct (0..100)"}), 400
        try:
            share = int(value)
        except (TypeError, ValueError):
            return jsonify({"error": "split_pct должен быть целым числом 0..100"}), 400
        if not 0 <= share <= 100:
            return jsonify({"error": "split_pct должен быть в интервале [0, 100]"}), 400
        _router().split_pct = share
        logger.info("Доля treatment-трафика изменена: %s%%", share)
        return jsonify(_router().describe())

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        features = payload.get("features")
        if not isinstance(features, dict):
            features = {
                key: value
                for key, value in payload.items()
                if key not in {"user_id", "converted", "features"}
            }
        if not features:
            return jsonify({"error": "пустой запрос: передайте признаки заявки"}), 400
        try:
            record = _router().score(
                features, user_id=payload.get("user_id"), converted=payload.get("converted")
            )
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(record)

    @app.get("/stats")
    def stats():
        return jsonify(summarize(load_requests(_router().log.path)))

    return app


def run_server(host: str | None = None, port: int | None = None, debug: bool = False) -> None:
    """Запуск роутера (`python -m src.pipeline serve`)."""
    bind_host = host or config.AB_ROUTER_HOST
    bind_port = int(port or config.AB_ROUTER_PORT)
    app = create_app()
    logger.info("A/B-роутер слушает http://%s:%s", bind_host, bind_port)
    app.run(host=bind_host, port=bind_port, debug=debug)


# --------------------------------------------------- синтетический трафик A/B
def simulate_requests(
    n: int = 400,
    conversion_control: float = 0.20,
    conversion_treatment: float = 0.24,
    split_pct: int | None = None,
    seed: int = config.RANDOM_STATE,
    log: RequestLog | None = None,
    start_ts: float | None = None,
) -> list[dict]:
    """Генерирует журнал эксперимента (демо/тесты без MLflow и Flask)."""
    rng = random.Random(seed)
    base_ts = start_ts if start_ts is not None else time.time()
    records: list[dict] = []
    for index in range(int(n)):
        user_id = f"user-{index:05d}"
        variant = assign_variant(user_id, split_pct)
        probability = conversion_treatment if variant == TREATMENT else conversion_control
        proba = rng.betavariate(2.0, 5.0)
        records.append(
            {
                "timestamp": base_ts + index * 1.0,
                "user_id": user_id,
                "variant": variant,
                "stage": CONTROL if variant == CONTROL else TREATMENT,
                "model_name": config.MLFLOW_REGISTERED_MODEL,
                "model_version": "simulated",
                "threshold": 0.5,
                "proba_bad": round(proba, 6),
                "y_pred": int(proba >= 0.5),
                "fallback": False,
                "latency_ms": round(rng.uniform(2.0, 25.0), 3),
                "converted": bool(rng.random() < probability),
            }
        )
    if log is not None:
        for record in records:
            log.append(record)
    return records
