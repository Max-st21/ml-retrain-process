"""Обёртка над MLflow Model Registry: регистрация версий и перевод Staging -> Production.

Модуль сознательно не знает, *как* обучалась модель: он принимает любой
sklearn-совместимый estimator (pipeline PyCaret, LightGBM, логистическая
регрессия) и складывает его в MLflow вместе с метаданными скоринга
(`serving_meta.json`: порог классификации и список признаков).

Стадии (`Staging` / `Production`) — legacy-механизм MLflow, который до сих
пор поддерживается (проверено на `mlflow 3.12`), поэтому он используется как
основной, а алиасы (`staging` / `production`) выставляются параллельно: так
проект остаётся совместимым и со старым, и с новым API реестра.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)

SERVING_META_ARTIFACT = "serving_meta.json"
STAGE_TO_ALIAS = {
    config.STAGE_STAGING: config.ALIAS_STAGING,
    config.STAGE_PRODUCTION: config.ALIAS_PRODUCTION,
}


# --------------------------------------------------------------------- утилиты
def configure_tracking(tracking_uri: str | None = None) -> str:
    """Настраивает MLflow tracking URI (по умолчанию — локальная sqlite-база)."""
    import mlflow

    uri = tracking_uri or config.MLFLOW_TRACKING_URI
    if uri.startswith("sqlite:///"):
        db_path = Path(uri.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return uri


def client(tracking_uri: str | None = None):
    """MlflowClient, привязанный к настроенному tracking URI."""
    from mlflow.tracking import MlflowClient

    uri = configure_tracking(tracking_uri)
    return MlflowClient(tracking_uri=uri)


def ensure_experiment(experiment_name: str | None = None, tracking_uri: str | None = None) -> str:
    """Создаёт (если нужно) эксперимент и делает его текущим. Возвращает experiment_id."""
    import mlflow

    configure_tracking(tracking_uri)
    name = experiment_name or config.MLFLOW_EXPERIMENT
    experiment = mlflow.set_experiment(name)
    return experiment.experiment_id


# ------------------------------------------------------------------- контракты
@dataclass
class ModelVersionInfo:
    """Снимок версии модели в реестре."""

    name: str
    version: str
    stage: str = "None"
    run_id: str | None = None
    source: str | None = None
    aliases: list[str] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"

    @property
    def stage_uri(self) -> str:
        return f"models:/{self.name}/{self.stage}"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "stage": self.stage,
            "run_id": self.run_id,
            "source": self.source,
            "aliases": list(self.aliases),
            "tags": dict(self.tags),
        }


@dataclass
class ServingModel:
    """Модель + метаданные, необходимые для онлайн-скоринга."""

    estimator: Any
    features: list[str] = field(default_factory=list)
    threshold: float = 0.5
    name: str = config.MLFLOW_REGISTERED_MODEL
    version: str | None = None
    stage: str | None = None
    backend: str = "sklearn"

    # ------------------------------------------------------------------ скоринг
    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.features:
            return df
        missing = [column for column in self.features if column not in df.columns]
        if missing:
            raise ValueError(f"В запросе отсутствуют признаки: {missing}")
        return df[self.features]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Вероятность положительного класса (`bad`) для каждой строки."""
        X = self._frame(df)
        if hasattr(self.estimator, "predict_proba"):
            proba = np.asarray(self.estimator.predict_proba(X))
        elif hasattr(self.estimator, "decision_function"):
            decision = np.asarray(self.estimator.decision_function(X), dtype=float)
            proba = 1.0 / (1.0 + np.exp(-decision))
        else:  # pyfunc-модель без вероятностей: берём предсказанный класс
            proba = np.asarray(self.estimator.predict(X), dtype=float).reshape(-1)
            proba = np.clip(proba, 0.0, 1.0)
        if proba.ndim == 2:
            # положительный класс — последний столбец (так делают sklearn и PyCaret)
            proba = proba[:, 0] if proba.shape[1] == 1 else proba[:, 1]
        return proba.reshape(-1)

    def predict_label(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "stage": self.stage,
            "threshold": self.threshold,
            "backend": self.backend,
            "n_features": len(self.features),
        }


# ------------------------------------------------------- логирование в MLflow
def _sklearn_serialization_kwargs() -> dict[str, Any]:
    """MLflow 3.x по умолчанию пишет sklearn-модель через skops.

    skops отказывается сохранять `sklearn.tree._tree.Tree` (деревья
    ExtraTrees/RandomForest/GradientBoosting) без явного списка «доверенных»
    типов, поэтому логирование падает с `Untrusted types found in the file`.
    Возврат к pickle-формату решает проблему без списков типов: модель всё равно
    загружается тем же окружением, что её обучало (host-venv или образ lab).
    В MLflow 2.x параметра нет — тогда просто ничего не добавляем.
    """
    import mlflow.sklearn

    fmt = getattr(mlflow.sklearn, "SERIALIZATION_FORMAT_PICKLE", None)
    return {"serialization_format": fmt} if fmt else {}


def _log_sklearn_model(estimator: Any, artifact_path: str, **kwargs: Any) -> Any:
    """Совместимость MLflow 2.x (`artifact_path`) и 3.x (`name`)."""
    import mlflow.sklearn

    kwargs = {**_sklearn_serialization_kwargs(), **kwargs}
    try:
        return mlflow.sklearn.log_model(estimator, name=artifact_path, **kwargs)
    except TypeError:  # pragma: no cover - старые версии MLflow
        return mlflow.sklearn.log_model(estimator, artifact_path=artifact_path, **kwargs)


def log_serving_model(
    estimator: Any,
    *,
    features: list[str],
    threshold: float,
    sample_input: pd.DataFrame | None = None,
    artifact_path: str = config.MLFLOW_ARTIFACT_PATH,
    extra_meta: dict | None = None,
) -> str:
    """Логирует модель в активный run и возвращает её model_uri для регистрации."""
    import mlflow

    signature = None
    input_example = None
    if sample_input is not None and len(sample_input) > 0:
        from mlflow.models import infer_signature

        sample = sample_input[features] if features else sample_input
        try:
            signature = infer_signature(sample, estimator.predict_proba(sample))
            input_example = sample.head(3)
        except Exception as exc:  # noqa: BLE001 - сигнатура не критична
            logger.warning("Не удалось вывести signature модели: %s", exc)

    info = _log_sklearn_model(
        estimator,
        artifact_path,
        signature=signature,
        input_example=input_example,
        metadata={"threshold": float(threshold)},
    )
    meta = {
        "threshold": float(threshold),
        "features": list(features),
        "backend": type(estimator).__name__,
        "registered_model": config.MLFLOW_REGISTERED_MODEL,
        **(extra_meta or {}),
    }
    mlflow.log_dict(meta, f"{artifact_path}/{SERVING_META_ARTIFACT}")
    logger.info("Модель залогирована: %s", info.model_uri)
    return info.model_uri


def load_serving_meta(
    version: ModelVersionInfo, artifact_path: str = config.MLFLOW_ARTIFACT_PATH
) -> dict:
    """Читает `serving_meta.json`, пробуя все доступные URI артефактов."""
    import mlflow

    candidates: list[str] = []
    if version.run_id:
        candidates.append(f"runs:/{version.run_id}/{artifact_path}/{SERVING_META_ARTIFACT}")
    if version.source:
        candidates.append(f"{version.source}/{SERVING_META_ARTIFACT}")
    candidates.append(f"{version.stage_uri}/{SERVING_META_ARTIFACT}")
    candidates.append(f"{version.uri}/{SERVING_META_ARTIFACT}")

    for uri in candidates:
        try:
            return dict(mlflow.artifacts.load_dict(uri))
        except Exception:  # noqa: BLE001 - просто пробуем следующий вариант
            continue
    logger.warning("serving_meta.json не найден для версии %s", version.uri)
    return {}


# ---------------------------------------------------------------- регистрация
def register_model(
    model_uri: str,
    name: str | None = None,
    tags: dict[str, str] | None = None,
    description: str | None = None,
    tracking_uri: str | None = None,
) -> ModelVersionInfo:
    """Регистрирует залогированную модель и возвращает созданную версию."""
    import mlflow

    configure_tracking(tracking_uri)
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    registered = mlflow.register_model(model_uri=model_uri, name=model_name)
    client_ = client(tracking_uri)
    for key, value in (tags or {}).items():
        client_.set_model_version_tag(model_name, registered.version, str(key), str(value))
    if description:
        client_.update_model_version(model_name, registered.version, description=description)
    logger.info("Зарегистрирована версия %s v%s", model_name, registered.version)
    return get_version(registered.version, model_name, tracking_uri)


def get_version(
    version: str | int,
    name: str | None = None,
    tracking_uri: str | None = None,
) -> ModelVersionInfo:
    """Метаданные конкретной версии."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    client_ = client(tracking_uri)
    mv = client_.get_model_version(model_name, str(version))
    aliases: list[str] = []
    try:
        registered = client_.get_registered_model(model_name)
        aliases = [
            alias for alias, value in (registered.aliases or {}).items() if str(value) == str(version)
        ]
    except Exception:  # noqa: BLE001 - алиасы появились только в MLflow 2.9
        aliases = []
    return ModelVersionInfo(
        name=model_name,
        version=str(mv.version),
        stage=str(getattr(mv, "current_stage", "None") or "None"),
        run_id=getattr(mv, "run_id", None),
        source=getattr(mv, "source", None),
        aliases=aliases,
        tags={str(k): str(v) for k, v in (getattr(mv, "tags", {}) or {}).items()},
    )


def list_versions(name: str | None = None, tracking_uri: str | None = None) -> list[ModelVersionInfo]:
    """Все версии модели, новые сверху."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    client_ = client(tracking_uri)
    versions = client_.search_model_versions(f"name='{model_name}'")
    infos = [
        ModelVersionInfo(
            name=model_name,
            version=str(mv.version),
            stage=str(getattr(mv, "current_stage", "None") or "None"),
            run_id=getattr(mv, "run_id", None),
            source=getattr(mv, "source", None),
            tags={str(k): str(v) for k, v in (getattr(mv, "tags", {}) or {}).items()},
        )
        for mv in versions
    ]
    return sorted(infos, key=lambda info: int(info.version), reverse=True)


def get_latest_version(
    stage: str | None = None,
    name: str | None = None,
    tracking_uri: str | None = None,
) -> ModelVersionInfo | None:
    """Последняя версия в указанной стадии (или просто последняя версия)."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    client_ = client(tracking_uri)
    if stage:
        try:
            versions = client_.get_latest_versions(model_name, stages=[stage])
        except Exception as exc:  # noqa: BLE001 - не все бэкенды поддерживают stages
            logger.warning("get_latest_versions(stages=[%s]) недоступен: %s", stage, exc)
            versions = []
        if versions:
            return get_version(versions[0].version, model_name, tracking_uri)
        # фолбэк на алиас (MLflow 3.x)
        alias = STAGE_TO_ALIAS.get(stage)
        if alias:
            try:
                mv = client_.get_model_version_by_alias(model_name, alias)
                return get_version(mv.version, model_name, tracking_uri)
            except Exception:  # noqa: BLE001 - алиас не выставлен
                pass
        return None

    versions = list_versions(model_name, tracking_uri)
    return versions[0] if versions else None


def set_metrics(version: str | int, metrics: dict[str, float], name: str | None = None) -> None:
    """Сохраняет метрики версии в тегах (работает на любой версии MLflow)."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    client_ = client()
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            client_.set_model_version_tag(model_name, str(version), key, f"{float(value):.6f}")
        except (TypeError, ValueError):
            client_.set_model_version_tag(model_name, str(version), key, str(value))


def promote(
    version: str | int,
    stage: str = config.STAGE_STAGING,
    name: str | None = None,
    archive_existing: bool = True,
    metrics: dict[str, float] | None = None,
    tracking_uri: str | None = None,
) -> ModelVersionInfo:
    """Переводит версию в стадию Staging/Production и зеркалит стадию в алиас."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    client_ = client(tracking_uri)
    try:
        client_.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage=stage,
            archive_existing_versions=bool(archive_existing),
        )
        logger.info("%s v%s -> %s", model_name, version, stage)
    except Exception as exc:  # noqa: BLE001 - MLflow 3.x может убрать stages
        logger.warning(
            "transition_model_version_stage недоступен (%s); выставляю только алиас", exc
        )
        alias = STAGE_TO_ALIAS.get(stage)
        if alias:
            client_.set_registered_model_alias(model_name, alias, str(version))

    alias = STAGE_TO_ALIAS.get(stage)
    if alias:
        try:
            client_.set_registered_model_alias(model_name, alias, str(version))
        except Exception as exc:  # noqa: BLE001 - алиасы опциональны
            logger.debug("Алиас %s не выставлен: %s", alias, exc)

    if metrics:
        set_metrics(version, metrics, model_name)
    info = get_version(version, model_name, tracking_uri)
    if info.stage != stage:
        info = replace(info, stage=stage)
    return info


def promote_to_staging(
    version: str | int, name: str | None = None, **kwargs: Any
) -> ModelVersionInfo:
    """Версия -> Staging (кандидат для A/B-теста)."""
    return promote(version, config.STAGE_STAGING, name=name, **kwargs)


def promote_to_production(
    version: str | int, name: str | None = None, **kwargs: Any
) -> ModelVersionInfo:
    """Версия -> Production (после успешного A/B-теста)."""
    return promote(version, config.STAGE_PRODUCTION, name=name, **kwargs)


def archive(version: str | int, name: str | None = None) -> ModelVersionInfo:
    """Убирает версию из ротации (Archived)."""
    return promote(version, config.STAGE_ARCHIVED, name=name, archive_existing=False)


# -------------------------------------------------------------------- загрузка
def load_serving_model(
    stage: str | None = None,
    name: str | None = None,
    version: str | int | None = None,
    tracking_uri: str | None = None,
) -> ServingModel:
    """Загружает модель из реестра в обёртке `ServingModel`."""
    model_name = name or config.MLFLOW_REGISTERED_MODEL
    configure_tracking(tracking_uri)

    if version is not None:
        info = get_version(version, model_name, tracking_uri)
        uri = info.uri
    else:
        info = get_latest_version(stage, model_name, tracking_uri)
        if info is None:
            raise LookupError(
                f"В реестре нет версии модели '{model_name}'"
                + (f" в стадии {stage}" if stage else "")
            )
        uri = info.stage_uri if stage and info.stage == stage else info.uri

    estimator, backend = _load_estimator(uri)
    meta = load_serving_meta(info)
    return ServingModel(
        estimator=estimator,
        features=list(meta.get("features", [])),
        threshold=float(meta.get("threshold", 0.5)),
        name=model_name,
        version=info.version,
        stage=info.stage if stage is None else stage,
        backend=backend,
    )


def _load_estimator(uri: str) -> tuple[Any, str]:
    """Пробует загрузить модель «родным» флейвором, затем pyfunc."""
    import mlflow

    errors: list[str] = []
    for backend in ("sklearn", "lightgbm", "pyfunc"):
        flavor = getattr(mlflow, backend, None)
        if flavor is None or not hasattr(flavor, "load_model"):
            continue
        try:
            return flavor.load_model(uri), backend
        except Exception as exc:  # noqa: BLE001 - пробуем следующий флейвор
            errors.append(f"{backend}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Не удалось загрузить модель {uri}: " + "; ".join(errors))


def format_versions(versions: list[ModelVersionInfo]) -> str:
    """Табличный вывод версий для CLI."""
    if not versions:
        return "В реестре пока нет версий модели."
    lines = [f"{'version':<8}{'stage':<12}{'run_id':<34}aliases", "-" * 76]
    for info in versions:
        lines.append(
            f"{info.version:<8}{info.stage:<12}{(info.run_id or '-'):<34}"
            f"{','.join(info.aliases) or '-'}"
        )
    return "\n".join(lines)
