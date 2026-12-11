"""AutoML для переобучения: PyCaret (основной путь) + sklearn-фолбэк.

Задача модуля — по reference-окну данных выбрать лучшую модель и залогировать
эксперимент в MLflow (метрики, параметры, leaderboard, сама модель).

* `backend="pycaret"` — `setup(log_experiment=False)` + `compare_models` +
  опциональный `tune_model` + `finalize_model`. Встроенный MLflow-логгер PyCaret
  выключен (несовместим с MLflow 3.x), кандидатов лидерборда пишем сами
  (`_log_candidates`) вложенными run'ами, а итоговая модель логируется нашим кодом
  (`registry.log_serving_model`) вместе с порогом и списком признаков.
* `backend="sklearn"` — фолбэк, если PyCaret не установлен: несколько
  кандидатов (LightGBM, логистическая регрессия, RandomForest, ExtraTrees)
  сравниваются по кросс-валидации F1, лучший дообучается на всём train-окне.

Модель всегда возвращается как sklearn-`Pipeline`, принимающий «сырой»
DataFrame с колонками `schema.features` — это же представление использует
A/B-роутер при онлайн-скоринге.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config, model, registry
from .data import Schema, encode_target

logger = logging.getLogger(__name__)

TARGET_COLUMN = "__target__"

# метрика задания -> (ключ PyCaret, sklearn scoring)
METRIC_ALIASES: dict[str, tuple[str, str]] = {
    "f1": ("f1", "f1"),
    "auc": ("auc", "roc_auc"),
    "roc_auc": ("auc", "roc_auc"),
    "recall": ("recall", "recall"),
    "precision": ("precision", "precision"),
    "accuracy": ("accuracy", "accuracy"),
}

# id модели PyCaret -> библиотека, без которой кандидат недоступен
PYCARET_REQUIREMENTS: dict[str, str] = {
    "lr": "sklearn",
    "rf": "sklearn",
    "et": "sklearn",
    "dt": "sklearn",
    "knn": "sklearn",
    "nb": "sklearn",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
    "catboost": "catboost",
}


@dataclass
class AutoMLResult:
    """Итог AutoML-прогона."""

    estimator: Any
    best_model: str
    backend: str
    metrics: dict[str, float]
    threshold: float
    features: list[str]
    leaderboard: pd.DataFrame = field(default_factory=pd.DataFrame)
    run_id: str | None = None
    model_uri: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Сериализуемый вид (без самого estimator)."""
        return {
            "best_model": self.best_model,
            "backend": self.backend,
            "metrics": {key: float(value) for key, value in self.metrics.items()},
            "threshold": float(self.threshold),
            "features": list(self.features),
            "run_id": self.run_id,
            "model_uri": self.model_uri,
            "params": dict(self.params),
            "leaderboard": (
                self.leaderboard.to_dict(orient="records")
                if isinstance(self.leaderboard, pd.DataFrame)
                else list(self.leaderboard)
            ),
        }


def resolve_metric(target_metric: str | None = None) -> tuple[str, str]:
    """Возвращает (ключ PyCaret, scoring sklearn) для метрики оптимизации."""
    key = str(target_metric or config.AUTOML_TARGET_METRIC).strip().lower()
    if key not in METRIC_ALIASES:
        raise ValueError(
            f"Неизвестная метрика '{target_metric}'. Доступны: {sorted(METRIC_ALIASES)}"
        )
    return METRIC_ALIASES[key]


def prepare_frame(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """DataFrame для AutoML: признаки + числовой таргет `__target__`."""
    frame = df[schema.features].copy()
    frame[TARGET_COLUMN] = encode_target(df[schema.target]).to_numpy()
    return frame


def split_train_holdout(
    frame: pd.DataFrame, train_size: float | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Стратифицированное деление reference-окна на train и holdout (оценка модели)."""
    share = config.AUTOML_TRAIN_SIZE if train_size is None else float(train_size)
    if not 0.5 <= share < 1.0:
        raise ValueError("AUTOML_TRAIN_SIZE должен быть в интервале [0.5, 1)")
    train, holdout = train_test_split(
        frame,
        train_size=share,
        random_state=config.RANDOM_STATE,
        stratify=frame[TARGET_COLUMN],
    )
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def pycaret_train_size(n_rows: int, n_classes: int = 2) -> float:
    """Доля train для внутреннего сплита PyCaret (валидная для sklearn >= 1.4).

    PyCaret прокидывает `train_size` в `sklearn.model_selection.train_test_split`,
    который с scikit-learn 1.4 требует float строго из интервала `(0, 1)` (или int,
    или `None`). Поэтому `setup(train_size=1.0)` — «весь train в обучение» — падает
    с `ValueError` и весь AutoML уходит в sklearn-фолбэк. Оставляем в внутреннем
    тесте минимум для стратификации (по два объекта на класс); итоговая модель
    всё равно дообучается на всём окне (`finalize_model`), а метрики считает наш
    внешний holdout, поэтому на качество это не влияет.
    """
    if n_rows <= 0:
        return 0.99
    keep_in_test = max(2 * max(int(n_classes), 1), int(round(n_rows * 0.01)))
    share = 1.0 - keep_in_test / n_rows
    return float(min(0.99, max(0.5, share)))


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - зависит от окружения
        return False


def pycaret_candidates(include: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Кандидаты PyCaret, для которых установлены нужные библиотеки."""
    requested = list(include or config.AUTOML_PYCARET_CANDIDATES)
    available = [
        candidate
        for candidate in requested
        if _module_available(PYCARET_REQUIREMENTS.get(candidate, "sklearn"))
    ]
    return available[: int(config.AUTOML_MAX_CANDIDATES)]


def resolve_backend(backend: str | None = None) -> str:
    """`auto` -> pycaret, если он установлен, иначе sklearn."""
    name = str(backend or config.AUTOML_BACKEND).strip().lower()
    if name in {"auto", "pycaret"}:
        if _module_available("pycaret"):
            return "pycaret"
        if name == "auto":
            logger.info("PyCaret не установлен — использую sklearn-фолбэк")
        else:
            logger.warning("DZ_AUTOML_BACKEND=pycaret, но pycaret не установлен: sklearn-фолбэк")
        return "sklearn"
    if name != "sklearn":
        raise ValueError(
            f"Неизвестный backend AutoML: {backend!r}. Доступны: pycaret, sklearn, auto"
        )
    return "sklearn"


# ------------------------------------------------------------- sklearn-фолбэк
def build_preprocessor(
    schema: Schema, one_hot: bool = False, scale: bool = False
) -> ColumnTransformer:
    """Имьютация пропусков + кодирование категорий для «сырых» признаков."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if schema.numerical:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:  # линейным моделям нужен масштаб: у credit_amount порядок 1e3..1e4
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(schema.numerical)))
    if schema.categorical:
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True))
        ]
        if one_hot:
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False, min_frequency=0.02
                    ),
                )
            )
        else:
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                )
            )
        transformers.append(("cat", Pipeline(cat_steps), list(schema.categorical)))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def _lgbm_factory() -> Any:
    import lightgbm as lgb

    params = dict(config.LGBM_PARAMS)
    params.update({"n_estimators": int(config.AUTOML_LGBM_TREES), "verbose": -1})
    return lgb.LGBMClassifier(**params)


def sklearn_candidates(
    schema: Schema,
    include: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Pipeline]:
    """Пул кандидатов sklearn-фолбэка: имя -> готовый Pipeline."""
    requested = [str(name).lower() for name in (include or config.AUTOML_SKLEARN_CANDIDATES)]
    factories = {
        "logreg": lambda: LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "lightgbm": _lgbm_factory,
    }
    pipelines: dict[str, Pipeline] = {}
    for name in requested:
        if name not in factories:
            logger.warning("Неизвестный sklearn-кандидат %r — пропускаю", name)
            continue
        if name == "lightgbm" and not _module_available("lightgbm"):
            logger.warning("lightgbm не установлен — кандидат пропущен")
            continue
        pipelines[name] = Pipeline(
            [
                (
                    "prep",
                    build_preprocessor(schema, one_hot=name == "logreg", scale=name == "logreg"),
                ),
                ("model", factories[name]()),
            ]
        )
    if not pipelines:
        raise ValueError("Не осталось ни одного sklearn-кандидата для обучения")
    return pipelines


def _proba(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    """Вероятность класса 1 с учётом порядка классов в модели."""
    proba = np.asarray(pipeline.predict_proba(X))
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]


def train_sklearn(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    schema: Schema,
    candidates: tuple[str, ...] | list[str] | None = None,
    folds: int | None = None,
    scoring: str = "f1",
) -> AutoMLResult:
    """Сравнивает кандидатов по CV, дообучает лучшего на train, считает метрики на holdout."""
    n_folds = int(folds or config.AUTOML_FOLD)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.RANDOM_STATE)
    X_train = train[schema.features]
    y_train = train[TARGET_COLUMN].astype(int)

    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in sklearn_candidates(schema, candidates).items():
        with warnings.catch_warnings():
            # LightGBM предупреждает о потере имён колонок после ColumnTransformer,
            # хотя Pipeline обучается и предсказывает на одном представлении данных.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        fitted[name] = pipeline
        mean_score = float(np.mean(scores))
        rows.append(
            {
                "model": name,
                f"cv_{scoring}_mean": mean_score,
                f"cv_{scoring}_std": float(np.std(scores)),
            }
        )
        logger.info("%s: CV %s = %.4f ± %.4f", name, scoring, mean_score, float(np.std(scores)))

    leaderboard = pd.DataFrame(rows).sort_values(
        f"cv_{scoring}_mean", ascending=False
    ).reset_index(drop=True)
    leaderboard.insert(0, "rank", np.arange(1, len(leaderboard) + 1))
    best_name = str(leaderboard.iloc[0]["model"])
    best = fitted[best_name]

    best.fit(X_train, y_train)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        holdout_proba = _proba(best, holdout[schema.features])
    y_holdout = holdout[TARGET_COLUMN].astype(int).to_numpy()
    threshold, _ = model.tune_threshold(y_holdout, holdout_proba)
    metrics = model.compute_metrics(
        y_holdout, (holdout_proba >= threshold).astype(int), holdout_proba
    )
    metrics[f"cv_{scoring}_mean"] = float(leaderboard.iloc[0][f"cv_{scoring}_mean"])
    logger.info(
        "sklearn-фолбэк: лучшая модель %s, F1(holdout)=%.3f, порог=%.2f",
        best_name,
        metrics["f1"],
        threshold,
    )
    return AutoMLResult(
        estimator=best,
        best_model=best_name,
        backend="sklearn",
        metrics=metrics,
        threshold=threshold,
        features=list(schema.features),
        leaderboard=leaderboard,
        params={"folds": n_folds, "scoring": scoring, "candidates": list(fitted)},
    )



# -------------------------------------------------------------------- PyCaret
def train_pycaret(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    schema: Schema,
    candidates: tuple[str, ...] | list[str] | None = None,
    folds: int | None = None,
    metric_key: str = "f1",
    experiment_name: str | None = None,
    tune_iter: int | None = None,
) -> AutoMLResult:
    """AutoML через PyCaret: compare_models -> tune_model -> finalize_model.

    `log_experiment=True` заставляет PyCaret писать прогон каждого кандидата
    в MLflow (эксперимент `DZ_MLFLOW_EXPERIMENT`).
    """
    from pycaret.classification import (
        compare_models,
        finalize_model,
        predict_model,
        pull,
        setup,
        tune_model,
    )

    registry.configure_tracking()
    experiment = experiment_name or config.MLFLOW_EXPERIMENT
    n_folds = int(folds or config.AUTOML_FOLD)
    include = pycaret_candidates(candidates) or None

    setup(
        data=train,
        target=TARGET_COLUMN,
        session_id=config.RANDOM_STATE,
        # 1.0 недопустим для sklearn >= 1.4 (интервал (0, 1)) — см. pycaret_train_size
        train_size=pycaret_train_size(len(train), train[TARGET_COLUMN].nunique()),
        fold=n_folds,
        fold_strategy="stratifiedkfold",
        numeric_features=list(schema.numerical) or None,
        categorical_features=list(schema.categorical) or None,
        imputation_type="simple",
        remove_multicollinearity=False,
        feature_selection=False,
        # PyCaret 3.3.2 несовместим с mlflow 3.x: mlflow_logger.py дергает приватный
        # mlflow._active_run_stack.copy(), а с 3.0 это ThreadLocalVariable без copy()
        # -> AttributeError и падение setup(). Кандидатов логируем сами (nested runs).
        log_experiment=False,
        log_data=False,
        log_plots=False,
        log_profile=False,
        verbose=False,
        html=False,
        n_jobs=1,
    )
    # verbose=True — в лог попадает таблица сравнения кандидатов (слайд «лог retrain»);
    # итог дополнительно пишем INFO-строкой ниже.
    best = compare_models(include=include, fold=n_folds, sort=metric_key, n_select=1, verbose=True)
    leaderboard = pull().reset_index()
    leaderboard = leaderboard.rename(columns={leaderboard.columns[0]: "model"})

    # Airflow PythonOperator не перенаправляет print() в task log, а compare_models
    # печатает таблицу именно в stdout. Поэтому дублируем сравнение кандидатов
    # через logger: строка видна и в UI Airflow (`retrain_model` -> Logs), и в
    # файле `reports/retrain_pycaret.log` при ручном запуске.
    logger.info(
        "PyCaret: сравнение кандидатов (folds=%d, оптимизация=%s):\n%s",
        n_folds,
        metric_key,
        leaderboard.to_string(index=False),
    )
    if len(leaderboard):
        metric_column = next(
            (column for column in leaderboard.columns if str(column).lower() == metric_key.lower()),
            None,
        )
        best_row = leaderboard.iloc[0]
        logger.info(
            "PyCaret: выбрана лучшая модель %s (CV %s=%s, кандидатов=%d)",
            best_row["model"],
            metric_key,
            f"{best_row[metric_column]:.4f}" if metric_column else "n/a",
            len(leaderboard),
        )

    total_tune = int(tune_iter if tune_iter is not None else config.AUTOML_TUNE_ITER)
    if total_tune > 0:
        best = tune_model(best, n_iter=total_tune, optimize=metric_key, fold=n_folds, verbose=False)

    final = finalize_model(best)
    features = list(schema.features)
    scored = predict_model(final, data=holdout[features].copy(), raw_score=True)
    score_column = next(
        (
            column
            for column in ("prediction_score_1", "prediction_score")
            if column in scored.columns
        ),
        None,
    )
    if score_column is None:
        raise RuntimeError("PyCaret не вернул колонку со скором — невозможно оценить модель")
    holdout_proba = np.asarray(scored[score_column], dtype=float)
    y_holdout = holdout[TARGET_COLUMN].astype(int).to_numpy()

    threshold, _ = model.tune_threshold(y_holdout, holdout_proba)
    metrics = model.compute_metrics(
        y_holdout, (holdout_proba >= threshold).astype(int), holdout_proba
    )
    best_model_name = str(leaderboard.iloc[0]["model"]) if len(leaderboard) else type(best).__name__
    logger.info(
        "PyCaret: лучшая модель %s, F1(holdout)=%.3f, порог=%.2f",
        best_model_name,
        metrics["f1"],
        threshold,
    )
    return AutoMLResult(
        estimator=final,
        best_model=best_model_name,
        backend="pycaret",
        metrics=metrics,
        threshold=threshold,
        features=features,
        leaderboard=leaderboard,
        params={
            "folds": n_folds,
            "optimize": metric_key,
            "tune_iter": total_tune,
            "candidates": include or "all",
            "experiment": experiment,
        },
    )


# --------------------------------------------------- логирование в MLflow run
def _metric_name(name: str) -> str:
    """Имя метрики MLflow: только буквы/цифры и `_ - . / пробел`.

    В лидерборде PyCaret есть служебные колонки вида `TT (Sec)` — MLflow такие
    имена отвергает (`INVALID_PARAMETER_VALUE`), поэтому чистим строку.
    """
    return re.sub(r"[^0-9A-Za-z_\-. /]+", "", str(name)).strip()


def _log_candidates(leaderboard: pd.DataFrame) -> None:
    """Пишет кандидатов лидерборда вложенными run'ами (замена PyCaret `log_experiment`).

    PyCaret 3.3.2 умеет логировать каждого кандидата сам, но только с MLflow 2.x:
    его `mlflow_logger` дергает приватный `mlflow._active_run_stack.copy()`, который
    в MLflow 3.x стал `ThreadLocalVariable`. Поэтому кандидатов пишем штатным API —
    родительский run остаётся общим итогом, а под ним видно сравнение моделей.
    """
    import mlflow

    for record in leaderboard.to_dict(orient="records"):
        name = str(record.pop("model", "candidate"))
        metrics = {
            clean: float(value)
            for key, value in record.items()
            if isinstance(value, (int, float))
            and np.isfinite(value)
            and (clean := _metric_name(key))
        }
        with mlflow.start_run(run_name=f"candidate-{name}", nested=True):
            mlflow.set_tags({"pipeline": "dz_monitoring.automl", "stage": "candidate"})
            mlflow.log_param("candidate", name)
            if metrics:
                mlflow.log_metrics(metrics)


def log_experiment_run(
    result: AutoMLResult,
    sample_input: pd.DataFrame,
    schema: Schema,
    experiment_name: str | None = None,
    run_name: str | None = None,
) -> AutoMLResult:
    """Пишет финальный прогон в MLflow и возвращает result с run_id/model_uri."""
    import mlflow

    try:
        registry.configure_tracking()
        mlflow.set_experiment(experiment_name or config.MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=run_name or f"retrain-{result.backend}") as run:
            mlflow.set_tags(
                {
                    "pipeline": "dz_monitoring.retrain",
                    "backend": result.backend,
                    "best_model": result.best_model,
                    "registered_model": config.MLFLOW_REGISTERED_MODEL,
                }
            )
            mlflow.log_params({f"automl_{key}": value for key, value in result.params.items()})
            mlflow.log_param("threshold", float(result.threshold))
            mlflow.log_param("n_features", len(result.features))
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in result.metrics.items()
                    if isinstance(value, (int, float)) and np.isfinite(value)
                }
            )
            if isinstance(result.leaderboard, pd.DataFrame) and len(result.leaderboard):
                mlflow.log_dict(
                    {"leaderboard": result.leaderboard.to_dict(orient="records")},
                    "leaderboard.json",
                )
                _log_candidates(result.leaderboard)
            model_uri = registry.log_serving_model(
                result.estimator,
                features=result.features,
                threshold=result.threshold,
                sample_input=sample_input[result.features] if result.features else sample_input,
                extra_meta={
                    "best_model": result.best_model,
                    "automl_backend": result.backend,
                    "run_name": run_name or f"retrain-{result.backend}",
                },
            )
            result.run_id = run.info.run_id
            result.model_uri = model_uri
    except Exception as exc:  # noqa: BLE001 - обучение важнее логирования
        logger.warning("MLflow-логирование не выполнено: %s", exc)
    return result


# ------------------------------------------------------------------ публичный API
def train_model(
    df: pd.DataFrame,
    schema: Schema,
    backend: str | None = None,
    candidates: tuple[str, ...] | list[str] | None = None,
    folds: int | None = None,
    target_metric: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
    log_to_mlflow: bool = True,
    fallback_on_error: bool = True,
) -> AutoMLResult:
    """Обучает модели на reference-окне и возвращает лучшую.

    `df` — данные с таргетом (`schema.target`). Внутри окно делится на train и
    holdout: по CV выбирается кандидат, на holdout подбирается порог и считаются
    метрики, затем модель дообучается на всём окне (PyCaret `finalize_model`,
    sklearn — `fit` на train-части).
    """
    frame = prepare_frame(df, schema)
    train, holdout = split_train_holdout(frame)
    resolved = resolve_backend(backend)
    metric_key, scoring = resolve_metric(target_metric)
    logger.info(
        "AutoML: backend=%s, метрика=%s, train=%d, holdout=%d",
        resolved,
        metric_key,
        len(train),
        len(holdout),
    )

    if resolved == "pycaret":
        try:
            result = train_pycaret(
                train,
                holdout,
                schema,
                candidates=candidates,
                folds=folds,
                metric_key=metric_key,
                experiment_name=experiment_name,
            )
        except Exception as exc:  # noqa: BLE001 - деградируем до sklearn
            if not fallback_on_error:
                raise
            logger.warning("PyCaret не справился (%s) — перехожу на sklearn-фолбэк", exc)
            result = train_sklearn(train, holdout, schema, candidates=candidates, folds=folds, scoring=scoring)
    else:
        result = train_sklearn(train, holdout, schema, candidates=candidates, folds=folds, scoring=scoring)

    if log_to_mlflow:
        result = log_experiment_run(
            result,
            holdout,
            schema,
            experiment_name=experiment_name,
            run_name=run_name,
        )
    return result


def format_result(result: AutoMLResult) -> str:
    """Человекочитаемая сводка AutoML-прогона для CLI/логов."""
    lines = [
        f"backend     : {result.backend}",
        f"best_model  : {result.best_model}",
        f"threshold   : {result.threshold:.3f}",
        f"run_id      : {result.run_id or '-'}",
        f"model_uri   : {result.model_uri or '-'}",
        "metrics     :",
    ]
    for key in ("f1", "roc_auc", "precision", "recall", "accuracy"):
        if key in result.metrics:
            lines.append(f"  {key:<12}{result.metrics[key]:.4f}")
    if isinstance(result.leaderboard, pd.DataFrame) and len(result.leaderboard):
        lines.append("leaderboard :")
        lines.append(result.leaderboard.to_string(index=False))
    return "\n".join(lines)
