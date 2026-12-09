"""Обучение LightGBM и расчёт метрик качества."""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from . import config
from .data import Schema, cast_features, encode_target

logger = logging.getLogger(__name__)


def tune_threshold(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Подбирает порог классификации, максимизирующий F1 на валидации.

    Возвращает (порог, F1). Порог нужен потому, что класс "bad" редкий (~30%)
    и стандартные 0.5 дают низкий recall.
    """
    y_true = np.asarray(y_true).astype(int)
    grid = np.linspace(0.2, 0.8, 25) if grid is None else grid
    scores = [f1_score(y_true, (proba >= thr).astype(int), zero_division=0) for thr in grid]
    best_index = int(np.argmax(scores))
    return float(grid[best_index]), float(scores[best_index])



@dataclass
class ScoredData:
    """Результат скоринга: исходный df + предсказания модели."""

    frame: pd.DataFrame  # исходные колонки + y_true / y_pred / proba_bad
    threshold: float

    @property
    def y_true(self) -> pd.Series:
        return self.frame["y_true"]

    @property
    def y_pred(self) -> pd.Series:
        return self.frame["y_pred"]

    @property
    def proba(self) -> pd.Series:
        return self.frame["proba_bad"]


class CreditModel:
    """Тонкая обёртка над LightGBM с сохранением схемы признаков."""

    def __init__(
        self,
        booster: lgb.LGBMClassifier,
        schema: Schema,
        threshold: float = 0.5,
        fit_report: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.booster = booster
        self.schema = schema
        self.threshold = float(threshold)
        self.fit_report = fit_report or {}
        self._positive_index = list(booster.classes_).index(1)

    # ------------------------------------------------------------------ обучение
    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        schema: Schema,
        params: dict[str, Any] | None = None,
        validation_fraction: float = config.VALIDATION_FRACTION,
        early_stopping_rounds: int = config.EARLY_STOPPING_ROUNDS,
        tune_threshold_on_validation: bool = True,
    ) -> "CreditModel":
        """Обучает LightGBM с early stopping и подбором порога на валидации.

        Валидация — стратифицированная часть reference-окна (метки таргета
        текущего окна при обучении не используются).
        """
        X = cast_features(df, schema)
        y = encode_target(df[schema.target])
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=validation_fraction, random_state=config.RANDOM_STATE, stratify=y
        )

        booster = lgb.LGBMClassifier(**(params or config.LGBM_PARAMS))
        booster.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="binary_logloss",
            categorical_feature=schema.categorical or "auto",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )

        proba_valid = booster.predict_proba(X_valid)[:, list(booster.classes_).index(1)]
        threshold = 0.5
        if tune_threshold_on_validation:
            threshold, valid_f1 = tune_threshold(y_valid, proba_valid)
            logger.info(
                "Early stopping: %d деревьев, порог=%.2f (F1 на валидации=%.3f)",
                booster.best_iteration_ or booster.booster_.num_trees(),
                threshold,
                valid_f1,
            )

        proba_train = booster.predict_proba(X_train)[:, list(booster.classes_).index(1)]
        fit_report = {
            "train": compute_metrics(y_train, (proba_train >= threshold).astype(int), proba_train),
            "valid": compute_metrics(y_valid, (proba_valid >= threshold).astype(int), proba_valid),
        }
        logger.info(
            "LightGBM обучен: F1(train)=%.3f, F1(valid)=%.3f",
            fit_report["train"]["f1"],
            fit_report["valid"]["f1"],
        )
        return cls(booster, schema, threshold, fit_report)

    # ------------------------------------------------------------------ скоринг
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = cast_features(df, self.schema)
        return self.booster.predict_proba(X)[:, self._positive_index]

    def score(self, df: pd.DataFrame) -> ScoredData:
        proba = self.predict_proba(df)
        out = df.copy()
        out["proba_bad"] = proba
        out["y_pred"] = (proba >= self.threshold).astype(int)
        if self.schema.target in df.columns:
            out["y_true"] = encode_target(df[self.schema.target])
        return ScoredData(frame=out, threshold=self.threshold)

    # ------------------------------------------------------------- сериализация
    def save(self, path: Path | str = config.MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "booster": self.booster,
            "schema": self.schema.to_dict(),
            "threshold": self.threshold,
            "fit_report": self.fit_report,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        self.schema.save(path.with_name(config.SCHEMA_PATH.name))
        logger.info("Модель сохранена: %s", path)
        return path

    @classmethod
    def load(cls, path: Path | str = config.MODEL_PATH) -> "CreditModel":
        with Path(path).open("rb") as fh:
            payload = pickle.load(fh)
        return cls(
            payload["booster"],
            Schema.from_dict(payload["schema"]),
            payload["threshold"],
            payload.get("fit_report"),
        )



# --------------------------------------------------------------------- метрики
def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray,
                    proba: pd.Series | np.ndarray | None = None) -> dict[str, float]:
    """Базовые метрики бинарной классификации (positive = "bad")."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    metrics = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, np.asarray(proba, dtype=float)))
    else:
        metrics["roc_auc"] = float("nan")
    metrics["n_samples"] = int(len(y_true))
    metrics["positive_rate_true"] = float(y_true.mean())
    metrics["positive_rate_pred"] = float(y_pred.mean())
    return metrics


def save_baseline(metrics: dict[str, float], path: Path | str = config.BASELINE_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_baseline(path: Path | str = config.BASELINE_PATH) -> dict[str, float]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
