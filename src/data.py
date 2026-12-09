"""Загрузка credit-g, схема признаков и разбиение reference/current.

Схема (какие колонки числовые, какие категориальные и какие у категориальных
уровни) фиксируется один раз при обучении и переиспользуется при скоринге,
чтобы модель и отчёты не "поплыли" на новых данных.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from . import config

logger = logging.getLogger(__name__)


@dataclass
class Schema:
    """Описание признакового пространства модели."""

    numerical: list[str]
    categorical: list[str]
    categories: dict[str, list[str]] = field(default_factory=dict)
    protected: list[str] = field(default_factory=list)
    target: str = config.TARGET
    positive_label: str = config.POSITIVE_LABEL
    negative_label: str = config.NEGATIVE_LABEL

    @property
    def features(self) -> list[str]:
        """Признаки, которые видит модель (protected-атрибуты исключены)."""
        return [*self.numerical, *self.categorical]

    @property
    def analysis_columns(self) -> list[str]:
        """Признаки для отчёта о дрифте: модель + защищённые атрибуты."""
        return [*self.features, *self.protected]

    def to_dict(self) -> dict:
        return {
            "numerical": self.numerical,
            "categorical": self.categorical,
            "categories": self.categories,
            "protected": self.protected,
            "target": self.target,
            "positive_label": self.positive_label,
            "negative_label": self.negative_label,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Schema":
        return cls(
            numerical=list(payload["numerical"]),
            categorical=list(payload["categorical"]),
            categories={k: list(v) for k, v in payload.get("categories", {}).items()},
            protected=list(payload.get("protected", [])),
            target=payload.get("target", config.TARGET),
            positive_label=payload.get("positive_label", config.POSITIVE_LABEL),
            negative_label=payload.get("negative_label", config.NEGATIVE_LABEL),
        )


    def save(self, path: Path | str = config.SCHEMA_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str = config.SCHEMA_PATH) -> "Schema":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------- данные
def derive_sex(df: pd.DataFrame) -> pd.Series:
    """Восстанавливает пол из `personal_status` (в OpenML-версии credit-g нет колонки sex).

    Уровни `personal_status`: 'male single', 'male mar/wid', 'male div/sep',
    'female div/dep/mar'. Для fairness-анализа нужен бинарный атрибут.
    """
    if config.SENSITIVE in df.columns:
        return df[config.SENSITIVE].astype(str)

    source = df["personal_status"].astype(str).str.lower()
    sex = np.where(source.str.startswith("female"), "female", "male")
    return pd.Series(sex, index=df.index, name=config.SENSITIVE)


def load_credit_g(force_reload: bool = False) -> pd.DataFrame:
    """Загружает OpenML credit-g (1000 строк) с локальным кэшем и колонкой sex."""
    cache = config.DATA_DIR / "credit_g.csv"
    if cache.exists() and not force_reload:
        logger.info("Кэш найден: %s", cache)
        df = pd.read_csv(cache)
    else:
        logger.info("Скачиваю %s v%s с OpenML...", config.OPENML_DATASET, config.OPENML_VERSION)
        bunch = fetch_openml(
            config.OPENML_DATASET,
            version=config.OPENML_VERSION,
            as_frame=True,
            parser="auto",
        )
        df = bunch.frame.copy()
        df.columns = [str(c) for c in df.columns]

        # В исходном датасете целевая колонка называется "class" и лежит в конце.
        if config.TARGET not in df.columns:
            df = df.rename(columns={df.columns[-1]: config.TARGET})

        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        logger.info("Сохранено в кэш: %s (%d x %d)", cache, *df.shape)

    df[config.SENSITIVE] = derive_sex(df)
    return df


def build_schema(df: pd.DataFrame) -> Schema:
    """Определяет типы колонок и уровни категорий по датасету."""
    protected = [c for c in config.PROTECTED_COLUMNS if c in df.columns]
    features = [c for c in df.columns if c != config.TARGET and c not in protected]
    numerical = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numerical]
    categorical_all = [*categorical, *protected]
    categories = {c: sorted(str(v) for v in df[c].dropna().unique()) for c in categorical_all}
    return Schema(
        numerical=numerical,
        categorical=categorical,
        categories=categories,
        protected=protected,
    )



def cast_features(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Приводит DataFrame к видам, ожидаемым LightGBM (numeric + category)."""
    X = pd.DataFrame(index=df.index)
    for col in schema.numerical:
        X[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in schema.categorical:
        known = schema.categories.get(col, [])
        values = df[col].astype("string").fillna("<NA>")
        X[col] = pd.Categorical(values, categories=known)
    return X[schema.features]


def encode_target(series: pd.Series) -> pd.Series:
    """Строковый таргет -> бинарный int (1 = POSITIVE_LABEL)."""
    return (series.astype(str) == config.POSITIVE_LABEL).astype(int)


def split_reference_current(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение на reference (обучение) и current (прод)."""
    reference, current = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[config.TARGET],
    )
    return reference.reset_index(drop=True), current.reset_index(drop=True)
