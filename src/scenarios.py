"""Симуляция дрифта: сдвиг возраста и изменение распределения целевых классов.

Сценарии имитируют "новое" поведение production-данных при неизменной модели:
    * age_shift   — age += 5 лет у всех объектов (ковариатный/числовой сдвиг);
    * class_shift — доля класса "bad" меняется с ~0.30 до 0.60 (сдвиг таргета
                    и, как следствие, априорных вероятностей и F1);
    * combined    — оба эффекта одновременно.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def apply_age_shift(df: pd.DataFrame, years: float = config.AGE_SHIFT_YEARS) -> pd.DataFrame:
    """Сдвигает числовой признак age на `years` лет (по умолчанию +5)."""
    shifted = df.copy()
    shifted["age"] = shifted["age"].astype("float64") + float(years)
    logger.info("Сценарий age_shift: age += %.1f (mean %.1f -> %.1f)", years,
                df["age"].mean(), shifted["age"].mean())
    return shifted


def apply_target_shift(
    df: pd.DataFrame,
    bad_share: float = config.SHIFTED_BAD_SHARE,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Меняет долю класса "bad" бутстрэп-ресемплингом каждого класса.

    Итоговый размер выборки сохраняется, меняется только соотношение классов.
    """
    if not 0.0 < bad_share < 1.0:
        raise ValueError("bad_share должен быть в интервале (0, 1)")

    bad = df[df[config.TARGET] == config.POSITIVE_LABEL]
    good = df[df[config.TARGET] == config.NEGATIVE_LABEL]
    n_total = len(df)
    n_bad = int(round(bad_share * n_total))
    n_good = n_total - n_bad
    if n_bad == 0 or n_good == 0:
        raise ValueError("После ресемплинга один из классов исчез — уменьшите bad_share")

    rng = np.random.default_rng(random_state)
    bad_sample = bad.sample(n=n_bad, replace=n_bad > len(bad), random_state=int(rng.integers(1 << 31)))
    good_sample = good.sample(n=n_good, replace=n_good > len(good), random_state=int(rng.integers(1 << 31)))

    shifted = (
        pd.concat([bad_sample, good_sample], axis=0)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    logger.info(
        "Сценарий class_shift: доля 'bad' %.3f -> %.3f",
        (df[config.TARGET] == config.POSITIVE_LABEL).mean(),
        (shifted[config.TARGET] == config.POSITIVE_LABEL).mean(),
    )
    return shifted


def build_scenarios(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Возвращает словарь «название сценария -> дрифтнутый DataFrame»."""
    age_shifted = apply_age_shift(df)
    class_shifted = apply_target_shift(df)
    combined = apply_age_shift(class_shifted)

    scenarios = {
        "clean": df.copy(),
        "age_shift": age_shifted,
        "class_shift": class_shifted,
        "combined": combined,
    }
    return scenarios
