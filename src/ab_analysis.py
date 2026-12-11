"""Статистика A/B-эксперимента: конверсия, uplift и решение о промоушене.

Модуль работает поверх JSONL-журнала роутера (`src/ab_test.py`) и отвечает на
вопрос «можно ли переводить Staging-модель в Production»:

* по каждому варианту считаются объём, конверсия, выручка (конверсия × ценность)
  и средняя вероятность дефолта; агрегаты выручки (суммы по вариантам, выручка на
  пользователя и её uplift) дополнительно попадают в блок `revenue` отчёта;
* значимость различия конверсий проверяется критерием хи-квадрат (и z-тестом
  для пропорций), выручки — t-тестом Уэлча;
* решение `promote` принимается только при достаточной выборке, значимом
  различии и относительном приросте не ниже `DZ_AB_MIN_UPLIFT_REL`.

Отчёт сериализуется в `reports/ab_report.json`.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import config, registry
from .ab_test import CONTROL, TREATMENT, load_requests, requests_frame

logger = logging.getLogger(__name__)

PROMOTE = "promote"
KEEP = "keep"
INSUFFICIENT = "insufficient_data"


# ------------------------------------------------------------------- агрегаты
@dataclass
class VariantStats:
    """Сводка по одному варианту эксперимента."""

    variant: str
    n: int = 0
    conversions: int = 0
    conversion_rate: float = 0.0
    revenue: float = 0.0
    revenue_per_user: float = 0.0
    mean_proba: float = 0.0
    bad_rate: float = 0.0
    fallbacks: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _converted_series(frame: pd.DataFrame) -> pd.Series:
    """Приводит колонку `converted` к 0/1, отбрасывая незаполненные значения."""
    if "converted" not in frame.columns:
        return pd.Series(dtype=float)
    values = pd.to_numeric(frame["converted"], errors="coerce")
    return values.dropna().astype(float)


def aggregate(records: list[dict] | None = None, frame: pd.DataFrame | None = None) -> dict[str, VariantStats]:
    """Считает статистику по вариантам `control`/`treatment`."""
    data_frame = requests_frame(records) if frame is None else frame
    stats: dict[str, VariantStats] = {}
    for variant in (CONTROL, TREATMENT):
        chunk = data_frame[data_frame["variant"] == variant] if not data_frame.empty else data_frame
        item = VariantStats(variant=variant)
        if chunk is None or chunk.empty:
            stats[variant] = item
            continue
        converted = _converted_series(chunk)
        item.n = int(len(chunk))
        item.conversions = int(converted.sum()) if len(converted) else 0
        item.conversion_rate = (
            float(converted.mean()) if len(converted) else 0.0
        )
        item.revenue = item.conversions * config.AB_CONVERSION_VALUE
        item.revenue_per_user = item.revenue / item.n if item.n else 0.0
        item.mean_proba = float(pd.to_numeric(chunk["proba_bad"], errors="coerce").mean())
        item.bad_rate = float(pd.to_numeric(chunk["y_pred"], errors="coerce").mean())
        item.fallbacks = int(chunk["fallback"].astype(bool).sum()) if "fallback" in chunk else 0
        stats[variant] = item
    return stats


# ------------------------------------------------------------------ критерии
def chi_square_test(control: VariantStats, treatment: VariantStats) -> dict:
    """Хи-квадрат на таблице 2×2 «вариант × конверсия»."""
    table = [
        [control.conversions, control.n - control.conversions],
        [treatment.conversions, treatment.n - treatment.conversions],
    ]
    if min(control.n, treatment.n) == 0:
        return {"test": "chi2", "statistic": None, "p_value": None, "dof": 1}
    try:
        from scipy.stats import chi2_contingency

        statistic, p_value, dof, _ = chi2_contingency(table, correction=False)
        return {
            "test": "chi2",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "dof": int(dof),
        }
    except Exception:  # pragma: no cover - scipy не установлен
        return _z_test_proportions(control, treatment)


def _z_test_proportions(control: VariantStats, treatment: VariantStats) -> dict:
    """Z-тест для двух пропорций (фолбэк без scipy)."""
    if min(control.n, treatment.n) == 0:
        return {"test": "z", "statistic": None, "p_value": None}
    pooled = (control.conversions + treatment.conversions) / (control.n + treatment.n)
    variance = pooled * (1.0 - pooled) * (1.0 / control.n + 1.0 / treatment.n)
    if variance <= 0:
        return {"test": "z", "statistic": 0.0, "p_value": 1.0}
    statistic = (treatment.conversion_rate - control.conversion_rate) / math.sqrt(variance)
    p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
    return {"test": "z", "statistic": float(statistic), "p_value": float(p_value)}


def revenue_ttest(
    records: list[dict] | None = None, frame: pd.DataFrame | None = None
) -> dict:
    """t-тест Уэлча по выручке на пользователя (информационная метрика)."""
    data_frame = requests_frame(records) if frame is None else frame
    if data_frame.empty:
        return {"test": "welch_t", "statistic": None, "p_value": None}
    revenue = pd.to_numeric(data_frame["converted"], errors="coerce") * config.AB_CONVERSION_VALUE
    is_control = data_frame["variant"] == CONTROL
    is_treatment = data_frame["variant"] == TREATMENT
    control = revenue[is_control & revenue.notna()].to_numpy()
    treatment = revenue[is_treatment & revenue.notna()].to_numpy()
    if len(control) < 2 or len(treatment) < 2:
        return {"test": "welch_t", "statistic": None, "p_value": None}
    try:
        from scipy.stats import ttest_ind

        statistic, p_value = ttest_ind(treatment, control, equal_var=False)
        return {"test": "welch_t", "statistic": float(statistic), "p_value": float(p_value)}
    except Exception:  # pragma: no cover - scipy не установлен
        return {"test": "welch_t", "statistic": None, "p_value": None}


# ---------------------------------------------------------------- вердикт
def analyse(
    records: list[dict] | None = None,
    alpha: float | None = None,
    min_samples: int | None = None,
    min_uplift_rel: float | None = None,
) -> dict:
    """Полный разбор эксперимента и решение `promote`/`keep`."""
    alpha = config.AB_ALPHA if alpha is None else float(alpha)
    min_samples = config.AB_MIN_SAMPLES if min_samples is None else int(min_samples)
    min_uplift_rel = (
        config.AB_MIN_UPLIFT_REL if min_uplift_rel is None else float(min_uplift_rel)
    )
    rows = load_requests() if records is None else records
    frame = requests_frame(rows)
    stats = aggregate(records=rows, frame=frame)
    control, treatment = stats[CONTROL], stats[TREATMENT]

    uplift_abs = treatment.conversion_rate - control.conversion_rate
    uplift_rel = (
        uplift_abs / control.conversion_rate if control.conversion_rate > 0 else 0.0
    )
    chi2 = chi_square_test(control, treatment)
    z_test = _z_test_proportions(control, treatment)
    revenue_test = revenue_ttest(records=rows, frame=frame)
    p_value = chi2.get("p_value")

    # бизнес-метрики выручки: суммарные значения и uplift по выручке на пользователя
    revenue_uplift_abs = treatment.revenue_per_user - control.revenue_per_user
    revenue_uplift_rel = (
        revenue_uplift_abs / control.revenue_per_user if control.revenue_per_user else 0.0
    )
    revenue_block = {
        "conversion_value": float(config.AB_CONVERSION_VALUE),
        "control": control.revenue,
        "treatment": treatment.revenue,
        "total": control.revenue + treatment.revenue,
        "per_user": {
            CONTROL: control.revenue_per_user,
            TREATMENT: treatment.revenue_per_user,
        },
        "uplift_abs": revenue_uplift_abs,
        "uplift_rel": revenue_uplift_rel,
        "p_value": revenue_test.get("p_value"),
    }

    reasons: list[str] = []
    if min(control.n, treatment.n) < min_samples:
        decision = INSUFFICIENT
        reasons.append(
            f"мало данных: control={control.n}, treatment={treatment.n}, "
            f"нужно >= {min_samples} на вариант"
        )
    elif p_value is None:
        decision = INSUFFICIENT
        reasons.append("не удалось посчитать значимость различия конверсий")
    elif p_value >= alpha:
        decision = KEEP
        reasons.append(
            f"различие незначимо: p={p_value:.4f} >= alpha={alpha:.3f}"
        )
    elif uplift_rel < min_uplift_rel:
        decision = KEEP
        reasons.append(
            f"прирост конверсии {uplift_rel:+.2%} ниже требуемых {min_uplift_rel:.2%}"
        )
    else:
        decision = PROMOTE
        reasons.append(
            f"прирост конверсии {uplift_rel:+.2%} значим (p={p_value:.4f} < {alpha:.3f})"
        )

    treatment_versions = sorted(
        {
            str(row.get("model_version"))
            for row in rows
            if row.get("variant") == TREATMENT and row.get("model_version")
        }
    )
    return {
        "generated_at": time.time(),
        "total": int(len(frame)),
        "alpha": alpha,
        "min_samples": min_samples,
        "min_uplift_rel": min_uplift_rel,
        "variants": {name: item.to_dict() for name, item in stats.items()},
        "uplift_abs": uplift_abs,
        "uplift_rel": uplift_rel,
        "revenue": revenue_block,
        "tests": {"chi2": chi2, "z_test": z_test, "revenue_ttest": revenue_test},
        "decision": decision,
        "reasons": reasons,
        "treatment_versions": treatment_versions,
        "treatment_version": treatment_versions[-1] if treatment_versions else None,
    }


def save_report(report: dict, path: Path | str | None = None) -> Path:
    """Сохраняет отчёт эксперимента в JSON."""
    target = Path(path) if path else config.AB_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Отчёт A/B сохранён: %s", target)
    return target


def promote_winner(report: dict | None = None, name: str | None = None) -> dict:
    """Переводит treatment-версию в Production, если решение — `promote`."""
    payload = report or analyse()
    if payload.get("decision") != PROMOTE:
        logger.info("Промоушен не требуется: решение %s", payload.get("decision"))
        return {"promoted": False, "decision": payload.get("decision")}
    version = payload.get("treatment_version")
    if not version:
        logger.warning("В отчёте нет версии treatment — промоушен невозможен")
        return {"promoted": False, "decision": payload.get("decision"), "reason": "no version"}
    if not str(version).isdigit():
        # Синтетический журнал (`ab-simulate`) не связан с версией реестра:
        # промоутить нечего, поэтому демо-прогон завершается отчётом, а не ошибкой.
        logger.info("Версия treatment %r не из Model Registry — промоушен пропущен", version)
        return {
            "promoted": False,
            "decision": payload.get("decision"),
            "reason": f"version {version!r} is not a registry version",
        }
    metrics = {
        key: float(value)
        for key, value in (payload.get("variants", {}).get(TREATMENT, {}) or {}).items()
        if isinstance(value, (int, float))
    }
    info = registry.promote(
        version,
        config.STAGE_PRODUCTION,
        name=name,
        archive_existing=True,
        metrics=metrics or None,
    )
    logger.info("Победитель A/B переведён в Production: %s v%s", info.name, info.version)
    return {"promoted": True, "decision": PROMOTE, "version": info.to_dict()}


def format_report(report: dict) -> str:
    """Текстовая сводка эксперимента для CLI/README.

    Печатает всё, что нужно для слайда «статистика A/B»: объём и конверсию по
    вариантам, выручку и выручку на пользователя, uplift, p-value всех трёх
    тестов (χ², z-тест пропорций, t-тест Уэлча по выручке) и вердикт.
    """
    lines = [
        f"decision      : {report.get('decision')}",
        f"total         : {report.get('total')}",
    ]
    for reason in report.get("reasons") or []:
        lines.append(f"  reason      : {reason}")
    for variant, item in (report.get("variants") or {}).items():
        lines.append(
            f"{variant:<14}: n={item.get('n')} conv={float(item.get('conversion_rate', 0.0)):.2%}"
            f" revenue={float(item.get('revenue', 0.0)):.1f}"
            f" revenue/user={float(item.get('revenue_per_user', 0.0)):.2f}"
            f" bad_rate={float(item.get('bad_rate', 0.0)):.3f}"
            f" mean_proba={float(item.get('mean_proba', 0.0)):.3f}"
        )
    lines.append(f"uplift abs    : {float(report.get('uplift_abs', 0.0)):+.2%}")
    lines.append(f"uplift rel    : {float(report.get('uplift_rel', 0.0)):+.2%}")
    revenue = report.get("revenue") or {}
    if revenue:
        per_user = revenue.get("per_user") or {}
        lines.append(
            f"revenue       : control={float(revenue.get('control', 0.0)):.1f}"
            f" treatment={float(revenue.get('treatment', 0.0)):.1f}"
            f" total={float(revenue.get('total', 0.0)):.1f}"
            f" (1 конверсия = {float(revenue.get('conversion_value', 0.0)):.1f})"
        )
        lines.append(
            f"revenue/user  : control={float(per_user.get(CONTROL, 0.0)):.2f}"
            f" treatment={float(per_user.get(TREATMENT, 0.0)):.2f}"
            f" uplift={float(revenue.get('uplift_abs', 0.0)):+.2f}"
            f" ({float(revenue.get('uplift_rel', 0.0)):+.2%})"
        )
    tests = report.get("tests") or {}
    for key, label in (
        ("chi2", "chi2 p-value"),
        ("z_test", "z-test p-value"),
        ("revenue_ttest", "welch p-value"),
    ):
        block = tests.get(key) or {}
        if block.get("p_value") is not None:
            lines.append(f"{label:<14}: {float(block['p_value']):.4g}")
    if report.get("treatment_version"):
        lines.append(f"treatment ver : {report['treatment_version']}")
    return "\n".join(lines)
