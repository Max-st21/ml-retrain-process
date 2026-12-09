"""Тесты модулей мониторинга (без сети и без обучения тяжёлых моделей)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from prometheus_client import CollectorRegistry

from src import config, data, drift, fairness, metrics_export, pipeline, scenarios


# --------------------------------------------------------------------- данные
def test_build_schema_excludes_protected_from_features(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    assert schema.numerical == ["age", "credit_amount"]
    assert schema.categorical == ["purpose"]  # sex выведен из признаков модели
    assert schema.protected == ["sex"]
    assert schema.features == ["age", "credit_amount", "purpose"]
    assert schema.analysis_columns == ["age", "credit_amount", "purpose", "sex"]
    assert schema.categories["sex"] == ["female", "male"]


def test_build_schema_without_protected_column(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame.drop(columns=["sex"]))
    assert schema.protected == []
    assert schema.categorical == ["purpose"]
    assert schema.features == ["age", "credit_amount", "purpose"]
    assert schema.analysis_columns == schema.features


def test_derive_sex_from_personal_status() -> None:
    frame = pd.DataFrame(
        {
            "personal_status": [
                "male single",
                "female div/dep/mar",
                "male mar/wid",
                "male div/sep",
            ]
        }
    )
    assert list(data.derive_sex(frame)) == ["male", "female", "male", "male"]


def test_schema_roundtrip(tmp_path, synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    schema.protected = ["purpose"]
    schema.categorical = ["sex"]
    path = schema.save(tmp_path / "schema.json")
    restored = data.Schema.load(path)
    assert restored.to_dict() == schema.to_dict()
    assert restored.protected == ["purpose"]


def test_cast_features_handles_unknown_category(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    frame = synthetic_frame.copy()
    frame.loc[0, "purpose"] = "unknown"  # значение, которого не было при обучении
    X = data.cast_features(frame, schema)
    assert X["purpose"].isna().sum() == 1  # неизвестный уровень -> NaN, а не ошибка
    assert X["age"].dtype == "float64"
    assert list(X.columns) == schema.features


def test_encode_target(synthetic_frame: pd.DataFrame) -> None:
    encoded = data.encode_target(synthetic_frame["class"])
    assert set(encoded.unique()) == {0, 1}
    assert encoded.mean() == pytest.approx((synthetic_frame["class"] == "bad").mean())


def test_split_reference_current(synthetic_frame: pd.DataFrame) -> None:
    reference, current = data.split_reference_current(synthetic_frame, test_size=0.3)
    assert len(reference) + len(current) == len(synthetic_frame)
    assert len(current) == pytest.approx(round(0.3 * len(synthetic_frame)), abs=1)
    assert (reference["class"] == "bad").mean() == pytest.approx(
        (synthetic_frame["class"] == "bad").mean(), abs=0.05
    )


# ------------------------------------------------------------------ сценарии
def test_age_shift_adds_five_years(synthetic_frame: pd.DataFrame) -> None:
    shifted = scenarios.apply_age_shift(synthetic_frame)
    assert (shifted["age"] - synthetic_frame["age"]).eq(config.AGE_SHIFT_YEARS).all()
    assert shifted["class"].equals(synthetic_frame["class"])  # остальные колонки не тронуты


def test_target_shift_changes_class_distribution(synthetic_frame: pd.DataFrame) -> None:
    shifted = scenarios.apply_target_shift(synthetic_frame, bad_share=0.6)
    assert len(shifted) == len(synthetic_frame)
    assert (shifted["class"] == "bad").mean() == pytest.approx(0.6, abs=0.01)
    assert set(shifted.columns) == set(synthetic_frame.columns)


def test_target_shift_rejects_invalid_share(synthetic_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        scenarios.apply_target_shift(synthetic_frame, bad_share=1.0)


def test_build_scenarios_keys(synthetic_frame: pd.DataFrame) -> None:
    built = scenarios.build_scenarios(synthetic_frame)
    assert set(built) == {"clean", "age_shift", "class_shift", "combined"}
    combined = built["combined"]
    # combined = class_shift + age_shift: проверяем композицию, а не построчное смещение
    expected = scenarios.apply_age_shift(built["class_shift"])
    assert combined["age"].equals(expected["age"])
    assert combined["class"].equals(built["class_shift"]["class"])
    assert (combined["class"] == "bad").mean() == pytest.approx(config.SHIFTED_BAD_SHARE, abs=0.02)


# --------------------------------------------------------------------- дрифт
@pytest.mark.parametrize(
    ("score", "method", "threshold", "expected"),
    [
        (0.001, "K-S p_value", 0.05, True),  # p-value < 0.05 -> дрифт
        (0.4, "K-S p_value", 0.05, False),
        (0.25, "psi", 0.1, True),  # PSI >= 0.1 -> дрифт
        (0.05, "psi", 0.1, False),
    ],
)
def test_is_drifted(score: float, method: str, threshold: float, expected: bool) -> None:
    assert drift._is_drifted(score, method, threshold) is expected


def test_parse_drift_result(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    evidently_result = {
        "metrics": [
            {
                "config": {"type": "evidently:metric_v2:DriftedColumnsCount", "drift_share": 0.5},
                "value": {"count": 2.0, "share": 0.5},
            },
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "age",
                    "method": "K-S p_value",
                    "threshold": 0.05,
                },
                "value": 0.0001,
            },
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "sex",
                    "method": "Z-test p_value",
                    "threshold": 0.05,
                },
                "value": 0.9,
            },
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "class",
                    "method": "psi",
                    "threshold": 0.1,
                },
                "value": 0.42,
            },
        ],
        "tests": [],
    }

    summary = drift.parse_drift_result(evidently_result, scenario="test", schema=schema)
    assert summary.drifted_columns == 2
    assert summary.drift_share == pytest.approx(0.5)
    assert summary.dataset_drift is True
    assert summary.target_drift is True
    assert summary.target_score == pytest.approx(0.42)
    assert summary.target_method == "psi"
    drifted_names = [column.column for column in summary.columns if column.drift_detected]
    assert drifted_names == ["age"]
    assert summary.columns[0].column == "age"  # дрейфующие признаки идут первыми


def test_parse_drift_result_without_summary_metric(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    result = {
        "metrics": [
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "age",
                    "method": "K-S p_value",
                    "threshold": 0.05,
                },
                "value": 0.0001,
            },
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "sex",
                    "method": "Z-test p_value",
                    "threshold": 0.05,
                },
                "value": 0.9,
            },
        ]
    }
    summary = drift.parse_drift_result(result, scenario="test", schema=schema)
    assert summary.total_columns == 2
    assert summary.drift_share == pytest.approx(0.5)
    assert summary.dataset_drift is True  # 0.5 >= порога 0.3 по умолчанию
    assert summary.target_score is None


def test_prepare_evidently_frame_adds_pred_label(synthetic_frame: pd.DataFrame) -> None:
    schema = data.build_schema(synthetic_frame)
    frame = synthetic_frame.copy()
    frame["proba_bad"] = np.linspace(0, 1, len(frame))
    prepared = drift.prepare_evidently_frame(frame, schema)
    assert set(prepared["pred_label"].unique()) <= {"bad", "good"}
    assert prepared["pred_label"].iloc[0] == "good"
    assert prepared["pred_label"].iloc[-1] == "bad"


# ------------------------------------------------------------------- fairness
@pytest.fixture()
def fairness_inputs() -> dict[str, list[int] | list[str]]:
    """Две группы по 8 объектов с заведомо разным качеством модели."""
    return {
        "y_true": [1, 1, 1, 1, 0, 0, 0, 0] * 2,
        "y_pred": [1, 1, 0, 0, 0, 0, 0, 0] + [1, 1, 1, 1, 1, 0, 0, 0],
        "sensitive": ["female"] * 8 + ["male"] * 8,
    }


def test_evaluate_fairness_gaps(fairness_inputs: dict) -> None:
    report = fairness.evaluate_fairness(**fairness_inputs)
    gaps = report.gaps
    assert gaps["demographic_parity_difference"] == pytest.approx(0.375)
    assert gaps["disparate_impact_ratio"] == pytest.approx(0.4)
    assert gaps["equal_opportunity_difference"] == pytest.approx(0.5, abs=1e-9)
    assert gaps["equalized_odds_difference"] == pytest.approx(0.5, abs=1e-9)
    assert gaps["f1_difference"] == pytest.approx(2 / 9, abs=1e-6)


def test_evaluate_fairness_group_metrics(fairness_inputs: dict) -> None:
    report = fairness.evaluate_fairness(**fairness_inputs)
    by_group = report.by_group
    assert report.sensitive == "sex"
    assert by_group.index.name == "sex"
    assert list(by_group.index) == ["female", "male"]
    assert by_group.loc["female", "count"] == 8
    assert by_group.loc["female", "selection_rate"] == pytest.approx(0.25)
    assert by_group.loc["male", "selection_rate"] == pytest.approx(0.625)
    assert by_group.loc["female", "tpr"] == pytest.approx(0.5)
    assert by_group.loc["male", "fpr"] == pytest.approx(0.25)


def test_fairness_to_records(fairness_report) -> None:
    records = fairness_report.to_records()
    assert len(records) == 2
    assert records[0]["sex"] == "female"
    assert {"count", "selection_rate", "f1"} <= set(records[0])


def test_fairness_violations_flags(fairness_inputs: dict) -> None:
    gaps = fairness.evaluate_fairness(**fairness_inputs).gaps
    flags = fairness.fairness_violations(gaps)
    assert flags == {"demographic_parity": True, "disparate_impact": True, "equalized_odds": True}


def test_fairness_violations_clean_case() -> None:
    flags = fairness.fairness_violations(
        {
            "demographic_parity_difference": 0.02,
            "disparate_impact_ratio": 0.95,
            "equalized_odds_difference": 0.03,
        }
    )
    assert not any(flags.values())


# ------------------------------------------------------------ экспорт метрик
@pytest.fixture()
def publisher():
    return metrics_export.PrometheusPublisher(CollectorRegistry())


def _value(registry: CollectorRegistry, name: str, **labels: str) -> float:
    return registry.get_sample_value(name, labels or None)


def test_publish_live_metrics(publisher, monitor_summary) -> None:
    publisher.publish(monitor_summary)
    registry = publisher.registry
    assert _value(registry, "dz_model_f1_score") == pytest.approx(0.52)
    assert _value(registry, "dz_model_roc_auc") == pytest.approx(0.63)
    assert _value(registry, "dz_baseline_f1_score") == pytest.approx(0.68)
    assert _value(registry, "dz_data_drift_share") == pytest.approx(0.5)
    assert _value(registry, "dz_data_drifted_columns") == pytest.approx(2.0)
    assert _value(registry, "dz_dataset_drift_detected") == pytest.approx(1.0)
    assert _value(registry, "dz_target_drift_score") == pytest.approx(0.42)
    assert _value(registry, "dz_target_drift_detected") == pytest.approx(1.0)
    assert _value(registry, "dz_monitoring_runs_total") == pytest.approx(1.0)
    assert _value(registry, "dz_monitoring_last_run_timestamp_seconds") > 0


def test_publish_per_column_metrics(publisher, monitor_summary) -> None:
    publisher.publish(monitor_summary)
    registry = publisher.registry
    assert _value(registry, "dz_column_drift_score", column="age") == pytest.approx(0.001)
    assert _value(registry, "dz_column_drift_detected", column="age") == pytest.approx(1.0)
    assert _value(registry, "dz_column_drift_score", column="sex") == pytest.approx(0.9)
    assert _value(registry, "dz_column_drift_detected", column="sex") == pytest.approx(0.0)


def test_publish_fairness_metrics(publisher, monitor_summary) -> None:
    publisher.publish(monitor_summary)
    registry = publisher.registry
    assert _value(
        registry, "dz_fairness_demographic_parity_difference", sensitive="sex"
    ) == pytest.approx(0.20)
    assert _value(registry, "dz_fairness_disparate_impact_ratio", sensitive="sex") == pytest.approx(0.60)
    assert _value(registry, "dz_fairness_equalized_odds_difference", sensitive="sex") == pytest.approx(0.15)
    assert _value(registry, "dz_fairness_f1_difference", sensitive="sex") == pytest.approx(0.15)
    # все три проверки нарушены согласно порогам config.ALERT_*
    for check in ("demographic_parity", "disparate_impact", "equalized_odds"):
        assert _value(
            registry, "dz_fairness_violation", sensitive="sex", check=check
        ) == pytest.approx(1.0)
    assert _value(
        registry, "dz_model_f1_by_group", sensitive="sex", group="female"
    ) == pytest.approx(0.55)
    assert _value(
        registry, "dz_model_selection_rate_by_group", sensitive="sex", group="male"
    ) == pytest.approx(0.50)


def test_publish_scenario_metrics(publisher, monitor_summary) -> None:
    publisher.publish(monitor_summary)
    registry = publisher.registry
    assert _value(registry, "dz_scenario_f1_score", scenario="combined") == pytest.approx(0.52)
    assert _value(registry, "dz_scenario_f1_score", scenario="clean") == pytest.approx(0.68)
    assert _value(
        registry, "dz_scenario_dataset_drift_detected", scenario="combined"
    ) == pytest.approx(1.0)
    assert _value(
        registry, "dz_scenario_fairness_dpd", scenario="combined", sensitive="sex"
    ) == pytest.approx(0.20)


def test_write_textfile(publisher, monitor_summary, tmp_path) -> None:
    publisher.publish(monitor_summary)
    path = publisher.write_textfile(tmp_path / "metrics.prom")
    text = path.read_text(encoding="utf-8")
    assert "dz_model_f1_score 0.52" in text
    assert 'dz_scenario_f1_score{scenario="clean"}' in text
    assert "# TYPE dz_data_drift_share gauge" in text


# ------------------------------------------------------------------ пайплайн
def test_format_metrics_row_handles_missing_metrics() -> None:
    row = pipeline.format_metrics_row("test", {"f1": 0.5})
    assert row.startswith("test")
    assert "F1=0.500" in row
    assert "ROC-AUC=nan" in row


def test_format_summary_marks_live_scenario(monitor_summary) -> None:
    text = pipeline.format_summary(monitor_summary)
    assert "baseline (clean window)" in text
    assert "[combined] <-- live" in text
    assert "дрифт: 2/4 признаков" in text
    assert "дрейфующие признаки: age(0.001)" in text
    assert "fairness(sex): DPD=0.200" in text
    assert "fit: train" not in text  # fit_report пустой -> строк нет


def test_format_summary_shows_fit_report(monitor_summary) -> None:
    monitor_summary.fit_report = {
        "train": {"f1": 0.91, "roc_auc": 0.97, "precision": 0.9, "recall": 0.92},
        "valid": {"f1": 0.61, "roc_auc": 0.78, "precision": 0.6, "recall": 0.62},
    }
    text = pipeline.format_summary(monitor_summary)
    assert "fit: train (in-sample)" in text
    assert "fit: valid (holdout)" in text


def test_summary_serialisation_contains_fit_report(monitor_summary) -> None:
    monitor_summary.fit_report = {"valid": {"f1": 0.61}}
    payload = json.loads(json.dumps(monitor_summary.to_dict()))
    assert payload["fit_report"]["valid"]["f1"] == pytest.approx(0.61)
    assert payload["drift"][0]["scenario"] == "combined"
    assert payload["drift"][0]["columns"]["age"]["drift_detected"] is True
    assert payload["fairness"]["combined"]["by_group"][1]["sex"] == "male"


def test_scenario_titles_match_scenarios() -> None:
    assert set(pipeline.SCENARIO_TITLES) == {"clean", "age_shift", "class_shift", "combined"}


def test_parser_run_defaults() -> None:
    args = pipeline.build_parser().parse_args(["run"])
    assert args.func is pipeline.cmd_run
    assert args.live_scenario == "combined"
    assert args.retrain is False
    assert args.textfile is None


def test_parser_rejects_unknown_scenario() -> None:
    with pytest.raises(SystemExit):
        pipeline.build_parser().parse_args(["run", "--live-scenario", "nope"])


def test_parser_serve_options() -> None:
    args = pipeline.build_parser().parse_args(["serve", "--port", "9100", "--interval", "5"])
    assert args.func is pipeline.cmd_serve
    assert args.port == 9100
    assert args.interval == 5


def test_parser_requires_command() -> None:
    with pytest.raises(SystemExit):
        pipeline.build_parser().parse_args([])
