"""Тесты контура переобучения: гейты, A/B-роутер, статистика эксперимента.

Тесты не ходят в MLflow и не обучают модели: реестр подменяется заглушками,
а журнал эксперимента пишется во временный каталог.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from src import ab_analysis, ab_test, config, registry, retraining
from src.contracts import DriftSummary


class _ConstantEstimator:
    """Заглушка модели: постоянная вероятность дефолта."""

    def __init__(self, proba: float) -> None:
        self.proba = proba

    def predict_proba(self, frame):  # noqa: ANN001, ANN201 - duck-typing sklearn
        return np.array([[1.0 - self.proba, self.proba]] * len(frame))


def _serving_model(
    proba: float,
    version: str = "1",
    stage: str = config.STAGE_PRODUCTION,
) -> registry.ServingModel:
    return registry.ServingModel(
        estimator=_ConstantEstimator(proba),
        features=["age"],
        threshold=0.5,
        name="fake_model",
        version=version,
        stage=stage,
    )


def _records(n: int, control_rate: float, treatment_rate: float, seed: int = 7) -> list[dict]:
    return ab_test.simulate_requests(
        n=n, conversion_control=control_rate, conversion_treatment=treatment_rate, seed=seed
    )


# ------------------------------------------------------------------- бакетинг
def test_bucket_is_deterministic_and_in_range() -> None:
    buckets = {ab_test.bucket_of(f"user-{index}") for index in range(500)}
    assert all(0 <= bucket < 100 for bucket in buckets)
    assert len(buckets) > 50  # хеш раскладывает пользователей по разным бакетам
    assert ab_test.bucket_of("user-1") == ab_test.bucket_of("user-1")
    assert ab_test.bucket_of("user-1", salt="a") != ab_test.bucket_of("user-1", salt="b")


def test_assign_variant_matches_requested_split() -> None:
    variants = [ab_test.assign_variant(f"user-{index}", split_pct=20) for index in range(3000)]
    share = variants.count(ab_test.TREATMENT) / len(variants)
    assert 0.15 <= share <= 0.25
    assert ab_test.assign_variant("any", split_pct=0) == ab_test.CONTROL
    assert ab_test.assign_variant("any", split_pct=100) == ab_test.TREATMENT
    with pytest.raises(ValueError):
        ab_test.assign_variant("any", split_pct=150)


# ---------------------------------------------------------------- A/B-роутер
def test_router_scores_and_writes_jsonl(tmp_path) -> None:
    log = ab_test.RequestLog(path=tmp_path / "ab.jsonl")
    router = ab_test.ABRouter(
        control_model=_serving_model(0.8),
        treatment_model=_serving_model(0.2, version="7", stage=config.STAGE_STAGING),
        split_pct=100,
        log=log,
    )
    record = router.score({"age": 35}, user_id="user-42", converted=True)

    assert record["variant"] == ab_test.TREATMENT
    assert record["model_version"] == "7"
    assert record["proba_bad"] == pytest.approx(0.2)
    assert record["y_pred"] == 0
    assert record["fallback"] is False
    lines = (tmp_path / "ab.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["user_id"] == "user-42"


def test_request_log_accepts_str_path(tmp_path) -> None:
    """CLI передаёт путь строкой (`ab-simulate --log ...`) — журнал должен работать."""
    log = ab_test.RequestLog(path=str(tmp_path / "nested" / "ab.jsonl"))
    log.append({"variant": ab_test.CONTROL, "user_id": "user-1"})

    assert isinstance(log.path, Path)
    assert log.read() == [{"variant": ab_test.CONTROL, "user_id": "user-1"}]


def test_router_falls_back_to_control(tmp_path, monkeypatch) -> None:
    router = ab_test.ABRouter(
        control_model=_serving_model(0.9),
        split_pct=100,
        log=ab_test.RequestLog(path=tmp_path / "ab.jsonl"),
    )
    monkeypatch.setattr(router, "_load", lambda variant: None)  # Staging недоступен

    record = router.score({"age": 40}, user_id="user-7")

    assert record["variant"] == ab_test.TREATMENT
    assert record["fallback"] is True
    assert record["proba_bad"] == pytest.approx(0.9)


def test_router_without_any_model_raises(tmp_path, monkeypatch) -> None:
    router = ab_test.ABRouter(log=ab_test.RequestLog(path=tmp_path / "ab.jsonl"))
    monkeypatch.setattr(router, "_load", lambda variant: None)
    with pytest.raises(LookupError):
        router.score({"age": 40}, user_id="user-1")


def test_flask_predict_endpoint(tmp_path) -> None:
    log = ab_test.RequestLog(path=tmp_path / "ab.jsonl")
    router = ab_test.ABRouter(
        control_model=_serving_model(0.3), treatment_model=_serving_model(0.7), split_pct=0, log=log
    )
    client = ab_test.create_app(router).test_client()

    assert client.get("/health").status_code == 200
    response = client.post("/predict", json={"user_id": "user-1", "age": 33})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["variant"] == ab_test.CONTROL
    assert 0.0 <= payload["proba_bad"] <= 1.0
    assert client.post("/predict", json={}).status_code == 400
    assert client.get("/stats").status_code == 200


def test_router_logs_input_features(tmp_path) -> None:
    """Этап 4: журнал хранит версию модели, входные фичи и результат предсказания."""
    log = ab_test.RequestLog(path=tmp_path / "ab_features.jsonl")
    router = ab_test.ABRouter(
        control_model=_serving_model(0.3), treatment_model=_serving_model(0.7), split_pct=0, log=log
    )

    record = router.score(
        {"age": np.int64(35), "purpose": "car", "credit_amount": np.nan}, user_id="user-9"
    )

    assert record["features"] == {"age": 35, "purpose": "car", "credit_amount": None}
    stored = json.loads((tmp_path / "ab_features.jsonl").read_text(encoding="utf-8").strip())
    assert stored["features"]["purpose"] == "car"
    assert stored["model_version"] == "1"
    assert stored["y_pred"] in (0, 1)


def test_flask_admin_split_is_dynamic(tmp_path) -> None:
    """Доля трафика меняется на лету через POST /admin/split (этап 4)."""
    router = ab_test.ABRouter(
        control_model=_serving_model(0.3),
        treatment_model=_serving_model(0.7),
        split_pct=20,
        log=ab_test.RequestLog(path=tmp_path / "ab.jsonl"),
    )
    client = ab_test.create_app(router).test_client()

    response = client.post("/admin/split", json={"split_pct": 50})

    assert response.status_code == 200
    assert response.get_json()["split_pct"] == 50
    assert router.split_pct == 50
    assert client.get("/model-info").get_json()["split_pct"] == 50
    assert client.post("/admin/split", json={"split_pct": 150}).status_code == 400
    assert client.post("/admin/split", json={}).status_code == 400


# ------------------------------------------------------- статистика A/B-теста
def test_analyse_promotes_clear_winner() -> None:
    report = ab_analysis.analyse(_records(1200, 0.20, 0.32), min_samples=200, min_uplift_rel=0.05)

    assert report["decision"] == ab_analysis.PROMOTE
    assert report["tests"]["chi2"]["p_value"] < config.AB_ALPHA
    assert report["uplift_rel"] > config.AB_MIN_UPLIFT_REL
    assert report["variants"][ab_test.TREATMENT]["n"] > 0
    assert report["treatment_version"] == "simulated"


def test_analyse_keeps_when_no_difference() -> None:
    report = ab_analysis.analyse(_records(1200, 0.20, 0.20), min_samples=200)

    assert report["decision"] == ab_analysis.KEEP
    assert "незначим" in report["reasons"][0]


def test_analyse_requires_min_samples() -> None:
    report = ab_analysis.analyse(_records(30, 0.20, 0.50), min_samples=200)

    assert report["decision"] == ab_analysis.INSUFFICIENT
    assert "мало данных" in report["reasons"][0]


def test_analyse_handles_empty_log(tmp_path) -> None:
    empty = ab_test.RequestLog(path=tmp_path / "empty.jsonl")
    empty.reset()

    report = ab_analysis.analyse(empty.read())

    assert report["total"] == 0
    assert report["decision"] == ab_analysis.INSUFFICIENT
    assert report["variants"][ab_test.CONTROL]["n"] == 0


def test_summarize_counts_variants() -> None:
    summary = ab_test.summarize(_records(400, 0.2, 0.3))

    assert summary["total"] == 400
    assert summary["by_variant"][ab_test.TREATMENT]["n"] > 0
    assert 0.0 <= summary["by_variant"][ab_test.CONTROL]["conversion"] <= 1.0


def test_promote_winner_skips_simulated_version() -> None:
    """Синтетический журнал ссылается на `simulated` — в реестр не идём."""
    report = ab_analysis.analyse(_records(1200, 0.20, 0.32), min_samples=200)

    outcome = ab_analysis.promote_winner(report)

    assert outcome["promoted"] is False
    assert "not a registry version" in outcome["reason"]


def test_save_report_writes_json(tmp_path) -> None:
    report = ab_analysis.analyse(_records(300, 0.2, 0.3), min_samples=100)
    path = ab_analysis.save_report(report, tmp_path / "ab_report.json")

    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["decision"] == report["decision"]
    assert "decision" in ab_analysis.format_report(report)


# --------------------------------------------------------------- drift-гейт
def test_drift_trigger_fires_on_share(drift_summary: DriftSummary) -> None:
    verdict = retraining.evaluate_drift_trigger(drift_summary, share_threshold=0.3)

    assert verdict.triggered
    assert verdict.details["drift_share"] == drift_summary.drift_share
    assert any("доля дрейфующих признаков" in reason for reason in verdict.reasons)


def test_drift_trigger_ignores_clean_window() -> None:
    clean = DriftSummary(
        scenario="clean",
        drift_share=0.0,
        drifted_columns=0,
        total_columns=4,
        dataset_drift=False,
        threshold=0.3,
        columns=[],
        target_score=0.01,
        target_drift=False,
        reference_size=700,
        current_size=300,
    )
    verdict = retraining.evaluate_drift_trigger(clean)

    assert not verdict.triggered
    assert verdict.reasons == []


def test_drift_trigger_without_summary_does_not_fire() -> None:
    verdict = retraining.evaluate_drift_trigger(None)

    assert not verdict.triggered
    assert verdict.reasons == ["drift-отчёт не передан"]


# ------------------------------------------------------------- quality gate
def test_quality_gate_blocks_weak_model() -> None:
    gate = retraining.evaluate_quality_gate({"f1": 0.2, "roc_auc": 0.5}, {"f1": 0.7})

    assert not gate.passed
    assert any("F1" in reason for reason in gate.reasons)
    assert gate.to_dict()["passed"] is False


def test_quality_gate_accepts_model_close_to_baseline() -> None:
    gate = retraining.evaluate_quality_gate({"f1": 0.70, "roc_auc": 0.80}, {"f1": 0.71})

    assert gate.passed
    assert gate.checks["f1_vs_baseline"]["passed"] is True


def test_quality_gate_flags_f1_drop() -> None:
    gate = retraining.evaluate_quality_gate({"f1": 0.62, "roc_auc": 0.80}, {"f1": 0.72})

    assert not gate.passed
    assert any("просадка" in reason for reason in gate.reasons)


# -------------------------------------------------- оркестрация переобучения
def test_run_retraining_skips_without_drift(monkeypatch) -> None:
    saved: dict = {}
    monkeypatch.setattr(retraining, "load_drift_payload", lambda path=None: None)
    monkeypatch.setattr(retraining.model, "load_baseline", lambda *args, **kwargs: {"f1": 0.7})
    monkeypatch.setattr(
        retraining,
        "save_retrain_report",
        lambda report, path=None: saved.update(report) or config.RETRAIN_REPORT_PATH,
    )

    report = retraining.run_retraining()

    assert report["status"] == "skipped_no_drift"
    assert report["duration_sec"] >= 0.0
    assert saved["status"] == "skipped_no_drift"
    assert "skipped_no_drift" in retraining.format_report(report)


def test_run_retraining_rejects_bad_train_window(monkeypatch) -> None:
    monkeypatch.setattr(retraining, "load_drift_payload", lambda path=None: {"trigger": {"triggered": True}})
    monkeypatch.setattr(retraining.model, "load_baseline", lambda *args, **kwargs: {"f1": 0.7})
    monkeypatch.setattr(retraining, "save_retrain_report", lambda report, path=None: config.RETRAIN_REPORT_PATH)

    with pytest.raises(ValueError):
        retraining.run_retraining(train_on="unknown")


# -------------------------------------------------------------- DAG-модуль
def test_dag_module_is_importable_without_airflow() -> None:
    dag_module = importlib.import_module("dags.retrain_dag")

    assert dag_module.DAG_ID == config.AIRFLOW_DAG_ID
    assert dag_module.TASK_BRANCH == "should_retrain"
    assert dag_module.task_skip() == "skipped"
    if not dag_module.AIRFLOW_AVAILABLE:
        with pytest.raises(RuntimeError):
            dag_module.build_dag()
    else:  # pragma: no cover - только при установленном Airflow
        assert dag_module.dag is not None

