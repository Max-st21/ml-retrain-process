"""End-to-end пайплайн мониторинга: обучение -> дрифт -> fairness -> Prometheus.

Примеры запуска:
    python -m src.pipeline train
    python -m src.pipeline run
    python -m src.pipeline run --textfile artifacts/dz_monitoring.prom
    python -m src.pipeline serve --port 8000 --interval 60
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from . import config, data, drift, fairness, metrics_export, model, scenarios
from .contracts import DriftSummary, FairnessReport, MonitorSummary

logger = logging.getLogger(__name__)

SCENARIO_TITLES = {
    "clean": "Чистое окно (без дрифта)",
    "age_shift": "Сдвиг age (+5 лет)",
    "class_shift": "Сдвиг распределения классов (bad 0.30 -> 0.60)",
    "combined": "Комбинированный (age + классы)",
}


# --------------------------------------------------------------------- утилиты
def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # сторонние библиотеки шумят
    for noisy in ("evidently", "lightgbm", "fairlearn", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def format_metrics_row(name: str, metrics: dict[str, float]) -> str:
    return (
        f"{name:<22} F1={metrics.get('f1', float('nan')):.3f}  "
        f"ROC-AUC={metrics.get('roc_auc', float('nan')):.3f}  "
        f"Precision={metrics.get('precision', float('nan')):.3f}  "
        f"Recall={metrics.get('recall', float('nan')):.3f}"
    )


def format_summary(summary: MonitorSummary) -> str:
    """Текстовый отчёт в консоль (он же попадает в README)."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("ИТОГИ МОНИТОРИНГА: credit-g / LightGBM")
    lines.append("=" * 78)
    if summary.fit_report:
        lines.append(format_metrics_row("fit: train (in-sample)", summary.fit_report.get("train", {})))
        lines.append(format_metrics_row("fit: valid (holdout)", summary.fit_report.get("valid", {})))
    lines.append(format_metrics_row("baseline (clean window)", summary.baseline))
    lines.append("-" * 78)

    for scenario, quality in summary.quality.items():
        title = SCENARIO_TITLES.get(scenario, scenario)
        marker = " <-- live" if scenario == summary.live_scenario else ""
        lines.append(f"[{scenario}]{marker} {title}")
        lines.append("  " + format_metrics_row("качество", quality))

        drift_summary = summary.drift.get(scenario)
        if drift_summary is not None:
            drifted = ", ".join(f"{c.column}({c.score:.3g})" for c in drift_summary.columns if c.drift_detected)
            lines.append(
                f"  дрифт: {drift_summary.drifted_columns}/{drift_summary.total_columns} признаков "
                f"(share={drift_summary.drift_share:.2f}, порог={drift_summary.threshold:.2f}) "
                f"-> dataset_drift={drift_summary.dataset_drift}"
            )
            if drifted:
                lines.append(f"  дрейфующие признаки: {drifted}")
            if drift_summary.target_score is not None:
                lines.append(
                    f"  дрифт таргета: PSI={drift_summary.target_score:.3f} "
                    f"-> target_drift={drift_summary.target_drift}"
                )

        fair = summary.fairness.get(scenario)
        if fair is not None:
            gaps = fair.gaps
            lines.append(
                f"  fairness({fair.sensitive}): DPD={gaps['demographic_parity_difference']:.3f}  "
                f"DIR={gaps['disparate_impact_ratio']:.3f}  "
                f"EOD={gaps['equalized_odds_difference']:.3f}  "
                f"EOpp={gaps['equal_opportunity_difference']:.3f}"
            )
            table = fair.by_group[["count", "selection_rate", "f1", "recall", "tpr", "fpr"]]
            for line in table.round(3).to_string().splitlines():
                lines.append("    " + line)
        lines.append("")

    return "\n".join(lines)



# -------------------------------------------------------------------- пайплайн
def train_model(
    reference: pd.DataFrame,
    schema: data.Schema,
    force: bool = False,
) -> model.CreditModel:
    """Обучает модель на reference-окне (или загружает сохранённую)."""
    if config.MODEL_PATH.exists() and not force:
        logger.info("Загружаю модель из %s", config.MODEL_PATH)
        return model.CreditModel.load()

    credit_model = model.CreditModel.fit(reference, schema)
    credit_model.save()
    return credit_model


def run_cycle(
    retrain: bool = False,
    live_scenario: str = "combined",
    build_html: bool = True,
) -> MonitorSummary:
    """Один полный цикл мониторинга на текущем окне данных."""
    frame = data.load_credit_g()
    schema = data.build_schema(frame)
    reference, current = data.split_reference_current(frame)
    logger.info(
        "Данные: всего %d строк, reference=%d, current=%d, доля 'bad'=%.3f",
        len(frame),
        len(reference),
        len(current),
        data.encode_target(frame[config.TARGET]).mean(),
    )

    credit_model = train_model(reference, schema, force=retrain)

    reference_scored = credit_model.score(reference)
    windows = scenarios.build_scenarios(current)

    quality: dict[str, dict[str, float]] = {}
    drift_summaries: dict[str, DriftSummary] = {}
    fairness_reports: dict[str, FairnessReport] = {}

    for name, window in windows.items():
        scored = credit_model.score(window)
        quality[name] = model.compute_metrics(scored.y_true, scored.y_pred, scored.proba)

        html_path = config.REPORTS_DIR / f"drift_{name}.html" if build_html else None
        drift_summaries[name] = drift.analyse_drift(
            reference_df=reference_scored.frame,
            current_df=scored.frame,
            schema=schema,
            scenario=name,
            html_path=html_path,
        )

        fairness_reports[name] = fairness.evaluate_fairness(
            y_true=scored.y_true,
            y_pred=scored.y_pred,
            sensitive=scored.frame[config.SENSITIVE],
            sensitive_name=config.SENSITIVE,
        )

    if live_scenario not in windows:
        raise ValueError(f"Неизвестный сценарий '{live_scenario}'. Доступны: {sorted(windows)}")

    # Baseline = качество модели на текущем окне БЕЗ искусственного дрифта:
    # именно с ним сравниваются live-метрики в правилах Prometheus.
    baseline = quality["clean"]
    model.save_baseline(
        {
            **baseline,
            "threshold": credit_model.threshold,
            "fit_train_f1": credit_model.fit_report.get("train", {}).get("f1"),
            "fit_valid_f1": credit_model.fit_report.get("valid", {}).get("f1"),
        }
    )

    summary = MonitorSummary(
        baseline=baseline,
        live_scenario=live_scenario,
        timestamp=time.time(),
        quality=quality,
        drift=drift_summaries,
        fairness=fairness_reports,
        fit_report=credit_model.fit_report,
    )

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MONITORING_JSON_PATH.write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Сводка сохранена: %s", config.MONITORING_JSON_PATH)
    return summary


# ------------------------------------------------------------------------- CLI
def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--retrain", action="store_true", help="переобучить модель перед прогоном")
    parser.add_argument(
        "--live-scenario",
        default="combined",
        choices=sorted(SCENARIO_TITLES),
        help="какой сценарий считать production-окном (по умолчанию combined)",
    )
    parser.add_argument("--no-html", action="store_true", help="не строить evidently HTML-отчёты")
    parser.add_argument("--textfile", type=str, default=None,
                        help="путь для textfile-метрик Prometheus (например, artifacts/dz_monitoring.prom)")
    parser.add_argument("--push-gateway", type=str, default=None,
                        help="URL Pushgateway, например http://localhost:9091")
    parser.add_argument("--verbose", action="store_true", help="подробный лог")


def cmd_train(args: argparse.Namespace) -> int:
    frame = data.load_credit_g()
    schema = data.build_schema(frame)
    reference, current = data.split_reference_current(frame)
    credit_model = train_model(reference, schema, force=True)

    if credit_model.fit_report:
        print(format_metrics_row("fit: train (in-sample)", credit_model.fit_report["train"]))
        print(format_metrics_row("fit: valid (holdout)", credit_model.fit_report["valid"]))
    print(f"Порог классификации: {credit_model.threshold:.2f}")

    # baseline = качество на текущем окне без искусственного дрифта.
    # clean-окно — это ровно `current` (build_scenarios здесь не нужен: он бы
    # посчитал все четыре сценария только ради копии исходного окна).
    scored = credit_model.score(current)
    baseline = model.compute_metrics(scored.y_true, scored.y_pred, scored.proba)
    model.save_baseline(
        {
            **baseline,
            "threshold": credit_model.threshold,
            "fit_train_f1": credit_model.fit_report.get("train", {}).get("f1"),
            "fit_valid_f1": credit_model.fit_report.get("valid", {}).get("f1"),
        }
    )
    print(format_metrics_row("baseline (clean window)", baseline))
    print(f"Модель: {config.MODEL_PATH}")
    print(f"Схема:  {config.SCHEMA_PATH}")
    print(f"Baseline-метрики: {config.BASELINE_PATH}")
    return 0


def _publish(summary: MonitorSummary, args: argparse.Namespace) -> None:
    publisher = metrics_export.PrometheusPublisher()
    publisher.publish(summary)
    if args.textfile:
        path = publisher.write_textfile(args.textfile)
        print(f"Textfile-метрики: {path}")
    if args.push_gateway:
        publisher.push(gateway=args.push_gateway)
        print(f"Метрики отправлены в Pushgateway: {args.push_gateway}")
    if not args.textfile and not args.push_gateway:
        print(
            "Метрики посчитаны. Чтобы отдать их Prometheus, запустите:\n"
            "  python -m src.pipeline serve --port 8000\n"
            "или сохраните textfile: python -m src.pipeline run --textfile artifacts/dz_monitoring.prom"
        )


def cmd_run(args: argparse.Namespace) -> int:
    summary = run_cycle(
        retrain=args.retrain,
        live_scenario=args.live_scenario,
        build_html=not args.no_html,
    )
    print(format_summary(summary))
    _publish(summary, args)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    publisher = metrics_export.PrometheusPublisher()
    publisher.serve(args.port)
    print(f"Экспортёр поднят: http://localhost:{args.port}/metrics (интервал {args.interval}s)")
    iteration = 0
    try:
        while True:
            iteration += 1
            logger.info("=== Цикл мониторинга #%d ===", iteration)
            try:
                summary = run_cycle(
                    retrain=args.retrain and iteration == 1,
                    live_scenario=args.live_scenario,
                    build_html=iteration == 1 and not args.no_html,
                )
                publisher.publish(summary)
                if iteration == 1:
                    print(format_summary(summary))
                if args.textfile:
                    publisher.write_textfile(args.textfile)
            except Exception:  # noqa: BLE001 — сервис не должен падать из-за одного цикла
                logger.exception("Цикл мониторинга завершился ошибкой")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Мониторинг дрифта, качества и fairness модели LightGBM (credit-g)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="обучить модель и сохранить baseline-метрики")
    train_parser.add_argument("--verbose", action="store_true")
    train_parser.set_defaults(func=cmd_train)

    run_parser = subparsers.add_parser("run", help="один цикл мониторинга + публикация метрик")
    _add_common_args(run_parser)
    run_parser.set_defaults(func=cmd_run)

    serve_parser = subparsers.add_parser("serve", help="HTTP-экспортёр /metrics с периодическим прогоном")
    _add_common_args(serve_parser)
    serve_parser.add_argument("--port", type=int, default=config.PROMETHEUS_PORT)
    serve_parser.add_argument("--interval", type=int, default=60, help="период прогона, секунд")
    serve_parser.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(getattr(args, "verbose", False))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

