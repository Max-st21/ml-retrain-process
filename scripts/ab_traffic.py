"""Реальный трафик в A/B-роутер: n запросов `/predict` по данным credit-g.

Зачем: синтетический журнал (`ab-simulate`) не связан с версиями в Model Registry,
поэтому `ab-analyze --promote` на нём честно отказывается промоутить. Этот скрипт
шлёт настоящие HTTP-запросы, и в журнале остаются реальные `model_version`,
`features`, `proba_bad`, `latency_ms` — промоушен победителя становится возможным.

Режимы конверсии (`converted`, бизнес-событие «клиент взял кредит»):

* `fixed` (по умолчанию) — ставки задаются параметрами `--control-rate` /
  `--treatment-rate`; вариант считается тем же бакетом, что и в роутере
  (`src.ab_test.assign_variant`), поэтому распределение совпадает с сервером.
  Нужен, чтобы показать статистически значимый результат и работающий промоушен.
* `truth` — конверсия = фактическая метка датасета (`class == good`): модель на неё
  не влияет, поэтому обычно получается `keep`. Полезно, чтобы показать, что система
  не «рисует» значимость там, где её нет.

Примеры:
    poetry run python scripts/ab_traffic.py --n 1200
    poetry run python scripts/ab_traffic.py --n 1200 --mode truth
    poetry run python scripts/ab_traffic.py --n 400 --split-pct 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ab_test, config, data  # noqa: E402 - путь до src добавляется выше


def _plain(value: object) -> object:
    """numpy-скаляр -> питоновский тип, NaN -> None (JSON-совместимость)."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


def _post(url: str, payload: dict, timeout: float = 30.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/ab_traffic.py",
        description="Сгенерировать реальный трафик в A/B-роутер по данным credit-g",
    )
    parser.add_argument("--n", type=int, default=1200, help="число запросов")
    parser.add_argument(
        "--url",
        default=f"http://{config.AB_ROUTER_HOST}:{config.AB_ROUTER_PORT}",
        help="базовый URL роутера",
    )
    parser.add_argument("--mode", choices=["fixed", "truth"], default="fixed")
    parser.add_argument("--control-rate", type=float, default=0.20)
    parser.add_argument("--treatment-rate", type=float, default=0.24)
    parser.add_argument(
        "--split-pct", type=int, default=None, help="доля treatment (по умолчанию из настроек)"
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args(argv)

    frame = data.load_credit_g()
    schema = data.build_schema(frame)
    rng = random.Random(args.seed)
    split_pct = config.AB_SPLIT_PCT if args.split_pct is None else int(args.split_pct)
    endpoint = args.url.rstrip("/") + "/predict"

    counts = {"control": 0, "treatment": 0}
    conversions = {"control": 0, "treatment": 0}
    fallbacks = 0
    failures = 0

    for index in range(int(args.n)):
        user_id = f"user-{index:05d}"
        row = frame.iloc[index % len(frame)]
        expected_variant = ab_test.assign_variant(user_id, split_pct=split_pct)
        if args.mode == "truth":
            converted = str(row[schema.target]) == config.NEGATIVE_LABEL
        else:
            rate = args.treatment_rate if expected_variant == ab_test.TREATMENT else args.control_rate
            converted = rng.random() < rate
        features = {
            column: _plain(row[column]) for column in schema.features
        }
        payload = {"user_id": user_id, "features": features, "converted": bool(converted)}
        try:
            record = _post(endpoint, payload)
        except urllib.error.URLError as exc:
            failures += 1
            if failures == 1:
                print(f"Ошибка запроса к {endpoint}: {exc}", file=sys.stderr)
            continue
        variant = str(record.get("variant"))
        counts[variant] = counts.get(variant, 0) + 1
        if record.get("converted"):
            conversions[variant] = conversions.get(variant, 0) + 1
        fallbacks += int(bool(record.get("fallback")))

    total = counts["control"] + counts["treatment"]
    print(f"запросов отправлено : {int(args.n)}")
    print(f"успешных ответов    : {total} (ошибок: {failures}, fallback: {fallbacks})")
    for variant in ("control", "treatment"):
        rate = conversions[variant] / counts[variant] if counts[variant] else 0.0
        print(f"{variant:<12}: n={counts[variant]:<5} конверсия={rate:.2%}")
    print(f"журнал              : {config.AB_REQUEST_LOG}")
    print("дальше              : poetry run python -m src.pipeline ab-analyze --promote")
    return 0 if total else 1


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    raise SystemExit(main())
