# ДЗ: мониторинг дрифта данных (credit-g + LightGBM)

Сквозной пример мониторинга продакшн-модели: обучение LightGBM на OpenML `credit-g`,
симуляция дрифта данных, отчёт **Evidently**, **fairness** по атрибуту `sex`,
экспорт метрик в **Prometheus** и правила алертов (Alertmanager).

```
данные → LightGBM → скоринг reference/current → Evidently (дрифт) ┐
                                                fairness (sex)  ├→ Prometheus → алерты
                                                F1 / ROC-AUC    ┘
```

## Что реализовано

| Требование задания | Где в проекте |
| --- | --- |
| Датасет `fetch_openml("credit-g")` | `src/data.py` (`load_credit_g`, кэш `data/credit_g.csv`) |
| Модель LightGBM | `src/model.py` (`CreditModel.fit`: early stopping + подбор порога) |
| Дрифт: `age += 5` | `src/scenarios.py` (`apply_age_shift`) |
| Дрифт: доля классов 0.30 → 0.60 | `src/scenarios.py` (`apply_target_shift`) |
| Отчёт Evidently + поиск дрифта | `src/drift.py` (`analyse_drift` → HTML в `reports/`) |
| Fairness по `sex` | `src/fairness.py` (fairlearn `MetricFrame`, DPD/DIR/EOD) |
| Экспорт F1 в Prometheus | `src/metrics_export.py` (`/metrics`, textfile, Pushgateway) |
| Алерты | `deploy/alert_rules.yml` + `deploy/prometheus.yml` + `deploy/alertmanager.yml` |

## Установка

```bash
git clone https://github.com/Max-st21/ml-retrain-process.git
cd ml-retrain-process
pip install -r requirements.txt
```

Первый запуск сам скачивает `credit-g` с OpenML в `data/credit_g.csv` (нужен интернет).
Папки `data/`, `artifacts/`, `reports/` в репозиторий не коммитятся — они создаются при прогоне.

Версии, на которых всё проверено: Python 3.12, `evidently 0.7.23`, `scikit-learn 1.9.1`,
`lightgbm 4.6.0`, `fairlearn 0.15.0`, `prometheus-client 0.20+`.

## Быстрый старт

```bash
python -m src.pipeline train                 # обучение + baseline-метрики
python -m src.pipeline run --retrain         # полный цикл: дрифт + fairness + отчёты
python -m src.pipeline run --textfile artifacts/dz_monitoring.prom   # + textfile для Prometheus
python -m src.pipeline serve --port 8000 --interval 60               # HTTP-экспортёр /metrics
```

Результаты прогона:

* `reports/drift_<scenario>.html` — интерактивные отчёты Evidently (по одному на сценарий);
* `reports/monitoring_summary.json` — машинночитаемая сводка (качество, дрифт, fairness);
* `artifacts/lgbm_credit_g.pkl`, `artifacts/schema.json` — модель и зафиксированная схема;
* `artifacts/baseline_metrics.json` — эталонные метрики для алертов.

## Данные и модель

* `credit-g`: 1000 строк, 20 признаков + восстановленный `sex`, бинарный таргет `class` (`good` / `bad`).
* Positive-класс — `bad` (дефолт заёмщика), поэтому F1/recall считаются по дефолтам.
* В OpenML-версии **нет** колонки `sex`, поэтому она восстанавливается из `personal_status`
  (`female div/dep/mar` → `female`, остальные → `male`) — см. `data.derive_sex`.
* `sex` **не подаётся в модель** (исключён из `schema.features`), но попадает в отчёт
  о дрифте (`schema.analysis_columns`) и в fairness-анализ.
* Данные делятся стратифицированно: 70% reference (обучение), 30% current (production-окно).

Гиперпараметры и логика обучения (`config.LGBM_PARAMS`, `CreditModel.fit`):

* LightGBM с early stopping на 20% стратифицированной валидации (максимум 600 деревьев;
  в прогоне выбрано 196 деревьев);
* порог классификации подбирается по F1 на валидации (класс `bad` — редкий, 0.5 даёт низкий recall);
  в прогоне выбран порог **0.30**, он сохраняется вместе с моделью и используется при скоринге;
* `F1(train) = 0.795`, `F1(valid) = 0.667` — разрыв небольшой, переобучения нет.


## Симуляция дрифта

Production-окно (30% данных) не меняется, но перед прогоном к нему применяются
сценарии из `src/scenarios.py`:

| Сценарий | Что делает | Зачем |
| --- | --- | --- |
| `clean` | без изменений | эталон качества (baseline) |
| `age_shift` | `age += 5` лет | ковариатный сдвиг одного числового признака |
| `class_shift` | бутстрэп-ресемплинг до доли `bad` = 0.60 | сдвиг распределения таргета (и априорных вероятностей) |
| `combined` | `class_shift` + `age += 5` | «production»-окно по умолчанию (`--live-scenario combined`) |

Размер окна при ресемплинге сохраняется (300 строк), меняется только соотношение классов.

## Результаты прогона (`python -m src.pipeline run --retrain`)

```
fit: train (in-sample)  F1=0.795  ROC-AUC=0.958  Precision=0.692  Recall=0.935
fit: valid (holdout)    F1=0.667  ROC-AUC=0.838  Precision=0.579  Recall=0.786
baseline (clean window) F1=0.565  ROC-AUC=0.750  Precision=0.496  Recall=0.656
```

| Сценарий | F1 | ROC-AUC | дрейфующих признаков | dataset drift | PSI (таргет) | DPD | DIR | EOD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clean` | 0.565 | 0.750 | 2/21 | нет | 0.000 | 0.091 | 0.802 | 0.091 |
| `age_shift` | 0.573 | 0.750 | 3/21 | нет | 0.000 | 0.059 | 0.861 | 0.066 |
| `class_shift` | 0.699 | 0.753 | 6/21 | нет (0.29 < 0.30) | 0.376 — да | 0.005 | 0.991 | 0.125 |
| `combined` | 0.713 | 0.745 | 7/21 | да (0.33) | 0.376 — да | 0.023 | 0.953 | 0.084 |

Дрейфующие признаки (`combined`): `age` (p-value 5.7e-11), `housing`, `employment`,
`personal_status`, `property_magnitude`, `checking_status`, `credit_history`.

### Как читать результат

* `age_shift` ловится точечно: p-value K-S для `age` падает до **1.1e-10**. Дрейфующих
  колонок 3 из 21 (`share = 0.14 < 0.30` → `dataset_drift = False`), причём `age` —
  единственное **новое** изменение: `credit_history` (p=0.033) и `savings_status` (p=0.021)
  дрейфуют ещё в `clean`-окне (`share = 0.10`) — это фон разбиения reference/current,
  а не эффект сдвига возраста. Точечный дрифт виден в
  `dz_column_drift_detected{column="age"} = 1` и в алерте `AgeFeatureDrifted`.
* `class_shift` сдвигает и таргет (`PSI = 0.376 >= 0.1`), и часть категориальных
  признаков (они коррелируют с классом): 6/21 = 0.29 — чуть ниже порога 0.30,
  поэтому `dataset_drift = False`, зато `target_drift = True`.
* В `combined` эффекты складываются: 7/21 = 0.33 → срабатывает флаг дрифта датасета.
* **Важная деталь:** при росте доли класса `bad` с 0.30 до 0.60 F1 *растёт* (0.565 → 0.713).
  Это не ошибка: при неизменных TPR/FPR precision = TPR·π / (TPR·π + FPR·(1−π)) растёт
  вместе с долей позитивов π. Поэтому «деградацию качества» в этом сценарии корректнее
  видеть по PSI/дрифту таргета, а F1-алерты в проекте — страховка
  (абсолютный минимум и падение относительно baseline).

## Отчёты Evidently

`src/drift.py` собирает отчёт из метрик (а не из «пресета целиком»), чтобы все числа
попадали и в JSON, и в Prometheus:

* `ValueDrift` для каждой колонки из `schema.analysis_columns` (признаки модели + `sex`)
  и отдельно для таргета `class`;
* `DriftedColumnsCount` — доля дрейфующих колонок.

Направление решения зависит от метода: для p-value тестов (K-S, Z-test, chi-square)
дрифт = `score < threshold`, для расстояний (PSI, Wasserstein) — `score >= threshold`.
Порог доли дрейфующих колонок — `config.DRIFT_SHARE_THRESHOLD = 0.30`.

Пример отчёта: `reports/drift_combined.html` (открывается в браузере).

## Fairness по `sex`

`src/fairness.py` использует `fairlearn.metrics.MetricFrame` и считает по группам
`count / selection_rate / f1 / precision / recall / accuracy / tpr / fpr`, а затем разрывы:

| Метрика | Формула / смысл |
| --- | --- |
| DPD (demographic parity difference) | `max(selection_rate) − min(selection_rate)` |
| DIR (disparate impact ratio) | `min(selection_rate) / max(selection_rate)`, правило 80% |
| EOD (equalized odds difference) | `max(|ΔTPR|, |ΔFPR|)` |
| EOpp (equal opportunity difference) | `|ΔTPR|` |

Прогон `clean` (окно без дрифта):

```
sex     count  selection_rate    f1  recall    tpr    fpr
female   96.0           0.458  0.571   0.667  0.667  0.349
male    204.0           0.368  0.561   0.649  0.649  0.259
```

DPD = 0.091, DIR = 0.802, EOD = 0.091 — формально в допуске (пороги 0.10 / 0.80 / 0.10),
но DIR на самой границе правила 80%: доля положительных решений для женщин выше
на ~25%. В сценарии `class_shift` EOD = 0.125 > 0.10 — алерт `FairnessEqualizedOddsViolation`
срабатывает:

```bash
python -m src.pipeline run --live-scenario class_shift --textfile artifacts/dz_monitoring.prom
```

## Метрики Prometheus

Публикуются в `src/metrics_export.py`, префикс `dz_`:

| Метрика | Тип | Смысл |
| --- | --- | --- |
| `dz_model_f1_score`, `dz_model_roc_auc`, `dz_model_precision`, `dz_model_recall`, `dz_model_accuracy` | gauge | качество в live-окне |
| `dz_baseline_f1_score` | gauge | F1 на чистом окне (эталон для алертов) |
| `dz_model_f1_by_group{sensitive,group}`, `dz_model_selection_rate_by_group{sensitive,group}` | gauge | качество по группам |
| `dz_data_drift_share`, `dz_data_drifted_columns`, `dz_dataset_drift_detected` | gauge | итоги дрифта |
| `dz_column_drift_score{column}`, `dz_column_drift_detected{column}` | gauge | дрифт по каждому признаку |
| `dz_target_drift_score`, `dz_target_drift_detected` | gauge | PSI и флаг дрифта таргета |
| `dz_fairness_demographic_parity_difference{sensitive}`, `dz_fairness_disparate_impact_ratio{sensitive}`, `dz_fairness_equalized_odds_difference{sensitive}`, `dz_fairness_equal_opportunity_difference{sensitive}`, `dz_fairness_f1_difference{sensitive}`, `dz_fairness_violation{sensitive,check}` | gauge | fairness-разрывы и флаги нарушений |
| `dz_scenario_f1_score{scenario}`, `dz_scenario_roc_auc{scenario}`, `dz_scenario_data_drift_share{scenario}`, `dz_scenario_dataset_drift_detected{scenario}`, `dz_scenario_fairness_dpd{scenario,sensitive}`, `dz_scenario_fairness_dir{scenario,sensitive}` | gauge | сравнение сценариев дрифта |
| `dz_monitoring_last_run_timestamp_seconds`, `dz_monitoring_runs_total` | gauge / counter | здоровье пайплайна |

Три способа доставки:

1. `python -m src.pipeline serve --port 8000` — HTTP-экспортёр `/metrics` (Prometheus скрейпит его);
2. `--textfile artifacts/dz_monitoring.prom` — textfile-коллектор node_exporter;
3. `--push-gateway http://localhost:9091` — Pushgateway для cron/batch-запусков.

## Алерты

`deploy/alert_rules.yml` (4 группы), пороги зеркалированы в `config.ALERT_*`:

| Алерт | Условие | Severity | Срабатывает в демо |
| --- | --- | --- | --- |
| `ModelF1BelowThreshold` | `dz_model_f1_score < 0.50` | critical | нет (live F1 = 0.713; порог — страховка) |
| `ModelF1Degradation` | падение F1 > 0.05 и > 10% от baseline | warning | нет (F1 растёт, см. раздел выше) |
| `ModelRecallDrop` | `dz_model_recall < 0.50` | warning | нет (recall = 0.65) |
| `DataDriftDetected` | `dz_dataset_drift_detected == 1` | warning | **да** (`combined`) |
| `HighDataDriftShare` | `dz_data_drift_share > 0.30` | warning | **да** (`combined`, 0.33) |
| `AgeFeatureDrifted` | `dz_column_drift_detected{column="age"} == 1` | info | **да** (`age_shift`, `combined`) |
| `TargetDriftDetected` | `dz_target_drift_detected == 1` | critical | **да** (`class_shift`, `combined`) |
| `FairnessDemographicParityViolation` | `DPD > 0.10` | warning | нет (максимум 0.091) |
| `FairnessDisparateImpactViolation` | `DIR < 0.80` | warning | нет (минимум 0.802) |
| `FairnessEqualizedOddsViolation` | `EOD > 0.10` | warning | **да** при `--live-scenario class_shift` (0.125) |
| `MonitoringStale` | метрики не обновлялись > 5 мин | warning | при остановленном пайплайне |
| `MonitoringExporterDown` | `up{job="dz_monitoring"} == 0` | critical | при остановленном экспортёре |

`deploy/alertmanager.yml` — заглушка-receiver (`noop`, без внешних уведомлений) и
`inhibit_rules`: при `MonitoringExporterDown` подавляются вторичные алерты по качеству.

### Запуск стека

```bash
python -m src.pipeline serve --port 8000 --interval 30   # 1) экспортёр на хосте
docker compose -f deploy/docker-compose.yml up -d        # 2) Prometheus + Alertmanager + Pushgateway
```

* Prometheus: http://localhost:9090 — графики `dz_*`, вкладка **Alerts** с активными алертами;
* Alertmanager: http://localhost:9093 — сработавшие уведомления;
* проверка правил: `promtool check rules deploy/alert_rules.yml`.

## Тесты

```bash
python -m pytest -q
```

37 тестов, ~11 секунд: схема и кастинг признаков, сценарии дрифта, парсинг результата
Evidently (оба направления решений — p-value и PSI), fairness-разрывы на
детерминированном примере, публикация метрик и textfile, форматирование сводки и CLI.
Тесты не ходят в сеть и не обучают модель (фикстуры — `tests/conftest.py`).

## Структура проекта

```
src/
  config.py          пути, гиперпараметры, пороги дрифта и алертов
  data.py            загрузка credit-g, derive_sex, Schema, кастинг, сплит
  scenarios.py       симуляция дрифта (age_shift, class_shift, combined)
  model.py           LightGBM: обучение с early stopping, порог, логирование, pickle
  drift.py           Evidently: DataDefinition, ValueDrift + DriftedColumnsCount, HTML
  fairness.py        fairlearn MetricFrame: метрики по группам, DPD/DIR/EOD/EOpp
  metrics_export.py  Prometheus: gauges, /metrics, textfile, Pushgateway
  contracts.py       датаклассы DriftSummary / FairnessReport / MonitorSummary
  pipeline.py        CLI: train / run / serve
deploy/
  prometheus.yml     скрейп экспортёра (host.docker.internal:8000) + правила
  alert_rules.yml    4 группы: quality, drift, fairness, health
  alertmanager.yml   noop-receiver + inhibit_rules
  docker-compose.yml Prometheus 2.55.1 + Alertmanager 0.27.0 + Pushgateway 1.9.0
tests/
  conftest.py        синтетические данные, сводки, fairness-отчёт
  test_monitoring.py 37 тестов
```

## Ограничения и допущения

* `sex` в OpenML-версии `credit-g` отсутствует — восстановлен из `personal_status`.
  Это прокси-атрибут: `female div/dep/mar` → `female`, остальные три уровня → `male`.
* Дрифт симулируется на одном и том же current-окне (300 строк), поэтому метрики
  сценариев зависимы: `combined` — это тот же набор строк, что и `class_shift`,
  плюс сдвиг возраста.
* Fairness-разрывы считаются на 300 объектах, где в группе `female` ~96 строк:
  доверительные интервалы широкие, значения DPD/EOD «дышат» на уровне ±0.03.
* Evidently 0.7.x решает о дрифте по-разному для p-value и расстояний — логика
  инкапсулирована в `drift._is_drifted` и покрыта тестами.
* Алерты в `deploy/` не отправляют уведомлений наружу (receiver `noop`) — это
  учебный стенд; для реальных уведомлений достаточно заменить receiver в
  `alertmanager.yml` на slack/webhook/email.
