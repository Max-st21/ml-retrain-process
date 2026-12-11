# Автоматическое переобучение ML-модели по data drift: Airflow → PyCaret → MLflow → Flask A/B

Сквозной **production-процесс** для модели кредитного скоринга (`credit-g`, LightGBM):
ночная проверка data drift (**Evidently**: K-S, chi-square, PSI), автоматический запуск
переобучения при превышении порога, отбор лучшей модели через **PyCaret** (AutoML) с
логированием всех экспериментов в **MLflow**, регистрация версии в **Model Registry**
(Staging → Production) и проверка качества на реальном трафике через **Flask A/B-роутер**
со статистическим анализом (хи-квадрат, z-тест, t-тест) и метриками для
**Prometheus**/**Alertmanager**.

```
   Airflow DAG `dz_credit_g_retraining`        (ежедневно 03:00 или по требованию)
   ┌────────────────────────────────────────────────────────────────────────────────┐
   │ monitor ──> check_drift ──> should_retrain ─┬──> retrain ──> verify            │
   │ (Evidently)  (PSI/KS > порога)              └──> skip      (smoke-тест Staging) │
   └──────────────────────────────────────┬─────────────────────────────────────────┘
                                          v  drift > threshold
         PyCaret AutoML: setup(log_experiment=True) → compare_models → tune_model
                                          v
              quality gate: F1 ≥ 0.60, ROC-AUC ≥ 0.75, ΔF1 ≤ 0.02 к baseline
                                          v
          MLflow run (params, CV-лидерборд, holdout, confusion matrix, lift) → Registry
                                          v                                    Staging
          Flask A/B-роутер: A = Production, B = Staging, доля трафика `split_pct`
                                          v
          `logs/ab_requests.jsonl` ──> ab-analyze (chi2 / z-test / t-test) ──> promote
                                                                         Production
```

Базовый слой (сам мониторинг дрифта, Evidently-отчёты, fairness по `sex`, экспорт в
Prometheus, правила алертов) сохранён полностью — именно его вердикт служит гейтом для
переобучения:

```
данные → LightGBM → скоринг reference/current → Evidently (дрифт) ┐
                                                fairness (sex)  ├→ Prometheus → алерты
                                                F1 / ROC-AUC    ┘
```

## Цель задания

Научиться строить полный production-процесс автоматического переобучения ML-модели при
обнаружении data drift, автоматического выбора лучшей модели с помощью PyCaret (AutoML),
регистрации её в MLflow Registry и проверки её качества на реальных данных через A/B-тест
с Flask-роутером. Текущий код и содержание репозитория сохранены — задание выполнено как
дополнение к ним, по этапам.

## Этапы работы: что и где сделано

| Этап | Что реализовано | Где в проекте |
| --- | --- | --- |
| **1. Мониторинг data drift и запуск retraining** | Airflow DAG `dz_credit_g_retraining`: `monitor` (Evidently: K-S для числовых, chi-square для категориальных, PSI для таргета) → `check_drift` (вердикт в `reports/drift_trigger.json` + XCom) → `BranchPythonOperator` `should_retrain` → `retrain` или `skip`. Расписание `DZ_DAG_SCHEDULE` (`0 3 * * *`, ≥ 1 раза в сутки), запуск по требованию — `Trigger DAG` в UI или `python -m dags.retrain_dag --force` | `dags/retrain_dag.py`, `src/retraining.py` (`run_drift_check`, `evaluate_drift_trigger`), `src/drift.py` |
| **2. AutoML с PyCaret** | `setup(log_experiment=True)` → `compare_models` по `AUTOML_PYCARET_CANDIDATES` (lightgbm, xgboost, rf, et, lr, dt; `fold=5`) → `tune_model` (`n_iter=10`) → `finalize_model`. Лучшая модель сохраняется вместе с препроцессором и подобранным порогом; таблица лидеров и гиперпараметры попадают в отчёт и MLflow. При отсутствии PyCaret автоматически работает sklearn-фолбэк (5-fold CV) | `src/automl.py` (`_search_pycaret`, `_search_sklearn`), `src/retraining.py` |
| **3. Регистрация модели в MLflow** | MLflow run: параметры AutoML, CV- и holdout-метрики, confusion matrix, lift-кривая, `feature_importance`, артефакт модели (`serving_meta.json`). `register_model()` создаёт версию `dz_credit_g` в стадии **Staging** (+ алиас `staging`), `promote()` переводит в **Production** и архивирует предыдущую (+ алиас `production`) | `src/tracking.py`, `src/registry.py` |
| **4. A/B-тест через Flask** | Детерминированное бакетирование `sha256(f"{user_id}:{salt}")[:8] % 100 < split_pct` (один пользователь всегда в одном варианте); эндпоинты `/predict`, `/stats`, `/model-info`, `/health`; журнал `logs/ab_requests.jsonl` хранит версию модели, фичи, `proba_bad`, `y_pred`, факт конверсии и `fallback`; доля трафика задаётся `DZ_AB_SPLIT_PCT` (20/30/50/70/80), стадии — `DZ_AB_CONTROL_STAGE`/`DZ_AB_TREATMENT_STAGE` | `src/ab_test.py` (`ABRouter`, `create_app`) |
| **5. Сбор метрик и анализ** | `ab-analyze`: conversion rate, revenue и revenue-per-user, bad rate; хи-квадрат (категориальные метрики), z-тест пропорций (односторонний), t-тест Уэлча (выручка), значимость `p < DZ_AB_ALPHA`; вердикт `promote` / `keep` / `insufficient_data` → `reports/ab_report.json`; ML-метрики (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) — в `reports/retrain_report.json`, MLflow и Prometheus `dz_*` | `src/ab_analysis.py`, `src/tracking.py`, `src/metrics_export.py` |

## Чек-лист самопроверки

| Пункт чек-листа | Статус | Чем подтверждается |
| --- | --- | --- |
| DAG-сенсор корректно отслеживает drift и только при `drift > threshold` инициирует retraining | ✅ | `evaluate_drift_trigger`: `share > DZ_DRIFT_GATE_SHARE` (0.30) \|\| `dataset_drift` \|\| `target_drift` (`DZ_DRIFT_TRIGGER_ON_TARGET`); иначе `status = "skipped_no_drift"` и модели не трогаются (`src/retraining.py`) |
| PyCaret-автоматизация полностью без ручных шагов (`setup → compare_models → save_model`) | ✅ | `src/automl.py`: `setup(log_experiment=True)`, `compare_models`, `tune_model`, `finalize_model`; отсутствующие библиотеки отфильтровываются, при отсутствии PyCaret — `DZ_AUTOML_BACKEND=sklearn` |
| Все эксперименты и параметры корректно логируются в MLflow | ✅ | `src/tracking.py`: params (бэкенд, кандидаты, фолды, тюнинг), CV-лидерборд, holdout- и baseline-метрики, графики, артефакт; PyCaret при `log_experiment=True` дополнительно пишет прогон каждого кандидата |
| Новая модель попадает в Registry со всеми метриками и стадиями | ✅ | `registry.register_model()` → **Staging** + алиас `staging`; `registry.promote()` → **Production** + алиас `production`, предыдущая версия → `Archived`; метрики остаются в run, привязанном к версии |
| Flask-роутер делит трафик правильно и логирует все заявки с указанием версии модели | ✅ | `assign_variant`/`bucket_of` (детерминированно, покрыто тестами на границах 0/100%), JSONL с `variant`, `model_version`, `proba_bad`, `y_pred`, `converted`, `fallback` |
| Все метрики сверяются в едином log/report, есть business-контроль (accuracy, recall) | ✅ | `reports/retrain_report.json` (accuracy/precision/recall/F1/ROC-AUC + confusion matrix + причины отказа гейта), `reports/ab_report.json` (conversion/revenue/chi2/z/t), единый `logs/ab_requests.jsonl`, Prometheus `dz_*` + алерты |
| Code versioning, оформление конфигов задано (лучше — через `.env`, отдельные параметры) | ✅ | git + Poetry (`pyproject.toml`, `poetry.lock`); все параметры контура — в `.env` (шаблон `.env.example`, чтение в `src/config.py` через `python-dotenv`) |

## Что реализовано (карта кода)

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
| Airflow DAG: drift → retrain | `dags/retrain_dag.py` (гейт по дрифту, ветвление, ретраи) |
| AutoML + логирование в MLflow | `src/automl.py` (PyCaret / sklearn-фолбэк), `src/tracking.py` |
| Model Registry: Staging → Production | `src/registry.py` (стадии + алиасы MLflow 3.x, промоушен) |
| A/B-роутер Production vs Staging | `src/ab_test.py` (Flask: `/predict`, `/stats`, `/model-info`) |
| Статистика A/B-теста | `src/ab_analysis.py` (хи-квадрат, z-тест, t-тест выручки) |
| Отчёт о переобучении | `reports/retrain_report.json`, `reports/ab_report.json` |

## Установка

Окружение собирается через **Poetry**: зависимости и их версии зафиксированы в
`pyproject.toml` и `poetry.lock`.

```bash
git clone https://github.com/Max-st21/ml-retrain-process.git
cd ml-retrain-process
poetry install --with dev     # dev-группа: pytest + ruff; .venv создаётся в проекте
poetry run pytest -q          # 60 тестов
```

Пакет ставится в editable-режиме, поэтому кроме `poetry run python -m src.pipeline`
доступны консольные команды:

```bash
poetry run dz-monitoring --help      # CLI: train/run/drift-check/retrain/ab-*
poetry run dz-retrain-dag --force    # прогон тасков DAG без Airflow
```

Альтернатива без Poetry (используется `requirements.txt`):

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Опциональные `pycaret` (AutoML-бэкенд) и `apache-airflow` (оркестрация) намеренно
не входят в lock-файл — они конфликтуют с ядром и ставятся отдельно:
`poetry add --group automl pycaret`, `poetry add --group orchestration apache-airflow==2.9.3`.

В `pyproject.toml` объявлен источник с `priority = "primary"` — зеркало PyPI
(`https://pypi.tuna.tsinghua.edu.cn/simple`), потому что прямой `pypi.org` в текущей
сети недоступен. Если у вас `pypi.org` работает — удалите блок `[[tool.poetry.source]]`
и выполните `poetry lock --no-update` (или просто `poetry lock`).

Первый запуск сам скачивает `credit-g` с OpenML в `data/credit_g.csv` (нужен интернет).
Папки `data/`, `artifacts/`, `reports/` в репозиторий не коммитятся — они создаются при прогоне.

Версии, на которых всё проверено (Python 3.12.2, `poetry.lock`): `scikit-learn 1.10.0`,
`lightgbm 4.7.0`, `pandas 2.3.3`, `numpy 1.26.4`, `mlflow 3.18.1`, `evidently 0.7.23`,
`fairlearn 0.15.0`, `prometheus-client 0.26.0`, `scipy 1.17.1`, `flask 3.1.3`,
`pytest 9.2.0`, `ruff 0.17.6`.

## Быстрый старт: полный контур

```bash
cp .env.example .env                              # 1) параметры контура (опционально, есть дефолты)
poetry run python -m src.pipeline train           # 2) базовая модель (A) + baseline-метрики
poetry run python -m src.pipeline drift-check     # 3) drift-гейт -> reports/drift_trigger.json
poetry run python -m src.pipeline retrain --force # 4) AutoML -> quality gate -> Staging в Registry
poetry run python -m src.pipeline ab-serve --port 8080   # 5) Flask-роутер (отдельный терминал)
poetry run python -m src.pipeline ab-simulate --n 800    # 6) трафик в журнал (или реальные запросы)
poetry run python -m src.pipeline ab-analyze --promote   # 7) статистика -> reports/ab_report.json
poetry run python -m dags.retrain_dag --force            # либо весь DAG без Airflow
```

## Быстрый старт: мониторинг (базовый контур)

```bash
python -m src.pipeline train                 # обучение + baseline-метрики
python -m src.pipeline run --retrain         # полный цикл: дрифт + fairness + отчёты
python -m src.pipeline run --textfile artifacts/dz_monitoring.prom   # + textfile для Prometheus
python -m src.pipeline serve --port 8000 --interval 60               # HTTP-экспортёр /metrics
```

Production-контур (переобучение по дрифту, Model Registry, A/B):

```bash
python -m src.pipeline drift-check                                # drift-гейт -> reports/drift_trigger.json
python -m src.pipeline retrain --force                            # гейт -> AutoML -> quality gate -> Staging
python -m src.pipeline ab-simulate --n 800                        # синтетический трафик в журнал A/B
python -m src.pipeline ab-analyze                                 # статистика -> reports/ab_report.json
python -m src.pipeline ab-serve --port 8080                       # A/B-роутер Production vs Staging
python -m dags.retrain_dag --force                                # DAG без Airflow (локальный прогон тасков)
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

## Production-контур: drift → retrain → A/B

```
drift-check ──> drift_trigger.json ──┐
                                     ├─(triggered?)─> AutoML ──> quality gate ──> MLflow
Airflow DAG (расписание / --force) ──┘                    │                        │
                                                          └─(провал)─> skip      Staging
                                                                                 │ A/B 20%
                                                            Production <── ab-analyze
```

Модули: `src/retraining.py` (оркестрация и гейты), `src/automl.py` (поиск модели),
`src/tracking.py` (MLflow-логирование), `src/registry.py` (Model Registry и serving),
`src/ab_test.py` (роутер), `src/ab_analysis.py` (статистика), `dags/retrain_dag.py` (DAG).

### 1. Гейт по дрифту

`retraining.run_drift_check()` прогоняет Evidently на production-окне
(`config.LIVE_SCENARIO`) и пишет вердикт в `reports/drift_trigger.json`
(`config.DRIFT_TRIGGER_PATH`) — это же содержимое Airflow передаёт через XCom.

Переобучение запускается, если сработал хотя бы один критерий
(`retraining.evaluate_drift_trigger`):

| Критерий | Порог | Переменная |
| --- | --- | --- |
| доля дрейфующих признаков | `> DZ_DRIFT_GATE_SHARE` (0.30) | `config.DRIFT_GATE_SHARE` |
| дрифт датасета (Evidently) | `dataset_drift == True` | — |
| дрифт таргета (PSI) | `target_drift == True` | `DZ_DRIFT_TRIGGER_ON_TARGET` |

Без вердикта (`reports/drift_trigger.json` отсутствует) гейт считается закрытым —
пайплайн отвечает `status = "skipped_no_drift"` и модели не трогает.

### 2. AutoML

`automl.search()` перебирает кандидатов и возвращает `AutoMLResult`
(лучшая модель, метрики на holdout, таблица лидеров, время поиска):

* `DZ_AUTOML_BACKEND=pycaret` — `compare_models` по `AUTOML_PYCARET_CANDIDATES`
  (lightgbm, xgboost, rf, et, lr, dt) с `fold=AUTOML_FOLD`, затем `tune_model`
  (`AUTOML_TUNE_ITER`); отсутствующие библиотеки отфильтровываются;
* `DZ_AUTOML_BACKEND=sklearn` (или pycaret не установлен) — 5-fold CV по
  `AUTOML_SKLEARN_CANDIDATES`, победитель дообучается на всём окне;
* метрика отбора — `DZ_AUTOML_METRIC` (`F1` по умолчанию, класс `bad` — positive).

### 3. Quality gate

`retraining.evaluate_quality_gate(candidate_metrics, baseline_metrics)` — модель
регистрируется только если она проходит оба условия:

* `F1 >= DZ_MODEL_GATE_MIN_F1` (0.60) и `ROC-AUC >= DZ_MODEL_GATE_MIN_ROC_AUC` (0.75);
* просадка F1 к baseline-метрикам модели A (`artifacts/baseline_metrics.json`) не больше
  `DZ_MODEL_GATE_MAX_F1_DROP` (0.02).

Провал гейта не ломает DAG: таск завершается отчётом `status = "rejected_quality_gate"`,
в `reports/retrain_report.json` сохраняются причины отказа и метрики кандидата.

### 4. MLflow и Model Registry

* по умолчанию трекинг — локальный sqlite `artifacts/mlflow.db`
  (`MLFLOW_TRACKING_URI`, эксперимент `MLFLOW_EXPERIMENT`), сервер не нужен;
* в run логируются параметры AutoML, метрики (CV, holdout, baseline), матрица
  ошибок, lift-кривая, `feature_importance` и артефакт модели (`serving_meta.json`
  с порогом, списком признаков и версией);
* `registry.register_model()` создаёт версию `MLFLOW_REGISTERED_MODEL` в стадии
  **Staging** и дублирует её алиасом `staging` (нужно для MLflow 3.x, где legacy
  stages объявлены устаревшими);
* `registry.promote(version, STAGE_PRODUCTION)` переводит версию в **Production**,
  архивную предыдущую и переключает алиас `production` — одна операция, обратимая
  указанием конкретной версии;
* `registry.load_serving_model(stage)` собирает `ServingModel` (модель + препроцессор
  + порог) прямо из Registry, поэтому роутер не зависит от локальных pickle-файлов.

### 5. Airflow DAG

`dags/retrain_dag.py` — DAG `dz_credit_g_retraining` (расписание `DZ_DAG_SCHEDULE`,
по умолчанию `0 3 * * *`, `catchup=false`, 2 ретрая по 5 минут):

| Таск | Что делает |
| --- | --- |
| `monitor` | Evidently-прогон production-окна, метрики и сводка |
| `check_drift` | вердикт гейта → `reports/drift_trigger.json` (+ XCom) |
| `should_retrain` | `BranchPythonOperator`: `retrain` или `skip` |
| `retrain` | AutoML → quality gate → регистрация в Staging |
| `verify` | smoke-проверка Staging-модели (`predict_proba` на пробе) |
| `skip` | фиксирует в логе, что переобучение не требуется |

Если Airflow не установлен, модуль остаётся импортируемым (`dag = None`), а
`python -m dags.retrain_dag --force` прогоняет таски последовательно в одном
процессе — это же используется в тестах.

#### Запуск DAG в контейнере (Airflow + PyCaret)

Airflow официально не поддерживается на Windows, а PyCaret 3.3.2 требует
`pandas<2.2` / `scipy<=1.11.4` / `matplotlib<3.8` (в основном venv `pandas 2.3`),
поэтому лаборатория этапов 1-2 собрана отдельным образом:

```powershell
docker compose -f deploy/lab/docker-compose.yml build    # один раз: Airflow 2.10.5 + PyCaret 3.3.2 (Python 3.11)
docker compose -f deploy/lab/docker-compose.yml up -d    # UI: http://localhost:8081
docker compose -f deploy/lab/docker-compose.yml logs -f airflow   # пароль admin
```

Репозиторий монтируется в `/opt/dz` и попадает в `sys.path` через `PYTHONPATH`
(пакетом проект не ставится, чтобы не тянуть `flask>=3` в Airflow),
`MLFLOW_TRACKING_URI=http://host.docker.internal:5000` смотрит в `mlflow server`
на хосте, а `DZ_AUTOML_BACKEND=pycaret` включает PyCaret-ветку в таске `retrain`.
Состав образа — `deploy/lab/requirements-lab.txt`, пошаговый сценарий показа — `DEMO.md`.

### 6. A/B-роутер

```bash
python -m src.pipeline ab-serve --port 8080        # Flask: Production vs Staging
```

Если модели обучались PyCaret'ом (контейнер `deploy/lab`), роутер поднимается там же —
пайплайн PyCaret требует `pycaret` при распаковке:

```powershell
docker compose -f deploy/lab/docker-compose.yml up -d abserve   # http://localhost:8090
```

| Эндпоинт | Назначение |
| --- | --- |
| `GET /health` | живость + какие модели загружены |
| `GET /model-info` | версии/стадии control и treatment, доля трафика |
| `POST /predict` | `{"user_id": "...", <признаки>}` → `{variant, proba_bad, y_pred, model_version}` |
| `GET /stats` | сводка по журналу запросов |
| `POST /admin/split` | `{"split_pct": 50}` — меняет долю treatment на лету (без рестарта) |

Распределение трафика детерминированное: `sha256(f"{user_id}:{DZ_AB_SALT}")[:8] % 100`
сравнивается с `DZ_AB_SPLIT_PCT` — один и тот же пользователь всегда попадает в один
и тот же вариант, а смена соли перезапускает эксперимент. Если Staging-версии нет
(или её не удалось загрузить), запрос обслуживается control-моделью, а в журнал
пишется `fallback: true` — деградации доступности нет.

Каждый запрос дописывается в JSONL `logs/ab_requests.jsonl` (`config.AB_REQUEST_LOG`): время, `user_id`,
вариант, входные фичи (`features`), вероятность, предсказание, порог, версия модели, `latency_ms`,
факт fallback и (если известен) факт конверсии. Приложение — фабрика `create_app(router=...)`,
поэтому в тестах роутер собирается на заглушках без MLflow.

### 7. Статистика эксперимента

```bash
python scripts/ab_traffic.py --n 1200              # реальные запросы к ab-serve (версии из Registry)
python -m src.pipeline ab-simulate --n 800         # синтетический трафик (для демо)
python -m src.pipeline ab-analyze                  # -> reports/ab_report.json
```

`scripts/ab_traffic.py` шлёт настоящие HTTP-запросы в `/predict` по данным credit-g
(`--mode fixed` — ставки конверсии, `--mode truth` — фактическая метка датасета).
На таком журнале `ab-analyze --promote` может реально перевести версию в Production,
потому что записи ссылаются на настоящие версии Model Registry.

`ab_analysis.analyse()` сравнивает варианты по конверсии (основная метрика) и выручке:

| Тест | Что проверяет |
| --- | --- |
| хи-квадрат | независимость конверсии от варианта (`scipy.stats.chi2_contingency`) |
| z-тест пропорций | односторонний тест на рост конверсии в treatment |
| t-тест Уэлча | разница средней выручки на пользователя (`AB_CONVERSION_VALUE`) |

Решение принимается по порядку: `insufficient_data` (в любом варианте меньше
`DZ_AB_MIN_SAMPLES` запросов) → `keep` (p ≥ `DZ_AB_ALPHA`) → `keep` (относительный
прирост меньше `DZ_AB_MIN_UPLIFT_REL`) → `promote`. `promote_winner(report)` переводит
Staging-версию в Production через `registry.promote`, то есть финальный шаг
замыкает контур: дрифт → переобучение → регистрация → онлайн-эксперимент → промоушен.
Промоушен срабатывает только для версий Model Registry: синтетический журнал
(`ab-simulate`) помечает запросы версией `simulated`, и `ab-analyze --promote`
возвращает `promoted: false`, не трогая реестр.

### 8. Конфигурация

Все параметры контура вынесены в переменные окружения и читаются в `src/config.py`,
шаблон — `.env.example` (копируется в `.env`, `python-dotenv` подхватывает автоматически):

* `DZ_LIVE_SCENARIO`, `DZ_DRIFT_GATE_SHARE`, `DZ_DRIFT_TRIGGER_ON_TARGET` — гейт;
* `DZ_AUTOML_*` — бэкенд, метрика, число фолдов и итераций тюнинга;
* `DZ_MODEL_GATE_*` — минимальные F1/ROC-AUC и допустимая просадка;
* `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT`, `MLFLOW_REGISTERED_MODEL` — трекинг;
* `DZ_AB_SPLIT_PCT`, `DZ_AB_SALT`, `DZ_AB_HOST`, `DZ_AB_PORT`, `DZ_AB_*_STAGE` — роутер;
* `DZ_AB_ALPHA`, `DZ_AB_MIN_SAMPLES`, `DZ_AB_MIN_UPLIFT_REL`, `DZ_AB_CONVERSION_VALUE` — статистика;
* `DZ_DAG_*` — id, расписание, catchup, ретраи и владелец DAG.

## Тесты

```bash
python -m pytest -q
```

60 тестов, ~15 секунд: схема и кастинг признаков, сценарии дрифта, парсинг результата
Evidently (оба направления решений — p-value и PSI), fairness-разрывы на
детерминированном примере, публикация метрик и textfile, форматирование сводки и CLI.
Отдельный файл `tests/test_mlops.py` (23 теста) покрывает production-контур:

* детерминированность бакетов A/B (`bucket_of`, `assign_variant`, границы 0/100%);
* роутер: скоринг и запись JSONL, fallback на control при недоступном Staging,
  ошибка при полном отсутствии моделей, Flask-эндпоинты `/health`, `/predict`, `/stats`;
* статистика: `promote` на явном выигрыше, `keep` без разницы, `insufficient_data`
  на малой выборке, пустой журнал, сохранение отчёта, пропуск промоушена для
  синтетической версии `simulated`;
* гейты: drift-триггер по доле дрейфующих колонок и по чистому окну, quality gate
  (слабый кандидат, допустимая просадка, отказ при падении F1);
* оркестрация: `skipped_no_drift` без вердикта гейта, ошибка на неизвестном
  train-окне, импортируемость DAG без Airflow.

Тесты не ходят в сеть, не обучают модель и не обращаются к MLflow
(фикстуры — `tests/conftest.py`, реестр подменяется заглушкой `ServingModel`).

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
  pipeline.py        CLI: train / run / serve / drift-check / retrain / ab-*
  automl.py          AutoML: PyCaret compare_models или sklearn-фолбэк
  tracking.py        MLflow: run, параметры, метрики, графики, артефакт модели
  registry.py        Model Registry: register / promote / load_serving_model
  retraining.py      оркестрация: drift-гейт -> AutoML -> quality gate -> Staging
  ab_test.py         A/B-роутер: бакетирование, журнал JSONL, Flask-приложение
  ab_analysis.py     статистика эксперимента: chi2 / z-test / t-test, промоушен
dags/
  retrain_dag.py     Airflow DAG drift -> retrain (+ локальный прогон без Airflow)
deploy/
  prometheus.yml     скрейп экспортёра (host.docker.internal:8000) + правила
  alert_rules.yml    4 группы: quality, drift, fairness, health
  alertmanager.yml   noop-receiver + inhibit_rules
  docker-compose.yml Prometheus 2.55.1 + Alertmanager 0.27.0 + Pushgateway 1.9.0
tests/
  conftest.py        синтетические данные, сводки, fairness-отчёт
  test_monitoring.py 37 тестов мониторинга
  test_mlops.py      23 теста контура переобучения и A/B
.env.example         шаблон переменных окружения контура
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
* Доля трафика A/B читается из `DZ_AB_SPLIT_PCT` при старте сервиса: чтобы перейти с
  20/80 на 50/50, измените переменную и перезапустите `ab-serve` (из кода то же
  делается через `ABRouter(split_pct=...)`). Смена соли `DZ_AB_SALT` открывает новый
  эксперимент — записи старого журнала к нему не относятся, поэтому на эксперимент
  удобно указывать отдельный `--log`.
* `user engagement` не выделен в отдельную метрику отчёта: журнал хранит `user_id` и
  `timestamp`, поэтому повторные/активные запросы считаются из JSONL напрямую, а
  `DZ_AB_ENGAGEMENT_VALUE` зарезервирован для денежной оценки вовлечённости.
* `pycaret` и `apache-airflow` не входят в `poetry.lock` (конфликт зависимостей ядра):
  по умолчанию AutoML идёт через sklearn-фолбэк, а DAG остаётся импортируемым
  (`dag = None`). После `poetry add --group automl pycaret` включается путь
  `setup(log_experiment=False) → compare_models → tune_model → finalize_model`;
  встроенный логгер PyCaret выключен намеренно: PyCaret 3.3.2 дергает приватный
  `mlflow._active_run_stack.copy()`, а в MLflow 3.x это `ThreadLocalVariable` —
  `setup()` падает с `AttributeError`. Вместо него кандидаты пишет
  `automl._log_candidates()` вложенными run'ами `candidate-<model>`; если
  PyCaret падает, `automl.search()` мягко откатывается на sklearn
  (`fallback_on_error=True`).
* Quality gate сравнивает кандидата с baseline-метриками модели A
  (`artifacts/baseline_metrics.json`, создаётся `train`), а не с метриками версии из
  Registry, поэтому гейт работает и до появления Production-версии. Если baseline-файла
  нет, проверка просадки считается пройденной («baseline-метрики недоступны»), а
  абсолютные пороги F1/ROC-AUC действуют всегда.
