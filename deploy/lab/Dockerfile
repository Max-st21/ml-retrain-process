# Лаборатория этапов 1-2: Apache Airflow + PyCaret в одном образе.
#
# Базовый образ содержит Airflow 2.10.5 и Python 3.11 — версия Python важна:
# PyCaret 3.3.2 официально поддерживает 3.9-3.11, а на 3.12 у него нет
# колёс под matplotlib<3.8, которые он требует.
#
# Сборка (из корня репозитория):
#   docker compose -f deploy/lab/docker-compose.yml build

FROM apache/airflow:2.10.5-python3.11

# LightGBM (и sklearn-часть PyCaret) грузят libgomp — в slim-образе её нет.
# Ставим системный пакет от root, дальше снова работаем от пользователя airflow.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow

# Код проекта не устанавливается как пакет (иначе pip подтянет flask>=3 и
# сломает веб-сервер Airflow) — он монтируется в /opt/dz и попадает в sys.path
# через PYTHONPATH, который задан в docker-compose.yml.
COPY deploy/lab/requirements-lab.txt /tmp/requirements-lab.txt

# Установка + проверка одним слоем: падает сборка, а не демо.
RUN pip install --no-cache-dir -r /tmp/requirements-lab.txt \
    && python -c "import pycaret, mlflow, evidently, fairlearn, lightgbm; print('pycaret', pycaret.__version__)"
