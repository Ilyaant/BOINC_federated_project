# Федеративное обучение текстур через BOINC

FastAPI управляет экспериментами. Отдельный координатор распределяет задания,
принимает обновления FastViT-T8 и сохраняет историю. На узле работает конечная
команда `python -m worker --task /app/task.json`, без Flower RPC и без паролей
БД или S3. Локальный и распределённый режимы используют один контракт файлов.

## Первый запуск (Linux, Python 3.12)

Запускайте команды из `BOINC_federated_project`. В уже подготовленной `.venv`
можно сразу выполнить `.venv/bin/python -m app.demo`. Для новой машины:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -e '.[server,test]'
python -m app.demo
python -m pytest -q
```

Демо без сети: две текстуры, 14 изображений, 2 логических клиента, 2 раунда,
1 эпоха, 224×224, CPU, случайная инициализация, TTA выключена, окно SWA 2.
Это реальное обучение, не проверка качества на микрофотографиях. БД и веса
сохраняются в `.runtime/demo/`, метрики каждого раунда выводятся в JSON.
Данные демо изолированы от рабочей БД. Обычный pytest не требует BOINC или MinIO.

Чтобы посмотреть **уже завершённое демо** через API без нового обучения:

```bash
DATABASE_LOCAL_PATH=.runtime/demo/demo.db STORAGE_ROOT=.runtime/demo/objects \
  .venv/bin/uvicorn app.api:create_app --factory --host 127.0.0.1 --no-proxy-headers
```

Откройте [историю первого эксперимента](http://127.0.0.1:8000/experiments/1/history)
или [список чекпоинтов](http://127.0.0.1:8000/experiments/1/checkpoints).
Эти ссылки для локального режима без `API_TOKEN`. Перед запуском отдельного
сервиса остановите просмотр демо на том же порту.

## Локальный сервис

```bash
source .venv/bin/activate
python -m app.cli init
uvicorn app.api:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

Во втором терминале: `.venv/bin/python -m app.cli run`. В третьем используйте
[пример с curl](docs/api.md) от загрузки ZIP до скачивания итогового checkpoint.
Без настроек используются `.runtime/control.db` и `.runtime/objects`.
Через `CONFIG` можно выбрать другой YAML. Меняйте конфигурацию конкретного
эксперимента через API; существующий раунд сохраняет неизменный snapshot.

## Ваши данные

`dataset2_exp_prepared_flatfield_filesplit` уже содержит 455 train, 96 val
и 103 test изображения пяти классов. Для сохранения исходного эксперимента:

```bash
python -m zipfile -c .runtime/prepared.zip dataset2_exp_prepared_flatfield_filesplit
curl -fsS -F name=prepared -F file=@.runtime/prepared.zip \
  --form-string 'config={"preprocessing":{"prepared":true,"preserve_splits":true,"group_by":"none"}}' \
  http://127.0.0.1:8000/datasets
```

Если включён `API_TOKEN`, добавьте заголовок `-H "Authorization: Bearer $API_TOKEN"`.
В этой выборке 72 группы кадров по правилу `sample` встречаются более чем в одном
split. Для новой оценки качества без такого пересечения задайте `prepared:true`,
`preserve_splits:false`, `group_by:"sample"`. Патчи в ZIP не нужны.
По умолчанию `model.pretrained=true` требует скачивания из timm при `/initialize`.
Вместо этого можно загрузить готовый `safetensors` или отключить предобучение.

## Развёртывание

* [PostgreSQL, MinIO, Compose и эксплуатация](docs/operations.md)
* [Установка BOINC, Docker/Podman, подписанная версия и callback](docs/boinc-deployment.md)
* [Архитектура и происхождение кода](docs/architecture.md)
* [Разбиение, preprocessing и формулы метрик](docs/data-flow.md)
* [API и пошаговый запуск](docs/api.md)

Для контрольного Flower/Ray установите `python -m pip install -e '.[simulation]'`,
исправьте `dataset.root` и `simulation.client_resources` в `configs/texture.yaml`
под свою машину и запустите `python simulation.py --mode simulation`. В production
эта зависимость не нужна. Используйте `configs/default.yaml` для сервиса.
