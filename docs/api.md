# Control Plane API

Запускайте из корня проекта после миграций БД и создания бакета MinIO. API не
создаёт схему или бакет и не запускает обучение. Демон оркестратора должен
работать отдельно, с той же БД и хранилищем. Для демо выберите `EXECUTOR=local`
у демона. Без него раунд останется `running`, а задания — `pending`.

```bash
source .venv/bin/activate
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
uvicorn app.api:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

`CONFIG` указывает на YAML (по умолчанию `configs/default.yaml`). Для PostgreSQL
задайте `DATABASE_URL`, для MinIO — `STORAGE_DRIVER=minio`, `STORAGE_ENDPOINT`,
`STORAGE_BUCKET`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`. По умолчанию используются
SQLite и локальные файлы; пути задаются через `DATABASE_LOCAL_PATH` и `STORAGE_ROOT`.

Если задан `API_TOKEN`, каждый запрос, включая `GET /openapi.json`, требует
`Authorization: Bearer <токен>` (иначе `401`). Передайте токен через окружение и
сервера, и клиента. Без токена разрешены только `127.0.0.1` и `::1` для локальной
разработки (иначе `403`). Не публикуйте этот режим через прокси. Для внешнего
доступа обязательны токен и HTTPS; на прокси настройте ограничения размеров загрузок.

## Два раунда на демо-данных

В другом терминале из корня проекта, Bash, curl ≥ 7.82 и jq. Если архива ещё нет,
создайте только данные, без запуска обучения:

```bash
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
.venv/bin/python -c 'from pathlib import Path; from app.demo import synthetic; p = Path(".runtime/demo/images.zip"); p.parent.mkdir(parents=True, exist_ok=True); synthetic(p)'
```

Ниже `small` соответствует `SMALL` из `app/demo.py`. Остальные значения берутся
из стандартного YAML. Сначала загрузите ZIP, затем создайте эксперимент:

```bash
set -euo pipefail
base=http://127.0.0.1:8000
auth=()
if [[ -n ${API_TOKEN:-} ]]; then auth=(-H "Authorization: Bearer $API_TOKEN"); fi
api() { curl -fsS --show-error "${auth[@]}" "$@"; }

small='{
  "model":{"num_classes":2,"pretrained":false},
  "train":{"num_workers":0,"batch_size":4,"local_epochs":1},
  "federated":{"num_clients":2,"rounds":2},
  "evaluation":{"tta":false,"swa_window":2}
}'
did=$(api -F name=stripes -F file=@.runtime/demo/images.zip \
  --form-string "config=$small" "$base/datasets" | jq -er .id)
api "$base/datasets/$did" | jq '{classes,checksum}'
eid=$(api --json "{\"name\":\"CPU smoke\",\"dataset_id\":$did}" \
  "$base/experiments" | jq -er .id)
exp="$base/experiments/$eid"

# Явно управляем обоими раундами. Без этого PATCH второй запустит демон.
api -X PATCH --json '{"federated":{"auto_advance":false}}' "$exp/config" | jq .status
api -X POST "$exp/initialize" | jq '{id,checkpoint_type,sha256}'

wait_for() {
  local deadline=$((SECONDS+900)) state
  while (( SECONDS < deadline )); do
    state=$(api "$exp" | jq -er .status)
    if [[ $state == "$1" ]]; then return 0; fi
    if [[ $state != running ]]; then break; fi
    sleep 2
  done
  api "$exp/jobs" | jq . >&2
  return 1
}
api -X PUT "$exp/rounds/1" | jq '{round_number,status}'
api "$exp/rounds/1" | jq '{status,expected_clients,config_hash}'
api "$exp/jobs?round_number=1" | jq .
wait_for paused
api -X PUT "$exp/rounds/2" | jq '{round_number,status,base_checkpoint_id}'
wait_for completed

api "$exp" | jq '{status,current_round,best_score}'
api "$exp/rounds" | jq 'map({round_number,status,base_checkpoint_id})'
api "$exp/results" | jq 'map({fl_round_id,logical_client_id,accepted,reason,metrics_json})'
api "$exp/history" | jq .
api "$exp/checkpoints" | jq .
cid=$(api "$exp" | jq -er .current_model_checkpoint_id)
out=".runtime/demo/global-$eid.safetensors"
api "$base/checkpoints/$cid/download" -o "$out"
sha=$(api "$exp/checkpoints" | jq -er --argjson id "$cid" '.[] | select(.id==$id) | .sha256')
printf '%s  %s\n' "$sha" "$out" | sha256sum -c -
```

`PUT /experiments/{eid}/rounds/{number}` запускает эксперимент с номера `1`.
Номер — порядковый в эксперименте, не `fl_round_id`. Повтор любого уже созданного
номера возвращает тот же раунд в текущем состоянии, без новых заданий. Пропуск
номера или попытка начать новый раунд до готовности вернёт `409`. При
`auto_advance=true` достаточно первого PUT. Остановить активный эксперимент можно
командой `api -X POST "$exp/stop"`: новые попытки не создаются, незавершённые задания
помечаются `cancelled`. Это не сигнал завершения процесса на удалённом узле.
`stopped` — конечное состояние.

## Свой ZIP и начальная модель

Поддерживаются JPG/JPEG, PNG, BMP, TIF/TIFF. В ZIP должны быть каталоги
`класс/изображение.png` или `train/класс/...`, `val/класс/...`, `test/класс/...`.
При готовом разбиении задайте `preprocessing.preserve_splits=true`, иначе изображения
делятся заново. `prepared=true` означает, что коррекция уже выполнена. Для кадров
одной съёмки используйте `group_by=sample`: внутри класса имена `sample-1-1.jpg`
и `sample-2-1.jpg` останутся в одной выборке. Режим `none` делит по файлам.

Пример для трёх классов и двух клиентов (использует `api` и `base` выше).
Замените пути, число классов и настройки разбиения своими. В train нужен каждый
класс, у каждого клиента должна быть хотя бы одна обучающая картинка.

```bash
cfg='{
  "seed":42,
  "preprocessing":{"prepared":false,"preserve_splits":false,"group_by":"sample",
                   "train_ratio":0.7,"val_ratio":0.15},
  "dataset":{"grayscale":true,"patch_size":224,"overlap":0.5},
  "model":{"num_classes":3,"pretrained":false},
  "federated":{"num_clients":2,"partition":"stratified","rounds":10,
               "min_success_clients":2,"auto_advance":true},
  "train":{"batch_size":8,"local_epochs":1}
}'
did=$(api -F name=textures -F file=@my-images.zip --form-string "config=$cfg" \
  "$base/datasets" | jq -er .id)
eid=$(api --json "{\"name\":\"textures\",\"dataset_id\":$did,\"config\":{\"train\":{\"lr\":0.0002}}}" \
  "$base/experiments" | jq -er .id)
exp="$base/experiments/$eid"
api -X PUT -F file=@initial.safetensors "$exp/initial-checkpoint" | jq .
api -X PUT "$exp/rounds/1" | jq .status
```

Загружайте полный `state_dict` FastViT-T8 в safetensors с теми же каналами, числом
и порядком классов (см. `GET /datasets/{id}` → `classes`). Сервер проверяет ключи,
формы, типы и значения тензоров. Вместо загрузки можно вызвать `POST .../initialize`:
при `pretrained=false` веса генерируются локально, при `true` могут скачиваться.

`config` при загрузке — строка JSON в multipart, при создании эксперимента —
необязательный объект JSON поверх рецепта датасета. `PATCH .../config` получает
частичный объект **без** обёртки `config`. Он не меняет `config_json` и `config_hash`
начатого раунда. Изменение `seed`, `preprocessing`, `model.num_classes`, числа и
стратегии разделения клиентов (включая параметры Dirichlet) требует новой загрузки.
После инициализации нельзя менять `dataset.grayscale`.

`GET /experiments` возвращает список экспериментов. У `GET .../jobs` и
`GET .../results` есть фильтр `?round_number=N`; без него видны все попытки и
результаты, включая отклонённые (`accepted=false`, `reason`). `GET .../history`
содержит агрегированные метрики по раундам, `GET .../checkpoints` — версии
`initial`, `global`, `best`, `swa`, если они созданы. Для скачивания используйте
именно `id` версии. Неизвестный объект даёт `404`, неверный формат данных —
`422`, недоступный или повреждённый артефакт при скачивании — `502`.
