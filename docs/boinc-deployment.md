# BOINC: классические workunit, Linux x86-64

Эта конфигурация предназначена для управляемого пула узлов. Центральный BOINC
project (со своей штатной БД и uploader) уже должен существовать. PostgreSQL
экспериментов его не заменяет. Все операции регистрации приложения и подписи
выполняет администратор проекта. Не выдавайте аккаунт проекта пользователям API.

## Контейнер

Есть два Dockerfile. Из корня репозитория **сначала** соберите образ с кодом:

```bash
docker build -f docker/worker/Dockerfile -t "$IMAGE" .
docker push "$IMAGE"
docker inspect --format '{{index .RepoDigests 0}}' "$IMAGE"
```

`IMAGE` — имя в доступном узлам реестре с версией. Используйте ссылку с полученным
`@sha256:...` в `WORKER_DIGEST` ниже. Не передавайте реестровые пароли в workunit.
На стороне узла wrapper собирает минимальный Dockerfile **из подписанного app version**:
только `FROM` опубликованного образа. Внутри образа уже есть `procps`, зависимости,
команда `python -I -m worker --task /app/task.json` и рабочий каталог `/app`.
Не пытайтесь `COPY` репозиторий из слота BOINC. Параметр `-I` исключает импорт
кода из слота, а сам пакет установлен вне `/app`.

## Сервер

Поддерживается [docker_wrapper 25](https://github.com/BOINC/boinc/releases/tag/dockerwrapper%2F25)
и современный `script_assimilator` с `wu_name result_id files2`
([исходник](https://github.com/BOINC/boinc/blob/master/sched/script_assimilator.cpp)).
Проверьте наличие этих аргументов в вашей версии: старый скрипт с одним wu_id
несовместим. Включите plan class `docker` из `sched/plan_class_spec.xml.sample`,
зарегистрируйте приложение `texture` через администрирование BOINC.
Укажите абсолютные пути `BOINC_PROJECT_DIR`, `BOINC_RESULTS_DIR` и экспортируйте их.
Для доверенных сред можно использовать общий системный аккаунт с доступом к
проекту и spool; скрипту обратной доставки не нужен доступ к БД или MinIO.

```bash
P="$BOINC_PROJECT_DIR"
V="$P/apps/texture/1.00/x86_64-pc-linux-gnu__docker"
mkdir -p "$V" "$BOINC_RESULTS_DIR"
gh release download 'dockerwrapper/25' -R BOINC/boinc \
  -p docker_wrapper_25_x86_64-pc-linux-gnu -D "$V"
echo "b9bc8e3c6dae7cadcaba64d10856d246a1a10a45de9360001f0cb5c5808d3f99  $V/docker_wrapper_25_x86_64-pc-linux-gnu" | sha256sum -c -
chmod +x "$V/docker_wrapper_25_x86_64-pc-linux-gnu"
printf 'FROM %s\n' "${WORKER_DIGEST:?registry/repo@sha256:... required}" > "$V/Dockerfile_texture_100"
cp docker/worker/version.xml "$V/"
cp docker/worker/job.toml "$V/texture_100.toml"
cp app/boinc/templates/texture_{in,out} "$P/templates/"
install -m 755 app/boinc/callback.py "$P/bin/fl_callback"
(cd "$P" && bin/update_versions --noconfirm)
```

Применяйте принятую в проекте процедуру подписи кода. При смене образа меняйте
версию приложения, имена физических файлов и `BOINC_APP_VERSION` согласованно.
Не изменяйте уже опубликованные подписанные файлы.

В `config.xml` BOINC, в секции daemons:

```xml
<daemon>
  <cmd>sample_trivial_validator --app texture</cmd>
</daemon>
<daemon>
  <cmd>script_assimilator --app texture --script "fl_callback wu_name result_id files2"</cmd>
</daemon>
```

В окружении **демонов BOINC** задайте `BOINC_RESULTS_DIR` равным пути
координатора. Нужен Python 3.12, доступный из shebang. Перезапустите демоны.
Минимальный quorum BOINC = 1, не путать с кворумом разных FL-разделов.
Этот validator не доказывает добросовестность обучения. Для недоверенных
публичных хостов одной проверки структуры и SHA256 недостаточно.

Запускайте `EXECUTOR=boinc python -m app.cli run` на сервере, где доступны
утилиты проекта. Не запускайте одновременно локальный оркестратор Compose.
`bin/stage_file --copy` вызывается для каждого уникального физического файла;
`create_work` получает список аргументов из `app/boinc/backend.py`, версия 1.00
кодируется числом 100. Переменные `BOINC_APP_NAME`, `BOINC_APP_VERSION`,
`BOINC_INPUT_TEMPLATE`, `BOINC_OUTPUT_TEMPLATE`, `BOINC_CREATE_WORK_PATH`,
`BOINC_PROJECT_DIR`, `BOINC_RESULTS_DIR`, `BOINC_COMMAND_TIMEOUT` переопределяют YAML.
Скорректируйте ресурсы в input template по замерам. Для маленьких узлов
уменьшите также `train.num_workers`, `cache_size` и `batch_size`.

Для [wrapper 25](https://github.com/BOINC/boinc/blob/9e98f7ca38d735a33280a4a406bb80f2143ab4b5/samples/docker_wrapper/docker_wrapper.cpp#L191-L225)
адаптер явно задаёт `--command_line` со значением `--config job.toml` одним
аргументом. Не дублируйте `command_line` в XML. При таймауте `create_work`
задание могло уже попасть на сервер: попытка остаётся `submitted` до доставки
результата или истечения `attempt_timeout`. Таймаут `stage_file` считается
ошибкой до создания workunit и допускает немедленный повтор.

Передаются три файла с `<copy_file/>`. Worker видит настоящие файлы в `/app`,
не разбирает XML-ссылки и не пишет в `/project` (read-only). Результаты с
`<copy_file/>` возвращаются под логическими именами, как в
[cookbook](https://github.com/BOINC/boinc/wiki/Docker-app-cookbook).
Прогресс — файл `fraction_done` от 0 до 1. Не нужны ручные mounts, Docker socket,
daemon внутри контейнера, `--ipc=host` или `--gpus all`.

`fl_callback` копирует каноническую пару outputs с хешами в staging, затем
публикует каталог `.ready` одним rename. В базе имя `result_N` соответствует
BOINC canonical result ID N. Ветка `--error mask wu_name wu_id batch_id`
передаёт отказ. Обработчик восстанавливает `.processing` после сбоя и повторно
проверяет содержимое. Доставка одного ID не создаёт второй записи.
В `EXECUTOR=dry-run` вместо CLI создаются `BOINC_RESULTS_DIR/dry-run/fl_*`
с `argv.json` и входами. Доставка не симулируется автоматически.

## Вычислительный узел

1. Установите клиент BOINC 9+ из [официальных пакетов](https://boinc.berkeley.edu/linux_install.php).
   Проверьте `boinc --version`; дистрибутивный `boinc-client` может оказаться старым.
2. На Ubuntu/Debian установите `sudo apt install podman uidmap`. Настройте
   непересекающиеся subuid/subgid для пользователя boinc по
   [инструкции BOINC](https://github.com/BOINC/boinc/wiki/Installing-Docker-on-Linux).
   Проверьте `sudo -u boinc -H podman info`, доступность образа и поддержку pause/resume.
   Альтернатива — [Docker Engine](https://docs.docker.com/engine/install/ubuntu/)
   и `sudo systemctl enable --now docker`. Доступ к Docker группы `docker`
   фактически даёт root: допустим только на выделенном доверенном узле.
3. Перезапустите `boinc-client`, проверьте обнаружение runtime в журнале.
   Присоедините проект в BOINC Manager. Проверьте получение задания, обновление
   прогресса, pause/resume, загрузку обоих outputs и статус в API.
4. GPU — отдельный вариант: образ с `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128`,
   совместимые драйверы и runtime, отдельное имя и GPU plan class на сервере,
   `use_gpu=true` в его job.toml, `worker.device=cuda` в конфигурации.
   Не отправляйте CUDA-задания в CPU-пул. Поставляемый вариант — CPU.

## BUDA

[BUDA](https://github.com/BOINC/boinc/wiki/BUDA-job-submission) поддерживает
science apps, варианты и batch ZIP с каталогом на задание, `shared_input_files`,
дескрипторами и sticky-файлами. Публикация описана через UI. Для будущего
адаптера `BoincBackend.submit` можно пакетировать задания по base SHA256,
хранить соответствия batch/job ↔ workunit и передавать завершения тому же
обработчику. Недокументированные веб-вызовы не используются.
