---
name: server-pytest-offline-windows
description: Рецепт офлайн-прогона tools/server/tests на Windows (venv в репозитории, зеркало моделей в LLAMA_CACHE, плагин forktests) и три семейства падений, которые здесь структурные
type: reference
category: tool_experience
keywords:
  - "pytest сервера офлайн Windows"
  - "LLAMA_CACHE зеркало вместо curl"
  - "forktests.py conftest без загрузки"
  - "spill terminate TerminateProcess"
  - "connect 0.0.0.0 WSAEADDRNOTAVAIL"
usage_scenarios:
  - "прогнать python-тесты сервера на этой машине"
  - "разобрать падения pytest не путая их с регрессией"
  - "проверить две сборки качеством и скоростью"
---

Python-тесты сервера на этой машине идут офлайн. Сборка под тесты - только `build-test` (живой `build-win` и живые серверы не трогать).

Стойка: `py -3 -m venv .qwen\venv` + `.qwen\venv\Scripts\python -m pip install -r tools\server\tests\requirements.txt` -> pytest 8.3.5 (в `.gitignore` добавлена строка `/.qwen/venv`). `--timeout` не передавать: `pytest-timeout` в requirements нет, pytest выходит с кодом 4 как на usage error.

`tools\server\tests\tmp\` обязан существовать - `TMP_DIR` (`utils.py:9`) в `.gitignore`, и без каталога каждая настройка `test_pool_fork.py` падает `FileNotFoundError` на записи ini (75 ошибок).

Каталог `.qwen\tmp\pytest\`:

- `hfmirror.py` - зеркало на stdlib urllib: читает `api/models/<repo>?blobs=true`, пишет `models--<org>--<name>/refs/main` = sha и `snapshots/<sha>/<файл>`; без имён файлов печатает список с размерами.
- `forktests.py` - плагин, который подменяет две session-фикстуры `conftest.py` (`configure_worker_port`, `stop_server_after_each_test`), но НЕ вызывает `ServerPreset.load_all()`. Именно `load_all` перед первым тестом поднимает сервер на каждый пресет ради скачивания моделей и взрывается без curl.
- `cache\` - зеркало из четырёх репозиториев, ~222 МБ: stories260K-f32 (1,1 МБ), tinygemma3-Q8_0 + mmproj (47,2 + 1,0 МБ), stories15M_MOE-F16 (73,5 МБ), плюс `tinyLFM3-Omni-for-testing-gguf` (19,1 + mmproj 18,4 МБ) и lora `moe_shakespeare15M.gguf`. **Это не scratch и не кэш прогонов - удалять его нельзя** (28.12.2026 его как раз выбросили при чистке мусора, и офлайн-прогон перестал находить модели). Восстанавливается только что перечисленным: `.qwen\venv\Scripts\python .qwen\tmp\pytest\hfmirror.py <repo> [файл...]` без файлов печатает список, сети для этого хватает (curl в сборке выключен, а не сеть).

Ловушка харнеса на Windows: `test_decode_failure_fork.py:539` ищет генератор как `os.path.join(dirname(server_bin), "test-llama-archs")` без `.exe`, поэтому `hybrid_model` скипает четыре кейса (`test-llama-archs is not built`), даже когда `test-llama-archs.exe` лежит рядом с сервером. Это structural на любой сборке Windows, проверяющим считается 12 passed + 4 skipped.

Зеркало нужно потому, что `00-build.bat` конфигурирует `-DLLAMA_CURL=OFF`: `get_repo_commit` бросает `HTTPS is not supported. Please rebuild with one of:` и пресет грузит модель `''`. При этом `common/download.cpp:794-800` при пустом ответе API откатывается к `hf_cache::get_cached_files(repo)`, а `common/hf-cache.cpp:34-66` берёт каталог сначала из `LLAMA_CACHE` - то есть зеркало в раскладке huggingface_hub читается без сети. Важная деталь: org пишется по-разному - пресеты `utils.py` берут `ggml-org-dev/...`, а тела ini в `test_pool_fork.py`/`test_router_fork.py` пишут `ggml-org/...`; SHA разные, файлы те же, зеркалить надо оба написания.

Запуск (cwd `tools\server\tests`):

```
set LLAMA_SERVER_BIN_PATH=<repo>\build-test\bin\Release\llama-server.exe
set LLAMA_CACHE=<repo>\.qwen\tmp\pytest\cache
set LLAMA_SERVER_TEST_PORT_BASE=18080
set PYTHONPATH=<repo>\tools\server\tests;<repo>\.qwen\tmp\pytest
<repo>\.qwen\venv\Scripts\python -m pytest -p forktests --confcutdir=unit unit\<файл> -q --no-header -p no:cacheprovider -rf
```

`LLAMA_SERVER_BIN_PATH` читается в `utils.py:162` (по умолчанию `../../../build/bin/Release/llama-server.exe`). Порт берётся из `PORT`, который выставляет `conftest.configure_worker_port` от `LLAMA_SERVER_TEST_PORT_BASE`.

Три-suite прогон 09.12: **81 passed, 11 failed, 4 skipped за 1609 с**; `--collect-only` видит 818 тестов во всём каталоге. Контроль на сборке без незакоммиченных правок (`build-head` = a36b9168b) даёт **тот же набор падений** - 10 failed, 1 passed. Ни одно падение не было вызвано правками дерева, и вот почему они вообще здесь падают:

- spill x3 (`test_cache_spill.py`): писатель состояния слота живёт только в `~server_context_impl` (`server-context.cpp:1233-1237` -> `save_slots_to_cache`), а `utils.stop()` -> `terminate()` на Windows = `TerminateProcess`, деструкторы не выполняются. На Linux `terminate()` = SIGTERM, его ловит обработчик `server.cpp:343-350`, поэтому в CI (`server-sanitize.yml`, `server-self-hosted.yml` -> `cd tools/server/tests && ./tests.sh`) те же тесты проходят. Доказательство стенкой: `.qwen\tmp\pytest\spillstop.py` - тот же бинарник, тот же запрос, тот же `terminate()`; без `--cache-idle-write` каталог пуст, с ним (тот же `save_slots_to_cache`, но вызванный пока сервер жив) файл 147 456 байт.
- broadcast x2 (`test_pool_fork.py`): сервер слушает `0.0.0.0` нормально, но `utils.make_url` строит адрес клиента из `server_host`, а Windows отклоняет `connect()` на `0.0.0.0` (`OSError 10049` = WSAEADDRNOTAVAIL); опрос `/health` крутится все 600 с и даёт `TimeoutError: Server did not start within 600 seconds`. Проверено прямо: `127.0.0.1 -> 200`, `localhost -> 200`, `0.0.0.0 -> 10049` при строке `listening on http://0.0.0.0:...` в логе. Так же устроены `test_router.py:941` и `test_security.py:203` - на Windows они падают по той же причине. Никакого файрвола и блокировки широковещания здесь ни при чём.
- пул x6 (`test_pool_fork.py`): падают дедлайны 20-30 с, не расхождения результатов; ноды видятся, ссылка меряется, загрузка просто не успевает начаться. Тесты плавающие: у `test_pool_sends_no_prompt_that_has_no_room_in_the_kv` на дереве с правками упал `[3]`, на HEAD - `[60]`.

**Why:** «11 падений» из коробки читаются как регрессия ветки, и без контроля на чужой сборке и этих двух экспериментов на разбор ушёл бы вечер; оба эксперимента стоят меньше минуты и не трогают GPU.

**Как применять:** перед прогоном помнить, что серверы pytest держат GPU - рука `03-profile`/`06-decode`/`07-kld` выходит с «a llama-server.exe is running: it holds gpu memory and spoils the numbers», поэтому между pytest и стеном ждать нуля процессов `llama-server.exe`. Контрольный прогон на сборке без правок - обязательная часть любого вердикта про падения здесь. Тесты и харнес не править без запроса пользователя (правка была бы такой: `/health` опрашивать на 127.0.0.1, останавливать через `CTRL_CLOSE`, а не `terminate()`). Правки в `.gitignore` - ровно одна строка `/.qwen/venv`, всё остальное лежит в `.qwen\tmp\`.
