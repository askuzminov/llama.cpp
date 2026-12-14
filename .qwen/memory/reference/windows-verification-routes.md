---
name: windows-verification-routes
description: Что реально проверяется на этой Windows-машине: build-test, какие тесты собираются в DLL-сборке, где маленькая модель, python-тесты сервера идут офлайн по отдельному рецепту
type: reference
category: tool_experience
keywords:
  - "build-test проверка HEAD"
  - "test-qsa-multi-fork маленькая модель"
  - "DLL-сборка не собирает тесты сбоев"
  - "test-rs-rollback-fork MSB1009"
  - "CHECKOPS список оперов гейта"
  - "test-prompt-cache-spill без модели"
  - "idlefail.py два одновременных запроса"
  - "pytest офлайн по рецепту server-pytest-offline-windows"
usage_scenarios:
  - "проверить коммит форка на Windows"
  - "выбрать тесты для быстрой проверки"
  - "найти стенд для руки картинок в unified"
---

Проверка HEAD на этой машине: отдельный каталог `build-test` (живые `build-win` и серверы не трогать). В DLL-сборке (`BUILD_SHARED_LIBS=ON`) `tests/tests-fork.cmake` под `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)` прячет `test-rs-rollback-fork`, `test-dsv4-failed-fork`, `test-image-split-fork`, `test-kv-window-fork` и другие; причин две - таким тестам нужны внутренние символы вне `LLAMA_API`, которых DLL не экспортирует, и модели матрицы от `test-llama-archs`, который на Windows не собран. Целей этих в `build-test\tests` просто нет, и `cmake --target` на них падает с MSB1009. Собираются и идут: `test-qsa-multi-fork` (нужна маленькая модель - `C:\Users\AI\Documents\github\llamacpp\llama.cpp\.qwen\tmp\qsa\test-models\qwen4exp-moe.gguf`, генератор моделей `test-llama-archs` на Windows не собран, заново её не получить), `test-prompt-cache-spill` (модель не нужна, гоняет `server_prompt_cache` напрямую). `tools\server\tests\unit\*.py` (в том числе `test_decode_failure_fork.py`) с 09.12 идут офлайн по рецепту «server-pytest-offline-windows»; 11 падений того прогона структурные (Windows-остановка процесса, `connect()` на `0.0.0.0`, дедлайны пула) и воспроизводятся на сборке без правок.

Рука картинок в общем кэше: `.qwen\tmp\qsa\duprun.py <port> <arm> <nconv> <img_mode> [chunks] [chunk_chars]` + `dup-serve-fix.bat <arm> <build-dir> [dbg] [fail]`, сводка `dupsum.py <arm>...`; 6 чанков на 2 разговора - это ~1.5-3 мин прогона и промахи видны с 3-го чанка. Сбой ubatch провоцируется прямо в сервере: `LLAMA_DEBUG_UBATCH_FAIL=N` (до графа) / `-N` (после графа), считает ubatch из `LLAMA_DEBUG_UBATCH_FAIL_SEQS` (2) последовательностей и срабатывает один раз; HTTP-500 в этот момент - штатный ответ сервера, стенд должен его переживать. Путь idle-слота при таком сбое (его python-тест здесь не запустить) даёт `.qwen\tmp\qsa\idlefail.py <port> <arm> [chars]`: три слота по ~4.3k токенов уходят idle, два из них генерируют одновременно. `n_cmpl=2` ubatch из двух последовательностей НЕ даёт (17.11: декодился один за 0.8 с) - последовательности появляются только от двух одновременных запросов к разным слотам.

Стенд пула без pytest: `.qwen\tmp\poolcheck\rig.py` (только stdlib) поднимает два роутера на `127.0.0.1:18081/18082` из `build-test` с `--models-preset`-ini (`pool-discover = 0`, `pool-peers`, `pool-poll-ms = 200`, модель `qwen4exp-moe.gguf`) и читает `nodes[].links[].probes`/`mbps_read`/`mbps_write` из `/pool/status`; `rig2.py` там же следит, как меняется измеренная скорость. Ловушка ini: ключ `path = <gguf>` резолвится в `--path` сервера (каталог статики) - ребёнок роутера грузит модель `''` и умирает с `exactly one out metadata, path_model, and file must be defined`, а `common_fit_params: ... failed to load model` при этом молчит; модель задаётся ключом `model = <gguf>`.

Стенд переезда состояния: `.qwen\tmp\poolcheck\rig3.py` - два роутера с `--host 0.0.0.0` и `pool-peers = 127.0.0.1:<порт>,192.168.60.2:<порт>` дают узлу ДВЕ ссылки (повтор того же host:port в peers отбрасывается); `POST /pool/drain` и второй запрос дают переезд, событие `migrate` в `/pool/status` несёт `MB in <s> (read MB/s)`. В фигурной модели `qwen4exp-moe.gguf` состояние больше 16 МБ не получается: метаданные дают `context_length` 256, и `-c` подгоняется вниз (`request (5532 tokens) exceeds the available context size (256 tokens)`). Лечится копией с записанным на месте uint32 в ключах `qwen4exp.context_length` и `qwen4exp.rope.scaling.original_context_length` (`patch_gguf.py` там же): `-c 49152` - состояние 47 МБ, три чанка переезда.

**Why:** ветка форка живёт на Mac/двух GPU-площадках, и «тесты не идут» на Windows обычно означает не поломку, а условия в cmake; время уходит на то, чтобы это обнаружить заново.

**Ещё одна молчаливая ловушка (`test-backend-ops perf`):** у `-p` порядок ключей значим - `type_a=q8_0,type_b=f32,n=8,m=320,k=10240` не находит ни одного случая, при этом код выхода тот же и последняя строка `OK`, без единого предупреждения; канон порядка - `type_a,type_b,m,n,k`. Два прогона по 12 case ушли в пустоту, прежде чем я это увидел. Признак: в логе есть `Testing 2 devices` / `2/2 backends passed`, но нет строк `us/run`. Второе: PowerShell `>` пишет UTF-16, и `Select-String -Encoding UTF8` на таком файле не находит ничего - для захвата нативного вывода либо `cmd /c "... > file"`, либо читать `-Encoding Unicode`.

**Ловушка «первый процесс платит компиляцией»:** `GGML_VK_PERF_LOGGER` приписывает время к op, на котором создаётся пайплайн, а не к самой компиляции - в первом графе после нового пути `DSV4_HC_PRE` показал 833.01 и 763.18 мс на 96 вызовах (`logs/profile-20261119-171157`), что выглядело как регрессия в 300 раз. Это одноразовая цена создания пайплайнов новых специализаций в первом процессе после старта. Проверка - второй профиль того же билда на тёплом кеше шейдеров драйвера (`logs/profile-20261119-173522`): 28 широких графиков, ни одного op тяжелее 40 мс, средние сходятся с медианами. По любой правке, меняющей путь matmul, первый профиль нечитаем - только повторный.

**Новый Vulkan-опер в гейт сам не попадает.** Список оперов, которые `01-check` сверяет с CPU, лежит в `CHECKOPS` в `scripts\win-qsa\_config.bat` (отдельные строки для 395-го и для 3090): `MUL_GATE_ADD` там не значился, и прогон 22.11 прошёл кодом 1 по качеству, ни разу не тронув новый шейдер - тестовые кейсы в `test-backend-ops-fork.inc` без строки в `CHECKOPS` гейт не выполняет. Долить имя в список 395-го; перемерить одну строку без пересборки - `set "CHECKOPS=MUL_GATE_ADD" && set "FORCE=MUL_GATE_ADD"` (прочие строки берутся из прошлого прогона той же сборки и помечаются `k`).

**How to apply:** для быстрой проверки коммита: собрать `llama-server` + нужные цели в `build-test`, прогнать `test-qsa-multi-fork` и `test-prompt-cache-spill`, дальше рука `duprun.py`/`idlefail.py` на реальной модели (сама опись стендов - «windows-test-rigs»), для пула и переезда состояния - `rig.py`/`rig3.py` (опись - «poolcheck-rigs-without-pytest»); про покрытие C++-тестами сбоев говорить прямо - на этой машине оно не проверено, python-тесты сервера проверять по рецепту «server-pytest-offline-windows».
