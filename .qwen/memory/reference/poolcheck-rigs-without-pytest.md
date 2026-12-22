---
name: стенды пула в .qwen\tmp\poolcheck без pytest - rig.py и rig3.py
description: Python-стенды пула на stdlib: роутеры из build-test с --models-preset, ловушка path vs model в ini, две ссылки через pool-peers, переезд состояния и разгон контекста фигурной модели
type: reference
category: tool_experience
keywords:
  - "poolcheck rig.py без pytest"
  - "pool-peers две ссылки"
  - "pool drain миграраз events"
  - "pool-discover = 0"
  - "path vs model в models-preset ini"
  - "patch_gguf context_length 256"
usage_scenarios:
  - "проверить пул и ранжирование ссылок без pytest"
  - "спровоцировать переезд состояния между узлами"
  - "разогнать контекст фигурной модели gguf"
---

С 22.12 самих скриптов на диске нет - в `.qwen\tmp\poolcheck` остались только логи прогонов 17-18.11 и `qwen4exp-moe-64k.gguf`; описания ниже полны настолько, чтобы собрать любой риг заново по месту.

Стенд пула без pytest: `.qwen\tmp\poolcheck\rig.py` (только stdlib) поднимает два роутера на `127.0.0.1:18081/18082` из `build-test` с `--models-preset`-ini (`pool-discover = 0`, `pool-peers`, `pool-poll-ms = 200`, модель `qwen4exp-moe.gguf`) и читает `nodes[].links[].probes` / `mbps_read` / `mbps_write` из `/pool/status`; `rig2.py` там же следит, как меняется измеренная скорость.

Ловушка ini: ключ `path = <gguf>` резолвится в `--path` сервера (каталог статики) - ребёнок роутера грузит модель `''` и умирает с `exactly one out metadata, path_model, and file must be defined`, а `common_fit_params: ... failed to load model` при этом молчит; модель задаётся ключом `model = <gguf>`.

Переезд состояния: `rig3.py` - два роутера с `--host 0.0.0.0` и `pool-peers = 127.0.0.1:<порт>,192.0.2.60:<порт>` (адрес документационный из RFC 5737) дают узлу ДВЕ ссылки (повтор того же host:port в peers отбрасывается); `POST /pool/drain` и второй запрос дают переезд, событие `migrate` в `/pool/status` несёт `MB in <s> over K of L links (read V, write W MB/s)`. Переменные `POOL_KEY` (роутеры с `--api-key`, клиент с `Authorization`) и `POOL_KEY_ENV=1` (тот же ключ через `LLAMA_API_KEY`) гоняют те же руки под токеном.

Прочие руки там же: `rig4.py` - побайтовая проверка cuts экспорта на дисковом плане; `rig5.py` - POST байтов импорта через прокси роутера против прямого порта экземпляра (порт ребёнка из строки лога `spawning server instance with name=\S+ on port (\d+)`); `rig6.py` - где проверяется ключ (порт роутера / порт экземпляра, флаг vs окружение); `rig7.py` - netstat-граница порта экземпляра и не светится ли он в `/props` / `/pool/status`; `rig8.py` - `POST /v1/streams/lookup` и `DELETE /v1/stream` через роутер при enforced-токене (клиент сам задаёт `x-conversation-id`, в роутер-режиме `model` в теле обязателен); `rig10.py <порт>` - страница `/pool` живого роутера и поля `links` / `links_in` из `/pool/status`; `rig9.js` - синтаксис скрипта дашборда из `tools/server/fork/server-pool-ui-fork.inc` (+ что страница не говорит про список адресов машины); `rig11.py` - что узлы отвечают на `/pool/router` и что из этого остаётся в `links_in`; `rig12.py` - `POST /pool/reprobe`
при `pool-reprobe-s = 0`: счётчик `links[].probes` растёт на обеих ссылках узла, `{}` = все узлы, неизвестный узел -
400; `watch.py` - живой опрос обоих роутеров.

Формат решения переезда с 18.11: `M MB in S s over K of L links (read V, write W MB/s), C of T checkpoints` - `K` ссылок привезли чанки (те же, что помечены `moves`/`in use` в карточке узла).

`links_in` (как узел достает эту машину) проверяется только с выдержкой: он приходит из `GET /pool/router`, который поллер просит раз в 5 с, а `ggml_time_ms()` - миллисекунды от старта программы, поэтому у нового роутера первые 5 с там пусто, и ещё столько же, если его `peers` на первом опросе был пуст. `rig3.wait_seen` ждёт непустой `links_in` у всех чужих узлов перед проверкой; риг, который проверяет его сразу, валидится пустым ответом.

Ловушка `rig9.js`: дашборд лежит в `.inc` несколькими склеенными строками `R"POOLUI(...)POOLUI",` (MSVC обрезает длинные), поэтому наивный разбор от `<script>` до последнего `</script>` даёт `Unexpected token ')'` ещё на HEAD. Сначала склеить стыки `\)POOLUI",\r?\nR"POOLUI\(` -> `` и снять голову/хвост, потом `new Function(...)` или `node --check`.

В фигурной модели `qwen4exp-moe.gguf` состояние больше 16 МБ не получается: метаданные дают `context_length` 256, и `-c` подгоняется вниз (`request (5532 tokens) exceeds the available context size (256 tokens)`). Лечится копией с записанным на месте uint32 в ключах `qwen4exp.context_length` и `qwen4exp.rope.scaling.original_context_length` (`patch_gguf.py` там же): `-c 49152` - состояние 47 МБ, три чанка переезда.
