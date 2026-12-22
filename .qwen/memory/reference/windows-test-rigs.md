---
name: руки qsa на Windows - duprun.py с картинками и idlefail.py со сбоем ubatch
description: Стенды рук в .qwen\tmp\qsa: duprun.py с картинками в общем кэше, idlefail.py для сбоя ubatch на idle-слоте, LLAMA_DEBUG_UBATCH_FAIL, n_cmpl=2 ubatch из двух последовательностей не даёт
type: reference
category: tool_experience
keywords:
  - "duprun.py 2x2 руки c1i c2i c2n c2o"
  - "idlefail.py два одновременных запроса"
  - "LLAMA_DEBUG_UBATCH_FAIL до и после графа"
  - "n_cmpl=2 не даёт ubatch из двух последовательностей"
  - "dupsum.py сводка руки"
usage_scenarios:
  - "прогнать картинки в unified-пуле"
  - "спровоцировать сбой ubatch на Windows"
  - "проверить путь idle-слота"
---

С 22.12 из `.qwen\tmp\qsa` убраны `duprun.py`, `dupsum.py` и `idlefail.py` - из скриптов стенда остались 47 других, включая `dup-serve-fix.bat`; руки ниже воспроизводятся по описанию.

Рука картинок в общем кэше: `.qwen\tmp\qsa\duprun.py <port> <arm> <nconv> <img_mode> [chunks] [chunk_chars]` + `dup-serve-fix.bat <arm> <build-dir> [dbg] [fail]`, сводка `dupsum.py <arm>...`; 6 чанков на 2 разговора - ~1.5-3 мин прогона, промахи видны с 3-го чанка. Списки `own`/`mine` в скрипте берегут чужие слоты, так что картинка бьёт по той последовательности, которой принадлежат её ячейки.

Сбой ubatch провоцируется прямо в сервере: `LLAMA_DEBUG_UBATCH_FAIL=N` (до графа) / `-N` (после графа), считает ubatch из `LLAMA_DEBUG_UBATCH_FAIL_SEQS` (2) последовательностей и срабатывает один раз; HTTP-500 в этот момент - штатный ответ сервера, стенд должен его переживать. Путь idle-слота при таком сбое (его python-тест POSIX-only, здесь не запускается) даёт `.qwen\tmp\qsa\idlefail.py <port> <arm> [chars]`: три слота по ~4.3k токенов уходят idle, два из них генерируют одновременно.

`n_cmpl=2` ubatch из двух последовательностей НЕ даёт (проверено 2026-11-17: декодился один за 0.8 с) - последовательности появляются только от двух одновременных запросов к разным слотам.

**How to apply:** сборку для руки передавать каталогом в `dup-serve-fix.bat` и сверять `llama.dll` в шапке лога (см. «qsa-arm-build-dir-trap»); промты рук картинок обычно `c1i/c2i/c2n/c2o`, результат руки сводить `dupsum.py`.
