---
name: что реально проверяется на Windows - build-test, DLL-сборка тестов, маленькая модель
description: Что реально проверяется на этой Windows-машине: отдельный build-test, какие C++-тесты собираются в DLL-сборке, где маленькая модель, python-тесты сервера идут офлайн по отдельному рецепту
type: reference
category: tool_experience
keywords:
  - "build-test проверка HEAD"
  - "DLL-сборка не собирает тесты сбоев"
  - "test-rs-rollback-fork MSB1009"
  - "test-qsa-multi-fork маленькая модель"
  - "pytest офлайн по рецепту server-pytest-offline-windows"
  - "test-prompt-cache-spill без модели"
usage_scenarios:
  - "проверить коммит форка на Windows"
  - "выбрать тесты для быстрой проверки"
  - "выяснить почему тест не собирается"
---

Проверка HEAD на этой машине: отдельный каталог `build-test` (живые `build-win` и серверы не трогать).

В DLL-сборке (`BUILD_SHARED_LIBS=ON`) `tests/tests-fork.cmake` под `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)` прячет `test-rs-rollback-fork`, `test-dsv4-failed-fork`, `test-image-split-fork`, `test-kv-window-fork` и другие. Причин две: таким тестам нужны внутренние символы вне `LLAMA_API`, которых DLL не экспортирует, и модели матрицы от `test-llama-archs`, который на Windows не собран. Целей этих в `build-test\tests` нет, `cmake --target` на них падает с MSB1009. Тесты сервера (`tools\server\tests\unit\*.py`, в том числе `test_decode_failure_fork.py`) с 09.12 здесь идут офлайн по рецепту «server-pytest-offline-windows»; из 11 падений того прогона ни одно не регрессия ветки.

Собираются и идут: `test-qsa-multi-fork` (нужна маленькая модель `.qwen\tmp\qsa\test-models\qwen4exp-moe.gguf`; генератор моделей `test-llama-archs` на Windows не собран, заново её не получить) и `test-prompt-cache-spill` (модель не нужна, гоняет `server_prompt_cache` напрямую).

**Why:** ветка форка живёт на Mac/двух GPU-площадках, и «тесты не идут» на Windows обычно означает не поломку, а условия в cmake; время уходит на то, чтобы обнаруживать это заново.

**How to apply:** для быстрой проверки коммита собрать `llama-server` плюс нужные цели в `build-test`, прогнать `test-qsa-multi-fork` и `test-prompt-cache-spill`, дальше руки `duprun.py`/`idlefail.py` на реальной модели (см. «windows-test-rigs»); для пула и переезда состояния - stdlib-стенды `rig.py`/`rig3.py` (см. «poolcheck-rigs-without-pytest»); про покрытие C++-тестами сбоев говорить прямо - на этой машине оно не проверено, python-тесты сервера проверять по рецепту «server-pytest-offline-windows».
