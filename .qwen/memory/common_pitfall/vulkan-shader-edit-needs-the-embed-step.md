---
name: vulkan-shader-edit-needs-the-embed-step
description: Правка .comp сама не пересобирает встроенные источники шейдеров - в выводе сборки обязана быть строка Embed Vulkan shader sources, иначе тесты гоняют старый шейдер
type: project
category: common_pitfall
keywords:
  - "Embed Vulkan shader sources"
  - "ggml-vulkan-shader-sources.cpp"
  - "старый шейдер в бинаре"
usage_scenarios:
  - "проверка правки Vulkan-шейдера после сборки"
  - "фикс выглядит красным хотя код правильный"
  - "сборка после правки только файлов vulkan-shaders"
---

Источники Vulkan-шейдеров попадают в бинарь шагом `Embed Vulkan shader sources` (он пишет
`build-*/ggml/src/ggml-vulkan/ggml-vulkan-shader-sources.cpp`). Если правка `.comp` появилась в дереве **после**
обхода зависимостей, MSBuild считает `ggml-vulkan` свежим и шаг не запускает: сборка зелёная, тесты гоняют старый
шейдер. 30.12.2026 первая проверка фикса выпрямляющего storing вышла красной именно по этой причине - правка была
верная.

**Why:** вид «исправил и не помогло» уводит в сторону от верного Diagnosis - начинает поиска второй причины там, где
её нет, и стоит лишний прогон тестов.

**Как применять:** после любой правки в `ggml/src/ggml-vulkan/vulkan-shaders/*.comp` искать в выводе сборки строку
`Embed Vulkan shader sources` (пересобранный `ggml-vulkan.dll` рядом с ней); её нет - тронуть файл заново и собрать
ещё раз. Косвенная проверка - время правки `mul_mm.comp` против времени `ggml-vulkan-shader-sources.cpp` в build-
каталоге.
