---
name: В Vulkan-пути читаются все 512 слотов A-фрагмента, трюк Gufo не переносится
description: Пробник coopmat_a_dup_probe показал, что на RDNA3 в Vulkan все 16 элементов f16 16x16 A-фрагмента на ланку доходят до матричного блока; экономия половины распаковки VALU/WMMA невозможна
type: project
category: important_decision
keywords:
  - "coopmat A фрагмент"
  - "coopmat_a_dup_probe"
  - "GGML_VK_PROBE_A_DUP"
  - "VALU на WMMA"
  - "mul_mmid_f16reg"
usage_scenarios:
  - ["оптимизация распаковки кодов в coopmat-ядрах", "перенос чужих трюков с HIP WMMA на Vulkan", "поиск экономии VALU в плотных GEMM"]
---

Факт: в нашем Vulkan-пути на 395 (AMD proprietary driver, KHR coopmat, subgroup 32) нужны **все** 16 элементов
f16 16x16 A-фрагмента на ланку - обнуление любой части фрагмента ломает произведение. Мерится пробником
`ggml/src/ggml-vulkan/vulkan-shaders/coopmat_a_dup_probe.comp` (`ggml_vk_fork_coopmat_a_dup_probe`, зовётся по
`GGML_VK_PROBE_A_DUP=1` на инициализации устройства; быстрый запуск - `test-micro-fork.exe -d Vulkan0 -c zzz`).

**Why:** gufo-org/gufo утверждает, что вторая копия A-операнда в WMMA на gfx1151 не читается и распаковку можно
урезать с VALU/WMMA 11 до 4,6. Их путь - HIP Wave32/Wave64, где они сами раскладывают регистры; у нас lowering
делает драйвер и он потребляет фрагмент целиком. Проверено 18.11.2026: control проходит, все пять вариантов
обнуления ("invocations 0..15", "elements 0..7", "elements 8..15", два комплементарных) даются "the rest is
needed".

**How to apply:** не начинать проект "половина распаковки в mul_mmid_f16reg / mul_mm_f16reg" - он закрыт до
написания кода. Если трюк снова всплывёт в чужих отчётах, сначала прогнать пробник на текущем драйвере:
вывод зависит от драйвера, а не от архитектуры.
