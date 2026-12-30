---
name: get-counter-paths-are-localized-use-cim
description: На этой машине пути Get-Counter не работают из-за локали — счётчики молча возвращают нули; брать Win32_PerfFormattedData_* через Get-CimInstance
type: project
category: common_pitfall
keywords: ["Get-Counter", "Win32_PerfFormattedData", "локаль счётчиков", "замер диска", "io-sampler2.ps1"]
usage_scenarios: ["замереть дисковый трафик или faults во время прогона", "разобрать, откуда берётся фиксированная цена узла", "написать сэмплер системных счётчиков на этой машине"]
---

`Get-Counter '\PhysicalDisk(_Total)\Read Bytes/sec'`, `'\Memory\Page Reads/sec'`, `'\Process(x)\Working Set'` на этой
Windows (ru-RU) **не находят счётчики и возвращают пустоту**, из-за чего все колонки лога получаются нулевыми —
в том числе во время загрузки 76 ГиБ весов, где нуль физически невозможен. Молчаливые нули легко принять за
«диска нет».

**Why:** имена категорий и счётчиков в реестре производительности локализованы; не-локализованные пути не
резолвятся, а `-ErrorAction SilentlyContinue` это прячет.

**How to apply:** брать классы `Win32_PerfFormattedData_*` через `Get-CimInstance` — они не локализованы:
`Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='_Total'"` → `DiskReadBytesPersec`,
`Win32_PerfFormattedData_PerfOS_Memory` → `PageReadsPersec`, `CacheBytes`, `AvailableBytes`,
`Win32_PerfFormattedData_PerfProc_Process -Filter "Name='llama-server'"` → `WorkingSet`, `PageReadsPersec`.
Класса `Win32_PerfFormattedData_PerfDisk_PhysicalMedia` на этой сборке нет (0 объектов) — только `PhysicalDisk`.
Рабочий сэмплер: `.qwen\tmp\hipprobe\io-sampler2.ps1`. Второе правило: перед тем как делать вывод по счётчику,
проверить его на заведомо ненулевом окне (загрузка модели, чтение большого файла).
