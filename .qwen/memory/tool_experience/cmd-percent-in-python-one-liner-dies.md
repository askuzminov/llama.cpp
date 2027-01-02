---
name: В bat-файле % в python -c съедает переменные окружения - проверку рига писать .py-файлом
description: In a .bat under cmd.exe, `%8d` inside a `python -c "..."` one-liner is expanded as an (empty) environment variable, so the printed format and the quoting collapse and the check dies with a SyntaxError; write the probe as a .py file next to the .bat and call it
type: reference
category: tool_experience
keywords:
  - "% в bat съедает python -c"
  - "unterminated string literal из bat"
  - "проверка рига .py файлом"
  - "cmd.exe переменные окружения в %%"
usage_scenarios:
  - ["проверить сборку задач стенда без GPU", "написать обёртку .bat для python-проверки", "отладить падение однострочника в bat"]
---

В `.bat`-обёртке строка `python -c "... '%8d' ..."` не работает: cmd раскрывает `%8d` как (пустую) переменную
окружения, из-за чего формат и кавычки однострочника схлопываются и проверка падает с `SyntaxError: unterminated
string literal`. Проверки, где нужен формат вывода, писать отдельным `.py`-файлом рядом с обёрткой и звать его
(`python "%~dp0tasks-check.py"`), а `.bat` оставить тонким.

**Why:** 31.12.2026 так умерла проверка новой задачи декода в `scripts\win-qsa\_qa.py` - сам код был исправен
(`py_compile` прошёл), сломался только способ его проверить.

**Как применять:** Правило выше.
