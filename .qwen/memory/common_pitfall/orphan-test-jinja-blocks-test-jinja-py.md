---
name: orphan-test-jinja-blocks-test-jinja-py
description: ctest на Windows виснет на test-jinja-py из-за осиротевшего процесса test-jinja из предыдущего теста, лечится taskkill по PID
type: project
category: common_pitfall
keywords: ["test-jinja-py", "ctest hang", "test-jinja", "WindowsApps python"]
usage_scenarios: ["ctest идёт аномально долго на одном тесте", "test-jinja-py красный без текста ошибки", "разбор красных ctest после мержа"]
---

На этой машине `test-jinja-py` виснет (684 с до снятия, воспроизведено дважды в прогоне
`.qwen\tmp\ctest-final-1219b.log`): после зелёного `test-jinja` остаётся процесс `test-jinja` с ~1 с
процессорного времени, он держит канал, через который `test-jinja-py` ждёт ответ. Признак - ctest стоит на
одном номере, а `Get-Process` показывает лишнее `test-jinja`. Лечится `taskkill /PID <n> /F`, прогон
идёт дальше сразу.

**Why:** падение виснет, а не падает, поэтому в списке красных `test-jinja-py` появляется без текста
ошибки и его читают как находку прогона.

**How to apply:** красный `test-jinja-py` в полном ctest сначала сверяют с временем теста (сотни секунд -
это виснa, не ошибка) и с наличием осиротевшего процесса; к CUDA и к правкам в `src/` это не относится -
`test-jinja` собирается без CUDA. Три теста с меткой `python behavior` (`test-jinja-py`,
`test-conversion-fp8`, `test-kv-cache-scales`) краснеют и сами по себе, когда в `PATH` заглушка
`WindowsApps` вместо настоящего `python`.
