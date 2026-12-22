---
name: qwen-file-history-restores-uncommitted-files
description: Хост Qwen Code хранит резервы правленых файлов в C:\Users\<user>\.qwen\file-history\<сессия>\<хеш>@vN, ими и восстанавливать незакоммиченное
type: project
category: tool_experience
keywords: ["file_history_snapshot", "trackedFileBackups", "file-history", "восстановление файла"]
usage_scenarios: ["случайно обнулён или испорчен файл вне git", "надо откатить файл к состоянию утром", "нужно узнать, как файл выглядел до правок"]
---

Qwen Code на Windows пишет резервные копии каждого правленого инструмента в
`C:\Users\<user>\.qwen\file-history\<sessionId>\<16-символьный хеш>@vN` (N растёт; копия лежит со своим
размером и временем). Соответствие «путь файла -> копия» лежит в транскрипте сессии
`C:\Users\<user>\.qwen\projects\<проект>\chats\<sessionId>.jsonl` в записях
`subtype: file_history_snapshot` -> `systemPayload.snapshots[].trackedFileBackups` (ключ - относительный путь,
значение - `backupFileName`, `version`, `backupTime`), а сама копия относится к моменту перед ближайшим проголом
и может быть новее последней сохранённой версии.

**Why:** рабочие файлы этого цикла (отчёты в `scripts/win-qsa/logs/`) не стоят в git, `git checkout` и история
VS Code (`%APPDATA%\Code\User\History`) для них пусты - инструмент правки пишет мимо редактора.

**How to apply:** файл испорчен - не пересоздавай его по памяти. Пройтись по `.jsonl` строкой
`ConvertFrom-Json` с фильтром `file_history_snapshot` и имени файла, взять самый свежий `backupFileName`,
скормить его `Copy-Item -LiteralPath` (имя с `@` - обычный файл, литеральный путь обязателен). Дальше
сверить `Compare-Object` резерва с тем, что получилось: расхождение должно быть равно ровно тем правкам,
которые ты делал после снимка. Копии чистит хост, руками их не трогать.
