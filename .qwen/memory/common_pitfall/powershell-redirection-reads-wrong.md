---
name: powershell-redirection-reads-wrong
description: On this Windows box PowerShell > writes UTF-16 so Select-String finds nothing, and %ERRORLEVEL% inside cmd /c expands before the run, faking a green exit code
type: project
category: common_pitfall
keywords:
  - "PowerShell UTF-16 redirect"
  - "Select-String -Encoding Unicode"
  - "%ERRORLEVEL% раньше запуска"
  - "cmd /c && делить команды"
usage_scenarios:
  - ["capture native tool output to a log", "read exit code of a batch run"]
---

Two redirection traps on this Windows box (win32, cmd.exe shell):

1. PowerShell `>` writes UTF-16. `Select-String -Encoding UTF8` on such a file finds nothing.
   Capture native output with `cmd /c "... > file"`, or read the file with `-Encoding Unicode`.
2. In `cmd /c "thing.bat > log 2>&1 & echo exit=%ERRORLEVEL%"` the `%ERRORLEVEL%` substitution happens
when the whole line is parsed, before the command runs, so the echo prints the previous command's code -
which can show green where the run returned 1.

**How to apply:** separate with `&&` inside `cmd /c`, and read `%ERRORLEVEL%` in a separate line or call.
