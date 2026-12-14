---
name: audit-of-missing-lines-is-file-scoped
description: A fork line missing from a merged file usually means upstream moved that code to another file, so grep the whole tree before calling it lost
type: feedback
category: common_pitfall
keywords: ["merge audit", "deltacheck.py", "markcount.py"]
usage_scenarios: ["Auditing a master merge for lost fork code", "Deciding whether a fork hook survived upstream rework"]
---

A line-level or marker-level audit of a merge (`.qwen\tmp\deltacheck.py`, `markcount.py`, `markdiff.py`) is file-scoped, so it reports
"lost" for every place upstream moved code to another file. On 2026-12-12 three such reports were false: GDN/SSM cache fusion
(`ggml-cuda.cu` -> new `ggml-cuda/fusion.cu`), `server_prompt_cache` with the fork's prompt-cache API (`server-task.h` ->
`server-slot-sched.h`), and the UI (`tools/ui` -> `ui/apps/chat`). Two were real: `mmid.cu` where upstream grew the same feature
(`b94959a64`), and `swa_reuse_shared_fork` which upstream made unconditional for every SWA cache (`ce94c097b`), leaving a set-but-unread flag.

**Why:** the audit compares one path against HEAD; a rename or split looks exactly like a deletion, and a genuinely superseded fork
feature also looks like a deletion. Only the tree-wide grep separates them.

**How to apply:** for every MISS/GONE, grep the whole worktree for the distinctive identifiers of that block (not the file). Present
elsewhere -> record the move in FORK.md. Absent -> check `git log -S <symbol>` on the upstream range for a commit that grew the same
behaviour before restoring the fork's version by hand.
