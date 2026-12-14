---
name: reference-arm-worktree-must-be-clean
description: Before building a comparison arm in an existing git worktree, run git status there - an abandoned merge leaves conflict markers that fail the compile with errors that look like real code bugs
type: feedback
category: common_pitfall
keywords: ["git worktree", "win-qsa arms", "00-build.bat"]
usage_scenarios: ["Setting up a build of an older revision to compare against", "Diagnosing C2059/C1004 in a file that builds fine elsewhere"]
---

A `git worktree` that sits next to the working one is not necessarily a clean checkout of its commit: it can hold a
merge someone started and abandoned. On 2026-12-12 `wt-ref-1210` (HEAD at the pre-merge fork tip) had `MERGE_HEAD` of
`757b728aa`, 3411 files in its index, 126 unmerged paths and `<<<<<<< HEAD` markers inside
`vulkan-shaders-gen.cpp`. `00-build.bat` there died with 31 errors (C2059 `<<`, C2143, C2365 redeclaration, C2447
"missing function header", C1004 at end of file) - shapes that read like a broken toolchain or a bad compiler, in a
file that compiles in every other tree.

**Why:** a worktree's HEAD says nothing about its index or its working files. The compiler reports the markers as
ordinary syntax errors, and nothing in the build log names the merge.

**How to apply:** before building an arm in a worktree, `git -C <worktree> status --porcelain | find /c /v ""` and
`git diff --name-only --diff-filter=U` there; if either is non-zero, create a fresh `git worktree add --detach <dir>
<tag>` instead. Do not clean or resolve the abandoned tree - it is someone's unfinished work; put the new arm in a
new directory and say in the runbook why the old one is unusable.
