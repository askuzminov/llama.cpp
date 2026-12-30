---
name: one-shot-cost-reads-as-regression
description: Four measurement traps on this machine that fake a regression - first-process shader compile attributed to an op, averaging 2 graphs hiding one cold graph, one ubatch printing two perf-logger blocks (target plus MTP head) at the same n, and the first arm of a multi-arm profile paying 3x on the CONT copies
type: project
category: common_pitfall
keywords:
  - "первый прогон платит пайплайнами"
  - "среднее по 2 графикам не измерение"
  - "GGML_VK_PERF_LOGGER warm shader cache"
  - "GGML_VK_PERF_LOGGER два блока на убатч"
  - "block_kind цель и голова"
  - "cold graph средний мс"
usage_scenarios:
  - ["read a perf profile after a path change", "judge a matmul route change"]
---

Two one-shot costs on this machine fake regressions in profiles.

1. Shader / pipeline compile: `GGML_VK_PERF_LOGGER` attributes compile time to the op that creates the
pipeline, not to a separate line. The first graph after a new code path can report 20x+ the steady cost
(observed 833.01 and 763.18 ms over 96 calls for `DSV4_HC_PRE`, `logs/profile-20261119-171157`).
2. Cold graph inside an average: a profile showed 46.46 ms per graph vs 8.15 because one cold graph of
174.9 ms averaged with a 2.88 ms graph. The repeated profile gave 7.16 and 2.78.

The same trap hides in a ubatch size that appears **once** in the process (the tail of a prompt), 29.12:
`MUL_MAT q8_0 m=320 n=90 k=10240` read 1.337 ms/call over 96 calls as the tail of a 4010-token prompt, while the
same shape measured at a size that repeats (44 ubatches) costs **0.283 ms/call**. A shape seen once is not a
kernel measurement.

3. One ubatch is **two** `GGML_VK_PERF_LOGGER` blocks: the target graph and the MTP head both print `n=90`, so a log
   of 87 ubatches holds 174 blocks and diffing block 0 against block 5 compares a head graph with a target one. That
   mixup invented a 780 ms cost at n=53 (the target block costs 383.85 ms, the head 2.95 ms). Split by
   `block_kind` in `scripts/win-qsa/_qa.py` (an expert matmul per layer = target, one = head) - `.qwen\tmp\hipprobe\perflog.py`.
   Once split, the one-time cost is real but small and not a pipeline compile: the first compute of each graph shape
   pays once per process (190 ms of the prompt graph, 82 ms of decode, 44 ms of a verify), it lands on an arbitrary
   node (three dense shapes in the prompt graph, `DSV4_HC_PRE` in decode), it is inside the device timeline (submit
   648.80 vs 642.35 logged, host gap 6.45 ms, same as steady, so no shaderc/`vkCreateComputePipelines`), and the QA
   warm request pays it before anything is measured. Stock `--warmup` does not.

4. The **first arm** of a multi-arm `03-profile` run pays the continuation copies (`CONT`) about three times more per
   call than every later arm, on each call rather than once: 0.4665 ms/call x 304 calls = 141.8 ms of an 8-token verify
   against 0.1556/0.1474 in the later arms (`logs/profile-20261230-010655`, 30.12). It is not the gate under test - the
   arm with the same env as the first one (`baseb`, run last) reads 137.26 ms where the first read 235.00, and `per
   token` 44.01 against 38.9-39.3. Totals, verify ms and per-token of the first arm are unreadable; the per-shape op
   rows are fine, so read the change off the rows and put the run order first in ABBA anyway.

**How to apply:** for any change that alters a matmul route, the first profile is unreadable - only the
second (warm driver shader cache) counts. Never average over 2 graph instances; read graphs individually
(`.qwen/tmp/wone.py`). To tell a rare-size artifact from a kernel cost, make the size uniform and re-measure:
`set "DECARGS=-fit off -b 16384 -ub 90"` with `03-profile.bat` gives ~8400 calls of the shape instead of 96,
and the one-shot washes out (`.qwen\tmp\hipprobe\nscan.py` prints the price of one shape at every N the log
measured, `.qwen\tmp\hipprobe\ubtiming.py` the wall time of every ubatch, `.qwen\tmp\hipprobe\blockdiff.py` two
blocks of one kind per op, `.qwen\tmp\hipprobe\pairwall.py` wall against device for the same computes).
