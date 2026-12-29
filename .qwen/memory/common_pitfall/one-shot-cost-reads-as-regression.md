---
name: one-shot-cost-reads-as-regression
description: Two measurement traps on this machine that fake a regression - first-process shader pipeline compile attributed to an op, and averaging 2 graphs hiding one cold graph
type: project
category: common_pitfall
keywords:
  - "первый прогон платит пайплайнами"
  - "среднее по 2 графикам не измерение"
  - "GGML_VK_PERF_LOGGER warm shader cache"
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

**How to apply:** for any change that alters a matmul route, the first profile is unreadable - only the
second (warm driver shader cache) counts. Never average over 2 graph instances; read graphs individually
(`.qwen/tmp/wone.py`).
