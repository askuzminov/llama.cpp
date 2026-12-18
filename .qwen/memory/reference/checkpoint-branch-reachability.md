---
name: checkpoint-branch-reachability
description: Ветку отказа чекпойнта спекуляции в сервере нажимают только рекуррентная модель плюс draft-simple; MTP-голова её не открывает
type: reference
category: tool_experience
keywords: ["use_ckpt_tgt", "need_n_rs_seq", "LLAMA_SERVER_DEBUG_CKPT_FAIL", "draft-simple", "COMMON_CONTEXT_SEQ_RM_TYPE_FULL"]
usage_scenarios: ["писать тест на отказ восстановления чекпойнта", "выбирать модель для руки по чекпойтам спекуляции", "разбирать почему ветка сервера не сработала"]
---

`use_ckpt_tgt` в `post_decode` (`tools/server/server-context.cpp`) true только при
`can_seq_rm == FULL`, либо при RS и `n_draft > llama_n_rs_seq()`. `need_n_rs_seq`
(`common/common.h:428`) задаёт окно только для MTP/EAGLE3/DFLASH/DSPARK/DFLASH2/LILICORR.
Дальше `common_context_can_seq_rm` (`common/common.cpp:1594`): рекуррентное состояние и нет
окна RS -> FULL, окно есть -> PART, обычная attention-модель со снятием части -> PART.

**Why:** выходим - модель с рекуррентным состоянием и черновиком `draft-simple` (окна RS не просит)
даёт FULL и чекпойты на каждом отвергнутом черновике. Пара MTP с `--spec-draft-n-max 3` и
`llama_n_rs_seq` 3 даёт PART: условие `n_draft > n_rs_seq` не выполняется, чекпойтов нет вовсе -
на ней ветку не проверить. Модель с окном внимания (window) тоже не подходит.

**How to apply:** рука - `tinyLFM3-Omni-for-testing-Q2_K` (`ggml-org-dev/tinyLFM3-Omni-for-testing-gguf`),
`--model-draft` та же, `--spec-type draft-simple`, `--spec-draft-n-min 2 --spec-draft-n-max 6`,
`-fa off`; жадная копия текста отвергает не каждый черновик, нужен `temperature 0.7 top_k 40`.
Отказ нажимается ключом `LLAMA_SERVER_DEBUG_CKPT_FAIL=N` (счётчик общий у обоих мест, черновой
контекст грузит состояние раньше - точек в сервере два, а ключом достижима одна). Постоянная
стража - `test_checkpoint_that_does_not_go_back_ends_the_slot` в
`tools/server/tests/unit/test_decode_failure_fork.py`. Контроль на сборке без правки: стража красная
на `assert refused` (пусто) - тест держит именно правку, а не собирается сам по себе.
