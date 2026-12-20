# Слияние master 12.19

`git merge --no-commit origin/master` в worktree `..\wt-merge-1219`, ветка `merge/master-1219` от `cache`.
Апстрим: 271 коммит после `06e5baa97` (на момент старта `50e24fd01`; мастер за день ушёл с `53e4a1aa6` - перед
коммитом ещё раз `git fetch` и переснять список конфликтов). Конфликтов `git` дал 31 файл, 91 область.

`python ..\llama.cpp\.qwen\tmp\conflict-hunks.py <файл...>` печатает области конфликта из этого worktree
(переменная `WT` вверху скрипта, `HUNK_CTX` - контекст). `python ..\llama.cpp\.qwen\tmp\conflict-count.py` -
сколько областей и строк в каждом файле.

## Решено и в индексе (19 файлов)

- `ggml-cann.cpp`, `ggml-opencl.cpp`, `ggml-openvino.cpp`, `ggml-webgpu.cpp`, `ggml-metal-device.m`: апстрим добавил
  в `supports_op` проверку `op->type != GGML_TYPE_F32` (шейдеры пишут F32) - она независима от наших guard'ов про
  вес-масштаб (`src[3]`) и вектор пропуска (`src[5]`), остались обе. Проверка в том же месте - причина конфликта.
- `ggml-backend.cpp`: наш счётчик `n_reserve++` и лог перерезервирования рядом с апстримовым `on_realloc`.
- `ggml-alloc.h`: наш `ggml_gallocr_get_n_realloc` + апстримовы `ggml_gallocr_new_child` и `can_reuse`.
  Наш счётчик и апстримов `pool->gen` означают одно и то же - кандидат удалить наш (очередь в `FORK.md`).
- `ggml-alloc.c`: ранний выход апстрима для `size == 0` раньше нашего пика-хука (пустой тензор нечего заносить в
  пик); в `needs_realloc` наш лог в stderr поставлен в апстримовы же ветки `n_nodes` / `n_leafs` и в новую ветку
  "буфер освобождён другим аллокатором" - в Release апстримовы `GGML_LOG_DEBUG` молчат, наш лог и был причиной правки.
- `common/common.h`: наш `n_ctx_checkpoints = -1` (в базе было 32, значит это наше расхождение) + новый апстримов
  `kv_unified_preempt = true`. Два механизма на один триггер - см. очередь в `FORK.md`, промерять вместе.
- `ggml-vulkan-types.h`, push-constants: наши поля и апстримовы FP8-поля вместе. `fusion_flags` оставлен ПЕРЕД
  апстримовыми `stride_a_k` / `stride_scale` / `a_index_size`: в шейдере те объявлены под `#ifdef DATA_B_F8_E4M3`,
  и после них смещение `fusion_flags` зависело бы от того, собран ли FP8. То же в `.comp` и в `-push-constants.h`.
- `flash_attn_cm2.comp`: шаг цикла апстрима `j += j_step` вместе с нашим выходом по `fa_sparse_tail`. Проверить на
  395 разреженный FA с `j_step > 1`: выход теперь срабатывает только на посещённых тайлах, лишние тайлы маска всё
  равно обнуляет, но промер `01-check`/`04-micro` это обязан увидеть.
- `llama-memory-recurrent.cpp`: ранний выход апстрима `io.layout_only()` идёт первым, наш `rec_flatten` за ним.
- CUDA `mmvq.cu`: апстрим сам добавил проверку `nrows_dst`, наш дубль снят (и проверка `use_gate` в редукции тоже
  оказалась у него).
- CUDA `quantize.cu`, `mmq-few.cu`: взято апстримово целиком. Их ядро теперь шаблонно по `type_dst` и у него две
  ветки - bitmap по токенам и новое hash-ядро, которое повторные `ids` внутри токена умеет (это ровно то, ради чего
  мы считали записи, а не токены). Проверить на 3090: `test-mul-mat-id-skip-fork` и `test-moe-cache-fork` - если
  hash-путь даёт то же обнуление строк, наше расхождение в этом месте снимается.
- `tools/server/README.md`: наши строки про `-cram`/спилл + три новые строки апстрима про `-cdisk`; в строке
  `-cdisk` сказано, что у форка есть второй механизм и очередь решает замером.
- **Оп-тесты перенесены в расщеплённый файл апстрима** (`git rm tests/test-backend-ops.cpp`,
  `git rm tests/test-backend-ops-fork.inc`). Группа `TEST_GROUP_FORK`, имя `"fork"`, `-g fork` прогоняет нашу
  матрицу. Один файл не получился: базовые классы апстрима теперь локальны для файла группы, поэтому
  `tests/test-backend-ops/fork.cpp` - свои кейсы (20 классов от `test_case`), а `fork-{gemm,attention,fusion,other}.inc`
  подключены в конце соответствующего файла апстрима одной строкой - там нужны `test_mul_mat`, `test_mul_mat_id`,
  `test_dsv4_hc`. Все наши кейсы обёрнуты в `test_fork<T>` (`common.h`) - она наследует конструктор и объявляет
  группу `fork`, иначе `--check-groups` требует перенести кейс в файл группы его оперы. Внутри наших классов правки
  апстримовых классов перенесены туда, где они теперь живут: `sparse_blk`/`sparse_grp` в `test_flash_attn_ext` и
  `init_tensor_kq_mask_sparse`, `gate_cont` + `op_flops` + `test_graph_optimize` в `test_mul_mat_fusion`, `K` и
  `tail_reader` в `test_gated_delta_net_cache_fusion`, `norm` в `test_dsv4_hc_post`, бит `1 << 5` в `test_concat`,
  `test_graph_optimize` в `test_case::run` (`common.cpp`). Проверено: `--check-groups` - 35224 кейса в своих файлах;
  число кейсов по каждому классу совпадает с HEAD (сверка `new test_X(` по HEAD `.inc` против пяти новых файлов),
  отличие одно - добавлен `test_mul_mat_fusion` с `gate_cont`. Отдельно: в HEAD кейс со `skip = true` был заменён на
  `gate_cont` (комментарий над ним всё ещё "with skipped slots" - похоже на случайность); здесь строка апстрима
  про `skip` вернулась как была, а `gate_cont` стал отдельным кейсом, то есть покрытие строго больше обоих.
  `static_assert(GGML_OP_COUNT == 101)` у апстрима стал 103 - наших опер осталось два,
  `GGML_OP_FLASH_ATTN_LIST` и `GGML_OP_GATED_DELTA_NET_LAZY`, оба заведены в `test_op_group()`.

## Свежесть апстрима

Мерж идёт против `MERGE_HEAD` = `50e24fd01`. На 19.12 `origin/master` ушёл на три коммита дальше:

```
8f3abefc7 llama: re-create the KV cache when flash attention resolves to disabled (performance and layout bug) (#26460)
3e3b48794 server : report allocated n_ctx as context_length in router /v1/models (#34276)
d01252fb5 mtmd : use BF16 accumulation in the muse-glimmer graph (#35195)
```

Середина мержа - не время менять цель: разрешённые области считаются от `50e24fd01`, и переезд на `8f3abefc7`
обнулил бы работу. Эти три коммита вливать отдельным мержем после гейтов этого. Первый трогает пересоздание KV при
выключенном flash attention - это рядом с нашей QSA-маской и `seq_cp`, второй - в `tools/server`, где у нас слоты и
кэш промптов.


## Разбор конфликтов

### Вулканские шейдеры: два места, которые сборка не поймает

`vulkan-shaders-gen.cpp` и `CMakeLists.txt` вулкана разобраны (наш список регистраций плюс новый апстримов, против
апстрима 0 удалённых строк в обоих файлах), но апстрим переварил саму подачу шейдеров: статическая glslc-подготовка
и макросы `GGML_VULKAN_COOPMAT_GLSLC_SUPPORT` / `GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT` удалены, теперь шейдеры
компилируются в рантайме, а вариантные спеки держатся в тех же символах `*_data`. Отсюда два места вне разбора
конфликтов:

1. `ggml/src/ggml-vulkan/fork/ggml-vulkan-fork.cpp:36` передаёт `shmem_probe_data` и `coopmat_*_probe_cm1_data`
   прямо в `createShaderModule`. В новой схеме апстрима в этих символах лежит НЕ SPIR-V, а спектр варианта - значит
   probes надо получать через `ggml_vk_compile_variant()`, как это делает апстрим для своих вариантов.
2. Те же два макроса всё ещё гейтят наш код в `ggml-vulkan.cpp:4908`, `:5007` и в `fork/ggml-vulkan-fork.cpp`, а
   определены они теперь нигде. Наших coopmat1/int8-dot путей просто не будет в бинарнике: не ошибка сборки, а тихое
   исчезновение маршрута. Заменять на то, чем апстрим гейтит варианты сейчас (рандовый probe + `ggml_vk_compile_variant`).

Оба - правка после аудита Vulkan, не раньше: аудит читает эти же файлы.

### Сервер разобран, но два кэша теперь живут вместе

`server-context.cpp`, `server-slot-sched.{cpp,h}` - все 12 областей. Дисциплина RAM осталась нашей
(`free_ram`/`evict_for_reserve`/`ram_outside`/`counted()`/`unspill_state`), `load()` взял новый сигнатур
`n_ctx_slot` и попытку чтения с диска апстрима, состояние по-прежнему выбирает наш `find_best`/`find_best_fork`.
Порядок, который важно не потерять: наш `unspill_state()` идёт ДО апстримовской проверки
`has_draft_state != (ctx_dft != nullptr)` - у выгруженного состояния `drft` пустой, и проверка сначала выбросила бы
восстанавливаемое состояние; в новый апстримовый путь отказа добавлен `erase_spill(*it_best)`, чтобы не осиротел файл
разгрузки. Флаги не сливались: наши `--cache-spill-mib`/`--cache-spill-dir` и три апстримовых `--cache-disk*`
существуют отдельно.

Что из этого следует для этапа «сравнить кеши»: у нас теперь два дисковых хранилища одного и того же состояния -
наш spill и апстримовый `--cache-disk`. Пути вытеснения RAM у форка (`free_ram`/`evict_for_reserve`/`drop_resident`
в `fork/server-task-fork.cpp`) на диск апстрима не писали, поэтому апстримовый
`tools/server/tests/unit/test_cache_disk.py::test_cache_disk_ram_eviction` обязан быть красным - это чинится с
доказательством прогона. Мерить надо три руки: только наш spill, только `--cache-disk`, и оба вместе.

Отдельно, это НЕ решение мержа: апстрим в `find_better()` заменил отсечение `f_keep_cur < 0.25f` на `is_better_match()`,
а наши `find_best()` (рука `LLAMA_CACHE_BEST=0`) и `find_best_fork()` остались со старым отсечением, то есть
`has_better()` стал чуть снисходительнее самого выбора. Решение за владельцем, по замеру.

### CUDA закрыта, но с одной перенесённой правкой в новом файле

Апстрим не просто правил CUDA - он её разобрал: `common.cuh` разложен на `common-arch/-context/-fastdiv/-float/-launch/-math/-reduce.cuh`,
а весь mul-mat раздел `ggml-cuda.cu` переехал в новый `mm.cu`, где `ggml_cuda_mul_mat_cublas` теперь возвращает `bool`.
Такие переносы конфликтом не выглядят, поэтому наши строки в них теряются молча: блок отчёта `GGML_CUDA_BLAS_ONLY`
(дедуп через `unordered_set` + `GGML_LOG_WARN` по каждому matmul, ушедшему в cuBLAS) уехал в `mm.cu` без нас - его
переносят следом, вместе с аудитом всего перенесённого раздела.

Что уже точно на месте: `ggml_cuda_blas_only()` в `common.cuh` (его читают `mmq.cu:417`, `mmvq.cu:319/356`,
`mmq-few.cu:1706`), очистка HIP `staged_host_buf`/`staged_stream` из деструктора стоит ПЕРЕД нашим выходом по
эластичному диапазону, `ggml_cuda_timing_fork_end` - перед их `convert_scratch_clear()`. Против `origin/master` в
`ggml-cuda.cu` удалена ровно одна апстримовая строка - `GGML_LOG_ERROR("%s: %s failed\n", ...)`, которую мы сами
когда-то заменили дамп узла с смесями; в `common.cuh` не удалена ни одной.

На 3090 смотреть отдельно: наш `GGML_HINT_IDS_REPEAT` отсекает только неквантованные `src0`, поэтому новый путь
апстрима `MUL_MAT_ID` на `F8_E4M3` остаётся разрешённым - намерение форка не изменилось, но взаимодействие новое.

Аудит перенесённого кода (каждая наша `+`-строка ищется по всему дереву, не только по своему файлу) нашёл ещё три
вещи, и все три - не про стиль. Проверены чтением построчно, компиляции CUDA здесь нет:

- `mmvq.cu` не собирался бы: у апстрима `nrows_dst` теперь параметр ядра (`mmvq.cu:781`), а наше локальное
  `const uint32_t nrows_dst` осталось в той же области. Наше удалено - граница та же (для пути с ids ленчер даёт
  `ne0`, для непрерывного dst `stride_channel_dst == nb[1]/ts == ne0`), и апстрим заодно закрывает multi-GPU split.
  В файле теперь одно определение на уровне ленчера (`mmvq.cu:1869`).
- `quantize.cu` писала за dynamic shared memory: наше ядро с подсчётом использований живёт вlayout
  `n_uses`/`pair0`/`n_seen` + 2 скаляра = `3*n_experts + 2` int (`quantize.cu:872-875`), а размер рядом был взят у
  апстрима (`2*n_experts + 1`). Теперь `nbytes_shared = (3*n_experts + 2)*sizeof(int)` (`quantize.cu:1360`).
  До правки каждый не-hash `MUL_MAT_ID` писал за выделенное.
- `mmq-few.cu` резервировала `pairs` и `src1_q` по капy `npairs_max` от `n_tokens`, а он верен только bitmap-ядру;
  с нашим ядром эксперт может использоваться несколькими слотами одного токена. Считается от `nentries =
  n_tokens*n_expert_used` (`mmq-few.cu:1577-1587`); гейт `should_use_mmq_fork` пересчитан под 3 int + 2 скаляра,
  иначе он пропускал конфигурации, на которых ленчер падал в `GGML_ASSERT`.

Открытое по CUDA, решать замером на 3090, не мержем: ветка `!use_hash` у нас почти недостижима (hash берётся, пока
`n_expert_used <= 1024/n_tokens`), а hash-ядро апстрима считает именно использования - то есть для реальных
конфигураций наше расхождение в `quantize.cu`/`mmq-few.cu` апстрим закрыл сам. Прежде чем объявлять его снятым и
что-то убирать, прогнать `test-mul-mat-id-skip-fork` и `test-moe-cache-fork` на CUDA.



### Vulkan закрыт

0. `ggml-vulkan.cpp` - все 40 областей разрешены, файл в индексе. Что при этом поехало и это надо проверить на 395:
   - апстрим разобрал `ggml_vk_mul_mat` на селектор `ggml_vk_mul_mat_path()` + `switch`, поэтому наши ранние ветки
     слияний (`fused_mm_headsum`, `fused_mm_hc_pre`, `fused_mm_q_norm`, `fused_mm_relu`) и ветка
     `ggml_vk_fork_mm_f16reg_verify` теперь стоят в начале `ggml_vk_mul_mat` ПЕРЕД `switch` - проверит, что слияния
     вообще по-прежнему включаются (`MUL_MAT_RELU`, `MUL_MAT_Q_NORM`, `HC_POST_NORM_MIX` на qwen4exp);
   - потолок широкой строки vec переехал внутрь апстримового `ggml_vk_use_mul_mat_vec` (он читал только
     `ggml_vk_mul_mat_vec_max_cols`);
   - `to_quant` в `ggml_vk_mul_mat_q_f16` теперь сам несёт вариант округления f16 (`pipeline_quantize_q8_1_x4_f16`),
     отдельного `to_q8_1` в этой функции больше нет - проверка пробы качества на `LLAMA_HC_F16`;
   - нарезка колонок по `mm_chunk_bytes` закрыта для fp8 (`!quantize_y_fp8`): смещения частей считаются по
     q8_1/f16/f32-шагу B, для fp8 они были бы неверны;
   - `ggml_vk_mul_mat_id_q_f16` у апстрима теперь возвращает `bool` (признак свёрнутого в шейдер weight scale) -
     наша подпись сохранила наши параметры, вызов GLU-ветки пишет результат в `folded`;
   - `ggml_vk_mat_vec_pipeline(ctx, dst, ..., quantize_y)` апстрима пришёл чистым хунком и сам выбирает `dmmv`
     (включая 64-битную индексацию), поэтому наших блоков `Check for mmq first` больше нет - от нас остались только
     `ggml_vk_fork_mmvq_quantize_pipeline` и `ggml_vk_fork_mmid_f16reg`.
1. `ggml-vulkan.cpp` - 12 областей из 40, все в fp8-ядре и в `ggml_vk_mul_mat_id_q_f16`. Разрешено 28. Порядок:
   сначала `#08` (подпись/возврат `ggml_vk_mul_mat_id_q_f16`, наших 24 против их 107) и `#09` (её тело), только потом
   `#12` - там наш вызов с `fused_scale`/`fused_dst`, а апстрим теперь присваивает результат в `folded`
   (`folded = ggml_vk_mul_mat_id_q_f16(...)`), то есть форма строки зависит от возвращаемого типа из `#08`. Остальное:
   `#01` (26/25), `#02` (186/8 - создание пайплайнов, наши `dsv4_hc_post_norm` и др. против их 8 строк), `#03`-`#05`,
   `#06` (20/9), `#07` (17/1), `#10` (30/1 - наш `ggml_vk_mul_mat_id_q_f16` хелпер), `#11` (12/8).
   Правила уже разрешённого: Ещё правила:
   апстрим вынес выбор vec-пайплайна в `ggml_vk_mat_vec_pipeline(ctx, dst, false, quantize_y)` (параметр
   `quantize_y` - выходной), наш блок `Check for mmq first` теперь переобъявлял бы `dmmv` - его брать у апстрима, от
   нас остаётся только `ggml_vk_fork_mmvq_quantize_pipeline(ctx, src0->type)` в `to_q8_1`;
   `ggml_vk_can_fuse_hc_post_gate` у апстрима сам делает `ggml_can_fuse_subgraph` + `ggml_check_edges`, наши явные
   проверки сверху выбрасывать;
   `ggml_vk_topk_moe_norm_pattern` получил 4-й параметр `plan` (у апстрима везде `true`), а наш предпросмотр списка
   паттернов остаётся нашим - в базе (`06e5baa97`) статические паттерны в этом `if` есть, убрали мы, потому что их
   покрывает `may_match`;
   потолок колонок vec (`ggml_vk_fork_vec_cols_wide`) надо перенести внутрь нового апстримового
   `ggml_vk_use_mul_mat_vec` - он пока читает только `ggml_vk_mul_mat_vec_max_cols`, без нас f32/f16/bf16 на 9-16
   колонок обратно уедут в coopmat (GUFO-395-20261112.md 13.14). Правила, которые из них следуют и которые надо держать в голове на
   остатке: параметр `fp8` идёт перед нашим `fusion_flags` (тогда вызовы апстрима не трогать вообще, а наши -
   править нам), а вот в `vk_mat_mat_push_constants` и `vk_mat_mat_id_push_constants` наш `fusion_flags` стоит
   ПЕРЕД их полями fp8 - те объявлены только под `DATA_B_F8_E4M3`, структура читается по смещению; `ggml_vk_matmul_id`
   всегда передаёт `fused_scale` (шейдер объявляет binding 5 ради совпадения нумерации), а binding 3 у fp8 - это
   `weight_scale` вместо `ids`, так что `ids_or_scale`; апстрим переименовал 6-й параметр
   `ggml_vk_mul_mat_q_f16` в `split_m`, внутри функции у него же `const bool disable_split_k = split_m;`, поэтому
   тело наших веток не переименовывать. Ещё: индекс по этому пути пересобран `git apply --3way` (стадии 1/2/3 теперь
   не те, что были у мержа) - сравнивать только с `HEAD:` и `origin/master:`, не с `:2:`/`:3:`. Плюс
   `ggml-vulkan/CMakeLists.txt` и `vulkan-shaders-gen.cpp`.
2. `ggml-cuda.cu` (3 области, наших 788 строк), `common.cuh` (1 область, наших 1158 строк) - читать против их new
   fp8/hash пути.
3. `llama-model.cpp` (наши 606 строк против их списка архитектур - память `upstream-arch-list-is-a-contract`),
   `llama-context.cpp` (4), `llama-graph.cpp` (2, их 82 строки вокруг нашего `graph_room_fork`),
   `server-context.cpp` (2: `7de71dc21` общий префикс между слотами и `a537382b2` pause/recompute),
   `server-slot-sched.{cpp,h}` (10 областей: их `571cefad8` дисковый кэш лёг на наши 123 строки кэша промптов).
4. Копии: `python scripts\fork\sync.py` и `--mark` на шесть копий против нового конца.

## Vulkan: что доделала сборка (19.12)

Класс опасности здесь тот же, что с пропавшими строками: апстрим ПЕРЕЕХАЛ код, и наш маршрут молча выключается, а
не падает. Четыре таких места нашёл компилятор или аудит, все закрыты.

1. Проб glslc больше нет: `GGML_VULKAN_{COOPMAT,COOPMAT2,COOPMAT2_DECODE_VECTOR,COOPMAT_MAINTENANCE1,INTEGER_DOT,BFLOAT16,FLOAT_E2M1,FLOAT_E4M3}_GLSLC_SUPPORT`
   не определяются нигде: апстрим убрал `test_shader_extension_support()` из `ggml-vulkan/CMakeLists.txt` и каталог
   `vulkan-shaders/feature-tests/`. У нас было 9 мест `#if defined(...*_GLSLC_SUPPORT)` - они собирались в ноль и
   молча выключали наши маршруты coopmat1, int8-dot, f16reg и mmvid. Теперь решение берётся из рантайм-флагов
   устройства (`device->coopmat_support`, `integer_dot_product`, `coopmat_bf16_support`, `coopmat2_decode_vector`)
   либо из макросов заголовка (`VK_KHR_cooperative_matrix`). Проверить на 395, что эти маршруты действительно
   включаются: `MUL_MAT_ID`/`MUL_MAT_ID_FUSION` на q4_K и q5_1 с `GGML_VK_MMID_F16REG_LOG=1`, int-coopmat на
   `GGML_VK_INT_COOPMAT=2`.
2. Символ шейдера сменил смысл. Генератор даёт `extern const char name_data[]` + `name_len`, и в `_data` лежит
   НЕ SPIR-V, а вариант-спека; собирает её `ggml_vk_compile_variant(size_t size, const char * data, ...)`
   (`ggml-vulkan-common.h:42`). Значит каждый `const void * data` у нас обязан стать `const char *`, и никто не
   должен отдавать `*_data` прямо в `createShaderModule`. Это и был рантайм-баг, который сборка не ловит:
   `ggml_vk_fork_run_probe` (`fork/ggml-vulkan-fork.cpp:17`) кормил драйверу текст спеки - теперь сначала
   компилирует вариант. Пробы `shmem_probe`, `coopmat_a_probe`, `coopmat_a_dup_probe`, `coopmat_c_probe` зарегистрированы
   в `vulkan-shaders-gen.cpp:810-813`, порядок аргументов `(variant, variant_len)` на всех четырёх вызовах верный.
3. `vk_mat_mat_push_constants` ровно 128 байт с четырьмя новыми fp8-полями, `static_assert` на 128
   (`ggml-vulkan-push-constants.h:53`) не даёт добавить своё. Наш `fusion_flags` лег в `union` со `stride_a_k`:
   `mul_mm.comp` и `mul_mmq*.comp` читают его там, где fp8-путь пишет `stride_a_k`, и только fp8-шейдеры
   (`mul_mm_f16reg`, `mul_mm_f8_cm1/cm2`) читают `stride_a_k` - то есть именно то расписание, которое диктует
   `#ifdef DATA_B_F8_E4M3`. В `ggml_vk_matmul` стоит `GGML_ASSERT(fusion_flags == 0 || fp8.weight_scale.buffer == nullptr)`,
   чтобы встреча двух маршрутов была падением, а не тихой порчей. У `vk_mat_mat_id_push_constants` наш `fusion_flags`
   остался отдельным полем перед fp8 - там fp8-шейдеры gating'ятся самим шейдером.
4. Зависимость узлов живёт теперь у апстрима. Новый `vk_epilogue_planner`
   (`ggml-vulkan-codegen.h:283-308`) получает предикат `std::function<bool(const ggml_tensor *, const ggml_tensor *)>`
   - по ТЕНЗОРАМ, а наш `node_srcs`-кэш был копией этого правила по индексам (в базе `06e5baa97` и у апстрима его
   нет - это наша надстройка). Держать два правила в одном проходе нельзя: расхождение в них молча меняет порядок
   узлов. Наша копия удалена, наши индексные вызовы идут через `is_src_of_idx`, который зовёт апстримово правило,
   а `ggml_vk_fork_keep_headsum`, `ggml_vk_fork_pull_nodes`, `ggml_vk_fork_find_mul_gate_add` (и статические
   `ggml_vk_find_headsum`, `ggml_vk_fork_q_norm_chain`) переведены на `std::vector<bool> & used`, как у апстрима.
   Это же место: апстрим перевёл 7-й параметр `ggml_vk_mul_mat_b_type` с `bool quantize_y` на
   `ggml_type quantize_type` (он несёт и `F8_E4M3`), поэтому `y_kernel_type` в `ggml_vk_mul_mat_id_q_f16` теперь один
   - наш override `f16reg` стоит перед вызовом апстрима и переехал вниз, к `quantize_type` (наш f16reg берёт только
   q4_K/q5_K/q5_1/q8_0, fp8 требует F8_E4M3 - пересечься не могут). Второй `const int NUM_TO_CHECK = 20;` внутри
   цикла удалён: значение теперь одно, на уровне функции, оно нужно нашему кэшу зависимостей.

## Что собрано в этом ворктри

Сборка `build-win` (VS 18 2026, Vulkan SDK 1.4.350, `-DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF`)
собрана целиком: `ggml-vulkan`, `llama`, инструменты, тесты и сервер - 0 ошибок. `ggml-vulkan.cpp` без единой ошибки;
9 предупреждений в нём - это 3 штучных вызова `IM2COL()` / `CREATE_CONVS( )` / `GDN_CM1_SHADER()` (C4003 на пустом
аргументе) и `ROUNDUP_POW2` (C4319), дословно строки апстрима, не наши. `build-test` без Vulkan больше не нужен:
файлы `ggml/` и `common/` больше не с маркерами. CUDA здесь не собирается (тулкита нет) - всё, помеченное
"проверить на 3090", осталось разрешённым чтением.

## Проверка после разрешения

Сборка Windows (VS 18, Vulkan SDK) в этом worktree, `01-check.bat`, `09-mask.bat`, пробы `QA_CHECK_CACHE` /
`QA_CHECK_ROOM`, `test-mul-mat-id-skip-fork`, `test-prompt-cache-spill`, `test-rs-rollback-fork` (он красный на
`qwen35-dense` и `kimi-k31-moe` и до мержа), `07-kld.bat` против `UPSTREAMREF` - и `UPSTREAMREF` в
`scripts/win-qsa/_config.bat` перед этим поднять до конца этого слияния. CUDA здесь не собирается: всё, что выше
помечено "проверить на 3090", разрешено чтением и на 395 не проверяется.

Руку для `07-kld` на поднятом `UPSTREAMREF` собирать в ЧИСТОМ ворктри под этот коммит, не в этом: `build-test` здесь
уже тёплый после наших файлов, и рука в том же каталоге молча поедет нашим деревом (память
`reference-arm-worktree-must-be-clean`).

Что уже снято с этого списка на 19.12: сборка целиком зелёная (см. "Что собрано"), `UPSTREAMREF` поднят до
`50e24fd01` - конца этого мержа, а не `bbad387cf`. Из трёх свежих коммитов апстрима (`8f3abefc7` пересоздание KV при
выключенном FA - рядом с нашей маской QSA и `seq_cp`, `3e3b48794`, `d01252fb5`) в этот мерж ничего не вошло: их
сливать отдельно, после гейтов.

Проверено статикой, чтобы не искать это руками после гейтов:
- все 34 llama-флага, которые гейты `scripts/win-qsa` подставляют в команды, есть в таблице аргументов исходников -
  апстрим за мерж ничего не переименовал и не снял (из 44 флагов 10 не llama: cmake, curl, taskkill);
- `CHECKOPS` в `_config.bat` (обе строки, и полная и урезанная) НЕ покрывает `GATED_DELTA_NET_REPLAY_LAYERS`:
  кейсы в `tests/test-backend-ops/fork.cpp:806` регистрируются всегда, а матчер `op_filter_entry_matches`
  (`tests/test-backend-ops/common.cpp:1046`) имя без скобок сравнивает ТОЧНО, поэтому запись `GATED_DELTA_NET` его
  не тянет. Так же было и до этого мержа - 4 кейса не прогонялись никогда. Запись добавлена в обе строки `_config.bat`,
  01-check с этого дня их гоняет;
- `server_prompt_cache::pop_oldest()` (`tools/server/server-slot-sched.h:425`, `.cpp:783`) после апстримового
  рефакторинга промпт-кэша остался без вызывающего. Публичный член апстрима - не трогать, но знать, что мёртвый код
  теперь наш.
- Python-тесты сервера разобраны офлайн (venv в репозитории, зеркало в `LLAMA_CACHE`, `-p forktests`,
  сборка `build-test`). Правку записей на диск при вытеснении агент проверял прогоном: `test_cache_disk_ram_eviction`
  до неё `assert 0 >= 1` (состояние ушло из RAM без файла), после - `saved prompt ... to disk` в логе и зелёный тест.
  Два падения рядом - НЕ от неё, и не из этого мержа:
  - `unit/test_cache_spill.py` не поднимал сервер в 12 кейсах из 14: `tools/server/tests/utils_fork.py:33` подставлял
    `--cache-disk <МиБ>` - это НАШ старый флаг, который мы сами переименовали в `--cache-spill-mib`
    (`common/fork/arg-fork.cpp:48`), а имя с мержа 1210 занято апстримовым `--cache-disk PATH`
    (`common/arg.cpp:1736`), и сервер отвечал `error while handling argument "--cache-disk": not a directory: 512`.
    На HEAD до этого мержа строка уже невалидна - красное приехало не отсюда. Поле харнеса переименовано в
    `cache_spill_mib` вместе с 12 записями в тесте, прогон на слитой `build-test`: было 12 failed / 2 passed за
    26.23 с, стало 3 failed / 11 passed за 13.85 с, и в командной строке сервера читается
    `--cache-spill-dir <tmp> --cache-spill-mib 512`. Три оставшихся падения (`written_on_shutdown`,
    `dir_shared_by_two_models`, `carries_checkpoints`) - все три `expected one spill file after a clean stop,
    got []`, то есть тот же terminate-класс, что ниже, а не новая регрессия;
  - 6 падений апстримового `unit/test_cache_disk.py` (restart, partial_match, similar_slot, broken_file,
    shared_dir, lora) требуют файл `.cache` ПОСЛЕ `server.stop()`. Граф `flush_prompt_cache` ->
    `prompt_cache->flush_to_disk` в слитом дереве совпадает с `origin/master` слово в слово (те же три места:
    `server-context.cpp:1420/1431/1435`, `server-slot-sched.cpp:777`), а зовётся он только из `destroy()`;
    `utils.stop()` на Windows - `TerminateProcess`, деструкторы не выполняются, а обработчик SIGTERM
    (`server.cpp:401-431`) здесь вообще не ставится. Тот же структурный класс, что `spill x3` в памяти
    `server-pytest-offline-windows`: на Linux те же тесты проходят, потому что SIGTERM ловится. Контрольная сборка
    без нашей guard-строки даёт ровно тот же набор - 6 failed, 5 passed. После правки харнеса - тот же набор и те
    же 6 failed / 5 passed за 9.28 с: переименование нашего поля апстримовым тестам не мешало, у них значение
    совпадало с самим собой в двух копиях флага.

## 01-check после мержа: наши фьюжны Vulkan молчали (19.12)

Первый прогон гейта на слитом дереве (`check-20261219-194616`) красный на пяти оп-секциях и одном юнит-тесте:
`RMS_NORM_SCALE` 6/15, `RMS_NORM_MUL_SIGMOID_MUL` 2/9, `DSV4_HC_POST` 25/32, `MUL_MAT_FUSION` 1686/1692 (падает
только `n_embd=128,n_ff=256`, и в int8, и в glu0), `MUL_MAT_Q_NORM` 11/13 и `test-mul-gate-add-fork` (`FAIL 7`).
Метка падения везде на дополнительном операнде - `[ADD]`, `[MUL]`, `[SCALE]`, то есть у склеенной цепочки теряется
addend / scale / gate.

Причина - сгенерированный эпилог апстрима. Мерж принёс `ggml_vk_fuse_epilogue`, и встал он ПЕРВЫМ в лестнице
склейки (комментарий апстрима: "Generated epilogues take precedence over the hand-written fusions they overlap
with"), а наши `ggml_vk_fork_fuse_*` идут в else-if после него. Сгенерированный эпилог забирает ровно те цепочки,
которые покрывает форк (`rms_norm`+`scale`, `rms_norm`+`mul`+`sigmoid`+`mul`, `hc_post`+`norm`, `mul`+`add`,
`sigmoid`+`scale`), поэтому наш `fuse`-хук до вызова не доходит и флаг (`fused_mul_gate_add` и компания) остаётся
false - отсюда `fused: 0 dispatches` во всех 7 формах у `test-mul-gate-add-fork`.

Второй, отдельный дефект: два диспатч-хука форка выбирают путь по форме графа, а не по своему флагу -
`ggml-vulkan.cpp:8533` (`ggml_vk_fork_mm_f16reg`) и `:14663` (`ggml_vk_fork_rms_norm_rows`). Они срабатывали и
после того, как цепочку уже забрал эпилог, а цикл прохода считал узлы цепочки съеденными (`num_additional_fused_ops`
ставит `ggml-vulkan-codegen.cpp:1612`) - дополнительный операнд не считался, dst проглоченного узла не писался.
Отсюда мусорные ERR до 86 на `DSV4_HC_POST`. Правка: этим двум местам возвращается ровно тот же guard
`!ctx->epilogue`, который есть у КАЖДОГО ручного фьюжна в файле (12 мест, idiom апстрима, напр. `ggml_vk_ssm_conv`),
а lookup сгенерированного эпилога переезжает в конец лестницы - иначе наши измеренные ядра (`rms_norm_rows.comp`,
тайлы `mul_mm_f16reg`, `mul_gate_add.comp`) тихо отдают апстриму все свои паттерны.

Контроли, которыми это поставлено (слитый бинарник, без пересборки):
- до-мержевая сборка (`32bfde72e`) гоняет все эти опыты зелёными - красное сделал мерж;
- `GGML_VK_DISABLE_CODEGEN=1` на слитом бинарнике зелёный, и `test-mul-gate-add-fork` возвращает `1 dispatch` -
  значит дело именно в сгенерированных эпилогах;
- `GGML_VK_RMS_NORM_ROWS_MAX_COLS=0` (наш диспатч-хук выключен, эпилог работает) зелёный - сами эпилоги считают
  правильно, портят данные только два неконтролируемых хука;
- `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` и `GGML_VK_DISABLE_DESCRIPTOR_REUSE=1` не меняют ничего - проход
  переупорядочивания графа и переиспользование дескрипторов ни при чём.

После правки, без единого выключателя: `RMS_NORM_SCALE` 15/15, `RMS_NORM_MUL_SIGMOID_MUL` 9/9, `DSV4_HC_POST`
32/32, `MUL_MAT_Q_NORM` 13/13, `MUL_MAT_FUSION` 1692/1692, `test-mul-gate-add-fork` `fused: 1 dispatch` x7.

Замерить отдельно - это вопрос скорости, а не правильности: где сгенерированный эпилог быстрее нашего ядра.
Порядок лестницы возвращает форку все его паттерны, но апстрим выбрал обратный не зря; по `rms_norm` до 128 колонок,
`mul*+add` и `sigmoid+scale` стоит прогнать `03-profile`/`07-kld` и оставить за эпилогом то, где он выигрывает,
а не по умолчанию.

Бытовое: в этом ворктри не было `scripts/win-qsa\wikitext-2-raw` (каталог в `.gitignore`), поэтому quality / ckpt /
spec / cache / room падали `no corpus`; `wiki.test.raw` (1,29 МБ) скопирован из основного чекаута. Новый ворктри
под стенд надо начинать с этого копирования.

## Гейт после правки фьюжнов (19.12)

Цепочка `00-build` -> `01-check` -> `09-mask` на `d65284950` зелёная, метка источника `src-39f3d61eb63ec5b4`, дерево
не грязное. В `01-check` 72 новых строки и ни одного FAIL: `RMS_NORM_SCALE` 15/15, `RMS_NORM_MUL_SIGMOID_MUL` 9/9,
`DSV4_HC_POST` 32/32, `MUL_MAT_Q_NORM` 13/13, `MUL_MAT_FUSION` 1692/1692 в трёх руках, `MUL_GATE_ADD` 10/10,
`GATED_DELTA_NET_REPLAY_LAYERS` 4/4 - правка списка опов работает. `09-mask`: `diff = 0` у всех рук, `pos1` и `list`
- пик 1353.7 МиБ и копия маски 0 против 1481.7 МиБ и 128 МиБ у `dense0`, сверено 55.85 млн пар. Качество этого
прогона: 384 пробы дают KLD 0.000168 / 0.001150 / 0.005147 на 4k / 16k / 32k, а `p90/ref` на 32k равен 0.148 против
0.326 у референса; `ckpt` - бит в бит с непрерывным прогоном. Пометка `PROMPT DIFFERS` на 4096 prompt (`p90/ref`
2.37) - тег зазора между путями у промпта, такой же стоит в логах 23-24.11 (2.39 и 2.55), гейт на него не краснеет.
Логи: `logs/check-20261219-213825` и `logs/mask-20261219-220223`.

## Разыменование moe_cache в sched_copy_experts (20.12)

`llama-context.cpp:3881` пускает тело цикла при `(moe_cache || moe_cache_fork)`, а `:3890` безусловно звала
`lctx->moe_cache->upload_experts(...)`. Форковый кэш создаётся ровно когда апстримового нет (`:720-725`,
`n_moe_cache != 0 && moe_cache_size == 0`), так что внутри цикла `moe_cache` законно пуст; `next` отстаёт от `e`
после промаха (`:3886-3888`), поэтому `next < e` достижимо, когда в одном подряд идущем диапазоне использованных
экспертов первый не закеширован, а следующий закеширован. Хвост того же цикла на `:3901` записан охранно
(`lctx->moe_cache && ...`) - правка повторяет ровно его форму: при непустом кэше поведение то же самое, при пустом
разрыв докачивается с хоста, как это уже делает `upload_weight`.

На 395 дефект не воспроизвёлся, и причина видна в коде: у нас кэш обслуживает upload-колбэк
(`sched_upload_experts_fork` -> `upload_weight`, `fork/llama-context-fork.cpp:316`), где разрыв закрыт, а copy-колбэк
нашей конфигурацией не запускается; и `--moe-cache auto` даёт 512 слотов на слой, то есть оба гостевых слоя покрыты
целиком и серия `copy_run` всегда начинается с `first`. Два прогона руки кэша (`logs/check-20261219-235855` и
`logs/check-20261220-000525`): `-ncmoe 2 --moe-cache 64` - кэш живой, `64 slots per layer`, `hit 6.5% of 1640`; тот
же прогон с `LLAMA_MOE_CACHE_COPY=2` - падений нет, `room` как обычно отдал 381 МиБ отказанному графу. Живым дефект
делает семейство конфигураций со настоящим сплитом: `DECARGS` 3090 (`-ncmoe 48 --moe-cache auto`), где промпт
докачивает экспертов, а 1.5 ГиБ на слой не дают слотам покрыть всех. Проверять там же, где лежит отложенный прогон
CUDA; до тех пор правка - страховка, а не исправление наблюдения.

## Три коммита сверх b13513 (20.12)

`d01252fb5` (mtmd: BF16-накопление в muse-glimmer), `3e3b48794` (server: `context_length` в роутере) и `8f3abefc7`
(llama: пересоздать KV, когда auto flash attention разрешился в выключенный) лежат свежее влитого тега, поэтому взяты
пиками с `-x`, а не мержем: `4c46ccf40`, `fe0a833d7`, `299c27cff`. Конфликтов не было ни в одном, а смёрженное руками
выглядит так:

- `8f3abefc7` делает `resolve_fused_ops` возвращаемой и ставит `return` в конец функции. Наш блок QSA (`:865`,
  `kv_rows` выключен для графа форка) и блок `top_k_mask` остались до `return fa_auto_disabled` (`:910`) - мёртвого
  кода не появилось;
- пересоздание памяти опасно архитектурам с общим KV, где кэш принадлежит другому контексту: для `GEMMA4_ASSISTANT`
  форк сам гасит `auto_fa` (`:345-355`), поэтому `fa_auto_disabled` там false и `memory.reset()` не случается. Других
  мест, где форк пересоздавал бы память, в `src` нет - `memory.reset(` встречается только в конструкторе и в новом
  блоке;
- апстрим обнуляет `params_mem.mem_other` после первого reserve. Форк читает `mem_other` один раз - в конструкторе
  (`:604`, `llama_get_memory(cparams.ctx_other)`), дальше этот параметр не нужен.

Гейт на `299c27cff` зелёный, и числа не шевельнулись: `01-check` без FAIL (70 новых строк), `09-mask` с `diff = 0` у
всех рук, строки качества совпали с прогоном `313a9282b` побитово - prompt 0.000206 / 0.001176 / 0.004011 и decode
0.000096 / 0.001408 / 0.004077 на 4k / 16k / 32k. Логи: `logs/check-20261220-011645`, `logs/mask-20261220-013343`.

Python: `unit/test_router.py` на новом бинарнике даёт 16 failed / 20 passed, на сборке до пиков из этого же ворктри -
19 failed / 16 passed / 1 skipped. Расходятся ровно три теста нового `context_length`: на старом бинарнике они падают
(`context_length: 256` вместо окна слота 2048), на новом проходят. Остальные 16 падают одинаково с двух сторон - это
офлайн-класс `resolves no file to download`, в зеркале `LLAMA_CACHE` нет `test-model-router-*`. Наш
`unit/test_router_fork.py` на новом бинарнике: 3 passed, 4 skipped - та же форма, что и в трёхсьюитном прогоне 09.12.
