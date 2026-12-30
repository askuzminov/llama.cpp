---
name: hip-gemm-lda-below-rows-bsods-the-box
description: GEMM-вызов с lda меньше числа строк (opN с activations первым операндом) читает за буфер и роняет 395 в BSOD 0x119; после opA=T те же формы проходят, а vendor BLAS на gfx1151 даёт лишь 4,7..5,7 TF/s и линейкой служит RTC-пик WMMA
type: reference
category: common_pitfall
keywords:
  - "BSOD 0x119 после HIP-пробы"
  - "rocblas status 4 invalid_size"
  - "leading dimension меньше числа строк"
  - "hipRTC вместо hipcc"
  - "hipcc -x hip конфликт с cmath VS18"
usage_scenarios:
  - "снять потолок GPU через HIP на 395"
  - "разобрать внезапную перезагрузку во время замера"
  - "собрать HIP-код под MSVC"
---

29.12 проба `gemm_probe.exe` (rocBLAS/hipBLASLt из TheRock Windows-дистрибутива gfx1151) дважды
уронила 395 в BSOD **0x119 SCHEDULER_INTERNAL_ERROR** (арг1 0x10), дампы
`C:\WINDOWS\Minidump\122926-16906-01.dmp` и второй от 15:36. Тогда это выглядело как «vendor BLAS
на этой машине убивает box», потому что перед смертью в логе стояли `Could not initialize Tensile
host` и `rocblas status 4`. Причина была в моём вызове.

Ялдал ggml MUL_MAT как `opA=N, opB=N` с activations первым операндом и `lda = k`. В колоночном
порядке этим заявляется матрица из `n` строк при ведущем шаге `k`, то есть дескриптор невалиден
всякий раз, когда `k < n` - а это все плотные формы чекпойнта (2560 < 4053). Отсюда `status 4`,
отсюда же выход ядра за конец буфера и bugcheck: на потребительском драйвере Adrenalin это не
заканчивается page fault'ом и TDR, а уводит планировщик. Квадрат 4096^3 выживал ровно потому, что
у него `lda == rows`.

Правильно (ggml `[k, m]` веса против `[k, n]` убатча - это классический TN):

```
C(m x n) = weight^T(m x k) * act(k x n)
opA = transpose, opB = none, A = weight lda = k, B = act ldb = k, C ldc = m
```

После правки плотные формы 10240x4053x2560 и остальные проходят подряд, по процессу на строку, на
том же железе. **Проверять `lda >= rows` у обоих операндов до первого прогона, который может
уронить машину, - дешевле, чем разбирать дамп.**

Что осталось правдой про ROCm на этом стенде:

- **vendor-BLAS не является линейкой качества GEMM.** TheRock 10.2.0 на gfx1151: hipBLASLt
  4,68..5,69 TF/s f16 по нашим формам, rocBLAS без hipBLASLt - 5,2 TF/s на 4096^3 (в
  `bin\rocblas\library\gfx1151` лежат только `_fallback` hsaco, 16 МиБ; у hipBLASLt 13 МиБ на
  всё). Наше вулканическое ядро на тех же формах 22,7..27,2 TF/s, то есть в 2,2..4,8 раза быстрее
  библиотек AMD. Потолок брать из RTC-пика WMMA (51,4 TF/s устойчивых), а не из BLAS.
- i8 через `rocblas_gemm_ex` и `gemm_strided_batched_ex` не проходит (`status 2`), int8-потолок
  тоже надо мерить своим ядром.
- **hipcc `-x hip` под VS 18 не собирается**: `__clang_cuda_math_forward_declares.h` объявляет
  `isgreater` как `__device__`, а `cmath` MSVC - как host+device. Хостовый код (только runtime API)
  собирается `cl.exe` с `/D__HIP_PLATFORM_AMD__ /I<dist>\include` и линковкой `amdhip64.lib`.
- **device-ядра без hipcc - через hipRTC**: `hiprtcCreateProgram` + `hiprtcCompileProgram
  ("--gpu-architecture=gfx1151")` + `hipModuleLoadData` + `hipModuleLaunchKernel`. В RTC-режиме
  определён `__HIPCC_RTC__`, STL не подтягивается, `__builtin_amdgcn_wmma_*` доступны.
- `hipModuleLaunchKernel` ждёт `void* params[] = {&arg0, &arg1}` - **адрес значения**, а не адрес
  указателя на значение. `void* p = (void*)&n; params[] = {&p}` передаёт в ядро мусор, `reps`
  выходит отрицательным, ядро ничего не считает, тайминг даёт 0 мс и абсурдные TFLOP/s. Признак -
  `0.0 ms` на работе, которая обязана идти секунды.
- Держать все 4 аккумулятора WMMA в хешe выхода, иначе clang съедает лишние цепи и пик завышается
  ровно во столько раз, сколько цепей выпало (было 103 TFLOP/s вместо 52,5 при 2 цепях из 4).

Связано с `one-shot-cost-reads-as-regression` (первый прогон серии читает иначе) и с
`gufo-windows-shared-ram-and-measurement-lessons` (их цифры как линейка).
