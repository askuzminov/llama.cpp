// pipeline choices and paths of single ops in the fork (see ggml-vulkan-fork.h)

#include "ggml-vulkan-fork.h"

// GET_ROWS: rows shorter than the 512-wide workgroup take the flat pipeline, which spreads the elements of
// all rows over the workgroup; one row per workgroup leaves it mostly idle (one-element rows: 1 of 512)
bool ggml_vk_get_rows_flat(const ggml_tensor * src0, const ggml_tensor * src1) {
    // GGML_VK_DISABLE_GET_ROWS_FLAT (experiment): the old dispatch, for the comparison
    static const bool disabled = getenv("GGML_VK_DISABLE_GET_ROWS_FLAT") != nullptr;
    return !disabled &&
           (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_I32) &&
           src0->ne[0] < 512 && (uint64_t)src0->ne[0] * src1->ne[0] <= UINT32_MAX / 2;
}

vk_pipeline ggml_vk_get_rows_flat_pipeline(ggml_backend_vk_context * ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    if (src0->type == GGML_TYPE_I32) {
        // i32 src only supports i32 result
        GGML_ASSERT(dst->type == GGML_TYPE_I32);
        return ctx->device->pipeline_get_rows_flat[src0->type];
    }
    if (dst->type == GGML_TYPE_F16) {
        return ctx->device->pipeline_get_rows_flat[src0->type];
    }
    if (dst->type == GGML_TYPE_F32) {
        return ctx->device->pipeline_get_rows_flat_f32[src0->type];
    }
    return nullptr;
}

vk_pipeline ggml_vk_concat_transpose_pipeline(ggml_backend_vk_context * ctx, const ggml_tensor * src0, const ggml_tensor * src1) {
    // a source with dim 1 innermost (a transposed view) goes through tiles, so its reads are contiguous
    auto transposed = [](const ggml_tensor * t) { return t->ne[0] > 1 && t->ne[1] > 1 && t->nb[1] < t->nb[0]; };
    if (!ggml_is_quantized(src0->type) && (transposed(src0) || transposed(src1))) {
        if (ggml_type_size(src0->type) == 4) {
            return ctx->device->pipeline_concat_transpose_32;
        }
        if (ggml_type_size(src0->type) == 2) {
            return ctx->device->pipeline_concat_transpose_16;
        }
    }
    return nullptr;
}

bool ggml_vk_topk_use_radix(uint32_t k, uint32_t ncols, uint32_t nrows, uint32_t tournament_cols) {
    // radix-select (one workgroup per row) for a large k over many long rows: the qwen4exp block top-k in prefill, k 513
    // of 31744 x 4096, takes 5.0 ms against 19.3 for the tournament on Strix Halo (8192 x 16: 19 against 32 us). the
    // tournament spreads a row over workgroups and stays faster for a few rows (decode, draft checks: 1 to 4 rows) and
    // has the short rows of MoE routing. a row longer than its widest workgroup (1024 elements) takes more passes, each
    // keeping k of every workgroup, so for k 513 a pass only halves the row: on the 395 (13.10, a 118K prompt, 12 calls
    // per ubatch of 4096) 8 ms at 960 columns (one pass), 20-25 at 1088 (two), 37-43 at 2112 (three), 64 at 3776
    // (four), radix 15 at 4160. GGML_VK_TOPK_RADIX: 1 = radix-select for every top-k, 0 = only past the k limit of the
    // tournament
    static const int radix_mode = [] {
        const char * env = getenv("GGML_VK_TOPK_RADIX");
        return env ? atoi(env) : -1;
    }();
    const bool radix_wins = k >= 256 && ncols > tournament_cols && nrows >= 8;
    return radix_mode == 1 || (radix_mode != 0 && radix_wins);
}

int ggml_vk_topk_radix_stable() {
    // the upstream select compacts its picks with an atomic counter: the order of the output and, at ties, the elements it
    // takes changed from run to run. the qwen4exp block top-k of a prompt past 4096 cells (k 513, rows longer than the
    // 1024 of the tournament) runs here, and with another order the attention adds the chosen blocks in another order:
    // the logits of two equal runs on the 395 differed from the first ubatch of 4096 tokens on (01.11). default 1: with
    // subgroups (5500M: 0 to 6 percent over upstream), on a device without full subgroups upstream, since the select
    // without them reads a contiguous run per invocation (5500M: +40 percent at 32768 columns, 3-11x at 131072);
    // GGML_VK_TOPK_RADIX_STABLE=0: upstream, 2: the stable select without subgroups
    static const int mode = [] {
        const char * env = getenv("GGML_VK_TOPK_RADIX_STABLE");
        const int v = env ? atoi(env) : 1;
        return v == 0 || v == 2 ? v : 1;
    }();
    return mode;
}

bool ggml_vk_mul_mat_int8_off(const ggml_backend_vk_context * ctx, const ggml_tensor * dst, uint64_t ne10) {
    // GGML_VK_INT_COOPMAT=3: int8 for MUL_MAT_ID only; with coopmat the q8_1 pipelines are the int8 coopmat ones.
    // a graph output (the logits) stays off int8 too: the error of the q8_1 activations goes straight into the
    // result. it is a matmul only when many rows need logits (perplexity), a prompt or a decode step reads one row.
    // so does K under 512: on Strix Halo the qwen4exp hc up projection (K 320) is 41% slower on int8 and takes
    // the KLD against exact sums from 0.020 to 0.044
    return ctx->device->coopmat_int_support && (!(ctx->device->coopmat_int_ops & 1u) || (dst->flags & GGML_TENSOR_FLAG_OUTPUT) || ne10 < 512);
}

bool ggml_vk_set_tensor_mapped(vk_context & cpy_ctx, const ggml_tensor * tensor, vk_buffer & buf, uint64_t dst_offset, const void * data,
                               size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    // on UMA the weights are mapped, so write them in place instead of staging plus a queue copy
    // weights only: nothing queued writes them during the load, and they are read only afterwards
    if (tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible)) {
        GGML_ASSERT(buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCoherent);

        if (size == stride_data && size == stride_tensor) {
            deferred_memcpy((uint8_t *)buf->ptr + dst_offset, data, size * n_copies, &cpy_ctx->in_memcpys);
        } else {
            for (size_t i = 0; i < n_copies; i++) {
                deferred_memcpy((uint8_t *)buf->ptr + dst_offset + i * stride_tensor, (const uint8_t *)data + i * stride_data, size, &cpy_ctx->in_memcpys);
            }
        }
        return true;
    }
    return false;
}

// MUL_MAT_ID on mul_mmid_f16reg.comp (GGML_VK_MMID_F16REG): q4_K, q5_K (also the fused gate/up), q5_1 and q8_0 experts
// with f32 activations read in place, the row map of count_experts.comp, rows in whole 128-row tiles and K in
// whole 64-column stages of whole blocks, 32-bit offsets. from GGML_VK_MMID_F16REG_MIN_ROWS rows per expert on average
// (16) - which a wide expert space never reaches, 8 slots over 512 experts is one row per expert until a pass has a
// thousand tokens, so GGML_VK_MMID_F16REG_PAST_VEC names the types that have no vec route past 8 tokens anyway.
// the tiles: GGML_VK_MMID_F16REG_BN (the single matmuls, the down projection) and GGML_VK_MMID_F16REG_GLU_BN (the fused
// gate/up) take 64 or 128 tokens a tile (64). 128 lost on the 395 at -ub 4096 (08.11, profile-20261108-170847, ms of a
// 4010-token ubatch): gate/up 664.9 -> 743.7, q5_1 down 445.4 -> 587.0 (221-255 VGPR against 150-171). the single
// matmuls of 256-row multiples take 256 rows a workgroup in two A tiles that share each B fragment, as the fused gate/up
// does (GGML_VK_MMID_F16REG_ROWS2): unset - q5_1 only (q5_1 down 445.4 -> 398.2, the q8_0 down lost, 52.6 -> 63.0:
// 144 VGPR against 92 for a cheap decode), 0 - none, 1 - every type. without a pipeline (the shared memory of the
// device) the 64-token tile and the plain one
vk_pipeline ggml_vk_fork_cpy_f16_sat(ggml_backend_vk_context * ctx, const ggml_tensor * src, const ggml_tensor * dst) {
    const vk_pipeline p = ggml_vk_get_cpy_pipeline(ctx, src, dst, GGML_TYPE_F16);
    if (p == ctx->device->pipeline_contig_cpy_f32_f16) {
        return ctx->device->pipeline_contig_cpy_f32_f16_sat_fork;
    }
    if (p == ctx->device->pipeline_cpy_f32_f16) {
        return ctx->device->pipeline_cpy_f32_f16_sat_fork;
    }
    return p;
}

vk_pipeline ggml_vk_fork_mmid_f16reg(ggml_backend_vk_context * ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * glu_up,
                                     bool y_in_place, uint64_t n_per_expert, bool * b16, bool d16, uint64_t n_tokens) {
    if (b16 != nullptr) {
        *b16 = false;
    }
    // f32 activations read in place or through an f16 copy; f16 ones (the down projection after the f16 result of the
    // fused gate/up) read in place
    if (ctx->device->mmid_f16reg_mode == 0 || !y_in_place || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        (d16 && glu_up == nullptr)) {
        return nullptr;
    }
    static const uint64_t min_rows = [] { const char * env = getenv("GGML_VK_MMID_F16REG_MIN_ROWS"); return env ? (uint64_t) atoi(env) : 16u; }();
    // GGML_VK_MMID_F16REG_PAST_VEC takes a comma list of type names and defaults to q5_K,q8_0: past the 8 tokens of the
    // vec-id shaders (ggml_vk_use_mul_mat_vec_id) the mat-vec of the fork takes only q4_K and q5_1, so the types it
    // leaves have no int8 route at all, and rows per expert cannot say so - over 512 experts the average stays under
    // min_rows until a pass has a thousand tokens. Measured on the 395 against this build with every matmul in f32
    // (02.01, ubatch 13 / 65): KLD mean 0.010165 -> 0.008535 and 0.010098 -> 0.008843, the max 2.537 -> 1.257 and 2.103
    // -> 1.675, top-1 97,55 -> 97,74 and 97,77 -> 98,03, the speed of a task with matching text 0,00%.
    static const std::string past_vec = [] { const char * env = getenv("GGML_VK_MMID_F16REG_PAST_VEC");
                                             return env != nullptr ? std::string(env) : std::string("q5_K,q8_0"); }();
    const bool past = !past_vec.empty() && n_tokens > GGML_VK_MMV_ID_UPSTREAM_TOKENS &&
                      past_vec.find(ggml_type_name(src0->type)) != std::string::npos;
    if (n_per_expert < min_rows && !past) {
        return nullptr;
    }
    int t = -1;
    switch (src0->type) {
        case GGML_TYPE_Q4_K: t = 0; break;
        case GGML_TYPE_Q5_K: t = 1; break;
        case GGML_TYPE_Q5_1: t = 2; break;
        case GGML_TYPE_Q8_0: t = 3; break;
        default: return nullptr;
    }
    const int64_t qk = ggml_blck_size(src0->type);
    const uint64_t range = ctx->device->properties.limits.maxStorageBufferRange;
    if (src0->ne[1] % 128 != 0 || src0->ne[0] % 64 != 0 || src0->ne[0] % qk != 0 || !ggml_vk_dim01_contiguous(src0) ||
        ggml_nbytes(src0) > range || ggml_nbytes(src1) > range) {
        return nullptr;
    }
    // the shader reads b as vec4 from element offsets divided by 4: the rows are contiguous (y_f32_kernel) and K is a
    // multiple of 64, the strides of the batch dimensions must keep the 16-byte steps too
    if (src1->nb[2] % 16 != 0 || src1->nb[3] % 16 != 0) {
        return nullptr;
    }
    if (glu_up != nullptr && (glu_up->type != src0->type || !ggml_are_same_shape(glu_up, src0) || ggml_nbytes(glu_up) > range)) {
        return nullptr;
    }
    // the variants under test (08.11): GGML_VK_MMID_F16REG_GLU_SPLIT=1 - the fused gate/up with gate and up in separate
    // subgroups (64-row multiples); GGML_VK_MMID_F16REG_B16 / _GLU_B16 = 1 - the single matmuls / the fused gate/up read
    // an f16 copy of the activations that the caller makes once (32 also for the tiles)
    static const int bn_single = [] { const char * e = getenv("GGML_VK_MMID_F16REG_BN"); return e ? atoi(e) : 64; }();
    static const int bn_glu    = [] { const char * e = getenv("GGML_VK_MMID_F16REG_GLU_BN"); return e ? atoi(e) : 64; }();
    static const int rows2_env = [] { const char * e = getenv("GGML_VK_MMID_F16REG_ROWS2"); return e ? atoi(e) : -1; }();
    static const bool glu_split = [] { const char * e = getenv("GGML_VK_MMID_F16REG_GLU_SPLIT"); return e != nullptr && atoi(e) != 0; }();
    // the fused gate/up reads the f16 copy by default since 08.11 (the 395, profile-20261108-181557: 664.3 -> 612.6 ms of
    // a 4010-token ubatch with the copy); the single matmuls not (the down projection 400.8 -> 412.9: its 103 MB input
    // costs more to copy than its kernel gains)
    static const bool b16_single = [] { const char * e = getenv("GGML_VK_MMID_F16REG_B16"); return e != nullptr && atoi(e) != 0; }();
    static const bool b16_glu    = [] { const char * e = getenv("GGML_VK_MMID_F16REG_GLU_B16"); return e == nullptr || atoi(e) != 0; }();
    const bool rows2 = rows2_env > 0 || (rows2_env < 0 && src0->type == GGML_TYPE_Q5_1);
    const int g = glu_up != nullptr ? 1 : 0;
    int v = g ? (glu_split && src0->ne[1] % 64 == 0 ? 3 : 1) : (rows2 && src0->ne[1] % 256 == 0 ? 2 : 0);
    const int bn_want = g ? bn_glu : bn_single;
    int b = bn_want == 128 ? 1 : bn_want == 32 ? 2 : 0;
    int h = src1->type == GGML_TYPE_F16 || (g ? b16_glu : b16_single) ? 1 : 0;
    const int o = d16 ? 1 : 0;
    auto & pipes = ctx->device->pipeline_mmid_f16reg;
    if (!pipes[t][v][b][h][o] && v == 3) {
        v = 1;
    }
    if (!pipes[t][v][b][h][o] && v == 2) {
        v = 0;
    }
    if (!pipes[t][v][b][h][o] && b != 0) {
        b = 0;
    }
    vk_pipeline pipeline = pipes[t][v][b][h][o];
    if (b16 != nullptr) {
        *b16 = pipeline != nullptr && h != 0;
    }
    // the first choice of each pipeline, every one with GGML_VK_MMID_F16REG_LOG=1; on stderr as well with
    // GGML_SCHED_LOG_REALLOC, which 02 sets (llama-bench drops the ggml log)
    static const bool log_all = getenv("GGML_VK_MMID_F16REG_LOG") != nullptr;
    static const bool log_stderr = getenv("GGML_SCHED_LOG_REALLOC") != nullptr;
    static bool logged[4][4][3][2][2] = {};
    if (pipeline && (!logged[t][v][b][h][o] || log_all)) {
        logged[t][v][b][h][o] = true;
        GGML_LOG_INFO("ggml_vulkan: MUL_MAT_ID %s on %s (%s, %ld rows per expert)\n", ggml_type_name(src0->type), pipeline->name.c_str(),
                      g ? "fused gate/up" : "single", (long) n_per_expert);
        if (log_stderr) {
            fprintf(stderr, "ggml_vulkan: MUL_MAT_ID %s on %s (%s, %ld rows per expert)\n", ggml_type_name(src0->type), pipeline->name.c_str(),
                    g ? "fused gate/up" : "single", (long) n_per_expert);
        }
    }
    return pipeline;
}

// the buffer of a tensor read or written in place, false when its offset is off the alignment the shader needs
static bool ggml_vk_fork_tensor_buffer(const ggml_backend_vk_context * ctx, const ggml_tensor * t, uint64_t align, vk_subbuffer & out) {
    if (t->buffer == nullptr) {
        // the graph pass asks before the allocator has placed the tensor: nothing to bind yet
        return false;
    }
    vk_buffer buffer = nullptr;
    size_t offset = 0;
    if (ctx->device->uma) {
        ggml_vk_host_get(ctx->device, t->data, buffer, offset);
    }
    if (!buffer) {
        const auto * buf_ctx = (const ggml_backend_vk_buffer_context *) t->buffer->context;
        buffer = buf_ctx->dev_buffer;
        offset = vk_tensor_offset(t) + t->view_offs;
    }
    align = std::max<uint64_t>(align, ctx->device->properties.limits.minStorageBufferOffsetAlignment);
    if (buffer == nullptr || offset % align != 0) {
        return false;
    }
    out = vk_subbuffer{ buffer, offset, ggml_nbytes(t) };
    return true;
}

// the f32 activations src1 (contiguous, at b) as f16 in prealloc_y through the saturating copy, once for the matmuls in a
// row that read the same tensor (the cached pipeline and tensor of prealloc_y); b becomes the copy
static bool ggml_vk_fork_f16reg_copy_b(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src1, vk_subbuffer & b) {
    vk_pipeline cpy = ggml_vk_fork_cpy_f16_sat(ctx, src1, nullptr);
    if (!cpy) {
        return false;
    }
    const size_t y_sz = sizeof(ggml_fp16_t) * (size_t) ggml_nelements(src1);
    if (ctx->prealloc_size_y < y_sz) {
        ctx->prealloc_size_y = y_sz;
        ggml_vk_preallocate_buffers(ctx, subctx);
    }
    ggml_pipeline_request_descriptor_sets(ctx, cpy, 1);
    if (ctx->prealloc_y_last_pipeline_used != cpy.get() || ctx->prealloc_y_last_tensor_used != src1 || ctx->prealloc_y_last_k_padded) {
        if (ctx->prealloc_y_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }
        ggml_vk_cpy_to_contiguous(ctx, subctx, cpy, src1, b, ggml_vk_subbuffer(ctx, ctx->prealloc_y, 0));
        ctx->prealloc_y_last_pipeline_used = cpy.get();
        ctx->prealloc_y_last_tensor_used   = src1;
        ctx->prealloc_y_last_k_padded      = false;
    }
    ggml_vk_sync_buffers(ctx, subctx);
    b = vk_subbuffer{ ctx->prealloc_y, 0, y_sz };
    ctx->prealloc_y_need_sync = true;
    return true;
}

// MUL_MAT of q8_0 weights on mul_mm_f16reg.comp (GGML_VK_MM_F16REG): f16 activations, f32 ones of K <= 4096 through an
// f16 copy, longer ones read in place; from GGML_VK_MM_F16REG_MIN_N tokens (64) and GGML_VK_MM_F16REG_MIN_M rows (512)
// (and K 1024 for f32 read in place), 2D, K a multiple of 64 (a block pair of a row on a word), the activations on 16
// bytes, nothing fused into the matmul
// hc_pre (MUL_MAT_DSV4_HC_PRE): the gated DSV4_HC_PRE that reads dst (through a reshape) takes the store, the result goes
// to its tensor and dst is not written. check_only: the answer without a dispatch (the fusion check). q_norm
// (MUL_MAT_Q_NORM): the RMS norm of the q heads that reads dst through a view by head and the mul by its weight after it,
// both in the store of the matmul
bool ggml_vk_fork_mm_f16reg(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            const ggml_tensor * dst, const ggml_tensor * fused_dst, uint32_t fusion_flags, const ggml_tensor * hc_pre,
                            bool check_only, const ggml_tensor * q_norm) {
    const vk_device & device = ctx->device;
    if (device->mm_f16reg_mode == 0 || fused_dst != nullptr || fusion_flags != 0 || src0->type != GGML_TYPE_Q8_0 ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    static const int64_t min_n = [] { const char * e = getenv("GGML_VK_MM_F16REG_MIN_N"); return e ? (int64_t) atoll(e) : (int64_t) 64; }();
    // few rows over a long K (the hc down projection of qwen4exp, 320 x 10240) leave few workgroups, each a long walk
    // over K: there the int8 path was faster on the 395 (07.11, 05-mm: 17.2 against 15.8 TFLOP/s with f16 activations)
    static const int64_t min_m = [] { const char * e = getenv("GGML_VK_MM_F16REG_MIN_M"); return e ? (int64_t) atoll(e) : (int64_t) 512; }();
    // the f32 activations of K <= GGML_VK_MM_F16REG_B16_MAX_K (4096) go to an f16 copy in prealloc_y first, once for the
    // matmuls in a row that read the same tensor, and the f16 pipeline reads that (GGML_VK_MM_F16REG_B16=0: B read in
    // place as f32). on the 395 (08.11, profile-20261108-181557, ms of a 4010-token ubatch) the f32 B read in place was
    // what lost in the model on a short K: 10240 x 320 232.8 in place, 101.8 from the copy, 143.9 on the int8 path; the
    // big shapes 10240 x 2560 334.6 -> 299.6, 6144 x 2560 186.4 -> 161.4; 2560 x 6144 233.2 -> 250.8 (a copy of 98 MB of
    // one consumer costs more than the kernel gains), hence the bound on K
    static const bool b16_copy = [] { const char * e = getenv("GGML_VK_MM_F16REG_B16"); return e == nullptr || atoi(e) != 0; }();
    static const int64_t b16_max_k = [] { const char * e = getenv("GGML_VK_MM_F16REG_B16_MAX_K"); return e ? (int64_t) atoll(e) : (int64_t) 4096; }();
    // a short K read in place as f32: in the model the hc up projection (10240 x 320) took 2.43 ms a call against 1.49 on
    // the int8 path (profile-20261107-232325); with the f16 copy no bound (GGML_VK_MM_F16REG_MIN_K: for both)
    static const int64_t min_k_env = [] { const char * e = getenv("GGML_VK_MM_F16REG_MIN_K"); return e ? (int64_t) atoll(e) : (int64_t) -1; }();
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    const bool to_f16 = b16_copy && src1->type == GGML_TYPE_F32 && K <= b16_max_k && device->pipeline_mm_f16reg[1] && ggml_is_contiguous(src1);
    const int64_t min_k = min_k_env >= 0 ? min_k_env : to_f16 ? 0 : 1024;
    if (N < min_n || M < std::max<int64_t>(16, min_m) || K < min_k || K % 64 != 0 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // A: rows of whole blocks, a row stride of whole block pairs; B: contiguous columns on 16-byte steps; D: f32 rows
    const size_t qs = ggml_type_size(src0->type);
    if (src0->nb[0] != qs || src0->nb[1] % (2 * qs) != 0 || src1->nb[0] != ggml_type_size(src1->type) || src1->nb[1] % 16 != 0 ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint64_t range = device->properties.limits.maxStorageBufferRange;
    if (ggml_nbytes(src0) > range || ggml_nbytes(src1) > range || ggml_nbytes(dst) > range) {
        return false;
    }
    const int bi = src1->type == GGML_TYPE_F16 || to_f16 ? 1 : 0;
    vk_pipeline pipeline = device->pipeline_mm_f16reg[bi];
    vk_subbuffer a, b, d, x, dq, qg;
    // the DSV4_HC_PRE: x [E, 4, N] (f32 or f16, values contiguous) with M = 4 E, its result [E, N] f32
    const ggml_tensor * hc_x = hc_pre ? hc_pre->src[0] : nullptr;
    if (hc_pre) {
        const int64_t E = M / 4;
        if (M % 4 != 0 || hc_x->ne[0] != E || hc_x->ne[1] != 4 || hc_x->ne[2] != N || hc_x->ne[3] != 1 ||
            (hc_x->type != GGML_TYPE_F32 && hc_x->type != GGML_TYPE_F16) || hc_x->nb[0] != ggml_type_size(hc_x->type) ||
            hc_pre->type != GGML_TYPE_F32 || hc_pre->ne[0] != E || hc_pre->ne[1] != N || hc_pre->nb[0] != sizeof(float) ||
            ggml_nbytes(hc_x) > range || ggml_nbytes(hc_pre) > range) {
            return false;
        }
        pipeline = device->pipeline_mm_f16reg_hcpre[bi][hc_x->type == GGML_TYPE_F16 ? 1 : 0];
        if (!pipeline || !ggml_vk_fork_tensor_buffer(ctx, hc_x, 4, x)) {
            return false;
        }
    }
    // MUL_MAT_Q_NORM: the norm takes a view of dst [qn_size, heads, N] of the q rows, a block of qn_size of them a head,
    // and the mul by its weight writes them back to a tensor of their own [qn_size, heads, N] (contiguous). The rows of
    // the gate that alternate with them in dst (the view of the gate takes every other block) go on coming from dst
    const ggml_tensor * qn_rms = nullptr;
    const ggml_tensor * qn_view = nullptr;
    const ggml_tensor * qn_gamma = nullptr;
    int64_t qn_size = 0;
    float qn_eps = 0.0f;
    if (q_norm) {
        qn_rms = q_norm->src[0] && q_norm->src[0]->op == GGML_OP_RMS_NORM ? q_norm->src[0] : q_norm->src[1];
        qn_gamma = qn_rms && qn_rms == q_norm->src[0] ? q_norm->src[1] : q_norm->src[0];
        qn_view = qn_rms ? qn_rms->src[0] : nullptr;
        const int64_t heads = qn_view ? qn_view->ne[1] : 0;
        qn_size = qn_view ? qn_view->ne[0] : 0;
        // the tile of the norm: BM = the rows of a block of it, so that a workgroup holds the whole of a head
        const std::array<uint32_t, 5> & qt = device->mm_f16reg_qn_tile[bi];
        if (hc_pre || !device->mm_f16reg_qn || q_norm->op != GGML_OP_MUL || !qn_rms || qn_rms->op != GGML_OP_RMS_NORM ||
            !qn_view || qn_view->op != GGML_OP_VIEW || qn_view->src[0] != dst || qn_view->view_src != dst ||
            qn_view->view_offs != 0 || M != 2 * heads * qn_size || qn_view->ne[2] != N || qn_view->ne[3] != 1 ||
            qn_view->nb[0] != (int64_t) sizeof(float) || qn_view->nb[1] != 2 * qn_size * (int64_t) sizeof(float) ||
            qn_view->nb[2] != 2 * heads * qn_size * (int64_t) sizeof(float) ||
            // BM of the tile is a block of the norm and the waves of a workgroup go along M only, all of them over one head
            qt[3] * qt[1] * 16 != (uint32_t) qn_size || qt[0] / 32 != qt[3] ||
            qn_rms->type != GGML_TYPE_F32 || !ggml_are_same_shape(qn_rms, qn_view) || q_norm->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(q_norm, qn_view) || q_norm->nb[0] != (int64_t) sizeof(float) ||
            q_norm->nb[1] != qn_size * (int64_t) sizeof(float) || q_norm->nb[2] != heads * qn_size * (int64_t) sizeof(float) ||
            !qn_gamma || qn_gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(qn_gamma) || qn_gamma->ne[0] != qn_size ||
            qn_gamma->ne[1] != 1 || qn_gamma->ne[2] != 1 || qn_gamma->ne[3] != 1 ||
            ggml_nbytes(q_norm) > range || ggml_nbytes(qn_gamma) > range) {
            return false;
        }
        qn_eps = ggml_get_op_params_f32(qn_rms, 0);
        pipeline = device->pipeline_mm_f16reg_qnorm[bi];
        if (!pipeline) {
            return false;
        }
        // the answer of the graph pass is in the shapes only: its tensors have no buffer yet (the allocator places them
        // at the recording pass, which binds them for real), and binding one of them here would read past the buffer
        if (check_only) {
            return true;
        }
        if (!ggml_vk_fork_tensor_buffer(ctx, q_norm, 4, dq) || !ggml_vk_fork_tensor_buffer(ctx, qn_gamma, 4, qg)) {
            return false;
        }
    }
    if (!pipeline || !ggml_vk_fork_tensor_buffer(ctx, src0, 4, a) || !ggml_vk_fork_tensor_buffer(ctx, src1, to_f16 ? 4 : 16, b) ||
        !ggml_vk_fork_tensor_buffer(ctx, hc_pre ? hc_pre : dst, 4, d)) {
        return false;
    }
    if (check_only) {
        return true;
    }
    if (to_f16 && !ggml_vk_fork_f16reg_copy_b(ctx, subctx, src1, b)) {
        return false;
    }

    // the fused f16reg shaders declare their own push constants (mul_mm_f16reg.comp), the coopmat fields of
    // vk_mat_mat_push_constants are not in them
    vk_fork_mm_push_constants pc = {};
    pc.M           = (uint32_t) M;
    pc.N           = (uint32_t) N;
    pc.K           = (uint32_t) K;
    pc.stride_a    = (uint32_t) (src0->nb[1] / qs * ggml_blck_size(src0->type));
    pc.stride_b    = to_f16 ? (uint32_t) K : (uint32_t) (src1->nb[1] / ggml_type_size(src1->type));
    pc.stride_d    = (uint32_t) (dst->nb[1] / sizeof(float));
    pc.num_batches = 1;
    pc.k_split     = (uint32_t) K;
    pc.ne02        = 1;
    pc.ne12        = 1;
    pc.broadcast2  = 1;
    pc.broadcast3  = 1;
    pc.padded_N    = (uint32_t) N;

    // the first use of each pipeline, every one with GGML_VK_MM_F16REG_LOG=1; on stderr as well with GGML_SCHED_LOG_REALLOC
    static const bool log_all    = getenv("GGML_VK_MM_F16REG_LOG") != nullptr;
    static const bool log_stderr = getenv("GGML_SCHED_LOG_REALLOC") != nullptr;
    static bool logged[2] = {};
    if (!logged[bi] || log_all) {
        logged[bi] = true;
        GGML_LOG_INFO("ggml_vulkan: MUL_MAT q8_0 %ld x %ld x %ld on %s\n", (long) M, (long) N, (long) K, pipeline->name.c_str());
        if (log_stderr) {
            fprintf(stderr, "ggml_vulkan: MUL_MAT q8_0 %ld x %ld x %ld on %s\n", (long) M, (long) N, (long) K, pipeline->name.c_str());
        }
    }

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    if (hc_pre) {
        vk_fork_mm_hc_pre_push_constants hpc = {};
        hpc.mm       = pc;
        hpc.hc_e     = (uint32_t) (M / 4);
        hpc.hc_x1    = (uint32_t) (hc_x->nb[1] / ggml_type_size(hc_x->type));
        hpc.hc_x2    = (uint32_t) (hc_x->nb[2] / ggml_type_size(hc_x->type));
        hpc.hc_d1    = (uint32_t) (hc_pre->nb[1] / sizeof(float));
        hpc.hc_scale = ggml_get_op_params_f32(hc_pre, 0);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a, b, d, x }, hpc, { (uint32_t) M, (uint32_t) N, 1 });
        return true;
    }
    if (q_norm) {
        vk_fork_mm_q_norm_push_constants qnc = {};
        qnc.mm        = pc;
        qnc.qn_norm   = (uint32_t) qn_size;
        qnc.qn_eps    = qn_eps;
        qnc.stride_dq = (uint32_t) (q_norm->nb[2] / sizeof(float));
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a, b, d, dq, qg }, qnc, { (uint32_t) M, (uint32_t) N, 1 });
        return true;
    }
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a, b, d }, pc, { (uint32_t) M, (uint32_t) N, 1 });
    return true;
}

// MUL_MAT of q8_0 weights over 2-8 columns (the draft checks of decode) on mul_mm_f16reg.comp with the tile of
// GGML_VK_MM_F16REG_VERIFY (the default on AMD RDNA3 since 13.11 night, see ggml_vk_fork_mm_f16reg_init; 16 tokens: the
// columns past N read no activations, they are zeros, and are not stored), f16 activations in place of the int8
// mat-vec on q8_1 activations. f32 activations are read in place and rounded to f16 in the shader
// (the saturating rounding of the f16 copy, the same values); GGML_VK_MM_F16REG_VERIFY_B16=1 copies them to f16 in
// prealloc_y first as the prompt path does (13.11 first 395 run: that copy, a dispatch and a barrier per activation
// tensor, and the q8_1 quantization of the mat-vecs that read the same tensor taking prealloc_y from it in turn, were
// the suspects of a base cost of +5.6-5.8 ms per verify). No floor of rows above the 16 of the tile: the 1024 came from
// the int8 mat-vec reading a few rows over a long K better, which split-K (GGML_VK_MM_F16REG_VERIFY_SPLIT_K, 13.13)
// took away, and the 320 x 10240 that motivated it is fused on the model, so this gate never saw it. 395, 30.12, the
// ruler of 07-kld at -ub 8 against the f32 of this build puts the tile in front of the q8_1 planes at every width from
// min_n: PPL/exact 0.9998 against 1.0059, KLD mean 0.007879 against 0.008317. Nothing fused
// into the matmul (ggml_vk_mul_mat asks without fused ops)
bool ggml_vk_fork_mm_f16reg_verify(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, const ggml_tensor * dst, bool check_only) {
    const vk_device & device = ctx->device;
    if (!device->mm_f16reg_vfy || src0->type != GGML_TYPE_Q8_0 || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }
    static const int64_t min_m = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_MIN_M"); return e ? (int64_t) atoll(e) : (int64_t) 16; }();
    static const bool b16_copy = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_B16"); return e != nullptr && atoi(e) != 0; }();
    // the fewest columns on the tile (5): its cost hardly depends on them (16 a tile), that of the mat-vec does, so the
    // shorter verifies go to the two int8 planes (ggml_vk_fork_mmvq_planes_init) at the same precision. 395, 03 at depth
    // 0 (profile-20261113-234415, -20261114-000455), ms of a verify on the two planes against the tile: 2 tokens 45.02
    // against 47.25, 3 49.94 against 51.38, 4 55.02 against 55.96, 5 62.25 against 60.15, 8 82.32 against 75.01
    static const int64_t min_n = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_MIN_N"); return e ? (int64_t) atoll(e) : (int64_t) 5; }();
    // above the mat-vec ceiling of 8 columns the tile reads the weights four times slower (395, 18.11, a check of 13
    // tokens 226.2 ms against 188.1 ms, GUFO-395-20261112.md 13.8). the kernel tiles 16 tokens, so it takes them as is;
    // 64 is the widest check whose rows must not fall to the coopmat tile while the experts of the same step stay on the
    // mat-vec of the fork (395, 20.11, +4,0% on the copy at 32 and no more at 128, GUFO-395-20261112.md 13.21)
    static const int64_t max_n = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_MAX_N"); return e ? (int64_t) atoll(e) : (int64_t) 64; }();
    // a prompt ubatch above the mat-vec ceiling: the int8 path walks K serially in every workgroup of a row tile, so its
    // price has a floor that grows with K (about 19 us per 1024 of it) while the tile splits K and pays about 16 us per
    // MiB of weights re-read per 16 tokens of N. The two lines cross at about 1900 rows, whatever K: 395, 29.12,
    // test-backend-ops perf of these cases at n=90, us per matmul on the tile against int8 - k 2560: 0.83 MiB 18/54,
    // 3.3 52/77, 6.6 97/83, 13.3 210/102, 26.6 492/203; k 10240: 1.7 35/202, 6.6 100/239, 13.3 197/253. Measured to 96
    // tokens, so the branch is capped there. A/B of the branch: GGML_VK_MM_F16REG_VERIFY_WIDE_MAX_N=64 turns it off,
    // VERIFY_MAX_N does not (it only moves the bound the branch extends)
    static const int64_t wide_max_n = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_WIDE_MAX_N"); return e ? (int64_t) atoll(e) : (int64_t) 96; }();
    static const int64_t max_m_wide = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_MAX_M_WIDE"); return e ? (int64_t) atoll(e) : (int64_t) 2048; }();
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    // above the mat-vec ceiling there is no int8 mat-vec to lose to, and the tile reads a small m better than the
    // coopmat one: 395, 19.11, a check of 9 tokens 92.9 ms against 102.9 ms with the floor of the rows off (the hc down
    // 16.35 against 8.16), +4-7 ms for 5-8 tokens with it off. GUFO-395-20261112.md 13.12
    static const int64_t min_m_wide = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_MIN_M_WIDE"); return e ? (int64_t) atoll(e) : (int64_t) 16; }();
    const int64_t floor_m = N > mul_mat_vec_max_cols ? min_m_wide : min_m;
    const bool wide = N > max_n && N <= wide_max_n && M <= max_m_wide;
    if (N < std::max<int64_t>(2, min_n) || (N > std::max<int64_t>(max_n, mul_mat_vec_max_cols) && !wide) ||
        M < std::max<int64_t>(16, floor_m) || K < 64 || K % 64 != 0 ||
        src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src1)) {
        return false;
    }
    const size_t qs = ggml_type_size(src0->type);
    if (src0->nb[0] != qs || src0->nb[1] % (2 * qs) != 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint64_t range = device->properties.limits.maxStorageBufferRange;
    if (ggml_nbytes(src0) > range || ggml_nbytes(src1) > range || ggml_nbytes(dst) > range) {
        return false;
    }
    vk_subbuffer a, b, d;
    if (!ggml_vk_fork_tensor_buffer(ctx, src0, 4, a) || !ggml_vk_fork_tensor_buffer(ctx, dst, 4, d)) {
        return false;
    }
    // B read in place: columns and the start on 16 bytes (the shader reads vec4 / 8 halves); otherwise f32 ones go to the
    // f16 copy, which reads them on 4 bytes
    bool to_f16 = src1->type == GGML_TYPE_F32 && (b16_copy || !device->pipeline_mm_f16reg_vfy[0]);
    if (!to_f16 && (src1->nb[1] % 16 != 0 || !ggml_vk_fork_tensor_buffer(ctx, src1, 16, b))) {
        if (src1->type != GGML_TYPE_F32) {
            return false;
        }
        to_f16 = true;
    }
    if (to_f16 && (!ggml_vk_fork_tensor_buffer(ctx, src1, 4, b) || !ggml_vk_fork_cpy_f16_sat(ctx, src1, nullptr))) {
        return false;
    }
    const int bi = src1->type == GGML_TYPE_F16 || to_f16 ? 1 : 0;
    vk_pipeline pipeline = device->pipeline_mm_f16reg_vfy[bi];
    if (!pipeline) {
        return false;
    }
    if (check_only) {
        return true;
    }
    if (to_f16 && !ggml_vk_fork_f16reg_copy_b(ctx, subctx, src1, b)) {
        GGML_ABORT("ggml_vk_fork_mm_f16reg_verify: no f16 copy of %s", src1->name);
    }

    // the fused f16reg shaders declare their own push constants (mul_mm_f16reg.comp), the coopmat fields of
    // vk_mat_mat_push_constants are not in them
    vk_fork_mm_push_constants pc = {};
    pc.M           = (uint32_t) M;
    pc.N           = (uint32_t) N;
    pc.K           = (uint32_t) K;
    pc.stride_a    = (uint32_t) (src0->nb[1] / qs * ggml_blck_size(src0->type));
    pc.stride_b    = to_f16 ? (uint32_t) K : (uint32_t) (src1->nb[1] / ggml_type_size(src1->type));
    pc.stride_d    = (uint32_t) (dst->nb[1] / sizeof(float));
    pc.num_batches = 1;
    pc.k_split     = (uint32_t) K;
    pc.ne02        = 1;
    pc.ne12        = 1;
    pc.broadcast2  = 1;
    pc.broadcast3  = 1;
    pc.padded_N    = (uint32_t) N;

    // K in slices, so that the tiles of M fill the cores: 320 rows over K 10240 is 5 workgroups of the 40 the 395 has,
    // 85 us a call against the 14 its bytes take at 231 GB/s (profile-20261119-130821, 96 calls of the hc down per check
    // of 9 tokens, 8.17 ms). The parts go one after another into the scratch of the matmul path and its reduce sums them.
    // GGML_VK_MM_F16REG_VERIFY_SPLIT_K caps the slices (1: off)
    static const int64_t split_cap = [] { const char * e = getenv("GGML_VK_MM_F16REG_VERIFY_SPLIT_K"); return e ? (int64_t) atoll(e) : (int64_t) 8; }();
    const uint32_t ne = (uint32_t) (M * N);
    const uint32_t m_tiles = (uint32_t) CEIL_DIV(M, (int64_t) pipeline->wg_denoms[0]);
    uint32_t split_k = 1;
    if (split_cap > 1 && K >= 2048 && pc.stride_d == (uint32_t) M && ne % 4 == 0 &&
        (int64_t) m_tiles * 2 <= (int64_t) device->shader_core_count) {
        split_k = (uint32_t) std::min<int64_t>(split_cap, (int64_t) device->shader_core_count / std::max<uint32_t>(m_tiles, 1));
    }
    // the slices are rounded up to a block pair of a row (256 columns) and the last one must stay non-empty
    while (split_k > 1) {
        const int64_t raw = CEIL_DIV(K, (int64_t) split_k);
        const int64_t chunk = std::max<int64_t>(256, (raw + 255) / 256 * 256);
        if (chunk * (split_k - 1) < K) {
            pc.k_split = (uint32_t) chunk;
            break;
        }
        split_k--;
    }
    if (split_k > 1 && (size_t) ne * split_k * sizeof(float) > range) {
        split_k    = 1;
        pc.k_split = (uint32_t) K;
    }

    // the first use of each pipeline, every one with GGML_VK_MM_F16REG_LOG=1 (test-mmvq-planes-fork --verify looks for it)
    static const bool log_all = getenv("GGML_VK_MM_F16REG_LOG") != nullptr;
    static bool logged[2] = {};
    if (!logged[bi] || log_all) {
        logged[bi] = true;
        const std::string note = split_k > 1 ? ", K in " + std::to_string(split_k) + " slices" : "";
        GGML_LOG_INFO("ggml_vulkan: MUL_MAT q8_0 %ld x %ld x %ld on %s%s\n", (long) M, (long) N, (long) K, pipeline->name.c_str(),
                      note.c_str());
    }

    vk_subbuffer dk = d;
    if (split_k > 1) {
        const size_t need = (size_t) ne * split_k * sizeof(float);
        if (ctx->prealloc_size_split_k < need) {
            ctx->prealloc_size_split_k = need;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }
        if (ctx->prealloc_split_k_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }
        ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_matmul_split_k_reduce, 1);
        dk = { ctx->prealloc_split_k, 0, need };
    }
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { a, b, dk }, pc,
                              { m_tiles * pipeline->wg_denoms[0] * split_k, (uint32_t) N, 1 });
    if (split_k > 1) {
        ggml_vk_sync_buffers(ctx, subctx);
        const std::array<uint32_t, 2> pc2 = { ne, split_k };
        ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_matmul_split_k_reduce, { dk, d }, pc2, { ne, 1, 1 });
        ctx->prealloc_split_k_need_sync = true;
    }
    return true;
}

// GATED_DELTA_NET_LAZY: one workgroup row per head of each info row, laid out as the plain net (gated_delta_net.comp);
// the replay alone (op_params[0] 2) has no q, k, v, g and beta and binds the state in their place
static int ggml_vk_gdn_size_idx(uint32_t S_v) {
    switch (S_v) {
        case 16:  return 0;
        case 32:  return 1;
        case 64:  return 2;
        case 128: return 3;
        default:  return -1;
    }
}

bool ggml_vk_gated_delta_net_lazy_supported(const ggml_tensor * op) {
    const int      mode = ggml_get_op_params_i32(op, 0);
    const uint32_t S_v  = mode == 2 ? (uint32_t) ggml_get_op_params_i32(op, 1) : (uint32_t) op->src[2]->ne[0];
    if (ggml_vk_gdn_size_idx(S_v) < 0 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[5]->type != GGML_TYPE_F32 || op->src[6]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_I32) {
        return false;
    }
    for (int i = 0; mode == 1 && i < 5; i++) {
        if (op->src[i]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    return true;
}

void ggml_vk_gated_delta_net_lazy(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const int mode = ggml_get_op_params_i32(dst, 0);

    const ggml_tensor * src_q    = dst->src[0];
    const ggml_tensor * src_k    = dst->src[1];
    const ggml_tensor * src_v    = dst->src[2];
    const ggml_tensor * src_beta = dst->src[4];
    const ggml_tensor * state    = dst->src[5];
    const ggml_tensor * rec      = dst->src[6];
    const ggml_tensor * info     = dst->src[7];

    const uint32_t S_v = mode == 2 ? (uint32_t) ggml_get_op_params_i32(dst, 1) : (uint32_t) src_v->ne[0];
    const uint32_t H   = mode == 2 ? (uint32_t) ggml_get_op_params_i32(dst, 2) : (uint32_t) src_v->ne[1];
    const uint32_t H_k = mode == 2 ? (uint32_t) ggml_get_op_params_i32(dst, 3) : (uint32_t) src_k->ne[1];

    const int si = ggml_vk_gdn_size_idx(S_v);
    GGML_ASSERT(si >= 0);
    vk_pipeline pipeline = ctx->device->pipeline_gated_delta_net_lazy[si][mode - 1];
    GGML_ASSERT(pipeline != nullptr);

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    const vk_subbuffer state_buf = ggml_vk_tensor_subbuffer(ctx, state);
    const vk_subbuffer rec_buf   = ggml_vk_tensor_subbuffer(ctx, rec);
    const vk_subbuffer info_buf  = ggml_vk_tensor_subbuffer(ctx, info);
    const vk_subbuffer dst_buf   = mode == 2 ? state_buf : ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer src_buf[5];
    for (int i = 0; i < 5; i++) {
        src_buf[i] = mode == 2 ? state_buf : ggml_vk_tensor_subbuffer(ctx, dst->src[i]);
    }

    vk_op_gated_delta_net_lazy_push_constants pc = {};
    pc.H          = H;
    pc.H_k        = H_k;
    pc.scale      = 1.0f / sqrtf((float) S_v);
    pc.rec_floats = (uint32_t) rec->ne[0];
    pc.rec_set    = (uint32_t) (rec->nb[2] / sizeof(float));
    if (mode == 1) {
        pc.n_tokens = (uint32_t) src_v->ne[2];
        pc.sq1 = (uint32_t) (src_q->nb[1] / sizeof(float));
        pc.sq2 = (uint32_t) (src_q->nb[2] / sizeof(float));
        pc.sq3 = (uint32_t) (src_q->nb[3] / sizeof(float));
        pc.sk1 = (uint32_t) (src_k->nb[1] / sizeof(float));
        pc.sk2 = (uint32_t) (src_k->nb[2] / sizeof(float));
        pc.sk3 = (uint32_t) (src_k->nb[3] / sizeof(float));
        pc.sv1 = (uint32_t) (src_v->nb[1] / sizeof(float));
        pc.sv2 = (uint32_t) (src_v->nb[2] / sizeof(float));
        pc.sv3 = (uint32_t) (src_v->nb[3] / sizeof(float));
        pc.sb1 = (uint32_t) (src_beta->nb[1] / sizeof(float));
        pc.sb2 = (uint32_t) (src_beta->nb[2] / sizeof(float));
        pc.sb3 = (uint32_t) (src_beta->nb[3] / sizeof(float));
        pc.rq3 = (uint32_t) (src_v->ne[3] / src_q->ne[3]);
    } else {
        pc.rq3 = 1;
    }

    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
        {src_buf[0], src_buf[1], src_buf[2], src_buf[3], src_buf[4], state_buf, rec_buf, info_buf, dst_buf},
        pc, { H, (uint32_t) info->ne[1], S_v });
}

vk_pipeline ggml_vk_fork_mmvq_quantize_pipeline(const ggml_backend_vk_context * ctx, ggml_type type) {
    return ggml_vk_fork_mmvq_planes_of(ctx->device, type) == 2 ? ctx->device->pipeline_quantize_q8_1_x4_p2
                                                               : ctx->device->pipeline_quantize_q8_1_x4;
}

// MUL_MAT_ID of the decode and of the draft checks on mul_mat_vec_id_fork.comp (GGML_VK_MMV_ID_FORK, see
// ggml_vk_fork_mmv_id_init): src1
// quantized to q8_1 x4 blocks in prealloc_y as the upstream mat-vec does it (and found there for the second projection
// of the same activations), then one dispatch over (row blocks, slots, tokens). A fused MUL by the routing weights is
// read as [token * nei0 + slot]; the fused ADD_ID of a bias stays on the upstream path
static bool ggml_vk_fork_mmv_id_impl(ggml_backend_vk_context * ctx, vk_context & subctx,
                                     const struct ggml_cgraph * cgraph, int node_idx);

bool ggml_vk_fork_mmv_id(ggml_backend_vk_context * ctx, vk_context & subctx, const struct ggml_cgraph * cgraph, int node_idx) {
    const bool took = ggml_vk_fork_mmv_id_impl(ctx, subctx, cgraph, node_idx);
    ggml_vk_fork_hook_mmv_id.count(took);
    return took;
}

static bool ggml_vk_fork_mmv_id_impl(ggml_backend_vk_context * ctx, vk_context & subctx,
                                     const struct ggml_cgraph * cgraph, int node_idx) {
    ggml_tensor * dst = cgraph->nodes[node_idx];
    if (!ggml_vk_fork_mmv_id_takes(ctx, dst)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    uint32_t fusion_flags = 0;
    const ggml_tensor * scale = nullptr;
    if (ctx->num_additional_fused_ops > 0) {
        const ggml_tensor * next = cgraph->nodes[node_idx + 1];
        if (ctx->num_additional_fused_ops != 1 || next->op != GGML_OP_MUL) {
            return false;
        }
        scale = next->src[1];
        fusion_flags |= 0x4;   // MAT_VEC_FUSION_FLAGS_SCALE0
    }

    // GGML_VK_MMV_ID_FORK_BF32: the shader reads src1 as it is, so there is no q8_1 pass, no prealloc_y and no planes
    const bool bf32 = ctx->device->mmv_id_fork_bf32;
    vk_pipeline pipeline = ctx->device->pipeline_mmv_id_fork[src0->type];
    vk_pipeline to_q8_1  = bf32 ? nullptr : ggml_vk_fork_mmvq_quantize_pipeline(ctx, src0->type);
    GGML_ASSERT(pipeline != nullptr && (bf32 || to_q8_1 != nullptr));

    // the shader takes GGML_VK_MMV_ID_FORK_NT tokens at once, whatever the gate let through: a longer draft check goes in
    // chunks of them over the same pipeline (GGML_VK_MMV_ID_FORK_MAX_TOK)
    const uint32_t nei0   = (uint32_t) ids->ne[0];
    const uint32_t ntok   = (uint32_t) ids->ne[1];
    const uint32_t nt     = std::min(ntok, GGML_VK_MMV_ID_FORK_NT);
    const uint32_t nchunk = (ntok + nt - 1) / nt;

    const uint64_t y_ne = ggml_nelements(src1);
    const uint64_t y_sz = ggml_vk_align_size(y_ne, 128) * ggml_type_size(GGML_TYPE_Q8_1) / ggml_blck_size(GGML_TYPE_Q8_1) *
                          ggml_vk_fork_mmvq_planes_of(ctx->device, src0->type);
    if (!bf32) {
        if (y_sz > ctx->device->properties.limits.maxStorageBufferRange) {
            GGML_ABORT("Requested preallocation size is too large");
        }
        if (ctx->prealloc_size_y < y_sz) {
            ctx->prealloc_size_y = y_sz;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }
        ggml_pipeline_request_descriptor_sets(ctx, to_q8_1, 1);
    }
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, nchunk);

    const ggml_tensor * out = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];
    vk_subbuffer d_D   = ggml_vk_tensor_subbuffer(ctx, out);
    vk_subbuffer d_X   = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_Qy  = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_ids = ggml_vk_tensor_subbuffer(ctx, ids);
    vk_subbuffer d_F0  = scale ? ggml_vk_tensor_subbuffer(ctx, scale) : d_D;
    vk_subbuffer d_Y   = bf32 ? d_Qy : vk_subbuffer{ ctx->prealloc_y, 0, ctx->prealloc_y->size };

    if (!bf32 && (ctx->prealloc_y_last_pipeline_used != to_q8_1.get() || ctx->prealloc_y_last_tensor_used != src1 ||
                  ctx->prealloc_y_last_k_padded)) {
        if (ctx->prealloc_y_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }
        ggml_vk_quantize_q8_1(ctx, subctx, d_Qy, d_Y, (uint32_t) y_ne, to_q8_1);
        ctx->prealloc_y_last_pipeline_used = to_q8_1.get();
        ctx->prealloc_y_last_tensor_used   = src1;
        ctx->prealloc_y_last_k_padded      = false;
    }

    const uint32_t nrows = (uint32_t) src0->ne[1];
    vk_mmv_id_fork_push_constants pc = {
        (uint32_t) src0->ne[0],
        nrows,
        (uint32_t) (src0->nb[2] / ggml_type_size(src0->type)),
        (uint32_t) src1->ne[1],
        nei0,
        nt,
        (uint32_t) (ids->nb[1] / sizeof(int32_t)),
        fusion_flags,
        (uint32_t) dst->ne[0],
        (uint32_t) (dst->ne[0] * dst->ne[1]),
    };
    // GGML_VK_MMV_ID_FORK_LOG: a line per dispatch (the tests count them)
    static const bool log = getenv("GGML_VK_MMV_ID_FORK_LOG") != nullptr;
    if (log) {
        GGML_LOG_INFO("ggml_vulkan: MUL_MAT_ID mat-vec fork %s %u x %u, %u tokens in %u of %u x %u slots%s\n", ggml_type_name(src0->type),
                      nrows, pc.ncols, ntok, nchunk, nt, nei0, scale ? ", router weights" : "");
    }
    // a chunk of tokens is the same dispatch with the buffers one token stride further
    auto tail = [](vk_subbuffer b, uint64_t off) { b.offset += off; b.size -= off; return b; };
    // a token of the activations is ne11 of its rows: rows of align(K, 128) q8_1 codes times the planes, or ne10 f32
    // values each (src1 is contiguous, the gate checks it)
    const uint64_t y_tok = bf32 ? (uint64_t) src1->nb[1] * src1->ne[1] :
                           (uint64_t) src1->ne[1] * ggml_vk_align_size(src0->ne[0], 128) * ggml_type_size(GGML_TYPE_Q8_1) /
                           ggml_blck_size(GGML_TYPE_Q8_1) * ggml_vk_fork_mmvq_planes_of(ctx->device, src0->type);
    const uint64_t d_tok = (uint64_t) pc.batch_stride_d * sizeof(float);
    const uint64_t f_tok = (uint64_t) nei0 * sizeof(float);
    const uint64_t i_tok = (uint64_t) pc.nbi1 * sizeof(int32_t);
    for (uint32_t t0 = 0; t0 < ntok; t0 += nt) {
        const uint64_t off = t0 * d_tok;
        pc.nei1 = std::min(nt, ntok - t0);
        // wg_denoms[0] holds the rows of a workgroup
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
                                  { d_X, tail(d_Y, t0 * y_tok), tail(d_D, off), tail(d_F0, scale ? t0 * f_tok : off), d_D,
                                    tail(d_ids, t0 * i_tok) },
                                  pc, { nrows, nei0, pc.nei1 });
    }
    if (!bf32) {
        ctx->prealloc_y_need_sync = true;
    }
    return true;
}
