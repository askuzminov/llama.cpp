// the fork's tests, included by test-backend-ops.cpp after the upstream test classes: its own test classes and the
// cases make_test_cases_eval and make_test_cases_perf append at their end

// a row of ids uses the last expert more than once, as the MoE cache does with its zero slot
struct test_mul_mat_id_repeat : public test_mul_mat_id {
    test_mul_mat_id_repeat(ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b, int64_t m, int64_t n, int64_t k)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_mul_mat_set_hint(out, GGML_HINT_IDS_REPEAT);
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_REPEAT";
    }

    void init_ids(ggml_context * ctx) {
        std::random_device rd;
        std::default_random_engine rng(rd());
        std::vector<int32_t> experts(n_mats - 1);
        for (int i = 0; i < n_mats - 1; i++) {
            experts[i] = i;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) {
                continue;
            }
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                // a random number of distinct experts, the other uses go to the last expert
                std::shuffle(experts.begin(), experts.end(), rng);
                const int n_distinct = std::min<int>(rng() % (n_used + 1), n_mats - 1);
                std::vector<int32_t> data(t->ne[0], n_mats - 1);
                std::copy(experts.begin(), experts.begin() + n_distinct, data.begin());
                std::shuffle(data.begin(), data.begin() + n_used, rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
            }
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_ids(ctx);
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_ids(ctx);
    }
};

// activations above the f16 range (|x| > 65504) in a few tokens. The Vulkan f16reg matmuls read f16 activations (the
// f16 copy, cpy_f16_sat_fork.comp, or the conversion in the tile, f16sat2): saturated there, 7e4 is read as 65504 and the
// result stays finite, 6% off in the columns of those tokens; an unsaturated conversion gives inf and NaN, which fail the
// compare. The weights stay within 0.25, so that the results stay within the f16 range of the upstream paths that sum in
// f16 (MoltenVK). The values come in pairs +7e4, -7e4 within a block of 32: the q8_1 activations of the CPU reference
// (q4_1, q5_1) keep d * sum of the block in f16, and a block that sums above 65504 makes the reference itself inf (the same
// holds for the q8_1 paths of Vulkan and CUDA). An upstream path that converts to f16 without saturation fails here
static void init_f16_range(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (strcmp(t->name, "a") == 0 || strcmp(t->name, "as") == 0) {
            init_tensor_uniform(t, -0.25f, 0.25f);
            continue;
        }
        if (strcmp(t->name, "b") != 0 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            continue;
        }
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        for (size_t i = 7; i + 1 < v.size(); i += 32*128 + 32) {
            v[i]     =  7.0e4f;
            v[i + 1] = -7.0e4f;
        }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
}

struct test_mul_mat_f16_range : public test_mul_mat {
    test_mul_mat_f16_range(ggml_type type_a, int64_t m, int64_t n, int64_t k)
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_F16_RANGE";
    }

    double max_nmse_err() override { return 0.02; }
    double max_nmse_err(ggml_backend_t backend) override { GGML_UNUSED(backend); return max_nmse_err(); }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat::initialize_tensors(ctx);
        init_f16_range(ctx);
    }
};

// the dense q8_0 matmuls of the draft checks (2-8 columns of 1024 rows and more): on Vulkan the f16 coopmat tile of
// GGML_VK_MM_F16REG_VERIFY when it is set, else the int8 mat-vec; its own name for CHECKOPS and -o
struct test_mul_mat_verify : public test_mul_mat {
    test_mul_mat_verify(ggml_type type_b, int64_t m, int64_t n, int64_t k)
        : test_mul_mat(GGML_TYPE_Q8_0, type_b, m, n, k, {1, 1}, {1, 1}) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_VERIFY";
    }
};

struct test_mul_mat_id_f16_range : public test_mul_mat_id {
    test_mul_mat_id_f16_range(ggml_type type_a, int n_mats, int n_used, int64_t m, int64_t n, int64_t k)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, false, m, n, k) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_F16_RANGE";
    }

    double max_nmse_err() override { return 0.02; }
    double max_nmse_err(ggml_backend_t backend) override { GGML_UNUSED(backend); return max_nmse_err(); }

    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_f16_range(ctx);
    }
};

// MUL_MAT_ID and the MUL by the router weights of each token's slots ([1, n_used, n_tokens]), as build_moe_ffn has it
// after the down projection. Vulkan fuses the MUL into the mat-vec of up to 8 tokens of the fork (GGML_VK_MMV_ID_FORK
// reads the weights per token and slot; the upstream mat-vec fuses it at one token only). Few experts: the tokens of a
// case share most of them, so the shared reads of that shader are taken
struct test_mul_mat_id_scale : public test_mul_mat_id {
    test_mul_mat_id_scale(ggml_type type_a, int n_mats, int n_used, bool b, int64_t m, int64_t n, int64_t k)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_SCALE";
    }

    // the whole graph, so that the backend may fuse the MUL
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n);
        ggml_set_name(w, "w");
        out = ggml_mul(ctx, out, w);
        ggml_set_name(out, "out_w");
        return out;
    }
};

// the expert FFN of qwen4exp on Vulkan with the down projection reading the f16 cast of the GLU (LLAMA_MOE_DOWN_F16):
// up and gate MUL_MAT_ID, swiglu, cast to f16, the down MUL_MAT_ID of the f16, the router weights. Vulkan runs the first
// four as one shader that writes the f16 (MUL_MAT_ID_MUL_MAT_ID_GLU_CPY) and the down reads it in place
struct test_moe_glu_f16_down : public test_case {
    const ggml_type type_gu;
    const ggml_type type_down;
    const int n_mats;
    const int n_used;
    const int64_t n_ff;
    const int64_t n_embd;
    const int64_t n_tokens;

    test_moe_glu_f16_down(ggml_type type_gu, ggml_type type_down, int n_mats, int n_used, int64_t n_ff, int64_t n_embd, int64_t n_tokens)
        : type_gu(type_gu), type_down(type_down), n_mats(n_mats), n_used(n_used), n_ff(n_ff), n_embd(n_embd), n_tokens(n_tokens) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_GLU_F16_DOWN";
    }

    std::string vars() override {
        return VARS_TO_STR7(type_gu, type_down, n_mats, n_used, n_ff, n_embd, n_tokens);
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 5e-4; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * 3 * (uint64_t) n_ff * n_embd * n_tokens * n_used;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gates = ggml_new_tensor_3d(ctx, type_gu, n_embd, n_ff, n_mats);
        ggml_tensor * ups   = ggml_new_tensor_3d(ctx, type_gu, n_embd, n_ff, n_mats);
        ggml_tensor * downs = ggml_new_tensor_3d(ctx, type_down, n_ff, n_embd, n_mats);
        ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n_tokens);
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n_tokens, ids->nb[1], 0);
        }
        ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
        ggml_set_name(cur, "cur");

        ggml_tensor * up    = ggml_mul_mat_id(ctx, ups, cur, ids);
        ggml_tensor * gate  = ggml_mul_mat_id(ctx, gates, cur, ids);
        ggml_tensor * act   = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor * act16 = ggml_cast(ctx, act, GGML_TYPE_F16);
        ggml_tensor * out   = ggml_mul_mat_id(ctx, downs, act16, ids); // [n_embd, n_used, n_tokens]
        ggml_tensor * w     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens);
        out = ggml_mul(ctx, out, w);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, false);
    }
};

// the up projection of a hyper-connection mix of qwen4exp and the gated DSV4_HC_PRE after it: MUL_MAT of q8_0 gates for
// 4 streams of n_embd values, the reshape to [n_embd, 4, n_tokens], the mean of sigmoid(gate) * x over the streams.
// Vulkan with mul_mm_f16reg.comp does the DSV4_HC_PRE in the matmul's store (MUL_MAT_DSV4_HC_PRE). x in f32 or, as on
// Vulkan with LLAMA_HC_F16, cast to f16
struct test_mm_hc_pre : public test_case {
    const bool    x_f16;
    const int64_t n_embd;
    const int64_t k;
    const int64_t n_tokens;

    test_mm_hc_pre(bool x_f16, int64_t n_embd, int64_t k, int64_t n_tokens) : x_f16(x_f16), n_embd(n_embd), k(k), n_tokens(n_tokens) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HC_PRE";
    }

    std::string vars() override {
        return VARS_TO_STR4(x_f16, n_embd, k, n_tokens);
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 5e-4; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * (uint64_t) 4 * n_embd * k * n_tokens;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, 4 * n_embd);
        ggml_tensor * lo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_set_name(lo, "lo");
        ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 4, n_tokens);
        ggml_set_name(x, "x");
        if (x_f16) {
            x = ggml_cast(ctx, x, GGML_TYPE_F16);
        }
        ggml_tensor * gate = ggml_mul_mat(ctx, w, lo);
        ggml_tensor * out  = ggml_dsv4_hc_pre_gated(ctx, x, ggml_reshape_3d(ctx, gate, n_embd, 4, n_tokens), 0.25f);
        ggml_set_name(out, "out");
        return out;
    }
};

// the q projection of an attention block of qwen4exp and what reads it: MUL_MAT of q8_0 weights whose rows are, head by
// head, n_embd_head rows of the query and n_embd_head rows of the gate; the view of the query rows by head, the RMS norm
// of a head and the mul by its weight; the view of the gate rows and their sigmoid. Vulkan with mul_mm_f16reg.comp does
// the norm and the mul in the store of the matmul (MUL_MAT_Q_NORM) when a head is the rows of its tile (256 by default,
// GGML_VK_MM_F16REG_QNORM) and writes the gate rows to the projection as before. The result reads both halves.
// kv: the k and v projections of the same input after the norm, as the model builds them, and graph_optimize over the
// graph: the projections are independent of one another, and the four nodes of the fusion have to end up in a row
struct test_mm_q_norm : public test_case {
    const ggml_type type_b;
    const int64_t   n_embd_head;
    const int64_t   n_head;
    const int64_t   k;
    const int64_t   n_tokens;
    const bool      kv;

    test_mm_q_norm(ggml_type type_b, int64_t n_embd_head, int64_t n_head, int64_t k, int64_t n_tokens, bool kv = false)
        : type_b(type_b), n_embd_head(n_embd_head), n_head(n_head), k(k), n_tokens(n_tokens), kv(kv) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_Q_NORM";
    }

    std::string vars() override {
        return VARS_TO_STR6(type_b, n_embd_head, n_head, k, n_tokens, kv);
    }

    bool run_whole_graph() override { return true; }
    bool test_graph_optimize() override { return kv; }

    // a q8_0 matmul of f16 activations under a norm: the int8 path ends near 1e-4
    double max_nmse_err() override { return 5e-4; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * (uint64_t) 2 * n_embd_head * n_head * k * n_tokens;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t fs = sizeof(float);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, 2 * n_embd_head * n_head);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tokens);
        ggml_set_name(x, "x");
        if (type_b != GGML_TYPE_F32) {
            x = ggml_cast(ctx, x, type_b);
        }
        ggml_tensor * q_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd_head);
        ggml_set_name(q_norm, "q_norm");

        ggml_tensor * q_full = ggml_mul_mat(ctx, wq, x);
        ggml_tensor * q = ggml_view_3d(ctx, q_full, n_embd_head, n_head, n_tokens,
                                       fs * n_embd_head * 2, fs * n_embd_head * 2 * n_head, 0);
        q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), q_norm);

        ggml_tensor * out = q;
        if (kv) {
            ggml_tensor * wk     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n_embd_head * n_head);
            ggml_tensor * wv     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n_embd_head * n_head);
            ggml_tensor * k_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd_head);
            ggml_set_name(k_norm, "k_norm");
            ggml_tensor * kc = ggml_mul_mat(ctx, wk, x);
            ggml_tensor * vc = ggml_mul_mat(ctx, wv, x);
            kc = ggml_reshape_3d(ctx, kc, n_embd_head, n_head, n_tokens);
            kc = ggml_mul(ctx, ggml_rms_norm(ctx, kc, 1e-6f), k_norm);
            vc = ggml_reshape_3d(ctx, vc, n_embd_head, n_head, n_tokens);
            out = ggml_add(ctx, ggml_add(ctx, out, kc), ggml_scale(ctx, vc, 1.0f / 16));
        }

        ggml_tensor * gate = ggml_view_3d(ctx, q_full, n_embd_head, n_head, n_tokens,
                                          fs * n_embd_head * 2, fs * n_embd_head * 2 * n_head, fs * n_embd_head);
        out = ggml_add(ctx, out, ggml_sigmoid(ctx, gate));
        ggml_set_name(out, "out");
        return out;
    }
};

// a whole hyper-connection mix of qwen4exp as its graph builds it on Vulkan (build_hc_mix): the grouped RMS norm cast to
// f16, the down projection, silu of 1/4 of it, the up projection, the gated DSV4_HC_PRE, and the injection matmul of the
// same streams. with graph_optimize, so that the injection matmul is free to move between the up projection and the
// DSV4_HC_PRE (the reorder of MUL_MAT_DSV4_HC_PRE keeps them together)
struct test_hc_mix : public test_case {
    const int64_t n_embd;
    const int64_t rank;
    const int64_t n_tokens;

    test_hc_mix(int64_t n_embd, int64_t rank, int64_t n_tokens) : n_embd(n_embd), rank(rank), n_tokens(n_tokens) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "HC_MIX";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_embd, rank, n_tokens);
    }

    bool run_whole_graph() override { return true; }
    bool test_graph_optimize() override { return true; }

    // two q8_0 matmuls in a row, the second of a silu of the first: the int8 path ends near 5e-4
    double max_nmse_err() override { return 2e-3; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hc = 4;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(x, "x");
        ggml_tensor * w_norm   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
        ggml_tensor * w_down   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc * n_embd, rank);
        ggml_tensor * w_up     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, rank, hc * n_embd);
        ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc * n_embd, hc);

        ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w_norm);
        xn = ggml_cast(ctx, xn, GGML_TYPE_F16);
        xn = ggml_reshape_2d(ctx, xn, hc * n_embd, n_tokens);

        ggml_tensor * lo   = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / hc));
        ggml_tensor * gate = ggml_mul_mat(ctx, w_up, lo);
        ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                                                     ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens), 1.0f / hc);
        ggml_tensor * inject = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, xn, w_inject))); // [hc, n_tokens]

        // both results in one output: the mix plus the sum of the injection of its token
        ggml_tensor * out = ggml_add(ctx, mixed, ggml_sum_rows(ctx, inject));
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL_MAT followed by RELU, as the per-head indexer scores of qwen4exp. heads > 1 reads b as every heads-th row of
// a larger matrix (the scores of one head). backends may rectify the result at the matmul store
struct test_mul_mat_relu : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t heads;

    std::string vars() override {
        return VARS_TO_STR6(type_a, type_b, m, n, k, heads);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_RELU";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    bool run_whole_graph() override { return true; }

    test_mul_mat_relu(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 64, int64_t n = 32, int64_t k = 128, int64_t heads = 1)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), heads(heads) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_2d(ctx, type_b, k, n*heads);
        ggml_set_name(b, "b");
        if (heads > 1) {
            b = ggml_view_2d(ctx, b, k, n, heads*b->nb[1], (heads - 1)*b->nb[1]);
            ggml_set_name(b, "b_head");
        }

        ggml_tensor * out = ggml_relu(ctx, ggml_mul_mat(ctx, a, b));
        ggml_set_name(out, "out");

        return out;
    }
};

// the scores of the qwen4exp indexer heads: for each head a MUL_MAT of the same a by the rows of that head in q (the heads
// of a token are adjacent rows), a RELU, the sum over the heads and the add of a bias. backends may do it in one matmul.
// no perf cases: perf mode repeats only the last node
struct test_mul_mat_headsum : public test_case {
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t heads;
    const bool bias;
    const ggml_type type_a; // the key pool: f16 by default since 09.10, f32 with LLAMA_QSA_POOL_F32
    const bool relu;        // false: the same chain without the RELU, which the fused head matmul must not take

    std::string vars() override {
        return VARS_TO_STR7(type_a, m, n, k, heads, bias, relu);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HEADSUM";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    bool run_whole_graph() override { return true; }

    test_mul_mat_headsum(int64_t m = 64, int64_t n = 32, int64_t k = 128, int64_t heads = 4, bool bias = true,
                         ggml_type type_a = GGML_TYPE_F32, bool relu = true)
        : m(m), n(n), k(k), heads(heads), bias(bias), type_a(type_a), relu(relu) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");

        ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, heads*n);
        ggml_set_name(q, "q");

        ggml_tensor * out = nullptr;
        for (int64_t h = 0; h < heads; ++h) {
            ggml_tensor * qh = ggml_view_2d(ctx, q, k, n, heads*q->nb[1], h*q->nb[1]);
            ggml_tensor * score = ggml_mul_mat(ctx, a, qh);
            if (relu) {
                score = ggml_relu(ctx, score);
            }
            out = out ? ggml_add(ctx, out, score) : score;
        }

        if (bias) {
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
            ggml_set_name(b, "bias");
            out = ggml_add(ctx, out, b);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// LIGHTNING_INDEXER as the qwen4exp graph builds it: unit head weights made by a FILL of 1, which lets a backend run a
// prompt on its fused head matmul (Vulkan: ggml_vk_fork_lid_headsum, 4 heads, one stream, from 65 tokens)
struct test_lightning_indexer_unit : public test_case {
    const int64_t nh;
    const int64_t kv;
    const int64_t nb;
    const ggml_type type_K;

    std::string vars() override {
        return VARS_TO_STR4(type_K, nh, kv, nb);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LIGHTNING_INDEXER_UNIT";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    bool run_whole_graph() override { return true; }

    test_lightning_indexer_unit(int64_t nh = 4, int64_t kv = 1000, int64_t nb = 300, ggml_type type_K = GGML_TYPE_F16)
        : nh(nh), kv(kv), nb(nb), type_K(type_K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, nh, nb, 1);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, 128, 1, kv, 1);
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, 1), 1.0f);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, 1);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->op == GGML_OP_NONE) {
                init_tensor_uniform(t);
            }
        }
    }
};

// fork: GGML_OP_FLASH_ATTN_LIST, each query row over its own list of cells (ggml_flash_attn_list). blk is the run of
// consecutive cells of a selection (4 for the qwen4exp blocks); the lists hold unique cells in random order, a few -1
// slots and -inf values, the rest values in [-1, 0]
struct test_flash_attn_list : public test_case {
    const int64_t hsk;
    const int64_t hsv;
    const int64_t nh;   // KV heads
    const int64_t gqa;  // query heads per KV head
    const int64_t kv;
    const int64_t nb;
    const int64_t n_list;
    const int64_t blk;
    const int64_t ns;   // streams (ne3)
    const ggml_type type_kv;

    std::string vars() override {
        return VARS_TO_STR10(hsk, hsv, nh, gqa, kv, nb, n_list, blk, ns, type_kv);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_list(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 1, int64_t gqa = 8, int64_t kv = 4096,
                         int64_t nb = 16, int64_t n_list = 512, int64_t blk = 4, int64_t ns = 1,
                         ggml_type type_kv = GGML_TYPE_F16)
        : hsk(hsk), hsv(hsv), nh(nh), gqa(gqa), kv(kv), nb(nb), n_list(n_list), blk(blk), ns(ns), type_kv(type_kv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, nb, nh*gqa, ns);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_kv, hsk, kv, nh, ns);
        ggml_set_name(k, "k");
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_kv, hsv, kv, nh, ns);
        ggml_set_name(v, "v");
        ggml_tensor * vals = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_list, nb, 1, ns);
        ggml_set_name(vals, "vals");
        ggml_tensor * idx = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, n_list, nb, ns);
        ggml_set_name(idx, "idx");

        ggml_tensor * out = ggml_flash_attn_list(ctx, q, k, v, vals, idx, 1.0f/sqrtf((float) hsk));
        // the Vulkan FA picks f32 accumulators by ggml_prec_get_acc (8e5a58df8), which has to know this op, or the
        // list runs with f16 accumulators where the device has fp16
        GGML_ASSERT(ggml_prec_get_acc(out) == GGML_PREC_F32);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x115Fu);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "idx") == 0) {
                const int64_t n_blk = kv/blk;
                std::vector<int32_t> order(n_blk);
                std::vector<int32_t> data(ggml_nelements(t));
                for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                    for (int64_t b = 0; b < n_blk; ++b) {
                        order[b] = (int32_t) b;
                    }
                    std::shuffle(order.begin(), order.end(), gen);
                    for (int64_t s = 0; s < n_list; ++s) {
                        const int64_t b = s/blk;
                        data[row*n_list + s] = (b < n_blk && (s % 37) != 11) ? (int32_t) (order[b]*blk + s % blk) : -1;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "vals") == 0) {
                std::uniform_real_distribution<float> dist(-1.0f, 0.0f);
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = ggml_fp32_to_fp16((i % 10) == 3 ? -INFINITY : dist(gen));
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
            } else if (t->op == GGML_OP_NONE) {
                init_tensor_uniform(t);
            }
        }
    }
};

// the qwen4exp hc combine: SCALE, SIGMOID, SCALE of the injection and DSV4_HC_POST with it as the post weights.
// Vulkan and CUDA run the four as one HC_POST (HC_POST_GATE)
struct test_hc_post_gate : public test_case {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    comb;

    std::string vars() override {
        return VARS_TO_STR3(n_embd, n_tokens, comb);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "HC_POST_GATE";
    }

    bool run_whole_graph() override { return true; }

    test_hc_post_gate(int64_t n_embd = 2560, int64_t n_tokens = 3, bool comb = false)
        : n_embd(n_embd), n_tokens(n_tokens), comb(comb) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hc = 4;
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");
        ggml_tensor * inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(inject, "inject");
        ggml_tensor * c = nullptr;
        if (comb) {
            c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);
            ggml_set_name(c, "comb");
        }
        ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / (float) hc)), 2.0f);
        ggml_tensor * out = ggml_dsv4_hc_post(ctx, x, residual, w, c);
        ggml_set_name(out, "out");
        return out;
    }
};

// the gated norm of the qwen4exp GDN output: RMS_NORM over rows of ne[0], MUL by a weight row, SIGMOID of the gate, MUL.
// pad > 0 reads a through a view with longer rows. backends may run it as one shader (Vulkan: RMS_NORM_MUL_SIGMOID_MUL)
struct test_rms_norm_gated : public test_case {
    const std::array<int64_t, 4> ne;
    const int64_t pad;

    std::string vars() override {
        return VARS_TO_STR2(ne, pad);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_SIGMOID_MUL";
    }

    bool run_whole_graph() override { return true; }

    test_rms_norm_gated(std::array<int64_t, 4> ne = {128, 48, 33, 1}, int64_t pad = 0) : ne(ne), pad(pad) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0] + pad, ne[1], ne[2], ne[3]);
        ggml_set_name(a, "a");
        if (pad > 0) {
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(w, "w");
        ggml_tensor * z = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(z, "z");

        ggml_tensor * out = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), w), ggml_sigmoid(ctx, z));
        ggml_set_name(out, "out");

        return out;
    }
};

// the l2 norm of the qwen4exp GDN q and k (build_gdn_l2_norm): RMS_NORM with eps/n, then SCALE by 1/sqrt(n), over heads
// of ne[0] read from rows of row_len (a view of the conv output). backends may fuse the scale (Vulkan: RMS_NORM_SCALE)
struct test_rms_norm_scale : public test_case {
    const std::array<int64_t, 3> ne;
    const int64_t row_len;

    std::string vars() override {
        return VARS_TO_STR2(ne, row_len);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_SCALE";
    }

    bool run_whole_graph() override { return true; }

    test_rms_norm_scale(std::array<int64_t, 3> ne = {128, 16, 33}, int64_t row_len = 10240) : ne(ne), row_len(row_len) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_len, ne[2]);
        ggml_set_name(src, "src");
        ggml_tensor * a = ggml_view_3d(ctx, src, ne[0], ne[1], ne[2], ne[0]*ggml_element_size(src), src->nb[1], ne[0]*ggml_element_size(src));
        ggml_set_name(a, "a");

        const float n = (float) ne[0];
        ggml_tensor * out = ggml_scale(ctx, ggml_rms_norm(ctx, a, 1e-6f/n), 1.0f/sqrtf(n));
        ggml_set_name(out, "out");

        return out;
    }
};

// the conv of a GDN layer: CONCAT of the conv state [ncs, nr, ns] and the transposed projection x [nr, nt, ns] along
// time, SSM_CONV with a [ncs + 1, nr] kernel, SILU. backends may read the state and x in the conv (Vulkan:
// CONCAT_SSM_CONV_SILU)
struct test_concat_ssm_conv : public test_case {
    const int64_t nr;
    const int64_t nt;
    const int64_t ns;
    const int64_t ncs;
    const bool silu;

    std::string vars() override {
        return VARS_TO_STR5(nr, nt, ns, ncs, silu);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONCAT_SSM_CONV";
    }

    bool run_whole_graph() override { return true; }

    test_concat_ssm_conv(int64_t nr = 1024, int64_t nt = 33, int64_t ns = 1, int64_t ncs = 3, bool silu = true)
        : nr(nr), nt(nt), ns(ns), ncs(ncs), silu(silu) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * st = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, ns);
        ggml_set_name(st, "state");
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, nt, ns);
        ggml_set_name(x, "x");
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncs + 1, nr);
        ggml_set_name(w, "w");

        ggml_tensor * out = ggml_ssm_conv(ctx, ggml_concat(ctx, st, ggml_transpose(ctx, x), 0), w);
        if (silu) {
            out = ggml_silu(ctx, out);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// the gate of a shared expert: MUL by one value per token (the sigmoid of a projection of the tokens) and ADD to the
// output of the routed experts, as in qwen4exp (ffn_shexp_gated, ffn_out). Vulkan runs the mul and the add in one pass
// (MUL_GATE_ADD, mul_gate_add.comp) when the sigmoid is not the node before the product: in the graphs of the model the
// graph pass has moved it away, here the gate is then an input (sigmoid = false). With the sigmoid next to the
// product (sigmoid = true) Vulkan takes SIGMOID_MUL and a plain ADD, and this shader does not run (08.12: every case
// was of that kind)
struct test_mul_gate_add : public test_case {
    const int64_t ne0;
    const int64_t nt;
    const bool    sigmoid;

    std::string vars() override {
        return VARS_TO_STR3(ne0, nt, sigmoid);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_GATE_ADD";
    }

    bool run_whole_graph() override { return true; }

    test_mul_gate_add(int64_t ne0 = 256, int64_t nt = 33, bool sigmoid = false) : ne0(ne0), nt(nt), sigmoid(sigmoid) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * moe   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
        ggml_set_name(moe, "moe_out");
        ggml_tensor * shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
        ggml_set_name(shexp, "ffn_shexp");
        ggml_tensor * gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);
        ggml_set_name(gate, "shared_gate");

        ggml_tensor * g   = sigmoid ? ggml_sigmoid(ctx, gate) : gate;
        ggml_tensor * mul = ggml_mul(ctx, shexp, g);
        ggml_tensor * out = ggml_add(ctx, moe, mul);
        ggml_set_name(out, "out");

        return out;
    }
};

// DSV4_HC_PRE over f16 streams, the f16 hc read of qwen4exp (LLAMA_HC_F16): x enters in f32 and is cast in the graph
struct test_dsv4_hc_pre_f16 : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    gated;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_PRE_F16";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_embd, n_tokens, gated);
    }

    bool run_whole_graph() override { return true; }

    test_dsv4_hc_pre_f16(int64_t n_embd, int64_t n_tokens, bool gated) : n_embd(n_embd), n_tokens(n_tokens), gated(gated) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * x16 = ggml_cast(ctx, x, GGML_TYPE_F16);

        if (gated) {
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
            ggml_set_name(gate, "gate");

            out = ggml_dsv4_hc_pre_gated(ctx, x16, gate, 1.0f/hc);
        } else {
            ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
            ggml_set_name(weights, "weights");

            out = ggml_dsv4_hc_pre(ctx, x16, weights);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// the hc_combine of qwen4exp and the grouped RMSNorm of the next hc read, cast to f16 (LLAMA_HC_F16): one shader on
// Vulkan from 32 tokens (HC_POST_NORM_F16), both outputs checked
struct test_dsv4_hc_post_norm_f16 : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;

    ggml_tensor * out_post = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST_NORM_F16";
    }

    std::string vars() override {
        return VARS_TO_STR2(n_embd, n_tokens);
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return { out_post, out };
    }

    test_dsv4_hc_post_norm_f16(int64_t n_embd, int64_t n_tokens) : n_embd(n_embd), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");

        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(post, "post");

        post = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, post, 1.0f / (float) hc)), 2.0f);

        out_post = ggml_dsv4_hc_post(ctx, x, residual, post, nullptr);
        ggml_set_name(out_post, "out_post");

        ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
        ggml_set_name(w_norm, "w_norm");

        out = ggml_cast(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, out_post, 1e-6f), w_norm), GGML_TYPE_F16);
        ggml_set_name(out, "out");
        return out;
    }
};

// the combine, the f16 norm and the injection of the next hc mix of qwen4exp: hc_post_norm_f16, the reshape of the f16
// streams to [hc*n_embd, n_tokens], the injection MUL_MAT(that, w_inject) transposed to [hc, n_tokens], and with rank > 0
// the hc down projection over the same reshape (q8_0, the int8 path quantizes the f16 streams; Vulkan: HC_POST_NORM_F16
// writes those q8_1 blocks itself, GGML_VK_HC_POST_NORM_Q8). the streams, the f16 copy, the injection (and the hc down)
// are compared
struct test_hc_post_mix : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const int64_t rank; // 0: no hc down

    ggml_tensor * out_post = nullptr;
    ggml_tensor * out_n    = nullptr;
    ggml_tensor * out_inj  = nullptr;
    ggml_tensor * out_down = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "HC_POST_MIX";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_embd, n_tokens, rank);
    }

    bool run_whole_graph() override { return true; }
    bool test_graph_optimize() override { return true; }

    // the CPU takes the f32 injection weight to f16 for its dot products (~1e-7); the hc down: an int8 matmul
    double max_nmse_err() override { return rank > 0 ? 2e-3 : 1e-6; }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        std::vector<ggml_tensor *> nodes = { out_post, out_n, out_inj };
        if (out_down) {
            nodes.push_back(out_down);
        }
        return nodes;
    }

    test_hc_post_mix(int64_t n_embd, int64_t n_tokens, int64_t rank) : n_embd(n_embd), n_tokens(n_tokens), rank(rank) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");

        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(post, "post");

        post = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, post, 1.0f / (float) hc)), 2.0f);

        out_post = ggml_dsv4_hc_post(ctx, x, residual, post, nullptr);
        ggml_set_name(out_post, "out_post");

        ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
        ggml_set_name(w_norm, "w_norm");

        out_n = ggml_cast(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, out_post, 1e-6f), w_norm), GGML_TYPE_F16);
        ggml_set_name(out_n, "out_n");

        ggml_tensor * xn = ggml_reshape_2d(ctx, out_n, hc * n_embd, n_tokens);

        ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc * n_embd, hc);
        ggml_set_name(w_inject, "w_inject");

        out_inj = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, xn, w_inject))); // [hc, n_tokens]
        ggml_set_name(out_inj, "out_inj");

        // one output that reads all of them
        out = ggml_sum_rows(ctx, out_inj);
        if (rank > 0) {
            ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc * n_embd, rank);
            ggml_set_name(w_down, "w_down");

            out_down = ggml_mul_mat(ctx, w_down, xn);
            ggml_set_name(out_down, "out_down");

            out = ggml_add(ctx, out, ggml_sum_rows(ctx, out_down));
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// GATED_DELTA_NET_LAZY, the qwen4exp delta net with deferred rollback (llama_memory_recurrent::rec_l). mode 1 runs the
// net from the rows of its cells with their records and writes the records of its tokens, mode 2 replays records into
// the rows the plain net reads. The info rows take the cases llama_memory_recurrent_context::lazy_info makes: a base
// with records, a rolled-back plane without them, a state left as it is, a base copied to a plane. The state rows and
// the records are read back after the op (each node runs alone, in graph order) and checked with its output
struct test_gated_delta_net_lazy : public test_case {
    const int     mode;
    const int64_t head_size;
    const int64_t H_v;
    const int64_t H_k;
    const int64_t n_seq_tokens;
    const int64_t n_seqs; // the info rows: the sequences of mode 1
    const int64_t R;      // the planes of a cell and the records of a set (1 + n_rs_seq)

    ggml_tensor * info = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_LAZY";
    }

    std::string vars() override {
        return VARS_TO_STR7(mode, head_size, H_v, H_k, n_seq_tokens, n_seqs, R);
    }

    test_gated_delta_net_lazy(int mode, int64_t head_size, int64_t H_v, int64_t H_k, int64_t n_seq_tokens, int64_t n_seqs,
                              int64_t R = 4)
        : mode(mode), head_size(head_size), H_v(H_v), H_k(H_k), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), R(R) {}

    // one cell per info row and a spare one
    int64_t n_cells() const { return n_seqs + 1; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S          = head_size;
        const int64_t rec_floats = H_v * S + H_k * S + H_v;

        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * H_v, n_cells() * R);
        ggml_tensor * rec   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rec_floats, R, 2 * n_cells());
        info = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 5, n_seqs);
        ggml_set_name(state, "state");
        ggml_set_name(rec,   "rec");
        ggml_set_name(info,  "info");

        ggml_tensor * res = nullptr;
        if (mode == 1) {
            ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
            ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
            ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, n_seq_tokens, n_seqs);
            ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_seq_tokens, n_seqs);
            ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_seq_tokens, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
            ggml_set_name(g, "g");
            ggml_set_name(beta, "beta");
            q = ggml_l2_norm(ctx, q, 1e-6f);
            k = ggml_l2_norm(ctx, k, 1e-6f);
            res = ggml_gated_delta_net_lazy(ctx, q, k, v, g, beta, state, rec, info);
        } else {
            res = ggml_gated_delta_net_replay(ctx, state, rec, info, (int) S, (int) H_v, (int) H_k);
        }
        ggml_set_name(res, "res");

        // the add visits its first source first, so the reads come after the op
        ggml_tensor * st = ggml_cont(ctx, ggml_view_2d(ctx, state, state->ne[0], state->ne[1], state->nb[1], 0));
        ggml_tensor * rc = ggml_cont(ctx, ggml_view_3d(ctx, rec, rec->ne[0], rec->ne[1], rec->ne[2], rec->nb[1], rec->nb[2], 0));
        ggml_set_name(st, "state_after");
        ggml_set_name(rc, "rec_after");
        return ggml_add(ctx, ggml_sum(ctx, res), ggml_add(ctx, ggml_sum(ctx, st), ggml_sum(ctx, rc)));
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op) || t->op != GGML_OP_NONE) {
                continue;
            }
            if (t == info) {
                const int64_t   C = n_cells();
                std::vector<int32_t> inf(5 * n_seqs);
                for (int64_t i = 0; i < n_seqs; i++) {
                    const int32_t c   = (int32_t) i;
                    const int32_t rho = (int32_t) (1 + i % (R - 1));
                    const int32_t a   = (int32_t) (i & 1);
                    int32_t *     r   = inf.data() + 5 * i;
                    r[3] = 2 * c + a;
                    r[4] = 2 * c + (a ^ 1);
                    if (mode == 1) {
                        // a base with records, the rolled-back plane of the plain net, a state without records
                        r[1] = c;
                        switch (i % 3) {
                            case 0:  r[0] = c;                 r[2] = (int32_t) (1 + i % R); break;
                            case 1:  r[0] = rho * (int32_t) C + c; r[2] = 0;                   break;
                            default: r[0] = c;                 r[2] = 0;                   break;
                        }
                    } else {
                        // records into a plane, records in place, nothing, a base copied to a plane
                        r[0] = c;
                        r[4] = r[3];
                        switch (i % 4) {
                            case 0:  r[1] = rho * (int32_t) C + c; r[2] = (int32_t) (1 + i % R); break;
                            case 1:  r[1] = c;                 r[2] = (int32_t) (1 + i % R); break;
                            case 2:  r[1] = c;                 r[2] = 0;                   break;
                            default: r[1] = rho * (int32_t) C + c; r[2] = 0;                   break;
                        }
                    }
                }
                ggml_backend_tensor_set(t, inf.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "rec") == 0) {
                // decays in (0, 1], keys and deltas of either sign do no harm over a few records
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the replay of llama_memory_recurrent::rec_flatten: one graph, a replay per layer (two states, one info row), run as a
// whole on the device of the layers
struct test_gated_delta_net_replay_layers : public test_case {
    const int64_t head_size;
    const int64_t H_v;
    const int64_t H_k;
    const int64_t R = 4;

    ggml_tensor * out1 = nullptr;
    ggml_tensor * out2 = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_REPLAY_LAYERS";
    }

    std::string vars() override {
        return VARS_TO_STR3(head_size, H_v, H_k);
    }

    test_gated_delta_net_replay_layers(int64_t head_size, int64_t H_v, int64_t H_k) : head_size(head_size), H_v(H_v), H_k(H_k) {}

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return { out1, out2 };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S          = head_size;
        const int64_t rec_floats = H_v * S + H_k * S + H_v;
        ggml_tensor * info = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 5, 1);
        ggml_set_name(info, "info");
        ggml_tensor * outs[2];
        for (int l = 0; l < 2; l++) {
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * H_v, 2 * R);
            ggml_tensor * rec   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rec_floats, R, 4);
            ggml_set_name(rec, "rec");
            outs[l] = ggml_gated_delta_net_replay(ctx, state, rec, info, (int) S, (int) H_v, (int) H_k);
        }
        out1 = outs[0];
        out2 = outs[1];
        return ggml_add(ctx, ggml_sum(ctx, out1), ggml_sum(ctx, out2));
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                const int32_t inf[5] = { 1, 1, 3, 3, 3 };
                ggml_backend_tensor_set(t, inf, 0, sizeof(inf));
            } else if (strcmp(t->name, "rec") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static void make_test_cases_eval_fork(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // the f16 range of the f16reg matmuls: dense q8_0 through the f16 copy (K <= 4096) and through the conversion in the
    // tile (K above), MUL_MAT_ID through the conversion in the tile
    test_cases.emplace_back(new test_mul_mat_f16_range(GGML_TYPE_Q8_0, 512, 129, 256));
    test_cases.emplace_back(new test_mul_mat_f16_range(GGML_TYPE_Q8_0, 512, 129, 4160));
    // the same range through the f16 copy of the draft checks (GGML_VK_MM_F16REG_VERIFY)
    test_cases.emplace_back(new test_mul_mat_f16_range(GGML_TYPE_Q8_0, 1024, 4, 256));
    // the draft checks: 2-8 columns over the 16 tokens of the tile, rows across the tile (1040), K of one stage (64), of
    // five (320), a short (640), qwen4exp's 2560 and a long one (6144); f16 activations read in place
    for (int64_t n : {2, 3, 5, 8}) {
        test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F32, 1024, n, 2560));
    }
    test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F32, 1040, 4, 64));
    test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F32, 2560, 8, 6144));
    test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F32, 4096, 7, 320));
    test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F32, 2560, 6, 640));
    test_cases.emplace_back(new test_mul_mat_verify(GGML_TYPE_F16, 1024, 4, 2560));
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id_f16_range(type_a, 4, 4, 256, 256, 256));
    }
    // the delta net with deferred rollback: the qwen4exp head sizes, grouped keys and not, a decode step and a verify
    for (int64_t S : {16, 32, 64, 128}) {
        for (auto hk : std::vector<std::array<int64_t, 2>>{{4, 2}, {2, 2}}) {
            for (int64_t nt : {1, 2, 4}) {
                for (int64_t ns : {1, 3, 7}) {
                    test_cases.emplace_back(new test_gated_delta_net_lazy(1, S, hk[0], hk[1], nt, ns));
                }
            }
            test_cases.emplace_back(new test_gated_delta_net_lazy(2, S, hk[0], hk[1], 1, 4));
            test_cases.emplace_back(new test_gated_delta_net_lazy(2, S, hk[0], hk[1], 1, 7));
        }
        test_cases.emplace_back(new test_gated_delta_net_replay_layers(S, 4, 2));
    }

    // FLASH_ATTN_LIST: the qwen4exp QSA shape (2 KV heads x 12, 256 dims, 2052 cells in blocks of 4), decode, MTP
    // checks and a prompt ubatch; GQA 8 and 1, two streams, a list longer than the cache
    for (int64_t nb : {1, 4, 64}) {
        test_cases.emplace_back(new test_flash_attn_list(256, 256, 2, 12, 8192, nb, 2052, 4));
    }
    test_cases.emplace_back(new test_flash_attn_list(128, 128, 1, 8, 4096, 37, 512, 4));
    test_cases.emplace_back(new test_flash_attn_list(128, 128, 4, 1, 4096, 33, 300, 1));
    test_cases.emplace_back(new test_flash_attn_list(256, 256, 2, 12, 4096, 16, 1024, 4, 2));
    test_cases.emplace_back(new test_flash_attn_list(64, 64, 1, 4, 256, 8, 512, 4));
    // a q8_0 KV cache (-ctk / -ctv q8_0, 22.10): the qwen4exp shape at decode and in a prompt ubatch
    for (int64_t nb : {1, 64}) {
        test_cases.emplace_back(new test_flash_attn_list(256, 256, 2, 12, 8192, nb, 2052, 4, 1, GGML_TYPE_Q8_0));
    }
    test_cases.emplace_back(new test_flash_attn_list(128, 128, 1, 8, 4096, 37, 512, 4, 1, GGML_TYPE_Q8_0));

    // GET_ROWS of short rows (CUDA: one thread per element, fork/getrows-fork.inc): the qwen4exp attention gathers of
    // a 64-token ubatch, the positions of the selected cells (rows of 1, flat), the mask values (rows of 1, per token)
    // and the cells of the selected blocks (rows of 4); a viewed source and index with a column offset
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 1, 4096, 2052*64, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 1, 4096, 2052, 64, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 4, 1024, 513*64, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 100, 30, 70, 3, 2, true, true, 2));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 128, 30, 70, 3, 2, true, true, 1));

    // Vulkan fuses the norm from 32 tokens on (GGML_VK_HC_POST_NORM_MIN_TOKENS)
    test_cases.emplace_back(new test_dsv4_hc_post(1, 1, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 33, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(257, 40, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(2560, 64, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 32, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(4097, 32, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 33, false, true, true, GGML_TYPE_F32, false, true));

    // one- and four-element rows (the qwen4exp sparse attention gathers) and an i32 row wider than 512
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 1, 64, 33, 16, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 4, 32, 100000, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 1000, 5, 4, 2, 1, false));

    // large tile coverage: m and n above 64 select the 128x128 tile on the non-coopmat2 path. n = 65
    // and 129 leave a partial last tile, m = 200 a partial row tile, k = 1056 the unaligned pipeline
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        for (int n : {65, 129, 512}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 256, n, 1024, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 200, 129, 1024, {1, 1}, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 256, 129, 1056, {1, 1}, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        for (int n : {65, 129, 512}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 256, n, 1024));
        }
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 2, false, 256, 256, 1024));
    }

    // 512 experts at prefill ubatch sizes (about 40 and 80 rows per expert)
    for (int n : {2048, 4096}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 10, false, 64, n, 256));
    }
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int64_t heads : {1, 4}) {
            test_cases.emplace_back(new test_mul_mat_relu(type_a, GGML_TYPE_F32, 64, 32, 128, heads));
            test_cases.emplace_back(new test_mul_mat_relu(type_a, GGML_TYPE_F32, 1000, 300, 128, heads));
            // a mat-vec size: no fusion, the same result
            test_cases.emplace_back(new test_mul_mat_relu(type_a, GGML_TYPE_F32, 64, 4, 128, heads));
        }
    }
    // the qwen4exp indexer has 4 heads; 1 token is a decode step, 3 a draft check, 2 and 8 heads are not fused
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (bool bias : {false, true}) {
            for (auto mn : std::vector<std::array<int64_t, 2>>{{64, 32}, {1000, 300}, {513, 77}, {1000, 1}, {1000, 3}}) {
                test_cases.emplace_back(new test_mul_mat_headsum(mn[0], mn[1], 128, 4, bias, type_a));
            }
            test_cases.emplace_back(new test_mul_mat_headsum(1000, 300, 128, 2, bias, type_a));
            test_cases.emplace_back(new test_mul_mat_headsum(1000, 300, 128, 8, bias, type_a));
            // review 10.11: the epilogue of the fused head matmul always rectifies, the chain check must refuse these
            for (auto mn : std::vector<std::array<int64_t, 2>>{{1000, 300}, {1000, 3}}) {
                test_cases.emplace_back(new test_mul_mat_headsum(mn[0], mn[1], 128, 4, bias, type_a, false));
            }
        }
    }
    // 4 heads take the fused head matmul on Vulkan at every token count, 64 heads the indexer shader
    for (ggml_type type_k : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto kn : std::vector<std::array<int64_t, 2>>{{1000, 65}, {1000, 300}, {4097, 512}, {513, 77}, {1000, 3}, {1000, 1}}) {
            test_cases.emplace_back(new test_lightning_indexer_unit(4, kn[0], kn[1], type_k));
        }
        test_cases.emplace_back(new test_lightning_indexer_unit(64, 1000, 300, type_k));
    }
    for (int64_t nt : {1, 3, 77}) {
        for (bool comb : {false, true}) {
            test_cases.emplace_back(new test_hc_post_gate(2560, nt, comb));
        }
    }

    // REPEAT of one element (the -inf the qwen4exp QSA mask starts from): Vulkan and CUDA run it as a fill, CUDA 16
    // bytes a thread, so sizes with a tail past a whole number of 16-byte stores
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32}) {
        test_cases.emplace_back(new test_repeat(type, {1, 1, 1, 1}, {1, 4096, 33, 1}));
        test_cases.emplace_back(new test_repeat(type, {1, 1, 1, 1}, {7, 13, 3, 2}));
        test_cases.emplace_back(new test_repeat(type, {1, 1, 1, 1}, {1, 1, 1, 1}));
    }

    // MoE cache: 37 slots and the zero slot, n_used 10 uses the templated ids helper and n_used 5 the generic one
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M}) {
        for (bool b : {false, true}) {
            for (int n : {1, 8, 9, 24, 31, 128}) {
                test_cases.emplace_back(new test_mul_mat_id_repeat(type_a, GGML_TYPE_F32, 38, 10, b, 256, n, 256));
            }
        }
    }
    for (int n : {9, 64}) {
        test_cases.emplace_back(new test_mul_mat_id_repeat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 17, 5, false, 256, n, 256));
    }

    // decode and draft checks of the qwen4exp experts (1-8 tokens, 10 of 12 or 40 experts): gate/up q4_K [640, 2560]
    // on the shared activation row, down q5_1 [2560, 640] on a row per slot, the router weights after the down; one
    // q4_K superblock per row and odd row counts for the tails
    for (int n : {1, 2, 3, 4, 8}) {
        for (int n_mats : {12, 40}) {
            test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, n_mats, 10, true, 640, n, 2560));
            test_cases.emplace_back(new test_mul_mat_id_scale(GGML_TYPE_Q5_1, n_mats, 10, false, 2560, n, 640));
        }
        test_cases.emplace_back(new test_mul_mat_id_scale(GGML_TYPE_Q4_K, 12, 10, true, 640, n, 2560));
        test_cases.emplace_back(new test_mul_mat_id_scale(GGML_TYPE_Q5_1, 12, 10, true, 2560, n, 640));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6, 4, false, 37, n, 256));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q5_1, GGML_TYPE_F32, 6, 4, true, 37, n, 160));
        // an expert twice in a token's ids next to experts the tokens share
        test_cases.emplace_back(new test_mul_mat_id_repeat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 38, 10, true, 64, n, 2560));
        test_cases.emplace_back(new test_mul_mat_id_repeat(GGML_TYPE_Q5_1, GGML_TYPE_F32, 38, 10, false, 64, n, 640));
    }

    // transposed sources; no i64, the CPU concat of it needs contiguous rows
    for (int v : { 16, 32, 48 }) {
        for (int dim : { 0, 1, 2, 3, }) {
            for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32 }) {
                test_cases.emplace_back(new test_concat(type, {11, 12, 13, 14}, 7, dim, v));
            }
        }
    }

    // conv state + transposed tokens, as before ssm_conv: many tiles, with partial tiles at the edges
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_concat(type, {3, 1100, 2, 1}, 67, 0, 16));
        test_cases.emplace_back(new test_concat(type, {45, 70, 3, 1}, 37, 1, 32));
    }

    // sparse mask, qwen4exp QSA shape: 24 q heads over 2 kv heads, head_dim 256
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // same, with the finite entries in aligned runs of 4 cells as the QSA block compression leaves them.
    // the last one has whole groups of query rows share a selection, which is what leaves a mask tile
    // entirely -inf and lets a backend skip it - that skip stays untested otherwise
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4, 64));

    // sparse prefill with few query rows: the heads of a group share the exact list of each row,
    // and the device is not full, so the list is also split over several workgroups
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 8192, 12, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 16, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2052, 0, 1, false, 4));

    // sparse mask where the rows of a tile pick different cells, so a tile cannot share one list
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 1024, 0, 1, false, 4,  8));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 1024, 0, 1, false, 4,  8));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512, 0, 1, false, 1, 16));

    // the depth the model is measured at: a 64k cache and a per-token selection of 2048 cells.
    // The Vulkan backend folds the 12 heads of a group into one tile here; without the fold the tile
    // walks the union of its rows, and without the union it re-tunes to a one-row tile
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    // the budget the model really asks for: top_k 2048 plus the tail of the last block, so 2052
    // cells, which is not a multiple of the 64-cell tile the backends walk
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 65536,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2052, 0, 1, false, 4));

    // prefill-sized batches go to matmul_id; on the Vulkan int8 coopmat path the experts' gate and up projections
    // and the swiglu run as one shader there (FUSED_GLU). q6_K has no fused shader and checks the plain path
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL,
                           GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (bool b : {false, true}) {
            for (int64_t m_batch : {16, 64, 200}) {
                test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, m_batch, 96, 256,
                    true, 16, 8, b, false, true, false, {1, 1}));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 32, 32, 256,
            true, 8, 2, false, false, true, false, {1, 1}, false, GGML_TYPE_F32, true));
    }

    // the shapes upstream keeps at K = 1, here with the fused cache copy of several snapshot slots
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   4, 1, false, 0, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   4, 1, false, 0, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 32,   4, 2, false, 0, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   8, 1, false, 0, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2, 2));

    // rms_norm_rows.comp on Vulkan: rows up to 512 columns, a row count that does not fill the last workgroup
    for (int64_t n : {1, 7, 33}) {
        test_cases.emplace_back(new test_rms_norm_gated({128, 48, n, 1}, 0));
        test_cases.emplace_back(new test_rms_norm_gated({128, 48, n, 1}, 64));
        test_cases.emplace_back(new test_rms_norm_scale({128, 16, n}, 10240));
    }
    test_cases.emplace_back(new test_rms_norm_gated({256, 3, 5, 2}, 0));
    test_cases.emplace_back(new test_rms_norm_gated({512, 4, 3, 1}, 0));
    test_cases.emplace_back(new test_rms_norm_gated({100, 5, 3, 1}, 7));
    test_cases.emplace_back(new test_rms_norm_scale({64, 4, 9}, 1000));
    test_cases.emplace_back(new test_rms_norm_scale({513, 2, 3}, 2000));
    for (int64_t nt : {1, 4, 33, 512}) {
        test_cases.emplace_back(new test_concat_ssm_conv(1024, nt, 1, 3, true));
    }
    // mul_gate_add.comp on Vulkan: the gate of a shared expert added to the experts' output in one pass. one value per
    // token, so the gate is read across the rows; 100 columns is a row that is not a multiple of the workgroup
    for (int64_t nt : {1, 5, 33}) {
        test_cases.emplace_back(new test_mul_gate_add(2560, nt));
        test_cases.emplace_back(new test_mul_gate_add(100, nt));
    }
    // the nodes as the model builds them, the sigmoid before the product: SIGMOID_MUL and ADD on Vulkan
    test_cases.emplace_back(new test_mul_gate_add(2560, 33, true));
    // ubatches of a prompt: 10 workgroups along x and nt along y, so 8192 and 16384 tokens stay on the fused shader too
    // (before the two axes -ub 8192 wanted 81920 workgroups along x and the pair fell back to mul.comp and add.comp).
    // which path a shape takes is test-mul-gate-add-fork's question, the numbers are the same on both
    test_cases.emplace_back(new test_mul_gate_add(2560, 4096));
    test_cases.emplace_back(new test_mul_gate_add(2560, 8192));
    test_cases.emplace_back(new test_mul_gate_add(2560, 16384));
    test_cases.emplace_back(new test_concat_ssm_conv(100, 17, 2, 3, true));
    test_cases.emplace_back(new test_concat_ssm_conv(64, 9, 1, 3, false));

    // mul_mmid_f16reg.comp on Vulkan (GGML_VK_MMID_F16REG): rows in 128-row tiles, K in 64-column stages, from 16 rows per
    // expert on average; an expert with more rows than a 64-token tile, the router weight scale, the fused gate/up
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, false, 256, 64, 512));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 384, 200, 768));
        test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, GGML_TYPE_F32, 16, 4, false, 256, 64, 512, 1, true));
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, 200, 256, 512,
            true, 8, 4, true, false, true, false, {1, 1}));
    }
    // the hc up projection and the DSV4_HC_PRE in one store (MUL_MAT_DSV4_HC_PRE; GGML_VK_MM_F16REG_MIN_N/_MIN_M=1 take
    // the small ones): qwen4exp at 2560 values a stream and K 320, partial tiles of rows and tokens
    test_cases.emplace_back(new test_hc_mix(256, 64, 128));
    test_cases.emplace_back(new test_hc_mix(640, 320, 100));
    for (bool x_f16 : { true, false }) {
        test_cases.emplace_back(new test_mm_hc_pre(x_f16, 640, 320, 257));
        test_cases.emplace_back(new test_mm_hc_pre(x_f16, 64, 320, 64));
        test_cases.emplace_back(new test_mm_hc_pre(x_f16, 96, 128, 100));
    }
    // the q projection and the norm of its heads in one store (MUL_MAT_Q_NORM): a head of 256 values, the rows of the
    // default tile of GGML_VK_MM_F16REG_QNORM, 2 and 3 heads, whole and partial tiles of tokens; the f32 activations
    // through the f16 copy (K 320, as the model reads them) and read in place (K 4160), the f16 ones (K 1088: read in
    // place, the f16reg path takes them from K 1024); the model's order of the projections under graph_optimize; a head
    // of 64 values, which the default tile leaves to the nodes apart (r16x96/4x1 takes it)
    for (ggml_type type_b : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        const int64_t k = type_b == GGML_TYPE_F16 ? 1088 : 320;
        for (int64_t n : { 64, 100, 257 }) {
            test_cases.emplace_back(new test_mm_q_norm(type_b, 256, 2, k, n));
        }
        test_cases.emplace_back(new test_mm_q_norm(type_b, 256, 3, k, 130));
        test_cases.emplace_back(new test_mm_q_norm(type_b, 256, 2, k, 100, true));
        test_cases.emplace_back(new test_mm_q_norm(type_b, 64, 5, k, 100));
    }
    test_cases.emplace_back(new test_mm_q_norm(GGML_TYPE_F32, 256, 2, 4160, 70));
    // the f16 GLU into the down projection (LLAMA_MOE_DOWN_F16; GGML_VK_MMID_GLU_MIN_TOKENS=0 fuses below 2048 tokens)
    test_cases.emplace_back(new test_moe_glu_f16_down(GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 8, 4, 256, 512, 200));
    test_cases.emplace_back(new test_moe_glu_f16_down(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 8, 4, 256, 512, 200));
    test_cases.emplace_back(new test_moe_glu_f16_down(GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 16, 4, 128, 256, 64));
    // up to 8 tokens Vulkan takes the mat-vec id path, which reads no f16 src1: an f16 down goes to the matmul path
    for (int64_t n : {1, 3, 8}) {
        test_cases.emplace_back(new test_moe_glu_f16_down(GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 8, 4, 256, 512, n));
    }
    // the tiles of 128 tokens and the 256-row pairs (GGML_VK_MMID_F16REG_BN, _GLU_BN, _ROWS2): 512 rows, 150 rows per
    // expert on average, so that some experts take two tiles of 128
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        const int64_t k = ggml_blck_size(type_a) == 256 ? 768 : 640;
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 512, 300, k));
        test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, GGML_TYPE_F32, 8, 4, false, 512, 300, k, 1, true));
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type_a, GGML_GLU_OP_SWIGLU, 300, 256, 512,
            true, 4, 2, true, false, true, false, {1, 1}));
    }

    // the f16 hc read of qwen4exp (LLAMA_HC_F16): the hc down projection (q8_0, 320 x 10240) of f16 streams, int8 on
    // Vulkan through an f16 quantize; DSV4_HC_PRE over f16 streams; the combine with the next norm stored in f16
    for (int64_t n : {32, 64, 77}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, n, 10240, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F16, 64, 40, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F16, 64, 40, 256, {1, 1}, {1, 1}));

    // the dense q8_0 matmul of mul_mm_f16reg.comp (GGML_VK_MM_F16REG; GGML_VK_MM_F16REG_MIN_N=1 takes the small n too):
    // M under, across and over the tile rows (48, 200, 320, 640), N across the tile tokens (64, 100, 257), K of five
    // stages (320), of one (64) and a long row (2560), f32 and f16 activations
    for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int64_t m : {48, 200, 320, 640}) {
            for (int64_t n : {64, 100, 257}) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, type_b, m, n, 320, {1, 1}, {1, 1}));
            }
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, type_b, 200, 300, 64, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, type_b, 640, 130, 2560, {1, 1}, {1, 1}));
    }
    for (bool gated : {false, true}) {
        test_cases.emplace_back(new test_dsv4_hc_pre_f16(31, 17, gated));
        test_cases.emplace_back(new test_dsv4_hc_pre_f16(2560, 40, gated));
    }
    for (int64_t n : {17, 33, 64}) {
        test_cases.emplace_back(new test_dsv4_hc_post_norm_f16(2560, n));
    }
    test_cases.emplace_back(new test_dsv4_hc_post_norm_f16(257, 40));
    // HC_POST_NORM_F16 with the injection of the next mix, and with the hc down that reads the q8_1 blocks of the shader
    // on the int8 path (rank 64 stays off the f16 coopmat path, GGML_VK_MM_F16REG_MIN_M); 2560 values a stream as in
    // qwen4exp, 320 not a multiple of 128 (blocks shared by two streams)
    for (int64_t n : {33, 64, 100}) {
        test_cases.emplace_back(new test_hc_post_mix(256, n, 0));
        test_cases.emplace_back(new test_hc_post_mix(256, n, 64));
    }
    test_cases.emplace_back(new test_hc_post_mix(2560, 64, 0));
    test_cases.emplace_back(new test_hc_post_mix(2560, 64, 320));
    test_cases.emplace_back(new test_hc_post_mix(320, 40, 64));

    // the qwen4exp block top-k (513) of a 4096-token ubatch at n_kv 4352, 8448 and 15104, and one column past the
    // widest workgroup of the tournament (1024): radix-select on Vulkan there from 8 rows (ggml_vk_topk_use_radix)
    for (int64_t n_blocks : {1088, 2112, 3776}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n_blocks, 4096, 1, 1}, 513));
    }
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 16, 1, 1}, 513));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 16, 1, 1}, 513, true));
}

static void make_test_cases_perf_fork(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // qwen4exp decode: the dense q8_0 mat-vecs of one token and of the draft checks (2, 4, 8 tokens), every shape of the
    // verify step (03, 13.11), the lm head included; the hc down of f16 streams too (LLAMA_HC_F16). 05-mm with QA_MM_N
    // = 1, 2, 4 or 8 compares the int8 mat-vec, its two planes and the verify tile of mul_mm_f16reg.comp
    for (int64_t n : {1, 2, 4, 8}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{10240, 2560}, {2560, 6144}, {10240, 320}, {248320, 2560},
                                                                      {6144, 2560}, {320, 10240}, {12288, 2560}, {640, 2560}, {2560, 640}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, n, 10240, {1, 1}, {1, 1}));
    }

    // qwen4exp prefill: the hyper-connection down projection [hc*n_embd] -> [hc_lr] (m 320, k 10240) at four
    // ubatch sizes, and q8_0 neighbours of the same graph to tell which of m, k and n makes it slow
    for (int64_t n : {512, 1024, 2048, 4096}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 320, n, 10240, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32,  320, 2048,  2560, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32,  640, 2048, 10240, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 2048, 10240, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32,  640, 2048,  2560, {1, 1}, {1, 1}));

    // qwen4exp prefill at -ub 4096: the other q8_0 projections of the graph by time (attention and GDN in and out,
    // the shared expert, the hyper-connection up projection), for tile sweeps
    for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{10240, 2560}, {2560, 6144}, {6144, 2560}, {12288, 2560}, {10240, 320}, {640, 2560}}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 4096, k, {1, 1}, {1, 1}));
    }
    // the rest of the dense q8_0 matmuls of that ubatch (the shared expert down, 512 x 2560, one 2560 x 2560) and the hc
    // down projection of f16 streams (LLAMA_HC_F16), for the variants of mul_mm_f16reg.comp (05-mm)
    for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{2560, 640}, {512, 2560}, {2560, 2560}}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 4096, k, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, 4096, 10240, {1, 1}, {1, 1}));

    // qwen4exp: 512 experts, 10 per token. gate/up is q4_K [640, 2560] and down is q5_1 [2560, 640],
    // and at prefill q4_K reads its weights at about half the rate of q5_1. q4_0 runs the same shape
    // at the same 0.5625 bytes per weight, so it tells the k-quant path apart from the bit width.
    // n = 2048, 4096 and 8192 are prefill at those -ub, about 40, 80 and 160 rows per expert
    for (int bs : {512, 2048, 4096, 8192}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q5_1}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 512, 10, false, 640, bs, 2560));
        }
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q5_1, GGML_TYPE_F32, 512, 10, false, 2560, bs, 640));
    }
    // the same gate and up with the swiglu as one graph, which Vulkan fuses into one shader (FUSED_GLU) from
    // GGML_VK_MMID_GLU_MIN_TOKENS tokens on: a short prompt and -ub 4096
    for (int64_t bs : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, bs, 640, 2560,
            true, 512, 10, true, false, true, false, {1, 1}));
    }

    // qwen4exp hc_combine at -ub 4096, alone and with the RMSNorm of the next hc mix (HC_POST_NORM on Vulkan)
    test_cases.emplace_back(new test_dsv4_hc_post(2560, 4096, true, true));
    test_cases.emplace_back(new test_dsv4_hc_post(2560, 4096, true, true, true, GGML_TYPE_F32, false, true));

    // sparse prefill, qwen4exp QSA shape and 2048-cell budget over a 32k cache.
    // n_kv_max=0 is the dense causal mask, the baseline the sparse cases have to beat.
    // blk is the run length of the selection, grp how many query rows share one selection:
    // a backend that only skips whole mask tiles needs both to be large, a row-granular
    // gather would run at the same speed for every combination.
    for (int64_t nb : {512, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0));
        for (int64_t grp : {1, 16, 64}) {
            for (int64_t blk : {1, 4}) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, blk, grp));
            }
        }
    }

    // the same for the block top-k (513 blocks of 4 cells), and a 512-token ubatch
    for (auto cols : {8192, 32768}) {
        for (auto nrows : {1, 4, 16, 64, 512}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 513));
        }
    }

    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3,  3328, 1, 1},  512, 0, 16)); // prefill conv input: state + transposed x
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 10240, 1, 1}, 2048, 0, 16)); // same, qwen4exp with a 2048 ubatch
    // qwen4exp GDN at a 4096-token ubatch: the conv over the concat sources, the gated output norm, the q/k l2 norm
    test_cases.emplace_back(new test_concat_ssm_conv(10240, 4096, 1, 3, true));
    test_cases.emplace_back(new test_rms_norm_gated({128, 48, 4096, 1}, 0));
    test_cases.emplace_back(new test_rms_norm_scale({128, 16, 4096}, 10240));

    // qwen4exp sparse attention gathers at a 4096-token ubatch: the KQ mask value of each selected cell
    // (one-element rows) and the cells of each selected 4-cell block
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 1, 4096, 2052, 4096, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 4, 1024, 513*4096, 1, 1, false));

    // qwen4exp indexer at a 4096-token ubatch over 4-cell blocks, n_kv 32768 and 126976: the top-k of 513 blocks
    for (int64_t n_blocks : {8192, 31744}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n_blocks, 4096, 1, 1}, 513));
    }
}
