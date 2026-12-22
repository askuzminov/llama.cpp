// the fork's cases of the other group, included by other.cpp after its own test classes
// (they need the classes of that file; every case here is reported in TEST_GROUP_FORK)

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

void add_eval_cases_fork_other(test_cases_t & test_cases) {

    // GET_ROWS of short rows (CUDA: one thread per element, fork/getrows-fork.inc): the qwen4exp attention gathers of
    // a 64-token ubatch, the positions of the selected cells (rows of 1, flat), the mask values (rows of 1, per token)
    // and the cells of the selected blocks (rows of 4); a viewed source and index with a column offset
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F32, 1, 4096, 2052*64, 1, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F16, 1, 4096, 2052, 64, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_I32, 4, 1024, 513*64, 1, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F32, 100, 30, 70, 3, 2, true, true, 2));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F16, 128, 30, 70, 3, 2, true, true, 1));

    // Vulkan fuses the norm from 32 tokens on (GGML_VK_HC_POST_NORM_MIN_TOKENS)
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(1, 1, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(31, 17, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(31, 33, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(257, 40, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(2560, 64, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(4096, 32, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(4097, 32, true, true, true, GGML_TYPE_F32, false, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(31, 33, false, true, true, GGML_TYPE_F32, false, true));

    // one- and four-element rows (the qwen4exp sparse attention gathers) and an i32 row wider than 512
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F16, 1, 64, 33, 16, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_I32, 4, 32, 100000, 1, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_I32, 1000, 5, 4, 2, 1, false));

    // REPEAT of one element (the -inf the qwen4exp QSA mask starts from): Vulkan and CUDA run it as a fill, CUDA 16
    // bytes a thread, so sizes with a tail past a whole number of 16-byte stores
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32}) {
        test_cases.emplace_back(new test_fork<test_repeat>(type, {1, 1, 1, 1}, {1, 4096, 33, 1}));
        test_cases.emplace_back(new test_fork<test_repeat>(type, {1, 1, 1, 1}, {7, 13, 3, 2}));
        test_cases.emplace_back(new test_fork<test_repeat>(type, {1, 1, 1, 1}, {1, 1, 1, 1}));
    }

    // transposed sources; no i64, the CPU concat of it needs contiguous rows
    for (int v : { 16, 32, 48 }) {
        for (int dim : { 0, 1, 2, 3, }) {
            for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32 }) {
                test_cases.emplace_back(new test_fork<test_concat>(type, {11, 12, 13, 14}, 7, dim, v));
            }
        }
    }

    // conv state + transposed tokens, as before ssm_conv: many tiles, with partial tiles at the edges
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_fork<test_concat>(type, {3, 1100, 2, 1}, 67, 0, 16));
        test_cases.emplace_back(new test_fork<test_concat>(type, {45, 70, 3, 1}, 37, 1, 32));
    }
    for (bool gated : {false, true}) {
        test_cases.emplace_back(new test_fork<test_dsv4_hc_pre_f16>(31, 17, gated));
        test_cases.emplace_back(new test_fork<test_dsv4_hc_pre_f16>(2560, 40, gated));
    }
    for (int64_t n : {17, 33, 64}) {
        test_cases.emplace_back(new test_fork<test_dsv4_hc_post_norm_f16>(2560, n));
    }
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post_norm_f16>(257, 40));
    // HC_POST_NORM_F16 with the injection of the next mix, and with the hc down that reads the q8_1 blocks of the shader
    // on the int8 path (rank 64 stays off the f16 coopmat path, GGML_VK_MM_F16REG_MIN_M); 2560 values a stream as in
    // qwen4exp, 320 not a multiple of 128 (blocks shared by two streams)
    for (int64_t n : {33, 64, 100}) {
        test_cases.emplace_back(new test_fork<test_hc_post_mix>(256, n, 0));
        test_cases.emplace_back(new test_fork<test_hc_post_mix>(256, n, 64));
    }
    test_cases.emplace_back(new test_fork<test_hc_post_mix>(2560, 64, 0));
    test_cases.emplace_back(new test_fork<test_hc_post_mix>(2560, 64, 320));
    test_cases.emplace_back(new test_fork<test_hc_post_mix>(320, 40, 64));

    // the qwen4exp block top-k (513) of a 4096-token ubatch at n_kv 4352, 8448 and 15104, and one column past the
    // widest workgroup of the tournament (1024): radix-select on Vulkan there from 8 rows (ggml_vk_topk_use_radix)
    for (int64_t n_blocks : {1088, 2112, 3776}) {
        test_cases.emplace_back(new test_fork<test_top_k>(GGML_TYPE_F32, {n_blocks, 4096, 1, 1}, 513));
    }
    test_cases.emplace_back(new test_fork<test_top_k>(GGML_TYPE_F32, {1025, 16, 1, 1}, 513));
    test_cases.emplace_back(new test_fork<test_top_k>(GGML_TYPE_F32, {1025, 16, 1, 1}, 513, true));
}

void add_perf_cases_fork_other(test_cases_t & test_cases) {
    test_cases.emplace_back(new test_fork<test_concat>(GGML_TYPE_F32, {3,  3328, 1, 1},  512, 0, 16)); // prefill conv input: state + transposed x
    test_cases.emplace_back(new test_fork<test_concat>(GGML_TYPE_F32, {3, 10240, 1, 1}, 2048, 0, 16)); // same, qwen4exp with a 2048 ubatch

    // qwen4exp hc_combine at -ub 4096, alone and with the RMSNorm of the next hc mix (HC_POST_NORM on Vulkan)
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(2560, 4096, true, true));
    test_cases.emplace_back(new test_fork<test_dsv4_hc_post>(2560, 4096, true, true, true, GGML_TYPE_F32, false, true));

    // the same for the block top-k (513 blocks of 4 cells), and a 512-token ubatch
    for (auto cols : {8192, 32768}) {
        for (auto nrows : {1, 4, 16, 64, 512}) {
            test_cases.emplace_back(new test_fork<test_top_k>(GGML_TYPE_F32, {cols, nrows, 1, 1}, 513));
        }
    }

    // qwen4exp sparse attention gathers at a 4096-token ubatch: the KQ mask value of each selected cell
    // (one-element rows) and the cells of each selected 4-cell block
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_F16, 1, 4096, 2052, 4096, 1, false));
    test_cases.emplace_back(new test_fork<test_get_rows>(GGML_TYPE_I32, 4, 1024, 513*4096, 1, 1, false));

    // qwen4exp indexer at a 4096-token ubatch over 4-cell blocks, n_kv 32768 and 126976: the top-k of 513 blocks
    for (int64_t n_blocks : {8192, 31744}) {
        test_cases.emplace_back(new test_fork<test_top_k>(GGML_TYPE_F32, {n_blocks, 4096, 1, 1}, 513));
    }
}
