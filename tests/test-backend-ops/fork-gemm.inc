// the fork's cases of the gemm group, included by gemm.cpp after its own test classes
// (they need the classes of that file; every case here is reported in TEST_GROUP_FORK)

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

void add_eval_cases_fork_gemm(test_cases_t & test_cases) {
    // the f16 range of the f16reg matmuls: dense q8_0 through the f16 copy (K <= 4096) and through the conversion in the
    // tile (K above), MUL_MAT_ID through the conversion in the tile
    test_cases.emplace_back(new test_fork<test_mul_mat_f16_range>(GGML_TYPE_Q8_0, 512, 129, 256));
    test_cases.emplace_back(new test_fork<test_mul_mat_f16_range>(GGML_TYPE_Q8_0, 512, 129, 4160));
    // the same range through the f16 copy of the draft checks (GGML_VK_MM_F16REG_VERIFY)
    test_cases.emplace_back(new test_fork<test_mul_mat_f16_range>(GGML_TYPE_Q8_0, 1024, 4, 256));
    // the draft checks: 2-8 columns over the 16 tokens of the tile, rows across the tile (1040), K of one stage (64), of
    // five (320), a short (640), qwen4exp's 2560 and a long one (6144); f16 activations read in place
    for (int64_t n : {2, 3, 5, 8}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 1024, n, 2560));
    }
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 1040, 4, 64));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 2560, 8, 6144));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 4096, 7, 320));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 2560, 6, 640));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F16, 1024, 4, 2560));
    // under the ceiling of the mat-vec the tile takes the check at any number of rows since the floor went to its own 16
    // (395, 30.12, the KLD arms of 07-kld at -ub 8): 640 rows over the 2560 of qwen4exp is the shape the floor of 1024
    // used to leave on the q8_1 planes, 320 rows over a long K is the one split-K was added for
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 640, 8, 2560));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 320, 5, 10240));
    // the two shapes the wide bound routes to the tile (see add_perf_cases_fork_gemm): they follow the route the gate
    // takes, so they are also the correctness case of the tile over a prompt ubatch
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 320, 90, 10240));
    test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, 640, 90, 2560));
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_id_f16_range>(type_a, 4, 4, 256, 256, 256));
    }

    // large tile coverage: m and n above 64 select the 128x128 tile on the non-coopmat2 path. n = 65
    // and 129 leave a partial last tile, m = 200 a partial row tile, k = 1056 the unaligned pipeline
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        for (int n : {65, 129, 512}) {
            test_cases.emplace_back(new test_fork<test_mul_mat>(type_a, GGML_TYPE_F32, 256, n, 1024, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_fork<test_mul_mat>(type_a, GGML_TYPE_F32, 200, 129, 1024, {1, 1}, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_fork<test_mul_mat>(type_a, GGML_TYPE_F32, 256, 129, 1056, {1, 1}, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        for (int n : {65, 129, 512}) {
            test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 4, 4, false, 256, n, 1024));
        }
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 16, 2, false, 256, 256, 1024));
    }

    // 512 experts at prefill ubatch sizes (about 40 and 80 rows per expert)
    for (int n : {2048, 4096}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(GGML_TYPE_Q4_0, GGML_TYPE_F32, 512, 10, false, 64, n, 256));
    }

    // MoE cache: 37 slots and the zero slot, n_used 10 uses the templated ids helper and n_used 5 the generic one
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M}) {
        for (bool b : {false, true}) {
            for (int n : {1, 8, 9, 24, 31, 128}) {
                test_cases.emplace_back(new test_fork<test_mul_mat_id_repeat>(type_a, GGML_TYPE_F32, 38, 10, b, 256, n, 256));
            }
        }
    }
    for (int n : {9, 64}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_id_repeat>(GGML_TYPE_Q4_0, GGML_TYPE_F32, 17, 5, false, 256, n, 256));
    }

    // decode and draft checks of the qwen4exp experts (1-8 tokens, 10 of 12 or 40 experts): gate/up q4_K [640, 2560]
    // on the shared activation row, down q5_1 [2560, 640] on a row per slot, the router weights after the down; one
    // q4_K superblock per row and odd row counts for the tails
    for (int n : {1, 2, 3, 4, 8}) {
        for (int n_mats : {12, 40}) {
            test_cases.emplace_back(new test_fork<test_mul_mat_id>(GGML_TYPE_Q4_K, GGML_TYPE_F32, n_mats, 10, true, 640, n, 2560));
            test_cases.emplace_back(new test_fork<test_mul_mat_id_scale>(GGML_TYPE_Q5_1, n_mats, 10, false, 2560, n, 640));
        }
        test_cases.emplace_back(new test_fork<test_mul_mat_id_scale>(GGML_TYPE_Q4_K, 12, 10, true, 640, n, 2560));
        test_cases.emplace_back(new test_fork<test_mul_mat_id_scale>(GGML_TYPE_Q5_1, 12, 10, true, 2560, n, 640));
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6, 4, false, 37, n, 256));
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(GGML_TYPE_Q5_1, GGML_TYPE_F32, 6, 4, true, 37, n, 160));
        // an expert twice in a token's ids next to experts the tokens share
        test_cases.emplace_back(new test_fork<test_mul_mat_id_repeat>(GGML_TYPE_Q4_K, GGML_TYPE_F32, 38, 10, true, 64, n, 2560));
        test_cases.emplace_back(new test_fork<test_mul_mat_id_repeat>(GGML_TYPE_Q5_1, GGML_TYPE_F32, 38, 10, false, 64, n, 640));
    }

    // the f16 hc read of qwen4exp (LLAMA_HC_F16): the hc down projection (q8_0, 320 x 10240) of f16 streams, int8 on
    // Vulkan through an f16 quantize; DSV4_HC_PRE over f16 streams; the combine with the next norm stored in f16
    for (int64_t n : {32, 64, 77}) {
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, n, 10240, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F16, 64, 40, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q4_K, GGML_TYPE_F16, 64, 40, 256, {1, 1}, {1, 1}));

    // the dense q8_0 matmul of mul_mm_f16reg.comp (GGML_VK_MM_F16REG; GGML_VK_MM_F16REG_MIN_N=1 takes the small n too):
    // M under, across and over the tile rows (48, 200, 320, 640), N across the tile tokens (64, 100, 257), K of five
    // stages (320), of one (64) and a long row (2560), f32 and f16 activations
    for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int64_t m : {48, 200, 320, 640}) {
            for (int64_t n : {64, 100, 257}) {
                test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, type_b, m, n, 320, {1, 1}, {1, 1}));
            }
        }
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, type_b, 200, 300, 64, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, type_b, 640, 130, 2560, {1, 1}, {1, 1}));
    }

    // mul_mmid_f16reg.comp on Vulkan (GGML_VK_MMID_F16REG): rows in 128-row tiles, K in 64-column stages, from 16 rows per
    // expert on average; an expert with more rows than a 64-token tile, the router weight scale
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 16, 4, false, 256, 64, 512));
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 8, 4, false, 384, 200, 768));
    }

    // the tiles of 128 tokens and the 256-row pairs (GGML_VK_MMID_F16REG_BN, _GLU_BN, _ROWS2): 512 rows, 150 rows per
    // expert on average, so that some experts take two tiles of 128
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        const int64_t k = ggml_blck_size(type_a) == 256 ? 768 : 640;
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 8, 4, false, 512, 300, k));
    }
}

void add_perf_cases_fork_gemm(test_cases_t & test_cases) {
    // qwen4exp decode: the dense q8_0 mat-vecs of one token and of the draft checks (2, 4, 8 tokens), every shape of the
    // verify step (03, 13.11), the lm head included; the hc down of f16 streams too (LLAMA_HC_F16). 05-mm with QA_MM_N
    // = 1, 2, 4 or 8 compares the int8 mat-vec, its two planes and the verify tile of mul_mm_f16reg.comp
    for (int64_t n : {1, 2, 4, 8}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{10240, 2560}, {2560, 6144}, {10240, 320}, {248320, 2560},
                                                                      {6144, 2560}, {320, 10240}, {12288, 2560}, {640, 2560}, {2560, 640}}) {
            test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, n, 10240, {1, 1}, {1, 1}));
    }

    // qwen4exp prefill: the hyper-connection down projection [hc*n_embd] -> [hc_lr] (m 320, k 10240) at four
    // ubatch sizes, and q8_0 neighbours of the same graph to tell which of m, k and n makes it slow
    for (int64_t n : {512, 1024, 2048, 4096}) {
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32, 320, n, 10240, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32,  320, 2048,  2560, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32,  640, 2048, 10240, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2560, 2048, 10240, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32,  640, 2048,  2560, {1, 1}, {1, 1}));

    // qwen4exp prefill at -ub 4096: the other q8_0 projections of the graph by time (attention and GDN in and out,
    // the shared expert, the hyper-connection up projection), for tile sweeps
    for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{10240, 2560}, {2560, 6144}, {6144, 2560}, {12288, 2560}, {10240, 320}, {640, 2560}}) {
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 4096, k, {1, 1}, {1, 1}));
    }
    // the rest of the dense q8_0 matmuls of that ubatch (the shared expert down, 512 x 2560, one 2560 x 2560) and the hc
    // down projection of f16 streams (LLAMA_HC_F16), for the variants of mul_mm_f16reg.comp (05-mm)
    for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{2560, 640}, {512, 2560}, {2560, 2560}}) {
        test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, 4096, k, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_fork<test_mul_mat>(GGML_TYPE_Q8_0, GGML_TYPE_F16, 320, 4096, 10240, {1, 1}, {1, 1}));

    // where the verify tile stops paying over a prompt ubatch of 90 tokens: the tile takes 16 tokens per tile of N and
    // reads the weights again for every one of them, so its price follows the bytes of src0 while the int8 path reads
    // them once. Rows doubled at K of 2560, and at K of 10240 to see whether K moves the bound (395, 29.12, 03 at -ub 90:
    // the tile wins at 0.4-3.2 MiB of weights and loses from 15 MiB, 10240 x 2560 at 0.207 ms against 0.539)
    for (int64_t m : {320, 640, 1280, 2560, 5120, 10240}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, m, 90, 2560));
    }
    for (int64_t m : {160, 320, 640, 1280}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, m, 90, 10240));
    }

    // the same checks under the ceiling of the mat-vec, where the only bound of the gate that can move them is the floor
    // of the rows (min_m of ggml_vk_fork_mm_f16reg_verify). 512 and 640 rows over the 2560 of qwen4exp are the nodes the
    // floor of 16 takes from the q8_1 planes at -ub 8, 320 rows is the short shape over a long K, and 1024 rows sits
    // above both floors of the rows, so it is the case that must not move
    for (int64_t m : {320, 512, 640, 1024}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_verify>(GGML_TYPE_F32, m, 8, 2560));
    }

    // qwen4exp: 512 experts, 10 per token. gate/up is q4_K [640, 2560] and down is q5_1 [2560, 640],
    // and at prefill q4_K reads its weights at about half the rate of q5_1. q4_0 runs the same shape
    // at the same 0.5625 bytes per weight, so it tells the k-quant path apart from the bit width.
    // n = 2048, 4096 and 8192 are prefill at those -ub, about 40, 80 and 160 rows per expert
    for (int bs : {512, 2048, 4096, 8192}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q5_1}) {
            test_cases.emplace_back(new test_fork<test_mul_mat_id>(type_a, GGML_TYPE_F32, 512, 10, false, 640, bs, 2560));
        }
        test_cases.emplace_back(new test_fork<test_mul_mat_id>(GGML_TYPE_Q5_1, GGML_TYPE_F32, 512, 10, false, 2560, bs, 640));
    }
}
