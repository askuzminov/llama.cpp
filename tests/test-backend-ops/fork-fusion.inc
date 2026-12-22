// the fork's cases of the fusion group, included by fusion.cpp after its own test classes
// (they need the classes of that file; every case here is reported in TEST_GROUP_FORK)

void add_eval_cases_fork_fusion(test_cases_t & test_cases) {

    // prefill-sized batches go to matmul_id; on the Vulkan int8 coopmat path the experts' gate and up projections
    // and the swiglu run as one shader there (FUSED_GLU). q6_K has no fused shader and checks the plain path
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL,
                           GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (bool b : {false, true}) {
            for (int64_t m_batch : {16, 64, 200}) {
                test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(type, GGML_GLU_OP_SWIGLU, m_batch, 96, 256,
                    true, 16, 8, b, false, true, false, {1, 1}));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(type, GGML_GLU_OP_SWIGLU, 32, 32, 256,
            true, 8, 2, false, false, true, false, {1, 1}, false, GGML_TYPE_F32, GGML_TYPE_F32, true));
    }

    // the shapes upstream keeps at K = 1, here with the fused cache copy of several snapshot slots
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 64,   4, 1, false, 0, 2));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 32,   4, 1, false, 0, 4));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 8, 32,   4, 2, false, 0, 4));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 32,   8, 1, false, 0, 4));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2, 1));
    test_cases.emplace_back(new test_fork<test_gated_delta_net_cache_fusion>(GGML_TYPE_F32, 4, 32,   2, 1, false, 0, 2, 2));
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(type_a, GGML_GLU_OP_SWIGLU, 200, 256, 512,
            true, 8, 4, true, false, true, false, {1, 1}));
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(type_a, GGML_GLU_OP_SWIGLU, 300, 256, 512,
            true, 4, 2, true, false, true, false, {1, 1}));
    }

    // the same gate and up with the gate weights as a contiguous copy, which is how the MoE cache keeps
    // them; the graph optimizer must not move the up matmul after the gate (test_graph_optimize)
    test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, 17, 5120, 256,
        true, 16, 8, true, false, true, false, { 4, 2 }, false, GGML_TYPE_F32, GGML_TYPE_F32, true));

    // the same shapes as the mul_mmid_f16reg cases of fork-gemm.inc, with the gate and up of the lane
    // so that the fused shader is the one that reads them
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_id_fusion>(type_a, GGML_TYPE_F32, 16, 4, false, 256, 64, 512, 1, true));
    }
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
        const int64_t k = ggml_blck_size(type_a) == 256 ? 768 : 640;
        test_cases.emplace_back(new test_fork<test_mul_mat_id_fusion>(type_a, GGML_TYPE_F32, 8, 4, false, 512, 300, k, 1, true));
    }
}

void add_perf_cases_fork_fusion(test_cases_t & test_cases) {
    // the same gate and up with the swiglu as one graph, which Vulkan fuses into one shader (FUSED_GLU) from
    // GGML_VK_MMID_GLU_MIN_TOKENS tokens on: a short prompt and -ub 4096
    for (int64_t bs : {512, 4096}) {
        test_cases.emplace_back(new test_fork<test_mul_mat_fusion>(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, bs, 640, 2560,
            true, 512, 10, true, false, true, false, {1, 1}));
    }
}
