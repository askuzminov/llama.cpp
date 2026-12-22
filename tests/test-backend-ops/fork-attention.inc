// the fork's cases of the attention group, included by attention.cpp after its own test classes
// (they need the classes of that file; every case here is reported in TEST_GROUP_FORK)

void add_eval_cases_fork_attention(test_cases_t & test_cases) {

    // sparse mask, qwen4exp QSA shape: 24 q heads over 2 kv heads, head_dim 256
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // same, with the finite entries in aligned runs of 4 cells as the QSA block compression leaves them.
    // the last one has whole groups of query rows share a selection, which is what leaves a mask tile
    // entirely -inf and lets a backend skip it - that skip stays untested otherwise
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4, 64));

    // sparse prefill with few query rows: the heads of a group share the exact list of each row,
    // and the device is not full, so the list is also split over several workgroups
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(128, 128, 1, { 8, 1}, 8192, 12, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 8192, 16, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2052, 0, 1, false, 4));

    // sparse mask where the rows of a tile pick different cells, so a tile cannot share one list
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 16384,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 1024, 0, 1, false, 4,  8));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 1024, 0, 1, false, 4,  8));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(128, 128, 1, { 8, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512, 0, 1, false, 1, 16));

    // the depth the model is measured at: a 64k cache and a per-token selection of 2048 cells.
    // The Vulkan backend folds the 12 heads of a group into one tile here; without the fold the tile
    // walks the union of its rows, and without the union it re-tunes to a one-row tile
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 65536,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 65536, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, 4));
    // the budget the model really asks for: top_k 2048 plus the tail of the last block, so 2052
    // cells, which is not a multiple of the 64-cell tile the backends walk
    test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 65536,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2052, 0, 1, false, 4));
}

void add_perf_cases_fork_attention(test_cases_t & test_cases) {

    // sparse prefill, qwen4exp QSA shape and 2048-cell budget over a 32k cache.
    // n_kv_max=0 is the dense causal mask, the baseline the sparse cases have to beat.
    // blk is the run length of the selection, grp how many query rows share one selection:
    // a backend that only skips whole mask tiles needs both to be large, a row-granular
    // gather would run at the same speed for every combination.
    for (int64_t nb : {512, 2048}) {
        test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0));
        for (int64_t grp : {1, 16, 64}) {
            for (int64_t blk : {1, 4}) {
                test_cases.emplace_back(new test_fork<test_flash_attn_ext>(256, 256, 2, {12, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048, 0, 1, false, blk, grp));
            }
        }
    }
}
