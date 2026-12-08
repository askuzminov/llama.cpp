#include "llama-memory-hybrid-idx-fork.h"

#include "llama-impl.h"
#include "llama-fork.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"


#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_map>

//
// llama_memory_hybrid_idx_fork
//

// LLAMA_QSA_CHECK: the carried groupings compared with a full one, and the kept pool prefixes compared with a full
// comparison, so that a run shows the check ran (an arm of 03 / 04 that never takes the carried path proves nothing)
static std::atomic<int64_t> g_qsa_check_groups{0};
static std::atomic<int64_t> g_qsa_check_pools{0};

llama_memory_hybrid_idx_fork::~llama_memory_hybrid_idx_fork() {
    const int64_t n_groups = g_qsa_check_groups.exchange(0);
    const int64_t n_pools  = g_qsa_check_pools.exchange(0);
    if (n_groups > 0 || n_pools > 0) {
        LLAMA_LOG_WARN("%s: LLAMA_QSA_CHECK: %lld carried groupings and %lld kept pool prefixes compared, all equal\n",
                __func__, (long long) n_groups, (long long) n_pools);
    }
}

static bool qsa_kv_host(const llama_model & model, ggml_type type_k, ggml_type type_v, bool v_trans) {
    if (llama_fork_env_int("LLAMA_QSA_KV_HOST", 0) == 0) {
        return false;
    }
    if (model.arch != LLM_ARCH_QWEN4EXP || type_k != GGML_TYPE_F16 || type_v != GGML_TYPE_F16 || v_trans) {
        throw std::runtime_error("LLAMA_QSA_KV_HOST requires qwen4exp with F16 KV and Flash Attention");
    }
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (!model.hparams.is_recr(il) && model.hparams.dsv4_compress_ratios[il] == 0) {
            throw std::runtime_error("LLAMA_QSA_KV_HOST requires QSA on every attention layer");
        }
    }
    return true;
}

llama_memory_hybrid_idx_fork::llama_memory_hybrid_idx_fork(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr, qsa_kv_host(model, type_k, type_v, v_trans)),
    kv_host(qsa_kv_host(model, type_k, type_v, v_trans)),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size;

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    if (kv_host) {
        LLAMA_LOG_INFO("%s: QSA KV in RAM, selected F16 rows staged for attention; indexer and recurrent state keep their device placement\n", __func__);
    }
    if (!mem_idx) {
        return;
    }

    // block keys pooled from the indexer cells. they only change where the cells change, so they
    // are kept across passes instead of being rebuilt from the whole cache on every one
    const llama_hparams & hp = model.hparams;

    const int64_t  idx_dim  = hp.indexer_head_size;
    const uint32_t n_cells  = mem_idx->get_size();
    const uint32_t n_stream = mem_idx->get_n_stream();

    if (idx_dim == 0) {
        return;
    }

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    for (uint32_t il = 0; il < hp.n_layer_all; il++) {
        if (filter_idx && !filter_idx(il)) {
            continue;
        }

        const uint32_t r = hp.dsv4_compress_ratios[il];

        if (r == 0) {
            continue;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            buft = ggml_backend_dev_buffer_type(model.dev_layer(il));
        }

        auto it = ctx_map.find(buft);

        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2*hp.n_layer_all*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the qsa pool");
            }

            it = ctx_map.emplace(buft, ctx).first;
        }

        // f16: the source keys in the indexer cache are f16 too, and the Vulkan lightning indexer rounds k to f16;
        // half the bytes for every score pass. LLAMA_QSA_POOL_F32=1: f32, as before 09.10
        static const bool pool_f32 = [] {
            return llama_fork_env_int("LLAMA_QSA_POOL_F32", 0) != 0;
        }();
        ggml_tensor * t = ggml_new_tensor_3d(it->second.get(), pool_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16, idx_dim, (n_cells + r - 1)/r, n_stream);

        ggml_format_name(t, "qsa_pool_l%d", il);

        pool_tensors[il] = t;
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf;

        if (no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        }

        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for the qsa pool");
        }

        LLAMA_LOG_INFO("%s: %10s QSA pool size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

        // a row past the last pooled block is still read, and a nan there would beat a real block
        // in the top-k. it is never read for its value, so any finite number does
        ggml_backend_buffer_clear(buf, 0);

        pool_bufs.emplace_back(std::move(ctx), buf);
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx_fork::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_fork_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_fork_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_fork_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_fork_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx_fork::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_fork_context>(this);
}

void llama_memory_hybrid_idx_fork::set_n_kv_full(uint32_t n_kv) {
    llama_memory_hybrid::set_n_kv_full(n_kv);

    // the indexer tracks the attention cells one for one
    if (mem_idx) {
        mem_idx->set_n_kv_full(n_kv);
    }
}

bool llama_memory_hybrid_idx_fork::kv_elastic_init_fork(bool emulate) {
    // the attention KV in RAM (LLAMA_QSA_KV_HOST) takes no device memory to begin with
    if (kv_host || !get_mem_attn()->elastic_init_fork(emulate)) {
        return false;
    }
    // the indexer keys sit in the cells of the attention cache: elastic where they can be, mapped in full otherwise
    idx_elastic = mem_idx && mem_idx->elastic_init_fork(emulate);
    if (mem_idx && !idx_elastic) {
        LLAMA_LOG_WARN("%s: the indexer cache stays mapped in full\n", __func__);
    }
    return true;
}

uint32_t llama_memory_hybrid_idx_fork::kv_capacity_fork(int32_t strm) const {
    const llama_kv_cache * attn = get_mem_attn();
    if (strm >= 0) {
        return attn->elastic_capacity_fork((uint32_t) strm);
    }
    uint32_t res = 0;
    for (uint32_t s = 0; s < attn->get_n_stream(); ++s) {
        res = s == 0 ? attn->elastic_capacity_fork(s) : std::min(res, attn->elastic_capacity_fork(s));
    }
    return res;
}

uint32_t llama_memory_hybrid_idx_fork::kv_set_capacity_fork(uint32_t n_cells, int32_t strm) {
    llama_kv_cache * attn = get_mem_attn();

    uint32_t res = 0;
    bool     any = false;
    for (uint32_t s = 0; s < attn->get_n_stream(); ++s) {
        if (strm >= 0 && (uint32_t) strm != s) {
            continue;
        }
        // more cells: the indexer memory first, it must hold every cell the attention cache may place
        uint32_t cap;
        if (idx_elastic && n_cells > attn->elastic_capacity_fork(s) && !mem_idx->elastic_commit_fork(s, n_cells)) {
            cap = attn->elastic_capacity_fork(s);
        } else {
            cap = attn->elastic_set_capacity_fork(s, n_cells);
            if (idx_elastic) {
                mem_idx->elastic_set_capacity_fork(s, cap);
            }
        }
        res = any ? std::min(res, cap) : cap;
        any = true;
    }

    return res;
}

size_t llama_memory_hybrid_idx_fork::kv_mapped_cells_fork() const {
    const llama_kv_cache * attn = get_mem_attn();
    size_t res = 0;
    for (uint32_t s = 0; s < attn->get_n_stream(); ++s) {
        res += attn->elastic_capacity_fork(s);
    }
    return res;
}

size_t llama_memory_hybrid_idx_fork::kv_heap_over_fork(size_t * demoted) const {
    size_t d0 = 0;
    size_t d1 = 0;
    const size_t res = std::max(get_mem_attn()->elastic_heap_over_fork(&d0), idx_elastic ? mem_idx->elastic_heap_over_fork(&d1) : (size_t) 0);
    if (demoted) {
        *demoted = std::max(d0, d1);
    }
    return res;
}

size_t llama_memory_hybrid_idx_fork::kv_cell_bytes_fork() const {
    return get_mem_attn()->elastic_cell_bytes_fork() + (idx_elastic ? mem_idx->elastic_cell_bytes_fork() : 0);
}

void llama_memory_hybrid_idx_fork::kv_set_grow_fork(std::function<bool(uint32_t, uint32_t)> grow) {
    get_mem_attn()->elastic_grow_fork = std::move(grow);
}

void llama_memory_hybrid_idx_fork::kv_alloc_deferred_fork() {
    get_mem_attn()->alloc_deferred_fork();
    if (mem_idx) {
        mem_idx->alloc_deferred_fork();
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx_fork::init_update(llama_context * lctx, bool optimize) {
    // note: the pool is dropped when the context is applied, not here: llama_context::decode asks
    //       for an update on every call and most of them turn out to be no-ops
    return std::make_unique<llama_memory_hybrid_idx_fork_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx_fork::ubatch_failed(bool started) {
    qsa_pool_drop();

    llama_memory_hybrid::ubatch_failed(started);
}

void llama_memory_hybrid_idx_fork::clear(bool data) {
    qsa_pool_drop();
    qsa_2d_rearm();

    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
    }
}

bool llama_memory_hybrid_idx_fork::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    // before the cells go: the trim reads which pooled cells the removal takes
    qsa_pool_trim(seq_id, p0, p1);

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, p0, p1);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx_fork::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    qsa_pool_drop();

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_hybrid_idx_fork::seq_keep(llama_seq_id seq_id) {
    qsa_pool_drop();

    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_idx_fork::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    qsa_pool_drop();

    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        mem_idx->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_hybrid_idx_fork::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    qsa_pool_drop();

    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx_fork::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & [_, buf] : pool_bufs) {
        mb[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }

    return mb;
}

void llama_memory_hybrid_idx_fork::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx_fork::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    qsa_pool_drop();
    qsa_2d_rearm();

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx_fork::state_drop(llama_seq_id seq_id) {
    qsa_pool_drop();

    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    // state_clear also zeroes the cells, a restore that failed halfway can leave NaN in them (upstream 649dcb103)
    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
    }
}

llama_kv_cache * llama_memory_hybrid_idx_fork::get_mem_idx() const {
    return mem_idx.get();
}

//
// qwen4exp QSA: pooled block keys
//

ggml_tensor * llama_memory_hybrid_idx_fork::get_pool(int32_t il) const {
    const auto it = pool_tensors.find(il);

    return it == pool_tensors.end() ? nullptr : it->second;
}

void llama_memory_hybrid_idx_fork::qsa_pool_drop() const {
    // only the bookkeeping is dropped. the rows keep their numbers, which is all the blocks past
    // the last pooled one need: their bias decides them, not their score
    qsa_pool.clear();
    qsa_cur .clear();
}

void llama_memory_hybrid_idx_fork::qsa_pool_trim(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (seq_id < 0 || !mem_idx) {
        qsa_cur .clear();
        qsa_pool.clear();
        return;
    }

    p0 = std::max<llama_pos>(p0, 0);
    p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;

    const auto &   cells = mem_idx->get_cells(seq_id);
    const uint32_t strm  = mem_idx->get_stream(seq_id);

    // a rollback of the tail of the one sequence of a stream keeps the grouping of the blocks before p0, the next
    // qsa_prepare groups again from there (qsa_group_update); with several sequences it takes slots of the
    // sequence's own groups, which the next qsa_group_update_multi clears. anything else groups every cell again
    const bool      tail  = p1 == std::numeric_limits<llama_pos>::max();
    const llama_pos p_max = cells.seq_pos_max(seq_id);
    for (auto & [ratio, st] : qsa_cur) {
        st.epoch = 0;
        for (auto & g : st.grp) {
            if (g.strm != strm) {
                continue;
            }
            if (tail && g.inc_ok && g.seq == seq_id) {
                g.dirty_pos = std::min(g.dirty_pos, p0);
            } else {
                g.inc_ok = false;
            }
            if (g.inc_multi && !tail) {
                g.inc_multi = false;
            } else if (g.inc_multi && p_max >= p0) {
                g.m_cut   [seq_id] = std::min(g.m_cut   [seq_id], p0);
                g.m_cut_hi[seq_id] = std::max(g.m_cut_hi[seq_id], p_max);
                g.m_any_cut = true;
            }
        }
    }

    for (auto & [ratio, streams] : qsa_pool) {
        if (strm >= streams.size()) {
            continue;
        }

        qsa_pool_stream & ps = streams[strm];

        const int64_t r = ratio;

        // qsa_prepare keeps a matching prefix of the pool, so the pool ends at the first block
        // the removal reaches. a pooled cell is never empty, but an empty one ends it too
        int32_t n = 0;

        for (; n < ps.n; ++n) {
            bool hit = false;

            for (int64_t i = 0; i < r && !hit; ++i) {
                const int32_t c = ps.cells[n*r + i];

                hit = cells.is_empty(c) ||
                      (cells.seq_has(c, seq_id) && cells.pos_get(c) >= p0 && cells.pos_get(c) < p1);
            }

            if (hit) {
                break;
            }
        }

        ps.n = n;
    }
}

void llama_memory_hybrid_idx_fork::qsa_step() const {
    qsa_epoch++;
}

bool llama_memory_hybrid_idx_fork::qsa_group_update(
        qsa_group & g,
        const llama_kv_cells & cells,
        const std::vector<uint32_t> & new_cells,
        int64_t n_kv,
        int64_t r) const {
    // still one sequence on positions 0..p_max without a hole: every used cell is one position of it
    const llama_seq_id seq = g.seq;
    if (cells.seq_pos_min(seq) != 0) {
        return false;
    }
    const llama_pos p_max = cells.seq_pos_max(seq);
    if ((int64_t) cells.get_used() != (int64_t) p_max + 1) {
        return false;
    }

    const int64_t n_blocks = (n_kv + r - 1)/r;
    const int64_t n_bid    = ((int64_t) p_max + 1)/r;
    const int64_t n_spare  = (int64_t) p_max + 1 - n_bid*r;

    if (n_bid + (n_spare > 0 ? 1 : 0) > n_blocks) {
        return false;
    }

    // the first block that can differ: the first incomplete one, the first one a rollback took, or the first one a
    // new cell falls into
    int64_t t = std::min<int64_t>(g.n_bid, g.dirty_pos/r);
    for (uint32_t c : new_cells) {
        if (c < cells.size() && !cells.is_empty(c)) {
            t = std::min<int64_t>(t, cells.pos_get(c)/r);
        }
    }
    t = std::min(t, n_bid);

    // the cells of the positions from t*r on: the old blocks from t on, the old spare cells and the new cells
    const int64_t n_tail = (int64_t) p_max + 1 - t*r;

    std::vector<int32_t> & tail = qsa_scratch;
    tail.assign((size_t) n_tail, -1);

    auto take = [&](int64_t c) {
        if (c < 0 || c >= (int64_t) cells.size() || cells.is_empty(c) || !cells.seq_has(c, seq)) {
            return;
        }
        const int64_t p = cells.pos_get(c);
        if (p >= t*r && p <= p_max) {
            tail[p - t*r] = (int32_t) c;
        }
    };
    for (int64_t b = t; b < g.n_bid; ++b) {
        for (int64_t k = 0; k < r; ++k) {
            take(g.blk_cells[b*r + k]);
        }
    }
    for (int64_t k = 0; k < g.n_spare; ++k) {
        take(g.blk_cells[g.n_bid*r + k]);
    }
    for (uint32_t c : new_cells) {
        take(c);
    }
    for (int32_t c : tail) {
        if (c < 0) {
            return false;
        }
    }

    // the full blocks from t on, in order: block b holds positions b*r..b*r + r-1
    g.blk_cells.resize((size_t) (r*n_blocks), 0);
    std::fill(g.blk_cells.begin() + t*r, g.blk_cells.end(), 0);

    g.bid_idx .resize((size_t) n_bid);
    g.bid_cell.resize((size_t) n_bid);

    for (int64_t b = t; b < n_bid; ++b) {
        int32_t c_min = std::numeric_limits<int32_t>::max();
        for (int64_t k = 0; k < r; ++k) {
            const int32_t c = tail[(b - t)*r + k];
            g.blk_cells[b*r + k] = c;
            c_min = std::min(c_min, c);
        }
        g.bid_idx [b] = (int32_t) (b*r);
        g.bid_cell[b] = c_min;
    }

    // the incomplete tail is the only spare block, its cells in cell order as the full grouping packs them
    g.spare_seq.assign((size_t) (n_blocks - n_bid), llama_kv_cells::seq_set_t());
    if (n_spare > 0) {
        int32_t * blk = g.blk_cells.data() + n_bid*r;
        std::copy(tail.end() - n_spare, tail.end(), blk);
        std::sort(blk, blk + n_spare);
        for (int64_t k = 0; k < n_spare; ++k) {
            g.spare_seq[0] |= cells.seq_get_all((uint32_t) blk[k]);
        }
        std::fill(blk + n_spare, blk + r, blk[n_spare - 1]);
    }

    // the positions of the full blocks: their first position in every section
    if (g.blk_pos.size() != (size_t) (4*n_blocks)) {
        g.blk_pos.assign((size_t) (4*n_blocks), 0);
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int64_t b = 0; b < n_bid; ++b) {
                g.blk_pos[sec*n_blocks + b] = (int32_t) (b*r);
            }
        }
    } else {
        const int64_t b_end = std::max<int64_t>(g.n_bid, n_bid);
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int64_t b = t; b < b_end; ++b) {
                g.blk_pos[sec*n_blocks + b] = b < n_bid ? (int32_t) (b*r) : 0;
            }
        }
    }

    g.n_bid     = (int32_t) n_bid;
    g.n_spare   = (int32_t) n_spare;
    g.n_end     = (int32_t) (n_bid + (n_spare + r - 1)/r);
    g.n_same    = (int32_t) t;
    g.dirty_pos = std::numeric_limits<llama_pos>::max();

    return true;
}

// the lowest sequence id of a set: the slots of a server hold small ids, so the loop is short
static int qsa_first_seq(const llama_kv_cells::seq_set_t & set) {
    int q = 0;
    while (q < LLAMA_MAX_SEQ && !set.test((size_t) q)) {
        ++q;
    }
    return q;
}

bool llama_memory_hybrid_idx_fork::qsa_group_update_multi(
        qsa_group & g,
        const llama_kv_cells & cells,
        const std::vector<uint32_t> & new_cells,
        int64_t n_kv,
        int64_t r) const {
    // the groups describe the last ubatch: one that skipped the selection (bypass) added cells they never saw.
    // a state cut short here is rebuilt by the full grouping the caller falls back to
    if (g.m_epoch + 1 != qsa_epoch || n_kv < (int64_t) g.m_cell_grp.size()) {
        return false;
    }

    const int64_t  n_blocks   = (n_kv + r - 1)/r;
    const uint64_t slots_full = r == 64 ? ~uint64_t(0) : ((uint64_t(1) << r) - 1);

    if ((int64_t) g.m_head.size() > n_blocks) {
        return false;
    }

    g.m_cell_grp.resize((size_t) n_kv, -1);
    g.m_head    .resize((size_t) n_blocks, -1);

    auto find = [&](int32_t q, int64_t pb) {
        for (int32_t gi = g.m_head[pb]; gi >= 0; gi = g.m_next[gi]) {
            if (g.m_seq[gi] == q) {
                return gi;
            }
        }
        return (int32_t) -1;
    };

    auto open = [&](int32_t gi) {
        if (!g.m_in_open[gi]) {
            g.m_in_open[gi] = 1;
            g.m_open.push_back(gi);
        }
    };

    // the rollbacks: q lost its positions from m_cut[q] on, the slots of its groups from that bucket on. a block
    // that lost a cell loses its id, unless the new cells below give it the same ones back
    std::vector<int32_t> lost;

    if (g.m_any_cut) {
        for (int q = 0; q < LLAMA_MAX_SEQ; ++q) {
            const llama_pos p0 = g.m_cut[q];
            if (p0 == std::numeric_limits<llama_pos>::max()) {
                continue;
            }
            const int64_t pb1 = std::min<int64_t>(g.m_cut_hi[q]/r, (int64_t) g.m_head.size() - 1);
            for (int64_t pb = p0/r; pb <= pb1; ++pb) {
                const int32_t gi = find(q, pb);
                if (gi < 0) {
                    continue;
                }
                if (g.m_bid[gi] >= 0 && g.m_slots[gi] == slots_full) {
                    lost.push_back(gi);
                }
                for (int64_t k = std::max<int64_t>(0, p0 - pb*r); k < r; ++k) {
                    const int32_t c = g.m_cell[gi*r + k];
                    if (c < 0) {
                        continue;
                    }
                    if (g.m_cell_grp[c] == gi) {
                        g.m_cell_grp[c] = -1;
                    }
                    g.m_cell[gi*r + k] = -1;
                    g.m_slots[gi] &= ~(uint64_t(1) << k);
                    g.m_n_cells--;
                }
                open(gi);
            }
            g.m_cut   [q] = std::numeric_limits<llama_pos>::max();
            g.m_cut_hi[q] = -1;
        }
        g.m_any_cut = false;
    }

    // the new cells
    std::vector<int32_t> done;

    for (uint32_t c : new_cells) {
        if ((int64_t) c >= n_kv || cells.is_empty(c) || g.m_cell_grp[c] >= 0) {
            return false;
        }
        const auto & set = cells.seq_get_all(c);
        if (set.count() != 1) {
            return false;
        }
        const int32_t   q  = qsa_first_seq(set);
        const llama_pos p  = cells.pos_get(c);
        const int64_t   pb = p/r;
        if (pb >= n_blocks) {
            return false;
        }

        int32_t gi = find(q, pb);
        if (gi < 0) {
            gi = (int32_t) g.m_seq.size();
            g.m_next   .push_back(g.m_head[pb]);
            g.m_seq    .push_back(q);
            g.m_pb     .push_back((int32_t) pb);
            g.m_slots  .push_back(0);
            g.m_bid    .push_back(-1);
            g.m_in_open.push_back(0);
            g.m_cell   .resize(g.m_cell.size() + r, -1);
            g.m_head[pb] = gi;
        }

        const uint64_t bit = uint64_t(1) << (p%r);
        if (g.m_slots[gi] & bit) {
            return false;
        }
        g.m_slots[gi] |= bit;
        g.m_cell[gi*r + p%r] = (int32_t) c;
        g.m_cell_grp[c] = gi;
        g.m_n_cells++;

        if (g.m_slots[gi] == slots_full) {
            done.push_back(gi);
        } else {
            open(gi);
        }
    }

    if (g.m_n_cells != (int64_t) cells.get_used()) {
        return false;
    }

    // a block keeps its id while its group is full with the cells it had; the first one that does not ends the
    // ids that stay as they are
    const int32_t n_bid_old = g.n_bid;
    const int32_t n_end_old = g.n_end;
    int32_t b_dead = n_bid_old;
    std::vector<int32_t> moved;
    for (int32_t gi : lost) {
        const int32_t b = g.m_bid[gi];
        bool same = g.m_slots[gi] == slots_full;
        for (int64_t k = 0; k < r && same; ++k) {
            same = g.m_cell[gi*r + k] == g.blk_cells[b*r + k];
        }
        if (!same) {
            g.m_bid[gi] = -1;
            b_dead = std::min(b_dead, b);
            moved.push_back(b);
        }
    }

    // the cells such a block had, all in one full group again (other positions or another sequence took them, f.ex. the
    // next prompt of a slot the server cleared): that group takes the place of the block among the old ones, as
    // group_full keeps the row of the pool for it
    for (int32_t b : moved) {
        const int32_t gx = g.m_cell_grp[g.blk_cells[b*r]];
        bool take = gx >= 0 && g.m_slots[gx] == slots_full && g.m_bid[gx] < 0;
        for (int64_t k = 1; k < r && take; ++k) {
            take = g.m_cell_grp[g.blk_cells[b*r + k]] == gx;
        }
        if (take) {
            g.m_bid[gx]    = b;
            g.m_bid_grp[b] = gx;
        }
    }

    // the ids from b_dead on: the old blocks still there in their order, then the blocks completed now by their
    // last cell
    std::vector<int32_t> & order = qsa_scratch;
    order.clear();
    for (int32_t b = b_dead; b < n_bid_old; ++b) {
        const int32_t gi = g.m_bid_grp[b];
        if (g.m_bid[gi] == b) {
            order.push_back(gi);
        }
    }
    const size_t n_old = order.size();
    for (int32_t gi : done) {
        if (g.m_bid[gi] < 0) {
            order.push_back(gi);
        }
    }
    auto last_cell = [&](int32_t gi) {
        return *std::max_element(g.m_cell.begin() + gi*r, g.m_cell.begin() + gi*r + r);
    };
    std::sort(order.begin() + n_old, order.end(), [&](int32_t a, int32_t b) {
        return last_cell(a) < last_cell(b);
    });

    const int32_t n_bid = b_dead + (int32_t) order.size();
    if (n_bid > n_blocks) {
        return false;
    }

    const bool relayout = g.blk_pos.size() != (size_t) (4*n_blocks);

    g.blk_cells.resize((size_t) (r*n_blocks), 0);
    g.bid_idx  .resize((size_t) n_bid);
    g.bid_cell .resize((size_t) n_bid);
    g.m_bid_grp.resize((size_t) n_bid);

    for (size_t i = 0; i < order.size(); ++i) {
        const int32_t gi = order[i];
        const int32_t b  = b_dead + (int32_t) i;

        g.m_bid[gi]    = b;
        g.m_bid_grp[b] = gi;
        g.bid_idx[b]   = g.m_pb[gi]*(int32_t) r;
        g.bid_cell[b]  = *std::min_element(g.m_cell.begin() + gi*r, g.m_cell.begin() + gi*r + r);
        std::copy(g.m_cell.begin() + gi*r, g.m_cell.begin() + gi*r + r, g.blk_cells.begin() + b*r);
    }

    // the positions of the full blocks: their first position in every section, 0 past them
    if (relayout) {
        g.blk_pos.assign((size_t) (4*n_blocks), 0);
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int32_t b = 0; b < n_bid; ++b) {
                g.blk_pos[sec*n_blocks + b] = g.bid_idx[b];
            }
        }
    } else {
        const int32_t b_end = std::max(n_bid, n_bid_old);
        for (int64_t sec = 0; sec < 4; ++sec) {
            for (int32_t b = b_dead; b < b_end; ++b) {
                g.blk_pos[sec*n_blocks + b] = b < n_bid ? g.bid_idx[b] : 0;
            }
        }
    }

    // the spare blocks: the cells of the incomplete groups, packed in cell order as the full grouping packs them
    std::fill(g.blk_cells.begin() + (size_t) n_bid*r,
              g.blk_cells.begin() + (size_t) std::min<int64_t>(n_blocks, std::max({ n_end_old, n_bid_old, n_bid }))*r, 0);

    std::vector<int32_t> spare;
    size_t n_open = 0;
    for (int32_t gi : g.m_open) {
        if (g.m_slots[gi] == 0 || g.m_slots[gi] == slots_full) {
            g.m_in_open[gi] = 0;
            continue;
        }
        g.m_open[n_open++] = gi;
        for (int64_t k = 0; k < r; ++k) {
            if (g.m_cell[gi*r + k] >= 0) {
                spare.push_back(g.m_cell[gi*r + k]);
            }
        }
    }
    g.m_open.resize(n_open);
    std::sort(spare.begin(), spare.end());

    const int64_t n_spare = (int64_t) spare.size();
    if (n_bid + (n_spare + r - 1)/r > n_blocks) {
        return false;
    }

    g.spare_seq.assign((size_t) (n_blocks - n_bid), llama_kv_cells::seq_set_t());
    for (int64_t i = 0; i < n_spare; ++i) {
        g.blk_cells[(n_bid + i/r)*r + i%r] = spare[i];
        g.spare_seq[i/r] |= cells.seq_get_all((uint32_t) spare[i]);
    }
    if (n_spare%r != 0) {
        int32_t * blk = g.blk_cells.data() + (n_bid + n_spare/r)*r;
        std::fill(blk + n_spare%r, blk + r, blk[n_spare%r - 1]);
    }

    g.n_bid   = n_bid;
    g.n_spare = (int32_t) n_spare;
    g.n_end   = n_bid + (int32_t) ((n_spare + r - 1)/r);
    g.n_same  = b_dead;
    g.m_epoch = qsa_epoch;

    return true;
}

llama_memory_hybrid_idx_fork::qsa_plan llama_memory_hybrid_idx_fork::qsa_prepare(
        const llama_ubatch * ubatch,
        uint32_t n_kv_arg,
        uint32_t ratio,
        bool blk_bias,
        uint32_t s0,
        uint32_t ns,
        const llama_kv_cache::slot_info * sinfo,
        uint32_t max_slices) const {
    GGML_ASSERT(ratio > 0);
    GGML_ASSERT(get_mem_idx() != nullptr);

    qsa_state & st = qsa_cur[ratio];

    // the graph asks once to size its inputs and once more to check it can be reused
    if (st.epoch == qsa_epoch && st.n_kv == n_kv_arg && st.blk_bias == blk_bias) {
        return { st.n_dirty, st.warm, st.n_slices, st.n_own_max };
    }

    const int64_t n_kv     = n_kv_arg;
    const int64_t n_ns     = ns;
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t r        = ratio;
    const int64_t n_blocks = (n_kv + r - 1)/r;

    GGML_ASSERT(n_tokens % n_ns == 0);
    const int64_t n_tps = n_tokens/n_ns;             // tokens per stream

    // a grouping of the same kind from the last ubatch, see qsa_group_update
    const bool st_carry = st.n_blocks > 0 && st.blk_bias == blk_bias && (int64_t) st.grp.size() == n_ns;

    st.epoch    = qsa_epoch;
    st.n_kv     = n_kv_arg;
    st.n_blocks = n_blocks;
    st.blk_bias = blk_bias;
    st.grp.resize(n_ns);

    auto & pool = qsa_pool[ratio];
    pool.resize(get_mem_idx()->get_n_stream());

    // a block is keyed on (sequence set, index bucket): a unified cache counts every sequence
    // from zero, so the bucket alone would pool two sequences into one block
    GGML_ASSERT(r <= 64);
    const uint64_t slots_full = r == 64 ? ~uint64_t(0) : ((uint64_t(1) << r) - 1);

    // TODO: this runs per ubatch and is O(n_kv) per stream, about 865 us at 33k context. the cost
    //       is the per-cell scan rather than these allocations, so hoisting them buys nothing
    std::vector<int32_t>  cell_grp(n_kv);
    std::vector<int32_t>  grp_head(n_blocks);
    std::vector<int32_t>  grp_next;
    std::vector<int32_t>  grp_first;
    std::vector<int32_t>  grp_slot0;
    std::vector<uint64_t> grp_slots;
    std::vector<int32_t>  grp_bid;
    std::vector<int32_t>  grp_pb;    // the bucket of each group
    std::vector<int32_t>  grp_cell;  // ratio per group: the cell of each slot
    std::vector<int32_t>  grp_done;  // the groups in the order the pass over the cells completes them
    std::vector<int32_t>  bid_slot0;

    int n_seq_max_seen = 1;

    // the grouping of the last ubatch is carried forward when only this ubatch's cells changed since: every op
    // that moves a cell clears qsa_cur, and a rollback of a sequence tail marks the positions it took
    // (qsa_pool_trim). LLAMA_QSA_INC=0 groups every cell each time, LLAMA_QSA_CHECK=1 compares the two
    static const bool inc_on    = llama_fork_env_int("LLAMA_QSA_INC",   1) != 0;
    static const bool inc_check = llama_fork_env_int("LLAMA_QSA_CHECK", 0) != 0;
    const bool inc = inc_on && sinfo != nullptr && st_carry && (int64_t) sinfo->idxs.size() == n_ns;

    for (int64_t s = 0; s < n_ns; ++s) {
        // ubatch index s*n_tps belongs to this stream; ask which cells array it uses
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = get_mem_idx()->get_cells(seq_of_stream);

        qsa_group & g = st.grp[s];

        int n_seq_present = 0;

        for (int sq = 0; sq < LLAMA_MAX_SEQ; ++sq) {
            if (cells.seq_pos_min(sq) >= 0) {
                n_seq_present++;
            }
        }

        n_seq_max_seen = std::max(n_seq_max_seen, n_seq_present);

        const bool one_seq = n_seq_present <= 1;

        // the full grouping: every cell of the stream
        auto group_full = [&](qsa_group & g) {
            g.strm = s0 + s;

            g.blk_cells.assign(r*n_blocks, 0);
            g.blk_pos  .assign(4*n_blocks, 0);
            g.blk_of   .assign(blk_bias ? 0 : n_kv, -1);

            g.bid_idx  .clear();
            g.bid_cell .clear();
            bid_slot0  .clear();


            // a cell no block covers needs its own -inf, which a per-block bias cannot carry
            // every cache path keeps the position below the cell window, so this stays false
            bool oor = false;

            bool dup = false;

            // a cell of several sequences (a copied prompt): qsa_group_update_multi keys a group on one sequence
            bool shared = false;

            int64_t n_grouped = 0;

            g.ranked = false;

            auto group_cells = [&]() {
                // -1 means no usable block: an incomplete or short group cannot be pooled
                std::fill(cell_grp.begin(), cell_grp.end(), -1);
                std::fill(grp_head.begin(), grp_head.end(), -1);

                grp_next .clear();
                grp_first.clear();
                grp_slot0.clear();
                grp_slots.clear();
                grp_bid  .clear();
                grp_pb   .clear();
                grp_cell .clear();
                grp_done .clear();

                oor = false;
                dup = false;

                shared    = false;
                n_grouped = 0;

                for (int64_t j = 0; j < n_kv; ++j) {
                    if (cells.is_empty(j)) {
                        continue;
                    }

                    const int64_t idx = g.ranked ? g.rank[j] : cells.pos_get(j);
                    const int64_t pb  = idx/r;

                    if (pb >= n_blocks) {
                        oor = true;
                        continue;
                    }

                    int32_t gi = -1;

                    for (int32_t c = grp_head[pb]; c >= 0; c = grp_next[c]) {
                        if (one_seq || cells.seq_get_all((uint32_t) grp_first[c]) == cells.seq_get_all((uint32_t) j)) {
                            gi = c;
                            break;
                        }
                    }

                    if (!one_seq) {
                        shared |= cells.seq_count((uint32_t) j) > 1;
                    }

                    if (gi < 0) {
                        gi = (int32_t) grp_first.size();

                        grp_next .push_back(grp_head[pb]);
                        grp_first.push_back((int32_t) j);
                        grp_slot0.push_back(-1);
                        grp_slots.push_back(0);
                        grp_bid  .push_back(-1);
                        grp_pb   .push_back((int32_t) pb);
                        grp_cell .resize(grp_cell.size() + r, -1);

                        grp_head[pb] = gi;
                    }

                    const uint64_t bit = uint64_t(1) << (idx%r);

                    dup |= (grp_slots[gi] & bit) != 0;

                    grp_cell[gi*r + idx%r] = (int32_t) j;
                    n_grouped++;

                    cell_grp[j]    = gi;
                    if (grp_slots[gi] != slots_full && (grp_slots[gi] | bit) == slots_full) {
                        grp_done.push_back(gi);
                    }
                    grp_slots[gi] |= bit;

                    if (idx%r == 0) {
                        grp_slot0[gi] = (int32_t) j;
                    }
                }
            };

            group_cells();

            // mrope repeats one position across an image, so rank cells instead of using the position. each sequence of
            // the stream ranks its own cells (15.11): left on the position with several sequences (the slots of a unified
            // cache), the patches of an image took one slot of one block, the rest went to spare blocks, and every later
            // token of that conversation had to select them: 1024 patches took half of its 513 blocks, 2048 all of them
            g.order_beg.clear();

            if (dup && ubatch->is_pos_2d()) {
                // (sequence, cell): a cell of several sequences once for each of them
                std::vector<std::pair<int32_t, int32_t>> ent;
                ent.reserve(n_kv);

                for (int64_t j = 0; j < n_kv; ++j) {
                    if (cells.is_empty(j)) {
                        continue;
                    }

                    const auto & set = cells.seq_get_all((uint32_t) j);

                    if (one_seq) {
                        ent.emplace_back(0, (int32_t) j);
                    } else if (set.count() == 1) {
                        ent.emplace_back(qsa_first_seq(set), (int32_t) j);
                    } else {
                        for (int sq = 0; sq < LLAMA_MAX_SEQ; ++sq) {
                            if (set.test((size_t) sq)) {
                                ent.emplace_back(sq, (int32_t) j);
                            }
                        }
                    }
                }

                // per sequence the total order the mrope causal mask uses: pos, then ext.y, then ext.x
                std::sort(ent.begin(), ent.end(), [&cells](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                    if (a.first != b.first) {
                        return a.first < b.first;
                    }

                    const llama_pos pa = cells.pos_get(a.second);
                    const llama_pos pb = cells.pos_get(b.second);

                    if (pa != pb) {
                        return pa < pb;
                    }

                    const auto & ea = cells.ext_get(a.second);

                    return cells.ext_get(b.second).is_2d_gt(ea.x, ea.y);
                });

                // where the cells of each sequence start in the order; one sequence takes all of it
                if (!one_seq) {
                    g.order_beg.assign(LLAMA_MAX_SEQ + 1, 0);

                    for (const auto & e : ent) {
                        g.order_beg[e.first + 1]++;
                    }
                    for (int sq = 0; sq < LLAMA_MAX_SEQ; ++sq) {
                        g.order_beg[sq + 1] += g.order_beg[sq];
                    }
                }

                g.order.resize(ent.size());
                g.rank.assign(n_kv, -1);

                // a cell of several sequences takes one rank, so it must be the same in each of them (a copied prompt
                // is: the same cells in front)
                bool one_rank = true;

                for (size_t k = 0; k < ent.size(); ++k) {
                    const int32_t c  = ent[k].second;
                    const int32_t rk = (int32_t) k - (one_seq ? 0 : g.order_beg[ent[k].first]);

                    one_rank   = one_rank && (g.rank[c] < 0 || g.rank[c] == rk);
                    g.rank[c]  = rk;
                    g.order[k] = c;
                }

                if (one_rank) {
                    g.ranked = true;

                    group_cells();
                } else {
                    g.order    .clear();
                    g.rank     .clear();
                    g.order_beg.clear();
                }
            } else {
                g.order.clear();
                g.rank .clear();
            }

            GGML_ASSERT((!blk_bias || !oor) && "qsa: cell position runs past the cell window");

            int32_t n_bid = 0;

            if (one_seq) {
                for (int64_t pb = 0; pb < n_blocks; ++pb) {
                    for (int32_t gi = grp_head[pb]; gi >= 0; gi = grp_next[gi]) {
                        if (grp_slots[gi] != slots_full) {
                            continue;
                        }

                        grp_bid[gi] = n_bid++;

                        g.bid_idx  .push_back((int32_t) (pb*r));
                        g.bid_cell .push_back(grp_first[gi]);
                        bid_slot0  .push_back(grp_slot0[gi]);
                    }
                }
            } else {
                // several sequences (23.10): the blocks the pool holds keep their rows, in the order it has them, and
                // the blocks completed since go after them, in the order the pass completes them. by the bucket, a
                // shorter conversation's new block went in front of the blocks of a longer one and moved all of them;
                // by the cell alone, a block in cells a cut tail freed went in front of the older blocks after them.
                // on the Mac, 4 slots, 8 turns of agents that drop their last answer every second turn: 161 of 371
                // decode passes rebuilt the whole pool by the bucket, 100 by the cell, 21 so (one per turn: the
                // server's prompt cache restores the slot and state_read drops the pool). the selection does not
                // depend on the order: the bias of a block comes from its position (bid_idx) and its sequence
                auto take = [&](int32_t gi) {
                    grp_bid[gi] = n_bid++;

                    g.bid_idx  .push_back(grp_pb[gi]*(int32_t) r);
                    g.bid_cell .push_back(grp_first[gi]);
                    bid_slot0  .push_back(grp_slot0[gi]);
                };

                // a row is a block of this pass when all its cells are in one full group: the groups split the
                // cells, so then they are the same cells. the rows past a trim count too (qsa_pool_trim leaves them
                // in the pool for this grouping, set_input_qsa_dirty writes the pool again after it): their blocks
                // keep their order (as in qsa_group_update_multi), the rows after a block that is gone move up and
                // are written again. whether the pool holds a row's key is for keep_from to say, from the cells and
                // the positions
                const qsa_pool_stream & ps = pool[g.strm];
                const int32_t n_rows = (int32_t) (ps.cells.size()/r);
                for (int32_t b = 0; b < n_rows; ++b) {
                    const int32_t c0 = ps.cells[b*r];
                    const int32_t gi = c0 < n_kv ? cell_grp[c0] : -1;
                    if (gi < 0 || grp_slots[gi] != slots_full || grp_bid[gi] >= 0) {
                        continue;
                    }
                    bool same = true;
                    for (int64_t i = 1; i < r && same; ++i) {
                        const int32_t c = ps.cells[b*r + i];
                        same = c < n_kv && cell_grp[c] == gi;
                    }
                    if (same) {
                        take(gi);
                    }
                }

                for (int32_t gi : grp_done) {
                    if (grp_bid[gi] < 0) {
                        take(gi);
                    }
                }
            }

            GGML_ASSERT(n_bid <= n_blocks);

            g.n_bid = n_bid;

            for (int32_t b = 0; b < n_bid; ++b) {
                int32_t sec_pos[4] = { g.bid_idx[b], g.bid_idx[b], g.bid_idx[b], g.bid_idx[b] };

                if (g.ranked) {
                    const int32_t   c = bid_slot0[b];
                    const llama_pos p = cells.pos_get(c);
                    const auto &    e = cells.ext_get(c);

                    sec_pos[0] = p;
                    sec_pos[1] = e.y;
                    sec_pos[2] = e.x;
                    sec_pos[3] = p;
                }

                for (int64_t sec = 0; sec < 4; ++sec) {
                    g.blk_pos[sec*n_blocks + b] = sec_pos[sec];
                }
            }

            for (int64_t j = 0; j < n_kv; ++j) {
                const int32_t gi  = cell_grp[j];
                const int32_t bid = gi < 0 ? -1 : grp_bid[gi];

                if (!blk_bias) {
                    g.blk_of[j] = bid;
                }

                if (bid >= 0) {
                    const int64_t idx = g.ranked ? g.rank[j] : cells.pos_get(j);

                    g.blk_cells[bid*r + (idx%r)] = (int32_t) j;
                }
            }

            // blk_cells also has to name the cells no block pools, so that a set of block ids still
            // covers every live cell. they are packed r at a time into the blocks past the pooled
            // ones and always fit: the pooled ones hold exactly n_bid*r cells and n_kv <= n_blocks*r.
            // two cells claiming one slot (duplicate positions across sequences) leave the loser here.
            int64_t n_spare = 0;

            g.spare_seq.assign((size_t) (n_blocks - n_bid), llama_kv_cells::seq_set_t());

            for (int64_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j)) {
                    continue;
                }

                const int32_t gi  = cell_grp[j];
                const int32_t bid = gi < 0 ? -1 : grp_bid[gi];

                if (bid >= 0) {
                    const int64_t idx = g.ranked ? g.rank[j] : cells.pos_get(j);

                    if (g.blk_cells[bid*r + (idx%r)] == (int32_t) j) {
                        continue;
                    }
                }

                const int64_t sb = n_spare/r;

                GGML_ASSERT(n_bid + sb < n_blocks);

                g.blk_cells[(n_bid + sb)*r + n_spare%r] = (int32_t) j;
                g.spare_seq[sb] |= cells.seq_get_all((uint32_t) j);

                n_spare++;
            }

            // pad the last spare block with one of its own cells: a slot left at zero would hand
            // the block cell 0, which has nothing to do with it
            if (n_spare%r != 0) {
                int32_t * blk = g.blk_cells.data() + (n_bid + n_spare/r)*r;

                std::fill(blk + n_spare%r, blk + r, blk[n_spare%r - 1]);
            }

            // the spare blocks are rebuilt with the pooled ones: they sit right after them, so the
            // two make up one range, and then every block a query can pick holds a current key
            g.n_end = n_bid + (int32_t) ((n_spare + r - 1)/r);

            // the next ubatch can carry this grouping forward (qsa_group_update): one sequence on positions 0..,
            // every full block in order, and the incomplete tail as the only spare cells
            g.inc_ok    = blk_bias && one_seq && !g.ranked && !oor && n_spare < r;
            g.n_spare   = (int32_t) n_spare;
            g.n_same    = 0;
            g.dirty_pos = std::numeric_limits<llama_pos>::max();
            g.seq       = -1;
            for (int sq = 0; sq < LLAMA_MAX_SEQ && g.inc_ok; ++sq) {
                if (cells.seq_pos_min(sq) >= 0) {
                    g.seq = sq;
                }
            }
            g.inc_ok = g.inc_ok && g.seq >= 0;
            for (int32_t b = 0; b < n_bid && g.inc_ok; ++b) {
                g.inc_ok = g.bid_idx[b] == b*r;
            }

            // several sequences, one per cell: the next ubatch can carry the groups forward (qsa_group_update_multi)
            g.inc_multi = blk_bias && !one_seq && !g.ranked && !oor && !dup && !shared;
            if (g.inc_multi) {
                const size_t n_grp = grp_first.size();

                g.m_epoch    = qsa_epoch;
                g.m_n_cells  = n_grouped;
                g.m_any_cut  = false;
                g.m_cell_grp = cell_grp;
                g.m_head     = grp_head;
                g.m_next     = grp_next;
                g.m_pb       = grp_pb;
                g.m_slots    = grp_slots;
                g.m_cell     = grp_cell;
                g.m_bid      = grp_bid;
                g.m_seq.resize(n_grp);
                g.m_in_open.assign(n_grp, 0);
                g.m_open.clear();
                for (size_t gi = 0; gi < n_grp; ++gi) {
                    g.m_seq[gi] = qsa_first_seq(cells.seq_get_all((uint32_t) grp_first[gi]));
                    if (grp_slots[gi] != slots_full) {
                        g.m_in_open[gi] = 1;
                        g.m_open.push_back((int32_t) gi);
                    }
                }
                g.m_bid_grp.resize((size_t) n_bid);
                for (size_t gi = 0; gi < n_grp; ++gi) {
                    if (grp_bid[gi] >= 0) {
                        g.m_bid_grp[grp_bid[gi]] = (int32_t) gi;
                    }
                }
                g.m_cut   .assign(LLAMA_MAX_SEQ, std::numeric_limits<llama_pos>::max());
                g.m_cut_hi.assign(LLAMA_MAX_SEQ, -1);
            }
        };

        const bool carried = inc && g.strm == (uint32_t) (s0 + s) &&
            (g.inc_ok    ? qsa_group_update      (g, cells, sinfo->idxs[s], n_kv, r) :
             g.inc_multi ? qsa_group_update_multi(g, cells, sinfo->idxs[s], n_kv, r) : false);

        if (!carried) {
            group_full(g);
        } else if (inc_check) {
            qsa_group ref;
            group_full(ref);
            const bool same = ref.n_bid == g.n_bid && ref.n_end == g.n_end && ref.blk_cells == g.blk_cells &&
                              ref.blk_pos == g.blk_pos && ref.bid_idx == g.bid_idx && ref.bid_cell == g.bid_cell &&
                              ref.spare_seq == g.spare_seq;
            if (!same) {
                GGML_ABORT("qsa: the carried grouping differs from the full one (LLAMA_QSA_CHECK)");
            }
            // at 1, 2, 4, ... so that a killed server leaves the count in its log; WARN, as llama-perplexity shows no INFO
            const int64_t n = ++g_qsa_check_groups;
            if ((n & (n - 1)) == 0) {
                LLAMA_LOG_WARN("%s: LLAMA_QSA_CHECK: %lld carried groupings matched the full one, %lld kept pool prefixes so far\n",
                        __func__, (long long) n, (long long) g_qsa_check_pools.load());
            }
        }

        // how much of the pool still stands. a block is the same block while it pools the same
        // cells at the same place on the position line; the cells themselves cannot change under
        // it, because every op that moves or reuses a cell drops the pool
        const qsa_pool_stream & ps = pool[g.strm];

        // the length of the prefix of blocks the pool already holds, comparing from block b0 on
        auto keep_from = [&](int32_t b0) {
            int32_t n_keep = std::min(ps.n, g.n_bid);

            for (int32_t b = std::min(b0, n_keep); b < n_keep; ++b) {
                bool same = true;

                for (int64_t i = 0; i < r && same; ++i) {
                    same = ps.cells[b*r + i] == g.blk_cells[b*r + i];
                }

                for (int64_t sec = 0; sec < 4 && same; ++sec) {
                    same = ps.pos[b*4 + sec] == g.blk_pos[sec*n_blocks + b];
                }

                if (!same) {
                    n_keep = b;
                    break;
                }
            }

            return n_keep;
        };

        // the blocks a carried grouping left alone are the ones the pool took from the last pass, so the
        // comparison starts after them
        g.n_keep = keep_from(g.n_same);

        if (inc_check && g.n_keep != keep_from(0)) {
            GGML_ABORT("qsa: the pool prefix of the carried grouping differs from the full comparison (LLAMA_QSA_CHECK)");
        }
        // a full grouping starts the comparison at block 0 anyway: count the carried ones
        if (inc_check && g.n_same > 0) {
            g_qsa_check_pools++;
        }
    }

    // a pass can only complete the blocks its own tokens fall into, plus the spare blocks after
    // them: one partial bucket per sequence. this covers the steady state; anything else - a
    // fresh cache, a restored one, a rolled back one - rebuilds the lot.
    // the size must hold still between passes, or the graph is rebuilt every time, so it counts
    // the sequences present rather than the spare cells this pass happens to have
    const uint32_t spare_cap = (uint32_t) ((n_seq_max_seen*(r - 1) + r - 1)/r) + 1;
    const uint32_t cap       = (uint32_t) ((n_tps + r - 1)/r + 1) + spare_cap;

    uint32_t need = 0;

    for (const auto & g : st.grp) {
        need = std::max(need, (uint32_t) (g.n_end - g.n_keep));
    }

    // a ubatch that fills the whole cache would ask for more than the blocks there are (upstream 81e39ad34)
    st.warm    = need <= cap;
    st.n_dirty = st.warm ? std::min<uint32_t>(cap, (uint32_t) n_blocks) : (uint32_t) n_blocks;

    qsa_slices(st, ubatch, n_tokens, n_blocks, max_slices);

    return { st.n_dirty, st.warm, st.n_slices, st.n_own_max };
}

// 12.11: the block lists of set_input_qsa rows. the indexer of one unified stream scored every token against the blocks
// of all the sequences there, and the per block bias hid those of the other sequences: with the slots of a server, a
// prompt of one slot paid for the long contexts of the others in the indexer, its top-k and the bias the host fills.
// the slices of the ubatch are those of kv_rows upstream (llama_kv_cache::get_n_kv_slices), the graph decides whether
// the lists pay (qsa_rows_width in qwen4exp-fork.cpp). one pass over the blocks; nothing when the cache holds no
// sequence outside the ubatch. LLAMA_QSA_ROWS=0: no lists
void llama_memory_hybrid_idx_fork::qsa_slices(qsa_state & st, const llama_ubatch * ubatch, int64_t n_tokens, int64_t n_blocks,
        uint32_t max_slices) const {
    st.n_slices  = 0;
    st.n_own_max = 0;
    st.own.clear();

    static const bool rows_on = llama_fork_env_int("LLAMA_QSA_ROWS", 1) != 0;
    if (!rows_on || !st.blk_bias || st.grp.size() != 1 || ubatch->n_seqs_unq < 1) {
        return;
    }

    const qsa_group & g     = st.grp[0];
    const auto &      cells = get_mem_idx()->get_cells(ubatch->seq_id[0][0]);

    // the sequences of the ubatch, and whether the cache holds another one
    llama_kv_cells::seq_set_t in_ubatch;
    for (uint32_t i = 0; i < ubatch->n_seqs_unq; ++i) {
        in_ubatch.set((size_t) ubatch->seq_id_unq[i]);
    }
    bool other = false;
    for (int q = 0; q < LLAMA_MAX_SEQ && !other; ++q) {
        other = !in_ubatch.test((size_t) q) && cells.seq_pos_min(q) >= 0;
    }
    if (!other) {
        return;
    }

    const uint32_t n_sl     = llama_kv_cache::get_n_kv_slices(*ubatch);
    const int64_t  n_tps_sl = n_tokens/n_sl;
    if (n_sl > max_slices) {
        return;
    }

    // a slice of several is one sequence (get_n_kv_slices); a single slice takes all of them
    std::vector<llama_seq_id> seq_of(n_sl, -1);
    if (n_sl > 1) {
        for (uint32_t sl = 0; sl < n_sl; ++sl) {
            seq_of[sl] = ubatch->seq_id[sl*n_tps_sl][0];
        }
    }

    auto mine = [&](const llama_kv_cells::seq_set_t & set, uint32_t sl) {
        return n_sl == 1 ? (set & in_ubatch).any() : set.test((size_t) seq_of[sl]);
    };

    st.own.assign(n_sl, {});

    for (uint32_t sl = 0; sl < n_sl; ++sl) {
        std::vector<int32_t> & own = st.own[sl];

        if (g.inc_ok) {
            // one sequence holds every pooled block (qsa_group_update)
            const bool all = n_sl == 1 ? in_ubatch.test((size_t) g.seq) : seq_of[sl] == g.seq;
            if (all) {
                own.resize((size_t) g.n_bid);
                for (int32_t b = 0; b < g.n_bid; ++b) {
                    own[b] = b;
                }
            }
        } else {
            for (int32_t b = 0; b < g.n_bid; ++b) {
                if (mine(cells.seq_get_all((uint32_t) g.bid_cell[b]), sl)) {
                    own.push_back(b);
                }
            }
        }

        for (int64_t b = g.n_bid; b < n_blocks; ++b) {
            const auto & set = g.spare_seq[b - g.n_bid];
            if (set.any() && mine(set, sl)) {
                own.push_back((int32_t) b);
            }
        }

        st.n_own_max = std::max<uint32_t>(st.n_own_max, (uint32_t) own.size());
    }

    st.n_slices = n_sl;
}

// the stride of the ranges of several sequences in one stream (set_input_qsa_pos). LLAMA_QSA_POS_STRIDE_LOG2 lowers it,
// for a test: positions of QSA stay below n_kv (qsa_prepare asserts it), so the 2^18 of the default takes a cache of more
// than 262144 cells to cross (tests/test-qsa-multi-fork.cpp)
static int qsa_pos_stride_log2() {
    static const int value = [] {
        const int64_t v = llama_fork_env_int("LLAMA_QSA_POS_STRIDE_LOG2", llama_memory_hybrid_idx_fork::QSA_POS_STRIDE_LOG2);
        return (int) std::min<int64_t>(std::max<int64_t>(v, 1), llama_memory_hybrid_idx_fork::QSA_POS_STRIDE_LOG2);
    }();
    return value;
}

// the cells of the gates of set_input_qsa_pos, once per state of the cache (qsa_epoch, n_kv): they do not depend on
// the ubatch. qsa_pos_ok for the ranges of several sequences in one stream, qsa_2d_needed for the (y, x) rule
void llama_memory_hybrid_idx_fork::qsa_cells_ok(uint32_t n_kv, const llama_ubatch * ubatch) const {
    if (qsa_pos_ok_epoch == qsa_epoch && qsa_pos_ok_n_kv == n_kv) {
        return;
    }

    const auto & cells = get_mem_attn()->get_cells(ubatch->seq_id[0][0]);
    const int    stride_log2 = qsa_pos_stride_log2();

    int  n_present = 0;
    bool ok        = true;
    for (int q = 0; q < LLAMA_MAX_SEQ && ok; ++q) {
        if (cells.seq_pos_min(q) >= 0) {
            n_present++;
            ok = cells.seq_pos_max(q) < (llama_pos(1) << stride_log2);
        }
    }

    // every cell the input reads carries exactly one sequence (set_input_qsa_pos asserts it), checked on the
    // attention cache itself, cell by cell. the count of the cells of each sequence against the used ones (24.10)
    // missed a shared cell next to a used cell without a sequence, which llama_kv_cells allows (a state read sets
    // the position before the sequences, and its format takes a cell of none). only with several sequences
    bool one_seq = true;
    bool need2d  = false;

    for (uint32_t j = 0; j < n_kv; ++j) {
        if (cells.is_empty(j)) {
            continue;
        }
        one_seq = one_seq && cells.seq_count(j) == 1;

        const auto & ext = cells.ext_get(j);
        need2d = need2d || ext.y != ext.x;
    }

    ok = ok && one_seq;

    // every value must stay exact in f32, the half-integer mid of a token included: below 2^23, up to 32 sequences
    ok = ok && ((int64_t) n_present << stride_log2) <= (int64_t(1) << 23);

    qsa_pos_ok_epoch = qsa_epoch;
    qsa_pos_ok_n_kv  = n_kv;
    qsa_pos_ok       = ok;

    qsa_2d_seen    = qsa_2d_seen || need2d;
    qsa_2d_unknown = false;
}

void llama_memory_hybrid_idx_fork::qsa_2d_rearm() const {
    qsa_pos_ok_epoch = 0;
    qsa_2d_seen      = false;
    qsa_2d_unknown   = true;
}

// what the cells say of the (y, x) rule, once after a rearm. every stream, whole: with a stream per sequence (no
// --kv-unified) the look used to be the one of qsa_cells_ok, at the stream of the first sequence of the ubatch that
// asked, and its answer stood for the other streams as well - a state read into one slot, a text ubatch of that slot,
// and the cells of an image that another slot holds were never seen (08.12). a stream is the cells of the sequence of
// its number (llama_kv_cache: seq_to_stream is the identity with several streams, one stream takes every sequence)
void llama_memory_hybrid_idx_fork::qsa_2d_scan() const {
    const llama_kv_cache * kv = get_mem_attn();

    bool need2d = false;
    for (uint32_t s = 0; s < kv->get_n_stream() && !need2d; ++s) {
        const auto &   cells = kv->get_cells((llama_seq_id) s);
        const uint32_t n     = cells.used_max_p1();

        for (uint32_t j = 0; j < n && !need2d; ++j) {
            if (cells.is_empty(j)) {
                continue;
            }
            const auto & ext = cells.ext_get(j);
            need2d = ext.y != ext.x;
        }
    }

    qsa_2d_seen    = qsa_2d_seen || need2d;
    qsa_2d_unknown = false;
}

bool llama_memory_hybrid_idx_fork::qsa_pos_multi_ok(const llama_ubatch * ubatch, uint32_t n_kv) const {
    qsa_cells_ok(n_kv, ubatch);

    // the tokens, on every call: the range [rank*stride, rank*stride + pos] of a token past the stride reaches into
    // the next rank. not in the memo, which a graph reserve with a ubatch of its own may fill under the same epoch
    const int stride_log2 = qsa_pos_stride_log2();

    bool ok = qsa_pos_ok;
    for (uint32_t i = 0; i < ubatch->n_tokens && ok; ++i) {
        ok = ubatch->pos[i] < (llama_pos(1) << stride_log2);
    }

    return ok;
}

// whether the (y, x) rule of the mask can say anything that the temporal positions do not say already. it speaks only
// where the positions are equal, and there two text rows carry the same value twice (llama_kv_cache::apply_ubatch
// stores sections 1 and 2 of a text row as its position), so while the cache and the ubatch hold nothing else, the rule
// repeats the positions. an image row is where they differ: its sections 1 and 2 are the position plus a grid offset.
// a cell of an image comes from a ubatch that has a row of an image, so the rows of the ubatches tell it without
// looking at the cache, which a decode of text would pay a pass over the cache for on every step
bool llama_memory_hybrid_idx_fork::qsa_pos_2d_needed(const llama_ubatch * ubatch) const {
    GGML_ASSERT(ubatch->is_pos_2d());

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        if (ubatch->pos[i + ubatch->n_tokens] != ubatch->pos[i + ubatch->n_tokens*2]) {
            qsa_2d_seen = true;
            return true;
        }
    }

    if (qsa_2d_unknown) {
        qsa_2d_scan();
    }

    return qsa_2d_seen;
}

void llama_memory_hybrid_idx_fork::set_input_qsa_pos(
        ggml_tensor * cell_pos,
        ggml_tensor * tok_pos,
        ggml_tensor * tok_half,
        ggml_tensor * cell_y,
        ggml_tensor * cell_x,
        ggml_tensor * tok_y,
        ggml_tensor * tok_x,
        const llama_ubatch * ubatch,
        uint32_t n_kv) const {
    GGML_ASSERT(cell_pos->buffer && ggml_backend_buffer_is_host(cell_pos->buffer));
    GGML_ASSERT(tok_pos->buffer && ggml_backend_buffer_is_host(tok_pos->buffer));
    GGML_ASSERT(cell_pos->type == GGML_TYPE_F32 && tok_pos->type == GGML_TYPE_F32);

    const int64_t n_ns     = cell_pos->ne[3];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(cell_pos->ne[1] == (int64_t) n_kv && n_tokens % n_ns == 0);
    GGML_ASSERT(tok_pos->ne[2] == n_tokens/n_ns && tok_pos->ne[3] == n_ns);

    const int64_t n_tps = n_tokens/n_ns;

    float * dst_cell = (float *) cell_pos->data;
    float * dst_tok  = (float *) tok_pos->data;

    // the y and the x of the M-RoPE rule, as set_input_kq_mask reads them: ext of the cell, sections 1 and 2 of the
    // position of a row (qsa_pos_2d_needed told whether the graph asks for them)
    float * dst_cell_y = nullptr;
    float * dst_cell_x = nullptr;
    float * dst_tok_y  = nullptr;
    float * dst_tok_x  = nullptr;

    if (cell_y) {
        GGML_ASSERT(cell_x && tok_y && tok_x && ggml_are_same_shape(cell_y, cell_pos) && ggml_are_same_shape(cell_x, cell_pos));
        GGML_ASSERT(ggml_are_same_shape(tok_y, tok_pos) && ggml_are_same_shape(tok_x, tok_pos));
        GGML_ASSERT(cell_y->buffer && ggml_backend_buffer_is_host(cell_y->buffer));
        GGML_ASSERT(cell_x->buffer && ggml_backend_buffer_is_host(cell_x->buffer));
        GGML_ASSERT(ubatch->is_pos_2d());

        dst_cell_y = (float *) cell_y->data;
        dst_cell_x = (float *) cell_x->data;
        dst_tok_y  = (float *) tok_y->data;
        dst_tok_x  = (float *) tok_x->data;
    } else {
        GGML_ASSERT(tok_y == nullptr && tok_x == nullptr && cell_x == nullptr);
    }

    if (tok_half) {
        GGML_ASSERT(tok_half->buffer && ggml_backend_buffer_is_host(tok_half->buffer) && tok_half->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_are_same_shape(tok_half, tok_pos));

        float * dst_half = (float *) tok_half->data;
        const float stride = (float) (1 << qsa_pos_stride_log2());

        for (int64_t s = 0; s < n_ns; ++s) {
            const auto & cells = get_mem_attn()->get_cells(ubatch->seq_id[s*n_tps][0]);

            // every sequence of the stream gets a range of positions of its own, in the order of the ids
            std::array<int32_t, LLAMA_MAX_SEQ> rank;
            rank.fill(-1);
            int32_t n_rank = 0;
            for (int q = 0; q < LLAMA_MAX_SEQ; ++q) {
                if (cells.seq_pos_min(q) >= 0) {
                    rank[q] = n_rank++;
                }
            }

            float * cur     = dst_cell + s*n_kv;
            float * cur_y   = dst_cell_y ? dst_cell_y + s*n_kv : nullptr;
            float * cur_x   = dst_cell_x ? dst_cell_x + s*n_kv : nullptr;

            for (uint32_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j)) {
                    cur[j] = INFINITY;
                    if (cur_y) {
                        cur_y[j] = INFINITY;
                        cur_x[j] = INFINITY;
                    }
                    continue;
                }
                const auto & set = cells.seq_get_all(j);
                GGML_ASSERT(set.count() == 1 && "qsa: a shared cell in the ranges of set_input_qsa_pos (see qsa_pos_multi_ok)");
                cur[j] = (float) rank[qsa_first_seq(set)]*stride + (float) cells.pos_get(j);
                if (cur_y) {
                    const auto & ext = cells.ext_get(j);

                    cur_y[j] = (float) ext.y;
                    cur_x[j] = (float) ext.x;
                }
            }

            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t      i   = s*n_tps + ii;
                const llama_seq_id seq = ubatch->seq_id[i][0];
                GGML_ASSERT(rank[seq] >= 0);
                const float half = 0.5f*(float) ubatch->pos[i];
                dst_tok [i] = (float) rank[seq]*stride + half;
                dst_half[i] = half;
                if (dst_tok_y) {
                    dst_tok_y[i] = (float) ubatch->pos[i + n_tokens];
                    dst_tok_x[i] = (float) ubatch->pos[i + n_tokens*2];
                }
            }
        }
        return;
    }

    for (int64_t s = 0; s < n_ns; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id[s*n_tps][0];
        const auto & cells = get_mem_attn()->get_cells(seq_id);

        float * cur    = dst_cell + s*n_kv;
        float * cur_y  = dst_cell_y ? dst_cell_y + s*n_kv : nullptr;
        float * cur_x  = dst_cell_x ? dst_cell_x + s*n_kv : nullptr;

        for (uint32_t j = 0; j < n_kv; ++j) {
            const bool keep = !cells.is_empty(j) && cells.seq_has(j, seq_id);

            cur[j] = keep ? (float) cells.pos_get(j) : INFINITY;
            if (cur_y) {
                if (keep) {
                    const auto & ext = cells.ext_get(j);

                    cur_y[j] = (float) ext.y;
                    cur_x[j] = (float) ext.x;
                } else {
                    cur_y[j] = INFINITY;
                    cur_x[j] = INFINITY;
                }
            }
        }

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t i = s*n_tps + ii;

            GGML_ASSERT(ubatch->seq_id[i][0] == seq_id && "qsa: one sequence per stream");
            dst_tok[i] = (float) ubatch->pos[i];
            if (dst_tok_y) {
                dst_tok_y[i] = (float) ubatch->pos[i + n_tokens];
                dst_tok_x[i] = (float) ubatch->pos[i + n_tokens*2];
            }
        }
    }
}

void llama_memory_hybrid_idx_fork::set_input_qsa(
        ggml_tensor * cell_blk,
        ggml_tensor * blk_cells,
        ggml_tensor * bias,
        ggml_tensor * rows,
        const llama_ubatch * ubatch,
        uint32_t n_kv_arg,
        uint32_t ratio,
        bool blk_bias,
        bool causal_attn) const {
    GGML_ASSERT(ratio > 0);
    GGML_ASSERT(get_mem_idx() != nullptr);

    GGML_ASSERT(bias->buffer && ggml_backend_buffer_is_host(bias->buffer));

    const auto it = qsa_cur.find(ratio);
    GGML_ASSERT(it != qsa_cur.end() && it->second.epoch == qsa_epoch && "qsa: set_input without prepare");

    const qsa_state & st = it->second;

    const int64_t n_kv     = n_kv_arg;
    const int64_t n_ns     = rows ? 1 : bias->ne[2]; // streams in this ubatch; with rows ne[2] counts the slices
    const int64_t n_blocks = st.n_blocks;
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t r        = ratio;

    // rows: the list of each slice, its blocks then blocks of other sequences, distinct, so that a pick of the padding
    // names cells hidden from the token and no cell twice
    const int64_t n_rows = rows ? rows->ne[0] : 0;
    if (rows) {
        GGML_ASSERT(blk_bias && st.n_slices > 0 && rows->ne[1] == (int64_t) st.n_slices && bias->ne[0] == n_rows &&
                    bias->ne[2] == (int64_t) st.n_slices && n_rows <= n_blocks && rows->buffer &&
                    ggml_backend_buffer_is_host(rows->buffer));

        int32_t * dst_rows = (int32_t *) rows->data;
        for (uint32_t sl = 0; sl < st.n_slices; ++sl) {
            const std::vector<int32_t> & own = st.own[sl];
            GGML_ASSERT((int64_t) own.size() <= n_rows);

            int32_t * dst = dst_rows + sl*n_rows;
            std::copy(own.begin(), own.end(), dst);

            int64_t j = (int64_t) own.size();
            size_t  k = 0;
            for (int32_t b = 0; b < n_blocks && j < n_rows; ++b) {
                if (k < own.size() && own[k] == b) {
                    ++k;
                    continue;
                }
                dst[j++] = b;
            }
            GGML_ASSERT(j == n_rows);
        }
    }

    GGML_ASSERT(!cell_blk || (cell_blk->ne[0] == n_kv && cell_blk->ne[1] == n_ns));
    GGML_ASSERT(!blk_cells || (blk_cells->ne[0] == r*n_blocks && blk_cells->ne[1] == n_ns));
    GGML_ASSERT(n_tokens % n_ns == 0);
    const int64_t n_tps = n_tokens/n_ns;             // tokens per stream

    GGML_ASSERT(st.n_kv == (uint32_t) n_kv && (int64_t) st.grp.size() == n_ns);

    int32_t * dst_cell_blk  = cell_blk ? (int32_t *) cell_blk->data : nullptr;
    int32_t * dst_blk_cells = blk_cells ? (int32_t *) blk_cells->data : nullptr;

    // f16: the mask of the lightning indexer (per-block bias only). it is added once and nothing adds a -inf after
    // it, so a forced block takes +inf, which also outranks any score; the f32 bias keeps a finite 1e9
    const bool  bias_f16 = bias->type == GGML_TYPE_F16;
    const float forced   = bias_f16 ? INFINITY : 1e9f;
    GGML_ASSERT(bias->type == GGML_TYPE_F32 || (bias_f16 && blk_bias));

    float       * dst_bias     = bias_f16 ? nullptr : (float *) bias->data;
    ggml_fp16_t * dst_bias_f16 = bias_f16 ? (ggml_fp16_t *) bias->data : nullptr;

    for (int64_t s = 0; s < n_ns; ++s) {
        const llama_seq_id seq_of_stream = ubatch->seq_id[s*n_tps][0];
        const auto & cells = get_mem_idx()->get_cells(seq_of_stream);

        const qsa_group & g = st.grp[s];

        if (dst_blk_cells) {
            int32_t * dst = dst_blk_cells + s*(r*n_blocks);
            std::copy(g.blk_cells.begin(), g.blk_cells.end(), dst);

            // Attention lists count repeated cells more than once. Pad with empty cells, masked for every sequence.
            int64_t j = g.n_bid*r + g.n_spare;
            for (int64_t c = 0; c < n_kv && j < r*n_blocks; ++c) {
                if (cells.is_empty(c)) {
                    dst[j++] = (int32_t) c;
                }
            }
        }

        // unpooled cells all point at one spare block. a spare block exists only when some
        // cell is unpooled: n_bid == n_blocks means every cell sits in a full block.
        const bool     have_dead = g.n_bid < n_blocks;
        const int32_t  dead_bid  = have_dead ? g.n_bid : (int32_t) n_blocks - 1;

        if (dst_cell_blk) {
            int32_t * cur_cell_blk = dst_cell_blk + s*n_kv;

            for (int64_t j = 0; j < n_kv; ++j) {
                cur_cell_blk[j] = g.blk_of[j] < 0 ? dead_bid : g.blk_of[j];
            }
        }

        // whether a block's cells belong to a sequence does not depend on the token: one pass per sequence.
        // spare_min: the first position (rank) of the sequence's cells in each spare block. a token whose spare
        // blocks lie wholly after it (a prefill token in a full block, with the incomplete tail of the sequence
        // later in the ubatch) leaves them out, so that the slot goes to a scored block, as the reference counts
        std::unordered_map<llama_seq_id, std::vector<uint8_t>> blk_in_seq;
        std::unordered_map<llama_seq_id, std::vector<int64_t>> spare_min;
        if (blk_bias) {
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const llama_seq_id seq_id = ubatch->seq_id[s*n_tps + ii][0];
                if (blk_in_seq.count(seq_id)) {
                    continue;
                }
                std::vector<int64_t> & sm = spare_min[seq_id];
                sm.assign((size_t) (n_blocks - g.n_bid), std::numeric_limits<int64_t>::max());
                for (int64_t b = g.n_bid; b < n_blocks; ++b) {
                    if (!g.spare_seq[b - g.n_bid].test((size_t) seq_id)) {
                        continue;
                    }
                    for (int64_t k = 0; k < r; ++k) {
                        const int32_t c = g.blk_cells[b*r + k];
                        if (!cells.is_empty(c) && cells.seq_has(c, seq_id)) {
                            sm[b - g.n_bid] = std::min<int64_t>(sm[b - g.n_bid], g.ranked ? g.rank[c] : cells.pos_get(c));
                        }
                    }
                }
                std::vector<uint8_t> & in_seq = blk_in_seq[seq_id];
                if (g.inc_ok) {
                    // one sequence holds every block (qsa_group_update)
                    in_seq.assign(g.n_bid, seq_id == g.seq ? 1 : 0);
                    continue;
                }
                in_seq.resize(g.n_bid);
                for (int64_t b = 0; b < g.n_bid; ++b) {
                    in_seq[b] = cells.seq_has((uint32_t) g.bid_cell[b], seq_id) ? 1 : 0;
                }
            }
        }

        // the rows are independent, so they are filled in parts, in parallel for a large ubatch
        llama_parallel_for(n_tps, n_tps*(rows ? n_rows : blk_bias ? n_blocks : n_kv), [&](int64_t ii0, int64_t ii1) {
            std::vector<float> row_f32(bias_f16 ? n_blocks : 0);

            for (int64_t ii = ii0; ii < ii1; ++ii) {
                const int64_t      i      = s*n_tps + ii;
                const llama_seq_id seq_id = ubatch->seq_id[i][0];

                int64_t q = ubatch->pos[i];

                if (g.ranked) {
                    const llama_pos qt = ubatch->pos[i];
                    const llama_pos qy = ubatch->pos[i + n_tokens];
                    const llama_pos qx = ubatch->pos[i + n_tokens*2];

                    // the cells of the token's sequence in the order
                    const int64_t beg = g.order_beg.empty() ? 0 : g.order_beg[seq_id];

                    int64_t lo = beg;
                    int64_t hi = g.order_beg.empty() ? (int64_t) g.order.size() : g.order_beg[seq_id + 1];

                    while (lo < hi) {
                        const int64_t   mid = (lo + hi)/2;
                        const int32_t   c   = g.order[mid];
                        const llama_pos pc  = cells.pos_get(c);

                        if (pc < qt || (pc == qt && !cells.ext_get(c).is_2d_gt(qx, qy))) {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }

                    q = lo - beg - 1;
                }

                // the tail is an incomplete block and is always visible, as in the reference
                const int64_t tail_start = (q + 1)/r*r;

                if (rows) {
                    // the blocks of the list of the token's slice, valued as below; the padding stays hidden
                    const int64_t                sl     = i/(n_tokens/(int64_t) st.n_slices);
                    const int32_t *              lst    = (const int32_t *) rows->data + sl*n_rows;
                    const int64_t                n_own  = (int64_t) st.own[sl].size();
                    const uint8_t *              in_seq = blk_in_seq.at(seq_id).data();
                    const int64_t *              sm     = spare_min.at(seq_id).data();
                    float *                      cur    = bias_f16 ? row_f32.data() : dst_bias + i*n_rows;

                    for (int64_t e = 0; e < n_rows; ++e) {
                        const int64_t b = lst[e];
                        if (e >= n_own) {
                            cur[e] = -INFINITY;
                        } else if (b < g.n_bid) {
                            cur[e] = !in_seq[b] || (causal_attn && g.bid_idx[b] > q) ? -INFINITY :
                                     causal_attn && g.bid_idx[b] >= tail_start ? forced : 0.0f;
                        } else {
                            const bool live = g.spare_seq[b - g.n_bid].test((size_t) seq_id) && !(causal_attn && sm[b - g.n_bid] > q);
                            cur[e] = live ? forced : -INFINITY;
                        }
                    }

                    if (bias_f16) {
                        ggml_fp32_to_fp16_row(cur, dst_bias_f16 + i*n_rows, n_rows);
                    }

                    continue;
                }

                if (blk_bias) {
                    // a block sits wholly inside or outside the tail, so one value covers it.
                    // selection is per block, so when causal whole future blocks drop out here; the block
                    // that straddles the query stays and the caller's mask trims its future cells
                    float * cur_blk_bias = bias_f16 ? row_f32.data() : dst_bias + i*n_blocks;

                    const uint8_t * in_seq = blk_in_seq.at(seq_id).data();
                    const int64_t * sm     = spare_min.at(seq_id).data();

                    for (int64_t b = 0; b < g.n_bid; ++b) {
                        if (!in_seq[b] || (causal_attn && g.bid_idx[b] > q)) {
                            cur_blk_bias[b] = -INFINITY;
                            continue;
                        }

                        // finite in f32, so it can never meet a -inf and produce a nan
                        cur_blk_bias[b] = (causal_attn && g.bid_idx[b] >= tail_start) ? forced : 0.0f;
                    }

                    // the spare blocks hold the unpooled cells, the incomplete tail among them, so
                    // they get the tail value. one stays finite whenever the sequence has any cell:
                    // a sequence shorter than `ratio` owns no full block, and a row of -inf only
                    // gives a nan.
                    for (int64_t b = g.n_bid; b < n_blocks; ++b) {
                        const bool live = g.spare_seq[b - g.n_bid].test((size_t) seq_id) && !(causal_attn && sm[b - g.n_bid] > q);
                        cur_blk_bias[b] = live ? forced : -INFINITY;
                    }

                    if (bias_f16) {
                        ggml_fp32_to_fp16_row(cur_blk_bias, dst_bias_f16 + i*n_blocks, n_blocks);
                    }

                    continue;
                }

                float * cur_bias = dst_bias + i*n_kv;

                for (int64_t j = 0; j < n_kv; ++j) {
                    float v = -INFINITY;

                    if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                        const int64_t idx = g.ranked ? g.rank[j] : cells.pos_get(j);

                        if (!causal_attn) {
                            // every visible block competes on score and the unpooled cells are always selected
                            v = g.blk_of[j] < 0 ? 1e9f : 0.0f;
                        } else if (idx <= q) {
                            // finite, so it can never meet a -inf and produce a nan
                            v = idx >= tail_start ? 1e9f : (g.blk_of[j] < 0 ? -INFINITY : 0.0f);
                        }
                    }

                    cur_bias[j] = v;
                }
            }
        });
    }
}

void llama_memory_hybrid_idx_fork::set_input_qsa_dirty(
        ggml_tensor * dirty_cells,
        ggml_tensor * dirty_pos,
        ggml_tensor * dirty_rows,
        uint32_t ratio) const {
    GGML_ASSERT(ratio > 0);
    GGML_ASSERT(dirty_cells->buffer && ggml_backend_buffer_is_host(dirty_cells->buffer));

    const auto it = qsa_cur.find(ratio);
    GGML_ASSERT(it != qsa_cur.end() && it->second.epoch == qsa_epoch && "qsa: set_input without prepare");

    const qsa_state & st = it->second;

    const int64_t r        = ratio;
    const int64_t n_ns     = dirty_rows->ne[1];
    const int64_t n_dirty  = dirty_rows->ne[0];
    const int64_t n_blocks = st.n_blocks;

    GGML_ASSERT((int64_t) st.grp.size() == n_ns);
    GGML_ASSERT(dirty_cells->ne[0] == r*n_dirty && dirty_cells->ne[1] == n_ns);
    GGML_ASSERT(dirty_pos->ne[0] == 4*n_dirty*n_ns);

    // the row numbers address the whole pool view, one stream after the other
    const int64_t n_pool = (get_mem_idx()->get_size() + r - 1)/r;

    int32_t * dst_cells = (int32_t *) dirty_cells->data;
    int32_t * dst_pos   = (int32_t *) dirty_pos  ->data;
    int32_t * dst_rows  = (int32_t *) dirty_rows ->data;

    auto & pool = qsa_pool[ratio];

    for (int64_t s = 0; s < n_ns; ++s) {
        const qsa_group & g = st.grp[s];

        GGML_ASSERT(g.n_end - g.n_keep <= n_dirty);

        // the list is a fixed size, so the tail repeats the last block: writing a row twice with
        // the value it already has costs a row and changes nothing
        for (int64_t i = 0; i < n_dirty; ++i) {
            const int64_t b = std::min<int64_t>(g.n_keep + i, std::max(g.n_end - 1, 0));

            for (int64_t k = 0; k < r; ++k) {
                dst_cells[s*(r*n_dirty) + i*r + k] = g.blk_cells[b*r + k];
            }

            for (int64_t sec = 0; sec < 4; ++sec) {
                dst_pos[sec*(n_dirty*n_ns) + s*n_dirty + i] = g.blk_pos[sec*n_blocks + b];
            }

            dst_rows[s*n_dirty + i] = (int32_t) (s*n_pool + b);
        }

        // the graph writes these rows in this pass, so the pool is up to date once it runs
        qsa_pool_stream & ps = pool[g.strm];

        ps.n = g.n_bid;

        // the first n_keep blocks are the ones the pool holds already
        const int64_t b0 = std::min<int64_t>(g.n_keep, g.n_bid);

        ps.cells.resize((size_t) r*g.n_bid);
        std::copy(g.blk_cells.begin() + r*b0, g.blk_cells.begin() + r*g.n_bid, ps.cells.begin() + r*b0);
        ps.pos.resize((size_t) 4*g.n_bid);

        for (int64_t b = b0; b < g.n_bid; ++b) {
            for (int64_t sec = 0; sec < 4; ++sec) {
                ps.pos[b*4 + sec] = g.blk_pos[sec*n_blocks + b];
            }
        }
    }
}

//
// llama_memory_hybrid_idx_fork_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_fork_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

llama_memory_hybrid_idx_fork_context::llama_memory_hybrid_idx_fork_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_fork_context::llama_memory_hybrid_idx_fork_context(llama_memory_hybrid_idx_fork * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    is_full = true;
}

llama_memory_hybrid_idx_fork_context::llama_memory_hybrid_idx_fork_context(
        llama_memory_hybrid_idx_fork * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {
    is_update = true;
}

llama_memory_hybrid_idx_fork_context::llama_memory_hybrid_idx_fork_context(
        llama_memory_hybrid_idx_fork * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_fork_ns(sinfos_idx)),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)),
    ubatches_peek(ubatches) {}

bool llama_memory_hybrid_idx_fork_context::next() {
    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_fork_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (mem) {
        // a shift or a stream copy moves cells under the blocks
        if (is_update) {
            mem->qsa_pool_drop();
        }

        // the cells moved, so the grouping qsa_prepare cached no longer describes them
        mem->qsa_step();
    }

    return res;
}

const llama_kv_cache_context * llama_memory_hybrid_idx_fork_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_fork_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

void llama_memory_hybrid_idx_fork_context::set_input_qsa(
        ggml_tensor * cell_blk,
        ggml_tensor * blk_cells,
        ggml_tensor * bias,
        ggml_tensor * rows,
        const llama_ubatch * ubatch,
        uint32_t ratio,
        bool blk_bias,
        bool causal_attn) const {
    GGML_ASSERT(mem != nullptr);
    GGML_ASSERT(get_idx() != nullptr);

    mem->set_input_qsa(cell_blk, blk_cells, bias, rows, ubatch, get_idx()->get_n_kv(), ratio, blk_bias, causal_attn);
}

llama_memory_hybrid_idx_fork::qsa_plan llama_memory_hybrid_idx_fork_context::qsa_prepare(
        const llama_ubatch * ubatch,
        uint32_t ratio,
        bool blk_bias,
        uint32_t max_slices) const {
    GGML_ASSERT(mem != nullptr);
    GGML_ASSERT(get_idx() != nullptr);
    GGML_ASSERT(ratio > 0);

    const uint32_t n_kv = get_idx()->get_n_kv();

    if (is_full) {
        return { (n_kv + ratio - 1)/ratio, false };
    }

    return mem->qsa_prepare(ubatch, n_kv, ratio, blk_bias, get_idx()->get_s0(), get_n_stream(), get_idx()->get_sinfo(), max_slices);
}

void llama_memory_hybrid_idx_fork_context::set_input_qsa_pos(ggml_tensor * cell_pos, ggml_tensor * tok_pos, ggml_tensor * tok_half,
        ggml_tensor * cell_y, ggml_tensor * cell_x, ggml_tensor * tok_y, ggml_tensor * tok_x, const llama_ubatch * ubatch) const {
    GGML_ASSERT(mem != nullptr);

    mem->set_input_qsa_pos(cell_pos, tok_pos, tok_half, cell_y, cell_x, tok_y, tok_x, ubatch, get_attn()->get_n_kv());
}

bool llama_memory_hybrid_idx_fork_context::qsa_pos_multi_ok(const llama_ubatch * ubatch) const {
    GGML_ASSERT(mem != nullptr);

    return mem->qsa_pos_multi_ok(ubatch, get_attn()->get_n_kv());
}

bool llama_memory_hybrid_idx_fork_context::qsa_pos_2d_needed(const llama_ubatch * ubatch) const {
    GGML_ASSERT(mem != nullptr);

    return mem->qsa_pos_2d_needed(ubatch);
}

void llama_memory_hybrid_idx_fork_context::set_input_qsa_dirty(
        ggml_tensor * dirty_cells,
        ggml_tensor * dirty_pos,
        ggml_tensor * dirty_rows,
        uint32_t ratio) const {
    GGML_ASSERT(mem != nullptr);

    mem->set_input_qsa_dirty(dirty_cells, dirty_pos, dirty_rows, ratio);
}

ggml_tensor * llama_memory_hybrid_idx_fork_context::get_pool(ggml_context * ctx, int32_t il) const {
    GGML_ASSERT(mem != nullptr);
    GGML_ASSERT(get_idx() != nullptr);

    ggml_tensor * pool = mem->get_pool(il);

    if (pool == nullptr) {
        return nullptr;
    }

    const int64_t s0 = get_idx()->get_s0();

    return ggml_view_3d(ctx, pool, pool->ne[0], pool->ne[1], get_n_stream(),
            pool->nb[1], pool->nb[2], s0*pool->nb[2]);
}
