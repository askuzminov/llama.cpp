// the fork's members of llama_context: the phase memory (--phase-mem), the ubatch split it sets, the graph cache
// and the delta state of a sequence. llama-context.h declares them in its fork block

#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "fork/llama-fork.h"
#include "fork/llama-memory-hybrid-idx-fork.h"
#include "fork/qwen4exp-fork.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

// phase_mem: device memory that the prompt compute buffers leave free
static const size_t PHASE_MEM_MARGIN = 1024ull*1024*1024;

// LLAMA_MOE_CACHE_KEEP (25.10): -1 (default) the moe-cache gives a prompt phase and the elastic KV only the layers of
// slots they need, and the next generation phase uploads only those layers again; 0 releases all slots, as before;
// N > 0 keeps at most N MiB through a prompt phase. on the 3090 (25.10) a ~3.8K-token turn released 13.5 GiB of slots
// for the 6 GiB of prompt buffers and uploaded them all again after the prompt, ~1 s of its ~5 s
static int64_t moe_cache_keep_mib() {
    static const int64_t keep = llama_fork_env_int("LLAMA_MOE_CACHE_KEEP", -1);
    return keep;
}

// n rounded up to a multiple of the elastic step: a multiple of 256 that LLAMA_KV_ELASTIC_STEP may set to a value that is
// no power of 2 (10000 -> 9984), which GGML_PAD cannot round to
static uint32_t kv_elastic_round_up(uint32_t n, uint32_t step) {
    return (uint32_t) std::min<uint64_t>(((uint64_t) n + step - 1)/step*step, UINT32_MAX/step*step);
}

uint32_t llama_context::n_ubatch_split() const {
    return phase_n_tokens > 0 ? std::min(phase_n_tokens, cparams.n_ubatch) : cparams.n_ubatch;
}

void llama_context::sched_free() {
    synchronize();

    const size_t max_nodes = graph_max_nodes();

    gf_res_prev.clear();
    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    gf_res_prev_active = nullptr;

    // the old scheduler frees its buffers, the new one allocates them only in a reserve. sched_new reuses a compatible
    // scheduler (upstream 3e86ce2c2), which would keep the buffers: drop it first
    sched.reset();
    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    sched_need_reserve = true;
}

uint32_t llama_context::phase_kv_end(uint32_t n_tokens, uint32_t n_pad) const {
    return memory ? std::min(cparams.n_ctx, GGML_PAD(memory->get_n_kv_used() + n_tokens, 256) + n_pad) : 0;
}

int llama_context::phase_size(uint32_t n_ub, uint32_t n_tokens, uint32_t n_pad, std::map<ggml_backend_dev_t, size_t> & sizes) {
    if (!memory) {
        return 0;
    }

    memory->set_n_kv_full(phase_kv_end(n_tokens, n_pad));
    const auto mctx = memory->init_full();
    memory->set_n_kv_full(0);

    std::vector<size_t> s(backend_ptrs.size(), 0);

    // a follower (the MTP head) splits its batches at its own n_ubatch (1024 on the 3090), as n_ubatch_split() and its
    // reserve do: sized at the ubatch of the target, its dense KQ mask of n_kv x n_ub counted 1.4 GiB at 214K x 3584
    // instead of 0.4, and the plan took a smaller ubatch for the target than the memory held (3072 at 214K, 15.10)
    n_ub = std::min(n_ub, cparams.n_ubatch);

    // the scheduler has no buffers, so the query does not change them
    graph_reserve(n_ub, cparams.n_seq_max, std::min(n_ub, cparams.n_outputs_max), mctx.get(), true, s.data());

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        sizes[ggml_backend_get_device(backend_ptrs[i])] += s[i];
    }

    return ggml_backend_sched_get_n_splits(sched.get());
}

void llama_context::kv_elastic_init_fork() {
    kv_elastic_try_fork();

    // the caches the memory built without memory for this (LLAMA_KV_ELASTIC=1, llama_kv_defer_scope_fork) and that did
    // not become elastic get their full buffers now
    if (memory) {
        memory->kv_alloc_deferred_fork();
    }
}

void llama_context::kv_elastic_try_fork() {
    // LLAMA_KV_ELASTIC: -1 (default) where the device maps memory on demand (CUDA with VMM, Vulkan with sparse buffers),
    // with --phase-mem and the moe-cache (the 3090) or with no expert cache at all (the 395, since 27.10); 1 also
    // elsewhere, emulated in ordinary buffers where the device has none (tests, LLAMA_KV_ELASTIC_POISON); 0 off
    const int  mode     = llama_kv_elastic_mode_fork();
    const bool no_cache = llama_kv_elastic_no_cache_fork(model, cparams);
    if (!memory || mode == 0 || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            (mode < 0 && !(cparams.phase_mem && moe_cache_fork) && !no_cache)) {
        return;
    }
    if (!memory->kv_elastic_init_fork(mode > 0)) {
        if (mode > 0) {
            LLAMA_LOG_WARN("%s: kv_elastic: the memory of this model or the device does not take it, off\n", __func__);
        }
        return;
    }

    // LLAMA_KV_ELASTIC_STEP: cells mapped beyond the ones in use (8192 cells = a 2 MiB granule of 256-byte indexer rows)
    {
        const int64_t step = llama_fork_env_int("LLAMA_KV_ELASTIC_STEP", kv_elastic_step);
        kv_elastic_step = std::max<uint32_t>(256, (uint32_t) std::min<int64_t>(std::max<int64_t>(0, step), UINT32_MAX)/256*256);
    }

    kv_elastic = true;

    // a cell search that runs out of capacity of a stream (a restored state, a batch past the plan) grows it, giving up
    // the moe-cache slots if it has to
    memory->kv_set_grow_fork([this](uint32_t strm, uint32_t n_cells) {
        return kv_elastic_set_fork(n_cells + kv_elastic_step, true, (int32_t) strm);
    });

    const uint32_t cap = kv_elastic_capacity_fork(kv_elastic_step);

    // the device has no memory for the first cells: a capacity of 0 reads as the whole cache to the code that does not
    // know the elastic one, which would write into memory never mapped. the context fails as a full allocation did
    if (cap == 0) {
        throw std::runtime_error("kv_elastic: the device has no memory for the first cells of the KV cache");
    }

    LLAMA_LOG_INFO("%s: kv_elastic: %u of %u cells mapped%s, step %u, %.1f MiB per 1024 cells%s\n", __func__, cap, cparams.n_ctx_seq,
            kv_n_stream_fork() > 1 ? format(" in each of %u streams", kv_n_stream_fork()).c_str() : "",
            kv_elastic_step, memory->kv_cell_bytes_fork()*1024/1024.0/1024.0,
            mode > 0 ? " (on request)" : no_cache ? " (by default: no expert cache, LLAMA_KV_ELASTIC=0 for a static one)" : "");
}

// LLAMA_KV_ELASTIC_TEST_MIB (tests): the device memory of the KV capacity and of the moe-cache slots together stops at this
// many MiB, so that a growth past it makes the cache give up layers as on a full device. the emulation of
// LLAMA_KV_ELASTIC=1 maps any capacity, and a host with free memory never gets there. 0 (default): no limit
uint32_t llama_context::kv_n_stream_fork() const {
    return cparams.kv_unified ? 1 : std::max(1u, cparams.n_seq_max);
}

uint32_t llama_context::kv_elastic_capacity_fork(uint32_t n_cells, int32_t strm) {
    static const int64_t test_mib = llama_fork_env_int("LLAMA_KV_ELASTIC_TEST_MIB", 0);
    const size_t cell = memory->kv_cell_bytes_fork();
    if (test_mib > 0 && cell > 0) {
        // all streams: one after the other, each within what the others left
        if (strm < 0 && kv_n_stream_fork() > 1) {
            uint32_t res = 0;
            for (uint32_t s = 0; s < kv_n_stream_fork(); ++s) {
                const uint32_t cap = kv_elastic_capacity_fork(n_cells, (int32_t) s);
                res = s == 0 ? cap : std::min(res, cap);
            }
            return res;
        }
        // the cells all streams may map together, the ones this stream maps now among them
        const size_t   held   = moe_cache_fork && moe_cache_fork->ready() ? moe_cache_fork->size_slots() : 0;
        const size_t   limit  = (size_t) test_mib*1024*1024;
        const size_t   fit    = limit > held ? (limit - held)/cell : 0;
        const size_t   mapped = memory->kv_mapped_cells_fork();
        const uint32_t cur    = memory->kv_capacity_fork(strm);
        const size_t   room   = fit > mapped ? (fit - mapped)/kv_elastic_step*kv_elastic_step : 0;
        n_cells = std::min<size_t>(n_cells, std::max<size_t>(cur, std::min<size_t>(cur + room, UINT32_MAX)));
    }
    return memory->kv_set_capacity_fork(n_cells, strm);
}

bool llama_context::kv_elastic_set_fork(uint32_t n_cells, bool release, int32_t strm) {
    if (!kv_elastic) {
        return false;
    }

    // the cells of one stream (all of them with one)
    const uint32_t full  = cparams.n_ctx_seq;
    const uint32_t old   = memory->kv_capacity_fork(strm);
    const uint32_t want  = kv_elastic_round_up(n_cells, kv_elastic_step);
    const int64_t  t0_us = ggml_time_us();

    uint32_t cap = kv_elastic_capacity_fork(want, strm);

    // the moe-cache holds the memory: it gives up layers of slots until the cells fit (all of them with
    // LLAMA_MOE_CACHE_KEEP=0), the next generation phase gives those layers slots from what is left
    if (cap < std::min(want, full) && release && moe_cache_fork && moe_cache_fork->ready()) {
        if (moe_cache_keep_mib() == 0) {
            moe_cache_fork->release();
            cap = kv_elastic_capacity_fork(want, strm);
        }
        while (cap < std::min(want, full) && moe_cache_fork->ready()) {
            // whole layers, at least one per try: the mapping rounds every tensor of the cache up to its granule
            moe_cache_fork->release_bytes(std::max<size_t>(1, (size_t) (std::min(want, full) - cap)*memory->kv_cell_bytes_fork()));
            cap = kv_elastic_capacity_fork(want, strm);
        }
        phase_cache = false;
        gf_res_prev_reset();
        gf_res_prev_active = nullptr;
    }

    // several streams: a stream that cannot grow takes the memory the others map past their cells in use (the capacity
    // only grows without --phase-mem, so a slot that once held a long conversation keeps its memory until then); each
    // of them takes a step again on its next cell search
    if (cap < std::min(want, full) && strm >= 0 && kv_n_stream_fork() > 1) {
        const size_t before = memory->kv_mapped_cells_fork();
        for (uint32_t s = 0; s < kv_n_stream_fork(); ++s) {
            if ((int32_t) s != strm) {
                memory->kv_set_capacity_fork(0, (int32_t) s);
            }
        }
        if (memory->kv_mapped_cells_fork() < before) {
            LLAMA_LOG_INFO("%s: kv_elastic: stream %d needs %u cells, the other streams give back %zu cells\n", __func__,
                    strm, want, before - memory->kv_mapped_cells_fork());
            cap = kv_elastic_capacity_fork(want, strm);
        }
    }

    // the time: the memory a growth maps (allocations, sparse binds) or a release unmaps (14.11: the price of giving
    // back the cells of a conversation that comes back)
    if (cap != old) {
        const double ms = 1e-3*(ggml_time_us() - t0_us);
        if (kv_n_stream_fork() > 1) {
            LLAMA_LOG_INFO("%s: kv_elastic: %s %u -> %u cells (%u in use, %zu cells mapped in all) in %.1f ms\n", __func__,
                    strm >= 0 ? format("stream %d", strm).c_str() : "every stream", old, cap,
                    memory->get_n_kv_used(), memory->kv_mapped_cells_fork(), ms);
        } else {
            LLAMA_LOG_INFO("%s: kv_elastic: %u -> %u cells (%u in use) in %.1f ms\n", __func__, old, cap, memory->get_n_kv_used(), ms);
        }
    }

    return cap >= std::min(n_cells, full);
}

// the elastic KV of a context without --phase-mem (the 395, 14.11, user): its capacity only grew, so a slot that once
// held a long conversation kept that memory, and when a desktop took device memory back the server held more of the heap
// than the others left (Windows moved part of it to the shared memory, the system swapped). a stream gives back the cells
// past the cells in use (the most of any stream: the streams of a ubatch read the same n_kv cells, which a device that
// does not read unmapped memory as zeros maps in each of them), the cells of the batch and a step:
// - all: an idle server (llama_kv_elastic_trim_fork). the user: memory goes back while idle, not under load - before a
//   batch the 395 took 156 / 349 / 684 ms to give back 1.5 / 3.5 / 6.5 GB after a conversation of 70K / 135K / 248K
//   cells, which the next request waited for (profile-20261114-135627), and mapping them again for the conversation
//   coming back 241 / 493 ms
// - else only while the device memory is in the reserve kept for the other processes (the backend: past its limit less
//   GGML_VK_DEVICE_RESERVE_MIB, ggml_backend_buffer_heap_over_fork; asked at most once a second): before a batch, and each
//   second of an idle server
size_t llama_context::kv_elastic_trim_fork(uint32_t n_tokens, bool all) {
    if (!kv_elastic || cparams.phase_mem) {
        return 0;
    }
    size_t over = 0;
    if (!all) {
        const int64_t t_us = ggml_time_us();
        if (t_us - kv_elastic_t_over_us < 1000000) {
            return 0;
        }
        kv_elastic_t_over_us = t_us;
        over = memory->kv_heap_over_fork();
        if (over == 0) {
            return 0;
        }
    }

    const uint32_t want   = kv_elastic_round_up(memory->get_n_kv_used() + n_tokens + kv_elastic_step, kv_elastic_step);
    const size_t   before = memory->kv_mapped_cells_fork();
    const int64_t  t0_us  = ggml_time_us();
    for (uint32_t s = 0; s < kv_n_stream_fork(); ++s) {
        if (memory->kv_capacity_fork((int32_t) s) > want) {
            memory->kv_set_capacity_fork(want, (int32_t) s);
        }
    }

    const size_t after = memory->kv_mapped_cells_fork();
    if (after >= before) {
        return 0;
    }
    const size_t bytes = (before - after)*memory->kv_cell_bytes_fork();
    const double ms    = 1e-3*(ggml_time_us() - t0_us);
    if (over > 0) {
        LLAMA_LOG_WARN("%s: kv_elastic: the device memory is %.0f MiB into the reserve kept for other processes: "
                "%zu -> %zu cells mapped, %.0f MiB given back (%u in use) in %.1f ms\n", __func__, over/1024.0/1024.0, before,
                after, bytes/1024.0/1024.0, memory->get_n_kv_used(), ms);
    } else {
        LLAMA_LOG_INFO("%s: kv_elastic: idle, %zu -> %zu cells mapped, %.0f MiB given back (%u in use) in %.1f ms\n", __func__,
                before, after, bytes/1024.0/1024.0, memory->get_n_kv_used(), ms);
    }
    return bytes;
}

bool llama_context::sched_upload_experts_fork(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    GGML_UNUSED(graph);
    auto * lctx = static_cast<llama_context *>(user_data);
    return lctx->moe_cache_fork && lctx->moe_cache_fork->upload_weight(backend, src, dst);
}

void llama_context::phase_update(uint32_t n_tokens) {
    // a non-causal batch must be one ubatch, it uses the static layout
    if (!cparams.causal_attn) {
        if (phase != LLAMA_PHASE_NONE) {
            if (moe_cache_fork) {
                moe_cache_fork->release();
            }
            phase_cache        = false;
            phase              = LLAMA_PHASE_NONE;
            phase_n_tokens     = 0;
            phase_n_kv         = 0;
            sched_need_reserve = true;
        }
        return;
    }

    // a short prompt runs in the generation layout, in ubatches of its workspace: the moe-cache stays, and the host
    // experts are not streamed to the device for a few tokens. on the 3090 (06.10) an 82-token prompt took 1.6 s so
    // (about 0.53 s per 31-token ubatch) against 2.7 s in the prompt layout and 0.73 s to fill the moe-cache again
    // after it; the prompt layout costs about 2.5 s + 1.8 ms per token, so the two meet near 200 tokens.
    // LLAMA_PHASE_SMALL_PROMPT sets the limit, 0 turns it off
    static const uint32_t n_small = [] {
        return (uint32_t) std::max<int64_t>(0, llama_fork_env_int("LLAMA_PHASE_SMALL_PROMPT", 192));
    }();
    const bool small = n_tokens > phase_n_gen && n_tokens <= n_small;
    const bool gen   = n_tokens <= phase_n_gen || small;

    if (gen && (phase != LLAMA_PHASE_GEN || (!small && n_tokens > phase_n_reserve))) {
        if (!small && n_tokens > phase_n_reserve) {
            phase_n_reserve = n_tokens;
        }
        // a larger generation reserve takes the memory of the slots; after a prompt phase the slots it left stay, its
        // buffers go before the generation ones are reserved
        if (moe_cache_fork && (phase == LLAMA_PHASE_GEN || moe_cache_keep_mib() == 0)) {
            moe_cache_fork->release();
        }
        phase_cache = false;
        phase_gen();
    }

    if (!gen && (phase != LLAMA_PHASE_PROMPT || phase_kv_end(n_tokens) > phase_n_kv)) {
        phase_prompt(n_tokens);
    }

    // elastic KV: the cells of this batch within the capacity before the slot search, and before a generation phase
    // gives the free memory to the moe-cache
    if (kv_elastic && memory->get_n_kv_used() + n_tokens > memory->kv_capacity_fork(-1)) {
        kv_elastic_set_fork(memory->get_n_kv_used() + n_tokens + kv_elastic_step, true);
    }

    // elastic KV: a capacity far over the cells in use within a generation phase (a cleared conversation, a short prompt
    // after it) goes back to the device, and the moe-cache takes its slots again below
    if (kv_elastic && gen) {
        const uint32_t want = memory->get_n_kv_used() + n_tokens + kv_elastic_step;
        if (memory->kv_capacity_fork(-1) > kv_elastic_round_up(want, kv_elastic_step) + std::max(2*kv_elastic_step, cparams.n_ctx/8)) {
            if (moe_cache_fork && moe_cache_fork->ready()) {
                moe_cache_fork->release();
                gf_res_prev_reset();
                gf_res_prev_active = nullptr;
            }
            phase_cache = false;
            kv_elastic_set_fork(want, false);
        }
    }

    // as in the static layout: the warmup of common and the first batch of a prompt start at position 0, the draft contexts
    // are created after the warmup
    if (gen && moe_cache_fork && !phase_cache && balloc->get_batch().pos[0] > 0) {
        phase_cache = true;

        if (!moe_cache_fork->is_init()) {
            moe_cache_fork->init(sched.get());
        }
        moe_cache_fork->alloc();

        if (moe_stats && moe_cache_fork->ready()) {
            moe_stats->set_cache(moe_cache_fork->get_n_slots(), moe_cache_fork->get_max_ins(), moe_cache_fork->uses_frequency_admission());
        }

        // the graphs keep the tensors of the old slots
        gf_res_prev_reset();
        gf_res_prev_active = nullptr;
    }
}

void llama_context::phase_gen() {
    const int64_t t_start_us = ggml_time_us();

    // elastic KV: the cells in use and a step; more than two steps over that go back to the device for the moe-cache
    if (kv_elastic) {
        const uint32_t want = memory->get_n_kv_used() + kv_elastic_step;
        const uint32_t cap  = memory->kv_capacity_fork(-1);
        if (cap < want || cap > kv_elastic_round_up(want, kv_elastic_step) + 2*kv_elastic_step) {
            kv_elastic_set_fork(want, false);
        }
    }

    // the followers first, so that the moe-cache gets all the memory that is left. sched_free() before each reserve:
    // sched_reserve() keeps a compatible scheduler (upstream 3e86ce2c2) and its buffers only grow, so the generation
    // phase kept the buffers of the prompt phase (12.11, the 3090: 7856 instead of 14614 MiB free for the moe-cache
    // after a 25K prompt, 46 instead of 93 slots per layer)
    for (auto * f : phase_followers) {
        f->phase_n_reserve = std::max(f->phase_n_reserve, std::min(phase_n_reserve, f->phase_n_gen));
        f->phase           = LLAMA_PHASE_GEN;
        f->phase_n_tokens  = f->phase_n_reserve;
        f->phase_n_kv      = 0;
        f->sched_free();
        f->sched_reserve();
    }

    phase          = LLAMA_PHASE_GEN;
    phase_n_tokens = phase_n_reserve;
    phase_n_kv     = 0;
    sched_free();
    sched_reserve();

    size_t size_f = 0;
    for (auto * f : phase_followers) {
        size_f += f->phase_compute_size();
    }

    // test-moe-cache-fork reads the compute sizes of this line and of the prompt line
    LLAMA_LOG_INFO("%s: phase_mem: generation, ubatch %u, compute %.1f + %.1f MiB (drafts), %.2f s\n", __func__, phase_n_tokens,
            phase_compute_size()/1024.0/1024.0, size_f/1024.0/1024.0, 1e-6*(ggml_time_us() - t_start_us));
}

size_t llama_context::phase_compute_size() const {
    size_t res = 0;
    for (auto * b : backend_ptrs) {
        const auto type = ggml_backend_dev_type(ggml_backend_get_device(b));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            res += ggml_backend_sched_get_buffer_size(sched.get(), b);
        }
    }
    return res;
}

void llama_context::phase_prompt(uint32_t n_tokens) {
    const int64_t t_start_us = ggml_time_us();

    // the moe-cache keeps the slots that the buffers of the plan leave room for, see moe_cache_keep_mib()
    const bool keep = moe_cache_fork && moe_cache_keep_mib() != 0;
    if (moe_cache_fork && !keep) {
        moe_cache_fork->release();
    }
    phase_cache = false;

    // the size queries need schedulers without buffers, and the free memory must not count the old buffers
    for (auto * f : phase_followers) {
        f->sched_free();
    }
    sched_free();

    // elastic KV: the cells of the prompt and a step mapped before the free memory is measured for the plan (the
    // moe-cache gives up layers for them if it has to)
    if (kv_elastic) {
        kv_elastic_set_fork(memory->get_n_kv_used() + n_tokens + kv_elastic_step, keep);
    }

    const int64_t t_free_us = ggml_time_us();

    // the slots count as free memory of their device for the plan, the cache gives up what the buffers take below
    ggml_backend_dev_t dev_cache  = keep && moe_cache_fork->ready() ? moe_cache_fork->get_dev() : nullptr;
    const size_t       size_cache = dev_cache ? moe_cache_fork->size_slots() : 0;
    size_t             size_kept  = 0;
    size_t             free_cache = 0; // free memory of the device of the cache, without its slots

    // free memory of each device that runs the graphs
    std::map<ggml_backend_dev_t, size_t> budget;
    size_t free_all = 0;

    auto add_devs = [&](const llama_context * c) {
        for (auto * b : c->backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(b);
            const auto type = ggml_backend_dev_type(dev);
            if ((type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) || budget.count(dev) > 0) {
                continue;
            }
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            if (dev == dev_cache) {
                free_cache = free;
                free      += size_cache;
            }
            if (total > 0) {
                budget[dev] = free > PHASE_MEM_MARGIN ? free - PHASE_MEM_MARGIN : 0;
                free_all += free;
            }
        }
    };
    add_devs(this);
    for (auto * f : phase_followers) {
        add_devs(f);
    }

    const uint32_t n_step = 256;
    const uint32_t n_max  = std::min(cparams.n_ctx, cparams.n_ubatch);

    // KV headroom of the plan: the next batches of a long prompt fit it and keep the buffers, without a new plan per
    // batch (on the 3090, 09.10: 0.19 s at 25K cells to 0.48 s at 120K per 4096-token batch, about 10 s of a 118K
    // prompt). taken only when it leaves the ubatch as large. LLAMA_PHASE_KV_STEP=<cells>, 0 (default): no headroom
    static const uint32_t kv_step = [] {
        return (uint32_t) std::max<int64_t>(0, llama_fork_env_int("LLAMA_PHASE_KV_STEP", 0));
    }();
    uint32_t n_pad = kv_step;

    int n_query = 0;

    int64_t e_last = 0; // bytes over the budget on the worst device
    int     s_last = 0; // graph splits

    std::map<ggml_backend_dev_t, size_t> sizes_last; // of the last query

    const char * func = __func__;

    auto query = [&](uint32_t n_ub) {
        std::map<ggml_backend_dev_t, size_t> sizes;
        s_last = phase_size(n_ub, n_tokens, n_pad, sizes);
        for (auto * f : phase_followers) {
            s_last += f->phase_size(n_ub, n_tokens, n_pad, sizes);
        }
        e_last = std::numeric_limits<int64_t>::min();
        for (const auto & [dev, b] : budget) {
            e_last = std::max(e_last, (int64_t) sizes[dev] - (int64_t) b);
        }
        sizes_last = sizes;
        n_query++;
        LLAMA_LOG_DEBUG("%s: phase_mem: ubatch %u, %.0f MiB over the free memory, %d graph splits\n", func, n_ub, e_last/1024.0/1024.0, s_last);
    };

    // a device can reject an op with a large tensor (Vulkan buffer limits), then the op runs on the CPU in an extra split
    int s_max = std::numeric_limits<int>::max();
    if (n_max > n_step) {
        query(n_step);
        s_max = s_last;
    }

    auto fits = [&](uint32_t n_ub) {
        query(n_ub);
        return e_last <= 0 && s_last <= s_max;
    };

    uint32_t n_lo = n_max;
    bool     ok   = fits(n_max);

    if (!ok && n_pad > 0) {
        n_pad = 0;
        ok    = fits(n_max);
    }

    if (!ok && n_max > n_step) {
        uint32_t n_hi = n_max;

        // halve until a size fits
        while (!ok && n_lo > n_step) {
            n_hi = n_lo;
            n_lo = std::max(n_step, n_lo/2/n_step*n_step);
            ok   = fits(n_lo);
        }

        // then bisect between the size that fits and the size that does not
        while (ok && n_hi - n_lo > n_step) {
            const uint32_t n = (n_lo + n_hi)/2/n_step*n_step;
            if (n <= n_lo) {
                break;
            }
            if (fits(n)) {
                n_lo = n;
            } else {
                n_hi = n;
            }
        }
    }

    if (!ok) {
        LLAMA_LOG_WARN("%s: phase_mem: a %u-token ubatch does not fit: %.0f MiB over the free memory, %d graph splits of %d\n",
                __func__, n_lo, e_last/1024.0/1024.0, s_last, s_max);
    }

    // the moe-cache gives up the layers of slots that the buffers of the plan take, and what LLAMA_MOE_CACHE_KEEP=N caps
    if (dev_cache) {
        query(n_lo);
        int64_t need = (int64_t) sizes_last[dev_cache] + (int64_t) PHASE_MEM_MARGIN - (int64_t) free_cache;
        if (moe_cache_keep_mib() > 0) {
            need = std::max(need, (int64_t) size_cache - moe_cache_keep_mib()*1024*1024);
        }
        moe_cache_fork->release_bytes(need > 0 ? (size_t) need : 0);
        size_kept = moe_cache_fork->ready() ? moe_cache_fork->size_slots() : 0;
    }

    const int64_t t_query_us = ggml_time_us();

    // the allocation can fail although the sizes fit, e.g. when a driver refuses a large buffer
    while (true) {
        try {
            for (auto * f : phase_followers) {
                f->phase          = LLAMA_PHASE_PROMPT;
                f->phase_n_tokens = n_lo;
                f->phase_n_kv     = f->phase_kv_end(n_tokens, n_pad);
                f->sched_reserve();
            }

            phase          = LLAMA_PHASE_PROMPT;
            phase_n_tokens = n_lo;
            phase_n_kv     = phase_kv_end(n_tokens, n_pad);
            sched_reserve();
            break;
        } catch (const std::exception & err) {
            // the slots that the cache kept go first, then the ubatch gets smaller
            if (moe_cache_fork && moe_cache_fork->ready()) {
                LLAMA_LOG_WARN("%s: phase_mem: %s at ubatch %u, the moe-cache gives up its slots\n", __func__, err.what(), n_lo);
                moe_cache_fork->release();
                size_kept = 0;
            } else {
                if (n_lo <= n_step) {
                    throw;
                }
                LLAMA_LOG_WARN("%s: phase_mem: %s at ubatch %u, trying a smaller one\n", __func__, err.what(), n_lo);
                n_lo = std::max(n_step, n_lo/2/n_step*n_step);
            }
            for (auto * f : phase_followers) {
                f->sched_free();
            }
            sched_free();
        }
    }

    size_t size_f = 0;
    for (auto * f : phase_followers) {
        size_f += f->phase_compute_size();
    }

    const int64_t t_end_us = ggml_time_us();

    char kept[96] = "";
    if (dev_cache) {
        snprintf(kept, sizeof(kept), " (moe-cache kept %.0f of %.0f MiB)", size_kept/1024.0/1024.0, size_cache/1024.0/1024.0);
    }

    LLAMA_LOG_INFO("%s: phase_mem: prompt, batch %u tokens, KV cells %u, ubatch %u of %u, compute %.1f + %.1f MiB (drafts), %.0f MiB were free%s, %d queries, %.2f s (free %.2f, queries %.2f, reserve %.2f)\n",
            __func__, n_tokens, phase_n_kv, n_lo, n_max, phase_compute_size()/1024.0/1024.0, size_f/1024.0/1024.0, free_all/1024.0/1024.0,
            kept, n_query, 1e-6*(t_end_us - t_start_us), 1e-6*(t_free_us - t_start_us), 1e-6*(t_query_us - t_free_us), 1e-6*(t_end_us - t_query_us));
}

llm_graph_result * llama_context::get_gf_res_reuse(const llm_graph_params & gparams) {
    if (graph_reuse_disable) {
        return nullptr;
    }

    for (size_t i = 0; i < gf_res_prev.size(); ++i) {
        auto & entry = gf_res_prev[i];
        auto * res   = entry.res.get();

        const bool active = res == gf_res_prev_active;
        if (!active && !entry.snapshot) {
            continue;
        }
        if (!res->can_reuse(gparams)) {
            continue;
        }
        if (!active) {
            if (!ggml_backend_sched_snapshot_restore(sched.get(), entry.snapshot.get())) {
                // the compute buffers were reallocated, the tensors of the graph are not valid
                entry.snapshot.reset();
                res->reset();
                continue;
            }
            gf_res_prev_active = res;
        }

        std::rotate(gf_res_prev.begin(), gf_res_prev.begin() + i, gf_res_prev.begin() + i + 1);

        return res;
    }

    return nullptr;
}

void llama_context::gf_res_prev_reset() {
    for (auto & entry : gf_res_prev) {
        entry.snapshot.reset();
        entry.res->reset();
    }
}

size_t llama_context::state_seq_get_delta(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos base_pos) {
    if (memory) {
        return memory->state_write_delta(io, seq_id, flags, base_pos);
    }

    // no memory, no delta: 0 makes the caller take a full checkpoint
    return 0;
}

int32_t llama_context::state_seq_apply_delta(
        const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos base_pos) {
    // Create a temporary io_read wrapper for the delta data
    struct memory_buffer_io : llama_io_read_i {
        const uint8_t * data;
        size_t pos = 0;
        size_t len;

        memory_buffer_io(const uint8_t * src, size_t size) : data(src), len(size) {}

        void read(void * dst, size_t n) override {
            if (n > len - pos) {
                throw std::runtime_error("buffer overflow in memory_buffer_io::read");
            }
            memcpy(dst, data + pos, n);
            pos += n;
        }

        void read_tensor(ggml_tensor * tensor, size_t offset, size_t size_read) override {
            if (size_read > len - pos) {
                throw std::runtime_error("buffer overflow in memory_buffer_io::read_tensor");
            }
            ggml_backend_tensor_set(tensor, data + pos, offset, size_read);
            pos += size_read;
        }

        size_t n_bytes() override {
            return pos;
        }
    };

    memory_buffer_io io(src, size);

    if (memory) {
        bool success = memory->state_read_delta(io, seq_id, flags, base_pos);
        return success && io.n_bytes() == size ? 0 : -1;
    }

    return -1;
}

uint32_t llama_mtp_window_kv(const llama_context * ctx, uint32_t * n_window) {
    // the cache llama_model::create_memory made for the dense MTP head: a plain KV cache, an SWA one of the window when
    // mtp_window_kv gave it the window only. read from the cache, not from the rule again: the signature of the prompt
    // cache has to describe the cache the states come from
    const auto & cparams = ctx->get_cparams();
    const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
    const uint32_t n_swa = kv != nullptr && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        dynamic_cast<const llama_model_qwen4exp_fork *>(&ctx->get_model()) != nullptr ? kv->get_n_swa_fork() : 0;
    if (n_window) {
        *n_window = n_swa;
    }
    return n_swa > 0 ? kv->get_size() : 0;
}

size_t llama_kv_elastic_trim_fork(llama_context * ctx, bool all) {
    return ctx ? ctx->kv_elastic_trim_fork(0, all) : 0;
}

// the state of the cache of one context, for the line that says there was nobody to ask
static const char * cache_state_fork(const llama_moe_cache_fork * cache, ggml_backend_dev_t dev) {
    if (!cache) {
        return "without a cache";
    }
    if (!cache->ready()) {
        return "with no slot yet";
    }
    return cache->get_dev() != dev ? "of another device" : "ready";
}

// gives the device `chunk` more bytes by taking whole layers of slots away from the moe-cache: those layers compute all
// of their experts on the host from now on, so the graphs that read the slots are of no use and go with them, and the
// next phase allocates and uploads what fits again (phase_update, phase_cache). returns what was given, 0 if the cache
// has nothing left to give
size_t llama_context::moe_cache_room_fork(ggml_backend_dev_t dev, size_t chunk, const char * to_who) {
    // a draft context holds no cache of its own, and on its device the experts of the target are what fills the memory:
    // the target is the one that has to give the room (llama_get_ctx_other). dev == nullptr asks whichever cache the
    // pair has: the caller that failed to give a graph its buffers does not know the device of them
    llama_context * owner = this;
    if (!owner->moe_cache_fork || !owner->moe_cache_fork->ready() ||
            (dev != nullptr && owner->moe_cache_fork->get_dev() != dev)) {
        llama_context * other = cparams.ctx_other;
        if (other == nullptr || !other->moe_cache_fork || !other->moe_cache_fork->ready() ||
                (dev != nullptr && other->moe_cache_fork->get_dev() != dev)) {
            LLAMA_LOG_WARN("%s: no expert cache to ask for room for %s (this %s, its pair %s)\n", __func__, to_who,
                    cache_state_fork(moe_cache_fork.get(), dev),
                    other ? cache_state_fork(other->moe_cache_fork.get(), dev) : "none");
            return 0;
        }
        owner = other;
    }

    dev = owner->moe_cache_fork->get_dev();

    const int64_t t_start_us = ggml_time_us();
    owner->synchronize();

    size_t free_before = 0;
    size_t total       = 0;
    ggml_backend_dev_memory(dev, &free_before, &total);

    const size_t freed = owner->moe_cache_fork->release_bytes(chunk);
    if (freed == 0) {
        LLAMA_LOG_WARN("%s: the expert cache has no slots left to give to %s\n", __func__, to_who);
        return 0;
    }

    owner->gf_res_prev_reset();
    owner->gf_res_prev_active = nullptr;
    owner->phase_cache        = false;

    size_t free = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    // the bytes of a released slot can stay in the allocator of the backend instead of reaching the driver, and the next
    // allocation is then measured against the old free memory: the caller fails right after this line
    LLAMA_LOG_WARN("%s: the moe-cache gave %.0f MiB of %s to %s%s (%.0f MiB free of %.0f MiB%s) in %.1f ms\n",
            __func__, freed/1048576.0, ggml_backend_dev_name(dev), to_who,
            owner == this ? "" : " of the paired context", free/1048576.0, total/1048576.0,
            free + freed/2 > free_before ? "" : ", the device did not get them back",
            1e-3*(ggml_time_us() - t_start_us));
    return freed;
}

// 14.11: the multimodal projector on demand (--mmproj-on-demand) asks for the device memory of an encode right before it
// is allocated, and the moe-cache holds all that a generation phase left free (phase_gen)
bool llama_context::device_make_room_fork(ggml_backend_dev_t dev, size_t bytes) {
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    if (free >= bytes) {
        return true;
    }
    if (!cparams.phase_mem) {
        return false;
    }
    return moe_cache_room_fork(dev, bytes - free, "another user of it") >= bytes - free;
}

bool llama_device_make_room_fork(llama_context * ctx, ggml_backend_dev_t dev, size_t bytes) {
    return ctx != nullptr && dev != nullptr && ctx->device_make_room_fork(dev, bytes);
}

// the buffers of a graph did not fit the device. the step is still ahead of it (the buffers are gathered before the
// first op runs), so nothing of the memory needs repairing: the moe-cache gives up layers of its slots and the graph is
// built again, with those layers computing their experts on the host.
// LLAMA_MOE_CACHE_RETRY (2): tries for one graph, 0 turns this off and leaves the failure as it was
// LLAMA_MOE_CACHE_ROOM_MIB (256): what one try asks the cache for
ggml_cgraph * llama_context::graph_room_fork(llm_graph_params & gparams, llm_graph_result * & res) {
    static const int64_t retry    = llama_fork_env_int("LLAMA_MOE_CACHE_RETRY", 2);
    static const int64_t room_mib = llama_fork_env_int("LLAMA_MOE_CACHE_ROOM_MIB", 256);

    if (retry <= 0 || room_mib <= 0) {
        return nullptr;
    }

    for (int64_t i = 0; i < retry; ++i) {
        if (moe_cache_room_fork(nullptr, (size_t) room_mib*1024*1024, "the buffers of a graph") == 0) {
            return nullptr;
        }

        res = get_gf_res_prev();
        gparams.res = res;

        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        ggml_cgraph * gf = model.build_graph(gparams);

        if (gf && ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_WARN("%s: the graph of %d nodes found its buffers after the moe-cache gave slots\n",
                    __func__, ggml_graph_n_nodes(gf));
            return gf;
        }
    }

    return nullptr;
}

size_t llama_kv_elastic_over_fork(llama_context * ctx, size_t * demoted) {
    static const int64_t test_mib = llama_fork_env_int("LLAMA_KV_TEST_DEMOTED_MIB", 0);
    size_t d = 0;
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    const size_t over = mem ? mem->kv_heap_over_fork(&d) : 0;
    if (demoted) {
        *demoted = test_mib > 0 ? (size_t) test_mib*1024*1024 : d;
    }
    return over;
}

bool llama_split_equal(const llama_context * ctx) {
    // the caches of attention alone try split_simple first when they keep one stream (init_batch); all other memories,
    // also ones not listed here, split a batch of several sequences equally
    const llama_memory_i * mem = ctx->get_memory();
    const bool attn_only =
        dynamic_cast<const llama_kv_cache          *>(mem) != nullptr ||
        dynamic_cast<const llama_kv_cache_iswa     *>(mem) != nullptr ||
        dynamic_cast<const llama_kv_cache_dsa      *>(mem) != nullptr ||
        dynamic_cast<const llama_kv_cache_dsa_iswa *>(mem) != nullptr ||
        dynamic_cast<const llama_kv_cache_msa      *>(mem) != nullptr;
    return !(attn_only && ctx->get_cparams().kv_unified);
}

// a ubatch of tokens of one sequence at consecutive positions, for the fork's reads ahead (the PLE rows need the tokens,
// their positions and their sequence)
static llama_ubatch llama_fork_tokens_ubatch(const llama_token * tokens, uint32_t n, llama_pos pos0, llama_seq_id seq_id) {
    auto data = std::make_shared<llama_ubatch::data_t>();
    data->token.assign(tokens, tokens + n);
    data->pos.resize(n);
    data->n_seq_id.assign(n, 1);
    data->seq_id_data.assign(n, seq_id);
    data->seq_id.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        data->pos[i]    = pos0 + (llama_pos) i;
        data->seq_id[i] = &data->seq_id_data[i];
    }
    data->seq_id_unq.assign(1, seq_id);

    llama_ubatch ub = {};
    ub.b_equal_seqs = 1;
    ub.n_tokens     = n;
    ub.n_seq_tokens = n;
    ub.n_seqs       = 1;
    ub.n_seqs_unq   = 1;
    ub.n_pos        = 1;
    ub.token        = data->token.data();
    ub.pos          = data->pos.data();
    ub.n_seq_id     = data->n_seq_id.data();
    ub.seq_id       = data->seq_id.data();
    ub.seq_id_unq   = data->seq_id_unq.data();
    ub.data         = data;
    return ub;
}

void llama_context::set_next_tokens(const llama_token * tokens, int32_t n_tokens, llama_pos pos0, llama_seq_id seq_id) {
    next_tokens.assign(tokens, tokens + std::max(0, n_tokens));
    next_pos0  = pos0;
    next_seq   = seq_id;
    next_calls = 0;
}

void llama_context::prefetch_tokens(const llama_token * tokens, int32_t n_tokens, int32_t n_new, llama_pos pos0, llama_seq_id seq_id) {
    if (n_tokens <= 0 || n_new <= 0 || !memory) {
        return;
    }
    const llama_ubatch ub = llama_fork_tokens_ubatch(tokens, (uint32_t) n_tokens, pos0, seq_id);
    llama_fork_prefetch_tokens(model, memory.get(), ub, n_new);
}

void llama_context::fork_before_compute(llama_memory_context_i * mctx) {
    const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_fork_context *>(mctx);
    if (hyb == nullptr) {
        next_tokens.clear();
        llama_fork_before_compute(model, mctx, nullptr);
        return;
    }
    // the tokens of set_next_tokens hold for the decode call right after it: a second call drops them
    if (!next_tokens.empty() && hyb->is_first() && ++next_calls > 1) {
        next_tokens.clear();
    }
    if (next_tokens.empty() || hyb->peek_next() != nullptr) {
        llama_fork_before_compute(model, mctx, nullptr);
        return;
    }
    // the last ubatch of this call: the next call starts with a ubatch of up to the split size of these tokens
    const uint32_t n = std::min<uint32_t>((uint32_t) next_tokens.size(), n_ubatch_split());
    const llama_ubatch hint = llama_fork_tokens_ubatch(next_tokens.data(), n, next_pos0, next_seq);
    llama_fork_before_compute(model, mctx, &hint);
    next_tokens.clear();
}

void llama_context::fork_prefetch_first() {
    if (!memory) {
        return;
    }
    // a prompt, tokens of one sequence at consecutive positions; the rows of a decode step of a few tokens come in well
    // under a millisecond, less than the thread of a read ahead costs
    const llama_batch & batch = balloc->get_batch();
    if (batch.token == nullptr || batch.embd != nullptr || batch.n_tokens < 32 || batch.n_seq_id[0] != 1) {
        return;
    }
    const llama_seq_id seq = batch.seq_id[0][0];
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != seq || batch.pos[i] != batch.pos[0] + i) {
            return;
        }
    }
    // the phase step after this picks the ubatch: the tokens of the largest one, the first takes its share of the rows
    const uint32_t n = std::min<uint32_t>((uint32_t) batch.n_tokens, cparams.n_ubatch);
    llama_fork_prefetch_first(model, memory.get(), llama_fork_tokens_ubatch(batch.token, n, batch.pos[0], seq));
}

llm_graph_result * llama_context::process_ubatch_fork(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    try {
        return process_ubatch(ubatch, gtype, mctx, ret);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: the graph of a ubatch of %u tokens failed: %s\n", __func__, ubatch.n_tokens, err.what());
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
}

int llama_context::debug_ubatch_fail_fork(const llama_ubatch & ubatch) {
    if (debug_ubatch_fail == 0 || (int32_t) ubatch.n_seqs_unq < debug_ubatch_fail_seqs) {
        return 0;
    }
    const int kind = debug_ubatch_fail > 0 ? 1 : -1;
    debug_ubatch_fail -= kind;
    if (debug_ubatch_fail != 0) {
        return 0;
    }
    return kind > 0 && debug_ubatch_fail_inputs ? 2 : kind;
}

// LLAMA_DEBUG_GRAPH_ROOM (tests): the next N graphs of this context are refused their buffers, the way a device without
// room leaves them, so that the layers the expert cache gives up are tested and not hoped for. Armed only while the
// pair holds slots: a graph of the first prompt is refused before any expert is cached, and the giving has nothing to
// take there, so refusing it would test the absence of a cache instead of the branch
int llama_context::debug_graph_room_fork() {
    if (debug_graph_room <= 0) {
        return 0;
    }
    const llama_moe_cache_fork * cache = moe_cache_fork.get();
    if (!cache || !cache->ready()) {
        cache = cparams.ctx_other ? cparams.ctx_other->moe_cache_fork.get() : nullptr;
    }
    if (!cache || !cache->ready()) {
        return 0;
    }
    debug_graph_room--;
    return 1;
}

bool llama_memory_rs_lazy_fork(const llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (const auto * recr = dynamic_cast<const llama_memory_recurrent *>(mem)) {
        return recr->lazy_on();
    }
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        return hyb->get_mem_recr() != nullptr && hyb->get_mem_recr()->lazy_on();
    }
    return false;
}

void llama_set_next_tokens(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, llama_pos pos0, llama_seq_id seq_id) {
    ctx->set_next_tokens(tokens, n_tokens, pos0, seq_id);
}

void llama_prefetch_tokens(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, int32_t n_new, llama_pos pos0, llama_seq_id seq_id) {
    ctx->prefetch_tokens(tokens, n_tokens, n_new, pos0, seq_id);
}
