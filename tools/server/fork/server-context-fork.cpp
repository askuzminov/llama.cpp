// fork: helpers of server_context, see server-context-fork.h

#include "server-context-fork.h"

#include "server-common.h"
#include "server-slot-sched.h" // server_prompt_cache moved out of server-task.h
#include "server-task.h"

#include "common.h"
#include "fork/env-fork.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

// count cap used when the host cannot be probed, so no byte budget can be measured
static constexpr int32_t CKPT_COUNT_CAP_FALLBACK = 32;

// smallest checkpoint pool handed out over all slots
static constexpr size_t CKPT_BUDGET_FLOOR = 512ull*1024*1024;

//
// server_ckpt_limits
//

void server_ckpt_limits::init_reserve(const common_params & params) {
    if (params.cache_ram_reserve_mib < 0) {
        // auto: a small, roughly-constant anti-swap headroom - the reserve only needs to keep
        // the OS/other processes from swapping, which does not scale with total RAM. Keep
        // ~1/16 of total, clamped to [512 MiB, 2 GiB], so it rarely evicts a full chain.
        const size_t total = common_host_mem_total();
        if (total > 0) {
            reserve_bytes = std::min<size_t>(std::max<size_t>(total / 16, 512ull*1024*1024), 2ull*1024*1024*1024);
            SRV_TRC("context-checkpoint host-RAM reserve: auto = %zu MiB (total host RAM = %zu MiB)\n",
                    reserve_bytes >> 20, total >> 20);
        } else {
            reserve_bytes = 0;
            SRV_WRN("%s", "could not determine total host RAM; context-checkpoint memory guard disabled (use --cache-ram-reserve)\n");
        }
    } else {
        reserve_bytes = (size_t) params.cache_ram_reserve_mib * 1024 * 1024;
    }
}

void server_ckpt_limits::init_ckpt(const common_params & params, const llama_model * model_tgt, const llama_model * model_dft) {
    // Bound the checkpoint footprint in bytes, not in checkpoint count: one checkpoint is
    // a few KiB of recurrent state on a hybrid model and several GiB of attention KV on a
    // dense model at long context, so a count says nothing about the memory used. How many
    // bytes there are to spend is measured on every checkpoint creation - see budget().

    // Mapped weights sit in the page cache, which the OS reports as available: on Linux
    // MemAvailable counts reclaimable page cache, on Windows ullAvailPhys counts the
    // standby list. Handing that memory to checkpoints would page the weights back out.
    // Ask the model what it mapped - --load-mode does not say: a lazy tensor maps its file
    // on any load mode, and `auto` drops mmap on a device without support for it.
    if (model_tgt) {
        weights_bytes = llama_model_mapped_size(model_tgt);
    }

    if (model_dft && model_dft != model_tgt) {
        weights_bytes += llama_model_mapped_size(model_dft);
    }

    count_cap = std::max(0, params.n_ctx_checkpoints);

    if (common_host_mem_available() == 0) {
        SRV_WRN("%s", "could not determine available host RAM; context checkpoints cannot be bounded in bytes\n");

        if (count_cap == 0) {
            // the host-RAM reserve reads the same probe that just failed, so a count cap is
            // all that is left to bound the footprint
            count_cap = CKPT_COUNT_CAP_FALLBACK;

            SRV_WRN("context checkpoints fall back to a count cap of %d per slot; set --ctx-checkpoints to choose one\n",
                    count_cap);
        }
    } else {
        SRV_TRC("context-checkpoint budget: measured per checkpoint (host-RAM reserve %zu MiB, mapped weights %zu MiB, %d slots)\n",
                reserve_bytes >> 20, weights_bytes >> 20, params.n_parallel);
    }

    const std::string cap = count_cap > 0
        ? std::to_string(count_cap) : std::string("no count limit");

    SRV_TRC("context checkpoints enabled, count cap = %s, min spacing = %d\n",
            cap.c_str(), params.checkpoint_min_step);
}

size_t server_ckpt_limits::budget(size_t held, int n_parallel) const {
    const size_t avail = common_host_mem_available();
    if (avail == 0) {
        return 0;
    }

    // The prompt cache is not subtracted. What it holds is out of `avail` already, and --cache-ram
    // bounds the rest of it, the checkpoints it carries included. Both sides stop at the reserve.
    const size_t taken = reserve_bytes + weights_bytes;

    // floor: below this the checkpoints would be evicted as fast as they are made and buy
    // nothing. The host-RAM reserve still evicts if the host really is that tight.
    const size_t pool = std::max<size_t>(avail + held > taken ? avail + held - taken : 0, CKPT_BUDGET_FLOOR);

    return pool / std::max(1, n_parallel);
}

//
// prompt cache
//

void server_prompt_cache_init(
        std::unique_ptr<server_prompt_cache> & prompt_cache,
        const common_params & params,
        int32_t n_ctx,
        size_t reserve_bytes,
        const llama_model * model_tgt,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft,
        bool has_mtmd) {
    int32_t cache_ram_mib_eff = params.cache_ram_mib;
    if (cache_ram_mib_eff < 0) {
        // -1: no size limit - the cache takes the free host RAM down to the reserve (server_ckpt_limits::reserve_bytes,
        // --cache-ram-reserve), so the prompts that fit are not computed again. until 03.11 it was 1/4 of the host RAM,
        // which left most of the RAM free while the conversations were evicted
        cache_ram_mib_eff = 0;
        SRV_INF("prompt cache size limit: none, it keeps %zu MiB of host RAM free\n", reserve_bytes >> 20);
    } else {
        SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", cache_ram_mib_eff);
    }
    SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

    // fork: --cache-disk-mode picks who writes the directory - here the fork's own writer, upstream's is made in
    // server_context_impl. one directory holds one writer, the two orders of eviction cannot share it
    const std::string spill_dir   = params.cache_disk_mode ? "" : params.cache_disk_path;
    const size_t      spill_limit = (size_t) std::max(0, params.cache_disk_max_size_mib) * 1024ull * 1024ull;
    prompt_cache = std::make_unique<server_prompt_cache>(
            (size_t) cache_ram_mib_eff, n_ctx, reserve_bytes, spill_dir, spill_limit,
            server_prompt_cache_signature(params, model_tgt, ctx_tgt, ctx_dft), (uint64_t) std::hash<std::string>{}(params.model.path), has_mtmd);
    prompt_cache->min_tokens     = (size_t) std::max(0, params.cache_min_tokens);
    prompt_cache->ram_min_tokens = (size_t) std::max(0, params.cache_ram_min_tokens);
    prompt_cache->signature_portable = server_prompt_cache_signature_portable(params, model_tgt, ctx_tgt, ctx_dft); // fork: --pool

    if (params.cache_min_tokens > 0) {
        SRV_INF("prompt cache minimum for a disk write: %d tokens\n", params.cache_min_tokens);
    }
    if (params.cache_ram_min_tokens > 0) {
        SRV_INF("prompt cache minimum prompt length in RAM: %d tokens\n", params.cache_ram_min_tokens);
    }

    if (!spill_dir.empty()) {
        const std::string budget = spill_limit ? (std::to_string(spill_limit >> 20) + " MiB") : std::string("unlimited");
        SRV_INF("prompt cache disk cache, mode fork: dir = %s, disk budget = %s, a write follows --cache-min-tokens\n",
                spill_dir.c_str(), budget.c_str());
    }
}

// portable (fork: --pool): only the size of each file, the same copy of a model on another machine has another path
// and file time
static std::string server_cache_file_identity(const std::string & name, const llama_model * model = nullptr, bool portable = false) {
    if (name.empty()) {
        return "|no-file";
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    auto add = [&](const std::string & file) {
        const auto path = std::filesystem::u8path(file);
        std::error_code ec;
        if (portable) {
            const auto size = std::filesystem::file_size(path, ec);
            out << '|' << (ec ? 0 : size);
            return;
        }
        const auto canonical = std::filesystem::weakly_canonical(path, ec);
        out << '|' << std::quoted(ec ? file : canonical.u8string());
        const auto size = std::filesystem::file_size(path, ec);
        out << '|' << (ec ? 0 : size);
        const auto modified = std::filesystem::last_write_time(path, ec);
        out << '|' << (ec ? 0 : (int64_t) modified.time_since_epoch().count());
    };
    add(name);
    char count[32] = {};
    if (model && llama_model_meta_val_str(model, "split.count", count, sizeof(count)) > 0) {
        const int n_split = std::atoi(count);
        if (n_split > 1 && n_split <= UINT16_MAX) {
            std::vector<char> prefix(name.size() + 1);
            if (llama_split_prefix(prefix.data(), prefix.size(), name.c_str(), 0, n_split) > 0) {
                std::vector<char> split(name.size() + 32);
                for (int i = 1; i < n_split; ++i) {
                    llama_split_path(split.data(), split.size(), prefix.data(), i, n_split);
                    add(split.data());
                }
            }
        }
    }
    return out.str();
}

// portable (fork: the pool): only what the format of a saved state depends on, so that another node of the same model has
// the same and a cached state can move to it: no path of the model or times of its files, no slots, KV streams or context
// sizes (the state of one sequence restores into a cache of any stream count since 03.11; a state larger than the context
// of the node fails to restore and is recomputed there). the text holds hexfloats, so it matches between builds of one
// standard library only
static uint64_t server_prompt_cache_signature_impl(
        const common_params & params,
        const llama_model * model_tgt,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft,
        bool portable) {
    char desc[256] = {};
    llama_model_desc(model_tgt, desc, sizeof(desc));

    std::string s;
    s += desc;
    if (!portable) {
        s += "|" + params.model.path;
    }
    s += "|" + std::to_string(llama_model_size(model_tgt));
    if (!portable) {
        s += "|" + std::to_string(llama_n_ctx(ctx_tgt));
        s += "|" + std::to_string(llama_n_ctx_seq(ctx_tgt));
        s += "|" + std::to_string(llama_n_rs_seq(ctx_tgt));
    }
    s += "|" + std::to_string((int) params.cache_type_k);
    s += "|" + std::to_string((int) params.cache_type_v);
    if (!portable) {
        s += "|" + std::to_string(params.n_parallel);
    }
    s += "|" + std::to_string((int) params.swa_full);
    if (!portable) {
        s += "|" + std::to_string((int) params.kv_unified);
    }
    s += "|" + std::to_string(ctx_dft != nullptr);
    s += "|" + std::to_string(LLAMA_STATE_SEQ_VERSION);
    // File timestamps avoid reading all weights at startup. Exact float text preserves close overrides.
    s += "|compat 2" + server_cache_file_identity(params.model.path, model_tgt, portable);
    std::ostringstream config;
    config.imbue(std::locale::classic());
    config << std::hexfloat << '|' << params.rope_scaling_type << '|' << params.rope_freq_base << '|' << params.rope_freq_scale
           << '|' << params.yarn_ext_factor << '|' << params.yarn_attn_factor << '|' << params.yarn_beta_fast
           << '|' << params.yarn_beta_slow << '|' << params.yarn_orig_ctx;
    config << "|attention " << params.attention_type << '|' << params.embedding;
    for (const auto & kv : params.kv_overrides) {
        if (kv.key[0] == 0) {
            break;
        }
        config << "|kv " << std::quoted(kv.key) << '|' << kv.tag;
        switch (kv.tag) {
            case LLAMA_KV_OVERRIDE_TYPE_INT:   config << '|' << kv.val_i64; break;
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT: config << '|' << kv.val_f64; break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL:  config << '|' << kv.val_bool; break;
            case LLAMA_KV_OVERRIDE_TYPE_STR:   config << '|' << std::quoted(kv.val_str); break;
        }
    }
    config << "|lora " << params.lora_init_without_apply;
    for (const auto & adapter : params.lora_adapters) {
        config << server_cache_file_identity(adapter.path, nullptr, portable) << '|' << adapter.scale;
    }
    config << "|control " << params.control_vector_layer_start << '|' << params.control_vector_layer_end;
    for (const auto & cv : params.control_vectors) {
        config << server_cache_file_identity(cv.fname, nullptr, portable) << '|' << cv.strength;
    }
    config << "|mmproj" << server_cache_file_identity(params.mmproj.path, nullptr, portable);
    config << '|' << params.image_min_tokens << '|' << params.image_max_tokens << '|' << params.video_fps;
    if (ctx_dft) {
        const auto & draft = params.speculative.draft;
        config << "|draft" << server_cache_file_identity(draft.mparams.path, llama_get_model(ctx_dft), portable);
        if (!portable) {
            config << '|' << llama_n_ctx(ctx_dft) << '|' << llama_n_ctx_seq(ctx_dft) << '|' << llama_n_rs_seq(ctx_dft);
        }
        config << '|' << draft.cache_type_k << '|' << draft.cache_type_v;
    }
    s += config.str();
    char arch[32] = {};
    if (llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) >= 0 && std::string(arch) == "qwen4exp") {
        // The old QSA padding could repeat live cells and corrupt cached recurrent states.
        s += "|qsa-padding 1";
    }
    // the KV cache of the dense MTP head keeping only its window (LLAMA_MTP_WINDOW_KV): a state saved with the whole
    // cache does not fit it ("not enough cells", the entry is dropped), one of another window holds other positions.
    // Added only then, so that the files of every other configuration keep their signature
    uint32_t n_window_dft = 0;
    const uint32_t n_cells_dft = ctx_dft ? llama_mtp_window_kv(ctx_dft, &n_window_dft) : 0;
    if (n_cells_dft > 0) {
        s += "|mtp-window-kv " + std::to_string(n_window_dft);
        if (!portable) {
            s += " " + std::to_string(n_cells_dft);
        }
    }

    return (uint64_t) std::hash<std::string>{}(s);
}

uint64_t server_prompt_cache_signature(
        const common_params & params,
        const llama_model * model_tgt,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft) {
    return server_prompt_cache_signature_impl(params, model_tgt, ctx_tgt, ctx_dft, false);
}

uint64_t server_prompt_cache_signature_portable(
        const common_params & params,
        const llama_model * model_tgt,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft) {
    return server_prompt_cache_signature_impl(params, model_tgt, ctx_tgt, ctx_dft, true);
}

//
// context checkpoints
//

bool server_ckpt_has_dependent_delta(const server_ckpt_list & ckpts, server_ckpt_list::const_iterator it) {
    return std::next(it) != ckpts.end() && (*std::next(it))->is_delta();
}

// the chain eviction takes: the front one, or the one after it when the front one is the checkpoint at `keep` (the end of
// a long system prompt) and another chain follows
static server_ckpt_list::iterator server_ckpt_evictable(server_ckpt_list & ckpts, int64_t keep) {
    auto it = ckpts.begin();
    if (keep >= 0 && it != ckpts.end() && !(*it)->is_delta() && (*it)->n_tokens == keep) {
        auto next = std::next(it);
        while (next != ckpts.end() && (*next)->is_delta()) {
            ++next;
        }
        if (next != ckpts.end()) {
            return next;
        }
    }
    return it;
}

size_t server_ckpt_evict_front_chain(server_ckpt_list & ckpts, int64_t keep) {
    auto it = server_ckpt_evictable(ckpts, keep);
    if (it == ckpts.end()) {
        return 0;
    }
    size_t freed = (*it)->size();
    const bool erased_base = !(*it)->is_delta();
    it = ckpts.erase(it);
    if (erased_base) {
        while (it != ckpts.end() && (*it)->is_delta()) {
            freed += (*it)->size();
            it = ckpts.erase(it);
        }
    }
    return freed;
}

llama_pos server_ckpt_next_base_pos(const server_ckpt_list & ckpts, const llama_model * model, int64_t keep) {
    // Walk back over the last chain: the deltas, then the base they hang off.
    bool   has_base          = false;
    size_t chain_base_bytes  = 0;
    size_t chain_delta_bytes = 0;

    for (auto it = ckpts.rbegin(); it != ckpts.rend(); ++it) {
        // a failed capture holds no data, so it cannot serve as a base
        if (!(*it)->is_delta() && !(*it)->data_tgt.empty()) {
            has_base         = true;
            chain_base_bytes = (*it)->size();
            // fork: no delta hangs off the checkpoint at the end of a long system prompt, so that it stays a chain of
            // its own, which eviction keeps (server_ckpt_evict_front_chain)
            if (keep >= 0 && (*it)->n_tokens == keep) {
                return -1;
            }
            break;
        }

        chain_delta_bytes += (*it)->size();
    }

    // Re-anchor once the deltas cost as much as the base they hang off. Eviction drops a chain
    // as a unit, so a chain that never ends is one the byte budget can never touch, and
    // the whole list is then only dropped at once by the host-RAM reserve. This bounds a chain
    // at about two full checkpoints and keeps the older chains evictable.
    const bool re_anchor = has_base && chain_delta_bytes >= chain_base_bytes;

    // The recurrent state is a running state that cannot be delta-encoded, so every checkpoint
    // of a recurrent or hybrid model is self-contained. With PARTIAL_ONLY a hybrid stores only
    // the recurrent state, which is small - the attention KV is rolled back from the live cache.
    const bool has_rs  = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
    const bool is_base = !has_base || re_anchor;

    if (is_base || has_rs) {
        return -1;
    }

    return ckpts.back()->pos_max;
}

size_t server_ckpt_evict_over_budget(server_ckpt_list & ckpts, size_t budget, int64_t keep) {
    size_t total = 0;
    for (const auto & cp : ckpts) {
        total += cp->size();
    }

    size_t freed = 0;
    while (total > budget && ckpts.size() > 1) {
        // the chain to evict is a base plus its trailing deltas; if it reaches the end of the list,
        // evicting it would take the checkpoint just created with it
        auto it = server_ckpt_evictable(ckpts, keep);
        if (it == ckpts.end()) {
            break;
        }
        auto end = std::next(it);
        while (end != ckpts.end() && (*end)->is_delta()) {
            ++end;
        }
        if (end == ckpts.end()) {
            break;
        }

        const size_t n = server_ckpt_evict_front_chain(ckpts, keep);
        if (n == 0) {
            break;
        }
        freed += n;
        total -= std::min(total, n);
    }

    return freed;
}

const common_prompt_checkpoint * server_ckpt_restore(
        const server_ckpt_list & ckpts,
        server_ckpt_list::const_iterator it_cur,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        llama_seq_id seq_id) {
    auto it_base = it_cur;
    while (it_base != ckpts.begin() &&
            ((*it_base)->is_delta() || (*it_base)->data_tgt.empty())) {
        --it_base;
    }

    // a failed capture holds no data: restore the base before it and process the
    // tokens after that base again
    const common_prompt_checkpoint & cur_cp = **it_cur;
    const common_prompt_checkpoint & base_cp = **it_base;
    const bool not_captured = cur_cp.data_tgt.empty();
    const common_prompt_checkpoint & restored_cp = not_captured ? base_cp : cur_cp;

    bool ok = !base_cp.is_delta() && !base_cp.data_tgt.empty();
    if (ok) {
        ok = base_cp.apply(
                ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }
    if (ok && !not_captured) {
        for (auto it_delta = std::next(it_base); ok && it_delta != std::next(it_cur); ++it_delta) {
            ok = (*it_delta)->apply(
                    ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
    }
    if (ok) {
        // no-op when the checkpoint holds no draft state: the caller trims the
        // draft context to the restored position right after this
        ok = restored_cp.apply_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    return ok ? &restored_cp : nullptr;
}

bool server_ckpt_user_break_fork() {
    // off by default since 16.10 (the 3090, see the header); LLAMA_CKPT_USER_BREAK=1: upstream
    static const bool brk = [] {
        return common_fork_env_int("LLAMA_CKPT_USER_BREAK", 0) != 0;
    }();
    return brk;
}

static int32_t server_env_int_fork(const char * name, int32_t def) {
    return (int32_t) std::clamp<int64_t>(common_fork_env_int(name, def), INT32_MIN, INT32_MAX);
}

int32_t server_ckpt_system_break_fork() {
    static const int32_t value = std::max(0, server_env_int_fork("LLAMA_CKPT_SYSTEM_BREAK", 1024));
    return value;
}

std::vector<int32_t> server_ckpt_tail_fork(const server_tokens & tokens, int32_t n_ubatch, int32_t n_batch, int32_t n_tail) {
    static const bool media_on = server_env_int_fork("LLAMA_CKPT_TAIL", 1) != 0;
    const int32_t n_total = (int32_t) tokens.size();

    std::vector<int32_t> res;
    for (const int32_t offset : { 4 + n_ubatch, 4, media_on ? n_tail : 0 }) {
        int32_t t = n_total - std::min(n_batch, offset);
        if (offset <= 0 || t <= 0) {
            continue;
        }
        while (media_on && t > 0 && tokens[t - 1] == LLAMA_TOKEN_NULL) {
            --t;
        }
        if (t > 0) {
            res.push_back(t);
        }
    }
    std::sort(res.begin(), res.end());
    res.erase(std::unique(res.begin(), res.end()), res.end());
    return res;
}

int32_t server_system_end_fork(const common_chat_msg_spans & spans) {
    if (spans.spans.empty()) {
        return -1;
    }
    // a template with a delimiter of the system role (Qwen3.5 and the like): the message after it. else the system
    // block stands before the first message the delimiters find (the autoparser has only user and assistant ones); a
    // template that puts the system prompt into the first user message leaves only its start there
    int32_t end = (int32_t) spans.spans[0].pos;
    if (spans.spans[0].role == COMMON_CHAT_ROLE_SYSTEM) {
        end = spans.spans.size() > 1 ? (int32_t) spans.spans[1].pos : -1;
    }
    return end;
}

int32_t server_ckpt_system_end_fork(const common_chat_msg_spans & spans) {
    const int32_t min_tokens = server_ckpt_system_break_fork();
    if (min_tokens <= 0) {
        return -1;
    }
    const int32_t end = server_system_end_fork(spans);
    return end >= min_tokens ? end : -1;
}

int32_t server_prefill_budget_fork() {
    static const int32_t value = server_env_int_fork("LLAMA_PREFILL_BUDGET", 2048);
    return value;
}

bool server_prefill_exclusive_fork() {
    static const bool value = server_env_int_fork("LLAMA_PREFILL_EXCLUSIVE", 1) != 0;
    return value;
}

int64_t server_prefill_gen_wait_us_fork() {
    static const int64_t value = 1000 * (int64_t) std::max(0, server_env_int_fork("LLAMA_PREFILL_GEN_WAIT", 10000));
    return value;
}

int64_t server_prefill_gen_run_us_fork() {
    static const int64_t value = 1000 * (int64_t) std::max(1, server_env_int_fork("LLAMA_PREFILL_GEN_RUN", 3000));
    return value;
}

bool server_prefill_order_fork() {
    static const bool value = server_env_int_fork("LLAMA_PREFILL_ORDER", 1) != 0;
    return value;
}

bool server_slot_continue_fork() {
    static const bool value = server_env_int_fork("LLAMA_SLOT_CONTINUE", 1) != 0;
    return value;
}

int32_t server_slot_tail_max_fork() {
    static const int32_t value = std::max(0, server_env_int_fork("LLAMA_SLOT_CONTINUE_TAIL", 8192));
    return value;
}

bool server_slot_continues_fork(size_t n_shared, size_t n_keep, size_t n_req, int32_t sys_end) {
    const size_t tail_max = (size_t) server_slot_tail_max_fork();
    if (n_shared + 16 >= n_keep) {
        return true;
    }
    const size_t lost = n_keep - n_shared;
    const size_t sys  = sys_end > 0 ? (size_t) sys_end : 0;
    if (lost > tail_max || n_shared < sys || n_req < n_shared + lost) {
        return false;
    }
    return 2*lost <= n_keep - sys;
}

bool server_debug_rollback_fail_fork() {
    static const int32_t every = server_env_int_fork("LLAMA_SERVER_DEBUG_ROLLBACK_FAIL", 0);
    static int64_t n_calls = 0;
    return every > 0 && ++n_calls % every == 0;
}

bool server_keep_decoded_fork() {
    static const bool value = server_env_int_fork("LLAMA_SLOT_KEEP_DECODED", 1) != 0;
    return value;
}

bool server_debug_encode_fail_fork() {
    static const int32_t n_fail = server_env_int_fork("LLAMA_SERVER_DEBUG_ENCODE_FAIL", 0);
    static int64_t n_calls = 0;
    return n_fail > 0 && ++n_calls == n_fail;
}

bool server_debug_ckpt_fail_fork() {
    static const int32_t n_fail = server_env_int_fork("LLAMA_SERVER_DEBUG_CKPT_FAIL", 0);
    static int64_t n_calls = 0;
    return n_fail > 0 && ++n_calls == n_fail;
}

bool server_debug_ckpt_make_fail_fork() {
    static const int32_t n_fail = server_env_int_fork("LLAMA_SERVER_DEBUG_CKPT_MAKE_FAIL", 0);
    static int64_t n_calls = 0;
    return n_fail > 0 && ++n_calls == n_fail;
}

int32_t server_answer_room_fork() {
    static const int32_t value = std::max(0, server_env_int_fork("LLAMA_SLOT_ANSWER_ROOM", 8192));
    return value;
}

// one model per server process: the loop writes, the HTTP thread of GET /pool/node reads
static std::mutex       g_room_mutex_fork;
static server_room_fork g_room_fork;

void server_room_report_fork(const server_room_fork & room) {
    std::lock_guard<std::mutex> lk(g_room_mutex_fork);
    g_room_fork = room;
}

server_room_fork server_room_get_fork() {
    std::lock_guard<std::mutex> lk(g_room_mutex_fork);
    return g_room_fork;
}

static server_stats_fork g_stats_fork;

void server_stats_report_fork(const server_stats_fork & stats) {
    std::lock_guard<std::mutex> lk(g_room_mutex_fork);
    g_stats_fork = stats;
}

server_stats_fork server_stats_get_fork() {
    std::lock_guard<std::mutex> lk(g_room_mutex_fork);
    return g_stats_fork;
}

bool server_slot_room_fork() {
    static const bool room = [] {
        return common_fork_env_int("LLAMA_SLOT_ROOM", 1) != 0;
    }();
    return room;
}

bool server_mtmd_mixed_fork(const llama_model * model) {
    const int32_t mode = server_env_int_fork("LLAMA_MTMD_MIXED", -1);
    if (mode >= 0) {
        return mode != 0;
    }
    char arch[64] = {};
    const int32_t n = llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    return n > 0 && std::string(arch) == "qwen4exp";
}

server_embd_cache_fork::server_embd_cache_fork() {
    limit = (size_t) std::max(0, server_env_int_fork("LLAMA_MTMD_EMBD_CACHE", 256)) * 1024 * 1024;
}

const float * server_embd_cache_fork::find(const std::string & key, size_t n) {
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->key == key && it->embd.size() == n) {
            entries.splice(entries.begin(), entries, it);
            n_hit++;
            return entries.front().embd.data();
        }
    }
    n_miss++;
    return nullptr;
}

void server_embd_cache_fork::put(const std::string & key, const float * embd, size_t n) {
    const size_t size = n * sizeof(float);
    if (key.empty() || size == 0 || size > limit) {
        return;
    }
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->key == key) {
            bytes -= it->embd.size() * sizeof(float);
            entries.erase(it);
            break;
        }
    }
    while (bytes + size > limit && !entries.empty()) {
        bytes -= entries.back().embd.size() * sizeof(float);
        entries.pop_back();
    }
    entries.push_front({ key, std::vector<float>(embd, embd + n) });
    bytes += size;
}

bool server_mmproj_device_room_fork(ggml_backend_dev_t dev, size_t bytes, void * user_data) {
    llama_context * ctx = user_data != nullptr ? *static_cast<llama_context **>(user_data) : nullptr;
    return ctx != nullptr && llama_device_make_room_fork(ctx, dev, bytes);
}
