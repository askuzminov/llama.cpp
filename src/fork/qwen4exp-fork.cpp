#include "qwen4exp-fork.h"
#include "llama-fork.h"
#include "llama-impl.h"
#include "llama-mtp-window-fork.h"
#include "llama-mtp-vocab-stats-fork.h"
#include "llama-memory-hybrid-idx-fork.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <filesystem>
#include <fstream>

// [TAG_QWEN4_REIMPLEMENT]
// TODO: this graph implementation is pending complete reimplementation - do not use it as a reference

// the PLE rows gathered ahead, see ple_prefetch_start
struct llama_model_qwen4exp_fork::ple_prefetch {
    std::mutex           mutex;
    std::thread          worker;
    bool                 active = false;
    bool                 ok     = true;    // false: the gather threw, the rows are not there
    std::vector<int32_t> idx;
    std::vector<float>   rows;

    int64_t n_started = 0;
    int64_t n_used    = 0;

    void finish() {
        if (worker.joinable()) {
            worker.join();
        }
    }

    ~ple_prefetch() { finish(); }
};

struct llama_model_qwen4exp_fork::ple_warmer {
    std::mutex                        mutex;
    std::condition_variable           cv;
    std::thread                       worker;
    std::vector<std::vector<int32_t>> queue;
    bool                              stop = false;

    int64_t n_rows = 0;

    void finish() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_one();
        if (worker.joinable()) {
            worker.join();
        }
    }

    ~ple_warmer() { finish(); }
};

// the LM head of the MTP head over a subset of the vocabulary (see mtp_vocab_for in the header). Slots 0..n_base-1 hold
// the base, slots n_base..cap-1 a ring the tokens of the head's batches replace, CLOCK order: a token seen again while
// in the ring sets its bit, and the hand passes a set bit once (clearing it) before it takes that slot
struct llama_model_qwen4exp_fork::mtp_vocab {
    const ggml_tensor * output = nullptr; // the LM head the subset is taken from
    int32_t n_vocab   = 0;
    int32_t n_base    = 0;
    int32_t cap       = 0;
    int32_t hand      = 0;                // the next ring slot the clock looks at, in [n_base, cap)
    size_t  row_bytes = 0;

    std::vector<uint8_t> rows;            // host copy of the LM head
    std::vector<int32_t> slot_tok;        // the token of each slot
    std::vector<int32_t> tok_slot;        // the slot of each token, -1 for none
    std::vector<uint8_t> ref;             // the CLOCK bit of each slot

    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         w   = nullptr;  // [n_embd, cap], the type of the LM head
    ggml_tensor *         ids = nullptr;  // I32 [cap], the token of each slot

    int64_t n_added   = 0;
    int64_t n_written = 0;                // slots written to the device

    // the file of the token counts (LLAMA_MTP_VOCAB_STATS, src/fork/llama-mtp-vocab-stats-fork.h) and the tokens of
    // the head's batches counted in this run; they are added to what the file holds when the model goes away, unless
    // LLAMA_MTP_VOCAB_STATS_SAVE=0
    std::vector<uint64_t> counts;
    std::filesystem::path stats_path;
    bool                  stats_save = false;
    int64_t               n_tok      = 0;
    int64_t               n_counted  = 0;

    std::mutex mtx;

    void save_stats() {
        if (!stats_save || stats_path.empty() || n_counted == 0) {
            return;
        }
        const std::string path = llama_mtp_vocab_stats_text_fork(stats_path);
        std::string err;
        if (!llama_mtp_vocab_stats_save_fork(stats_path, n_vocab, n_tok, counts, err)) {
            LLAMA_LOG_WARN("%s: %s: %s\n", __func__, path.c_str(), err.c_str());
            return;
        }
        LLAMA_LOG_WARN("%s: %" PRId64 " tokens counted into %s\n", __func__, n_counted, path.c_str());
    }

    ~mtp_vocab() {
        save_stats();
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    // slots [s0, s0 + n) of w and ids from the host copy
    void write(int32_t s0, int32_t n) {
        if (n <= 0) {
            return;
        }
        std::vector<uint8_t> run_rows((size_t) n * row_bytes);
        for (int32_t i = 0; i < n; ++i) {
            std::memcpy(run_rows.data() + (size_t) i * row_bytes, rows.data() + (size_t) slot_tok[s0 + i] * row_bytes, row_bytes);
        }
        ggml_backend_tensor_set(w,   run_rows.data(),      (size_t) s0 * row_bytes,       run_rows.size());
        ggml_backend_tensor_set(ids, slot_tok.data() + s0, (size_t) s0 * sizeof(int32_t), (size_t) n * sizeof(int32_t));
        n_written += n;
    }

    // the tokens of a batch into the ring: the slots the hand passed are written to the device after the graphs of sched
    // that may read them are done
    void add(const llama_token * tokens, int64_t n, ggml_backend_sched_t sched) {
        std::lock_guard<std::mutex> lock(mtx);
        const int32_t n_ring = cap - n_base;
        const int32_t h0     = hand;
        int64_t       moved  = 0;      // slots the hand passed
        int64_t       taken  = 0;
        for (int64_t i = 0; i < n; ++i) {
            const llama_token t = tokens[i];
            if (t < 0 || t >= n_vocab) {
                continue;
            }
            if (!counts.empty()) {
                counts[t]++;
                n_counted++;
            }
            const int32_t s = tok_slot[t];
            if (s >= 0) {
                if (s >= n_base) {
                    ref[s] = 1;
                }
                continue;
            }
            // a set bit is passed once, so a full turn finds a slot
            while (ref[hand]) {
                ref[hand] = 0;
                hand = hand + 1 == cap ? n_base : hand + 1;
                moved++;
            }
            tok_slot[slot_tok[hand]] = -1;
            slot_tok[hand] = t;
            tok_slot[t]    = hand;
            hand = hand + 1 == cap ? n_base : hand + 1;
            moved++;
            taken++;
        }
        if (taken == 0) {
            return;
        }
        n_added += taken;
        if (sched) {
            ggml_backend_sched_synchronize(sched);
        }
        if (moved >= n_ring) {
            write(n_base, n_ring);
        } else if (h0 + moved <= cap) {
            write(h0, (int32_t) moved);
        } else {
            write(h0, cap - h0);
            write(n_base, (int32_t) (h0 + moved - cap));
        }
    }
};

// adds the tokens of each batch of the MTP head to the subset before its graph runs; no tensor of the graph comes from it
class llm_graph_input_mtp_vocab_fork : public llm_graph_input_i {
public:
    llm_graph_input_mtp_vocab_fork(llama_model_qwen4exp_fork::mtp_vocab * v, ggml_backend_sched_t sched) : v(v), sched(sched) {}
    void set_input(const llama_ubatch * ubatch) override {
        if (ubatch->token) {
            v->add(ubatch->token, ubatch->n_tokens, sched);
        }
    }
    bool can_reuse(const llm_graph_params & params) override {
        return params.sched == sched;
    }
private:
    llama_model_qwen4exp_fork::mtp_vocab * v;
    ggml_backend_sched_t                   sched;
};

// the buffer type the subset is allocated in: the one of the LM head when its rows have the plain layout, a CPU buffer
// for a mapped file, null for repacked or split rows
static ggml_backend_buffer_type_t qwen4exp_mtp_vocab_buft(const ggml_tensor * output) {
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(output->buffer);
    ggml_backend_dev_t         dev  = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return ggml_backend_buft_is_host(buft) ? ggml_backend_cpu_buffer_type() : nullptr;
    }
    if (buft == ggml_backend_dev_buffer_type(dev) || ggml_backend_buft_is_host(buft)) {
        return buft;
    }
    return nullptr;
}

// the scripts LLAMA_MTP_VOCAB_SCRIPTS names, as bits of qwen4exp_mtp_vocab_piece_scripts
enum : uint32_t {
    QWEN4EXP_SCRIPT_CYRILLIC = 1u << 0,
    QWEN4EXP_SCRIPT_LATIN    = 1u << 1,   // Latin letters past ASCII
    QWEN4EXP_SCRIPT_GREEK    = 1u << 2,
    QWEN4EXP_SCRIPT_CJK      = 1u << 3,   // Han, kana, Hangul
    QWEN4EXP_SCRIPT_ARABIC   = 1u << 4,
    QWEN4EXP_SCRIPT_HEBREW   = 1u << 5,
};

static uint32_t qwen4exp_mtp_vocab_script_mask(const char * list) {
    static const struct { const char * name; uint32_t bit; } names[] = {
        { "cyrillic", QWEN4EXP_SCRIPT_CYRILLIC }, { "latin",  QWEN4EXP_SCRIPT_LATIN  }, { "greek",  QWEN4EXP_SCRIPT_GREEK  },
        { "cjk",      QWEN4EXP_SCRIPT_CJK      }, { "arabic", QWEN4EXP_SCRIPT_ARABIC }, { "hebrew", QWEN4EXP_SCRIPT_HEBREW },
    };
    uint32_t mask = 0;
    std::string s = list;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t end = std::min(s.find(',', pos), s.size());
        const std::string name = s.substr(pos, end - pos);
        bool known = name.empty() || name == "none";
        for (const auto & n : names) {
            if (name == n.name) {
                mask |= n.bit;
                known = true;
            }
        }
        if (!known) {
            LLAMA_LOG_WARN("%s: unknown script '%s' in LLAMA_MTP_VOCAB_SCRIPTS (cyrillic, latin, greek, cjk, arabic, hebrew, none)\n",
                    __func__, name.c_str());
        }
        pos = end + 1;
    }
    return mask;
}

// the scripts of the code points of a piece; bytes that do not form a UTF-8 sequence count for none
static uint32_t qwen4exp_mtp_vocab_piece_scripts(const std::string & piece) {
    uint32_t mask = 0;
    const auto * p = (const unsigned char *) piece.data();
    const size_t n = piece.size();
    for (size_t i = 0; i < n; ) {
        uint32_t cp  = p[i];
        size_t   len = 1;
        if      (cp >= 0xF0 && cp < 0xF8) { len = 4; cp &= 0x07; }
        else if (cp >= 0xE0)              { len = cp < 0xF0 ? 3 : 1; cp &= 0x0F; }
        else if (cp >= 0xC0)              { len = 2; cp &= 0x1F; }
        if (len > 1) {
            if (i + len > n) {
                break;
            }
            bool ok = true;
            for (size_t k = 1; k < len; ++k) {
                ok = ok && (p[i + k] & 0xC0) == 0x80;
                cp = (cp << 6) | (p[i + k] & 0x3F);
            }
            if (!ok) {
                i++;
                continue;
            }
        } else if (cp >= 0x80) {
            i++;
            continue;
        }
        i += len;
        if      (cp >= 0x0400 && cp <= 0x052F)                                          mask |= QWEN4EXP_SCRIPT_CYRILLIC;
        else if ((cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF))      mask |= QWEN4EXP_SCRIPT_LATIN;
        else if ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x1F00 && cp <= 0x1FFF))      mask |= QWEN4EXP_SCRIPT_GREEK;
        else if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                 (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF) ||
                 (cp >= 0xF900 && cp <= 0xFAFF))                                        mask |= QWEN4EXP_SCRIPT_CJK;
        else if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F))      mask |= QWEN4EXP_SCRIPT_ARABIC;
        else if (cp >= 0x0590 && cp <= 0x05FF)                                          mask |= QWEN4EXP_SCRIPT_HEBREW;
    }
    return mask;
}

// the name of the default counts file: the tokens of the vocabulary, so models with one tokenizer share it
static uint64_t qwen4exp_mtp_vocab_hash(const llama_vocab & vocab) {
    const uint32_t n_tok = vocab.n_tokens();
    uint64_t h = llama_mtp_vocab_stats_hash_fork(LLAMA_MTP_VOCAB_STATS_HASH0_FORK, &n_tok, sizeof(n_tok));
    for (uint32_t t = 0; t < n_tok; ++t) {
        const char * text = vocab.token_get_text((llama_token) t);
        h = llama_mtp_vocab_stats_hash_fork(h, text, strlen(text) + 1);
    }
    return h;
}

llama_model_qwen4exp_fork::mtp_vocab * llama_model_qwen4exp_fork::mtp_vocab_for(const ggml_tensor * output) const {
    static const bool    on       = llama_fork_env_int("LLAMA_MTP_VOCAB", 1) != 0;
    static const int64_t n_first  = llama_fork_env_int("LLAMA_MTP_VOCAB_BASE", 32768);
    static const int64_t n_ring_e = llama_fork_env_int("LLAMA_MTP_VOCAB_RING", 16384);
    // no data: a model loaded to measure memory (common_fit_params), the full head
    if (!on || output == nullptr || w_scales.get(output) != nullptr || output->buffer == nullptr || output->data == nullptr ||
        ggml_n_dims(output) != 2 || !ggml_is_contiguous(output)) {
        return nullptr;
    }

    static std::mutex init_mtx;
    std::lock_guard<std::mutex> lock(init_mtx);

    if (mtp_vocab_sub) {
        return mtp_vocab_sub->output == output ? mtp_vocab_sub.get() : nullptr;
    }
    if (mtp_vocab_failed) {
        return nullptr;
    }
    // every return below without the subset warns once
    mtp_vocab_failed = true;

    const int64_t n_vocab = output->ne[1];
    ggml_backend_buffer_type_t buft = qwen4exp_mtp_vocab_buft(output);
    if (!buft) {
        LLAMA_LOG_WARN("%s: the LM head of the MTP head is in a %s buffer the subset cannot copy rows from, the full head\n",
                __func__, ggml_backend_buffer_name(output->buffer));
        return nullptr;
    }

    // the base: the n_first most frequent tokens of the counts file (the first ids without it, and after the counted
    // tokens), the tokens of the scripts asked for, the control and user-defined tokens. the file: LLAMA_MTP_VOCAB_STATS,
    // by default one per vocabulary in the llama.cpp cache (llama_mtp_vocab_stats_path_fork)
    const char *   scripts_env = getenv("LLAMA_MTP_VOCAB_SCRIPTS");
    const uint32_t scripts     = qwen4exp_mtp_vocab_script_mask(scripts_env ? scripts_env : "cyrillic");
    const char *   stats_env   = getenv("LLAMA_MTP_VOCAB_STATS");
    const int64_t  n_freq      = std::min(std::max<int64_t>(n_first, 0), n_vocab);
    const std::filesystem::path stats_path = llama_mtp_vocab_stats_path_fork(stats_env, stats_env ? 0 : qwen4exp_mtp_vocab_hash(vocab));
    const std::string           stats_text = llama_mtp_vocab_stats_text_fork(stats_path);
    std::vector<uint64_t> counts;
    bool    stats_ok  = false;
    int64_t n_counted = 0;
    if (!stats_path.empty()) {
        counts.assign((size_t) n_vocab, 0);
        switch (llama_mtp_vocab_stats_read_fork(stats_path, n_vocab, vocab.n_tokens(), counts)) {
            case LLAMA_MTP_VOCAB_STATS_READ_FORK:
                stats_ok = true;
                break;
            case LLAMA_MTP_VOCAB_STATS_MISSING_FORK:
                break;
            case LLAMA_MTP_VOCAB_STATS_FOREIGN_FORK:
                LLAMA_LOG_WARN("%s: %s is not a vocabulary statistics file, ignored and left as it is\n", __func__, stats_text.c_str());
                break;
            case LLAMA_MTP_VOCAB_STATS_OTHER_FORK:
                LLAMA_LOG_WARN("%s: %s counts another vocabulary (not %" PRId64 " or %" PRId64 " tokens), ignored and left as it is\n",
                        __func__, stats_text.c_str(), n_vocab, (int64_t) vocab.n_tokens());
                break;
        }
    }
    std::vector<int32_t> base;
    std::vector<uint8_t> in_base((size_t) n_vocab, 0);
    if (stats_ok) {
        std::vector<int32_t> seen;
        for (int64_t t = 0; t < n_vocab; ++t) {
            if (counts[t]) {
                seen.push_back((int32_t) t);
            }
        }
        std::stable_sort(seen.begin(), seen.end(), [&](int32_t a, int32_t b) { return counts[a] > counts[b]; });
        for (size_t i = 0; i < seen.size() && (int64_t) base.size() < n_freq; ++i) {
            base.push_back(seen[i]);
            in_base[seen[i]] = 1;
        }
        n_counted = (int64_t) seen.size();
    }
    for (int64_t t = 0; t < n_vocab && (int64_t) base.size() < n_freq; ++t) {
        if (!in_base[t]) {
            base.push_back((int32_t) t);
            in_base[t] = 1;
        }
    }
    int64_t n_script  = 0;
    int64_t n_special = 0;
    const int64_t n_tok = std::min<int64_t>(vocab.n_tokens(), n_vocab);
    for (int64_t t = 0; t < n_tok; ++t) {
        if (in_base[t]) {
            continue;
        }
        const llama_token tok = (llama_token) t;
        bool add = false;
        if (vocab.token_get_attr(tok) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) {
            add = true;
            n_special++;
        } else if (scripts && (qwen4exp_mtp_vocab_piece_scripts(vocab.token_to_piece(tok)) & scripts)) {
            add = true;
            n_script++;
        }
        if (add) {
            base.push_back((int32_t) t);
            in_base[t] = 1;
        }
    }
    const int64_t n_base = (int64_t) base.size();
    const int64_t n_ring = std::max<int64_t>(n_ring_e, 1);
    const int64_t cap    = n_base + n_ring;
    if (n_base < 1 || cap >= n_vocab) {
        LLAMA_LOG_WARN("%s: a subset of %" PRId64 " base tokens and %" PRId64 " ring slots is not below the %" PRId64
                " tokens of the vocabulary, the full head\n", __func__, n_base, n_ring, n_vocab);
        return nullptr;
    }

    auto v = std::make_unique<mtp_vocab>();
    v->output    = output;
    v->n_vocab   = (int32_t) n_vocab;
    v->n_base    = (int32_t) n_base;
    v->cap       = (int32_t) cap;
    v->hand      = (int32_t) n_base;
    v->row_bytes = output->nb[1];

    // the host copy of the LM head: the rows of new tokens come from here, not from the device
    v->rows.resize(v->row_bytes * (size_t) n_vocab);
    ggml_backend_tensor_get(output, v->rows.data(), 0, v->rows.size());

    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    v->ctx = ggml_init(ip);
    v->w   = ggml_new_tensor_2d(v->ctx, output->type, output->ne[0], cap);
    v->ids = ggml_new_tensor_1d(v->ctx, GGML_TYPE_I32, cap);
    ggml_set_name(v->w,   "mtp_vocab_w");
    ggml_set_name(v->ids, "mtp_vocab_ids");
    v->buf = ggml_backend_alloc_ctx_tensors_from_buft(v->ctx, buft);
    if (!v->buf) {
        LLAMA_LOG_WARN("%s: no %s buffer for the vocabulary subset of the MTP head, the full head\n", __func__, ggml_backend_buft_name(buft));
        return nullptr;
    }
    ggml_backend_buffer_set_usage(v->buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // the base slots, then the ring with the lowest ids outside the base until batches bring tokens
    v->slot_tok = base;
    v->slot_tok.reserve((size_t) cap);
    for (int64_t t = 0; t < n_vocab && (int64_t) v->slot_tok.size() < cap; ++t) {
        if (!in_base[t]) {
            v->slot_tok.push_back((int32_t) t);
        }
    }
    v->tok_slot.assign((size_t) n_vocab, -1);
    for (int32_t s = 0; s < (int32_t) cap; ++s) {
        v->tok_slot[v->slot_tok[s]] = s;
    }
    v->ref.assign((size_t) cap, 0);
    v->write(0, (int32_t) cap);
    v->n_written = 0;

    // the counts of this run start from zero: the save adds them to the file as it is then
    if (!stats_path.empty()) {
        counts.assign((size_t) n_vocab, 0);
        v->counts     = std::move(counts);
        v->stats_path = stats_path;
        v->n_tok      = (int64_t) vocab.n_tokens();
        v->stats_save = llama_fork_env_int("LLAMA_MTP_VOCAB_STATS_SAVE", 1) != 0;
    }

    std::string freq_src;
    if (stats_ok) {
        freq_src = "the " + std::to_string(n_freq) + " most frequent tokens of " + stats_text + " (" + std::to_string(n_counted) + " counted)";
    } else {
        freq_src = "ids below " + std::to_string(n_freq) + (stats_path.empty() ? std::string() : " (no statistics in " + stats_text + " yet)");
    }
    // a warning so that the server shows it at its default verbosity (06 logs)
    LLAMA_LOG_WARN("%s: the LM head of the MTP head over %" PRId64 " of %" PRId64 " tokens (%.1f%%): %s, %" PRId64
            " of the scripts %s, %" PRId64 " control, %" PRId64 " slots for the tokens of its batches (LLAMA_MTP_VOCAB_BASE, _STATS,"
            " _SCRIPTS, _RING), %.1f MiB in %s, a %.0f MiB host copy%s; LLAMA_MTP_VOCAB=0 for the whole head\n", __func__,
            cap, n_vocab, 100.0 * (double) cap / (double) n_vocab, freq_src.c_str(), n_script,
            scripts_env ? scripts_env : "cyrillic", n_special, n_ring,
            (double) ggml_backend_buffer_get_size(v->buf) / (1024.0 * 1024.0), ggml_backend_buft_name(buft),
            (double) v->rows.size() / (1024.0 * 1024.0), v->stats_save ? ", counts added to the file at the end" : "");

    mtp_vocab_sub    = std::move(v);
    mtp_vocab_failed = false;
    return mtp_vocab_sub.get();
}

llama_model_qwen4exp_fork::llama_model_qwen4exp_fork(const struct llama_model_params & params) : llama_model_base(params) {}

int64_t llama_model_qwen4exp_fork::mtp_window() {
    static const int64_t value = [] {
        return llama_fork_env_int("LLAMA_MTP_WINDOW", 16384);
    }();
    return value;
}

bool llama_model_qwen4exp_fork::mtp_window_kv(const llama_cparams & cparams, uint32_t & kv_size, uint32_t & n_swa, llama_swa_type & swa_type) {
    static const int mode = [] {
        return (int) llama_fork_env_int("LLAMA_MTP_WINDOW_KV", 1);
    }();
    const llama_mtp_window_kv_fork res = llama_mtp_window_kv_rule_fork(mtp_window(), mode, cparams.n_seq_max,
            cparams.kv_unified, cparams.n_ubatch, cparams.n_ctx_seq);
    if (!res.on) {
        return false;
    }
    kv_size  = res.kv_size;
    n_swa    = res.n_swa;
    swa_type = LLAMA_SWA_TYPE_STANDARD;
    return true;
}

llama_model_qwen4exp_fork::~llama_model_qwen4exp_fork() {
    if (mtp_vocab_sub) {
        LLAMA_LOG_WARN("%s: the vocabulary subset of the MTP head took %" PRId64 " tokens from its batches, %" PRId64 " slots written\n",
                __func__, mtp_vocab_sub->n_added, mtp_vocab_sub->n_written);
    }
    if (ple_pf) {
        ple_pf->finish();
    }
    if (ple_wm) {
        ple_wm->finish();
    }
    if (ple_pf && ple_pf->n_started > 0) {
        LLAMA_LOG_INFO("%s: PLE rows of %" PRId64 " ubatches gathered ahead, %" PRId64 " of them used\n", __func__,
                ple_pf->n_started, ple_pf->n_used);
    }
    if (ple_wm && ple_wm->n_rows > 0) {
        LLAMA_LOG_INFO("%s: %" PRId64 " PLE rows of coming tokens read ahead\n", __func__, ple_wm->n_rows);
    }
    if (ple_cache) {
        ple_cache->print_stats("PLE table");
    }
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// a shared draft head keeps no embedding table and no LM head of its own: it reads them out of the
// model it drafts for, reached through the target context
static const llama_model & qwen4exp_target_model(const llama_cparams & cparams, const llama_model & model, const char * name) {
    if (cparams.ctx_other == nullptr) {
        throw std::runtime_error(format("this qwen4exp draft head has no '%s' of its own; "
                                        "load it with -md against the model it drafts for", name));
    }

    const llama_model & other = *llama_get_model(cparams.ctx_other);
    if (other.hparams.n_embd != model.hparams.n_embd || other.vocab.n_tokens() != model.vocab.n_tokens()) {
        throw std::runtime_error(format("the qwen4exp draft head and the target model disagree on the shape of '%s'", name));
    }

    return other;
}

void llama_model_qwen4exp_fork::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // the width the MTP head reads; the model output of the final mixer stays n_embd wide (upstream 77ea610b2)
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // the MTP block attends densely (graph_mtp), whatever ratio the file gives it: our converter writes 0, the upstream
    // one the trunk ratio
    for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
        hparams.dsv4_compress_ratios[il] = 0;
    }

    // the KV cells come in multiples of 256 (the context and n_kv are padded to it), and the block index is built and
    // tested for blocks that split them evenly: a ratio that does not divide 256 leaves a partial last block of n_kv,
    // which no model has and no test covers
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r > 0 && 256 % r != 0) {
            throw std::runtime_error(format("compress ratio %u of layer %u does not divide 256", r, il));
        }
    }

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        // the token the KV cache keeps for an embedding (image) position, the n-gram predecessor of the tokens after it
        // (upstream 74bca3950: llama_kv_cache reads it from here since)
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        // two uint32 metadata values: wide or the product can wrap past the range check (upstream c0c90515a)
        const uint64_t ple_n_heads = (uint64_t) (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp_fork::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // a draft-only sidecar (converted with --mtp) carries the head, the embedding table and the
    // LM head, but none of the trunk; a trunk-only file declares the head without its tensors
    // (upstream 448147d42: load_mtp is set for the main model whenever draft-mtp is asked for, -md or not)
    const auto nf           = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const bool mtp_only     = (nf.trunk & TENSOR_NOT_REQUIRED) != 0;
    const int  trunk_flags  = nf.trunk;
    // a hand-made shared head carries neither, so the graph reads both out of the target
    const bool borrows      = mtp_only && ml.get_weight("token_embd.weight") == nullptr;
    const int  borrow_flags = borrows ? TENSOR_NOT_REQUIRED | TENSOR_BORROWED : trunk_flags;
    // MTP tensors sit in the trailing blocks: skipped unless a draft head was asked for, optional in a trunk-only file
    const int  mtp_flags    = nf.mtp;

    // a shared draft head has no table of its own, the graph borrows the target one
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, borrow_flags);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | trunk_flags);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | borrow_flags);
    // never tie to a token_embd that a borrowing draft head does not have
    if (output == NULL && tok_embd != NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows },
                                           TENSOR_READ_LAZY | TENSOR_READ_CACHE);

        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        // (upstream d3064fddc, ad9d9e8f5)
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }

        // -lzm dio creates no tensor, the rows come out of the file through the row cache
        ple_cached = per_layer_tok_embd == nullptr;

        if (ple_cached && !ml.no_alloc) {
            const auto * loc = ml.lazy.get_location(ple_name);
            GGML_ASSERT(loc != nullptr);
            // the row cache opens the file by its path, a model loaded from a FILE * has none
            if (loc->idx >= ml.file_paths.size()) {
                throw std::runtime_error(format("%s: the row cache of -lzm dio needs the path of the model file, "
                                                "load it from a path or with another lazy mode", ple_name.c_str()));
            }
            // the cache gathers the rows in place of the graph, so the scale of an FP8 table comes to it
            ple_cache.reset(new llama_row_cache(ml.file_paths[loc->idx], loc->offs, loc->type,
                                                loc->ne0, loc->ne1, /*n_threads =*/ 0, &per_layer_tok_embd_scale));
        }
    }

    for (int il = 0; il < n_layer_all; ++il) {
        auto & layer = layers[il];

        // the MTP block is structurally a trunk block: is_recr()/is_ple() are both false past
        // the trunk, so it takes the full-attention + MoE path below with no special casing
        const int flags = il < n_layer ? trunk_flags : mtp_flags;

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: the merged [a | b] weight the upstream converter writes (2280f0fd1), else the
        // separate ones of older files
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);

        if (il < n_layer) {
            continue;
        }

        // NextN/MTP head. enorm/hnorm gate the two inputs; eh_proj is the checkpoint's
        // fc_embedding and fc_hidden fused side by side, so one matmul over concat(e, h)
        // computes fc_embedding@e + fc_hidden@h.
        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        // one gamma per stream, the shape the stream-wise norm in graph_mtp multiplies by
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);

        // the head's own output mixer, mirroring the trunk's hc_head_*: it collapses the hc
        // streams and stands in for the output norm, of which qwen4exp has none
        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE | flags);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);
    }
}

// the layers the default memory of the arch keeps (upstream b8cf501a3 moved them out of llama_model::create_memory)
llama_model::memory_layers llama_model_qwen4exp_fork::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    // the fork's head is dense: create_memory takes create_memory_attn, which sets its own filter
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp_fork::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
// (upstream 18a0777a5 on gg/qwen4exp-dflash-layer-inp, not in master yet)
// a device of the Vulkan backend. the meta device of a tensor split (-sm tensor) has no registry: not Vulkan
static bool qwen4exp_dev_is_vulkan(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0;
}

static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp_fork::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);

    // the normalized streams in f16 (LLAMA_HC_F16, 0 = f32 as upstream). three nodes read them (the down projection, the
    // gated mean and the injection), each a pass over hc_dim floats per token; the reference keeps the whole residual in
    // FP8 "with almost no loss" (tech report, 2.2), the residual itself stays f32 here. on Vulkan only, which stores
    // them in f16 in the combine before (HC_POST_NORM_F16), quantizes them for the int8 matmul from f16 and reads them in
    // the mean, and from 32 tokens, where that fusion runs. the 395 (14.10): -2.7 to -3.0 percent of the GPU time of a
    // prompt ubatch at 0 / 15K / 118K, KLD 0.015284 against 0.015465 (13.10)
    static const bool hc_f16 = [] {
        return llama_fork_env_int("LLAMA_HC_F16", 1) != 0;
    }();
    if (hc_f16 && il >= 0 && nt >= 32 && cparams.fused_dsv4_hc_pre &&
            qwen4exp_dev_is_vulkan(model.dev_layer(il))) {
        xn = ggml_cast(ctx0, xn, GGML_TYPE_F16);

        // the inputs of the combine before (block output, residual, injection) stay alive until the f16 copy is
        // allocated: half the size of the f32 streams, it fit where they had been freed, and Vulkan then dropped the
        // fusion of the combine with the norm and the copy, whose shader still reads them (395, 13.10: 45 of 93
        // fused). the copy reads only its src[0], extra sources only order the allocation
        if (x->op == GGML_OP_DSV4_HC_POST) {
            const ggml_tensor * w = x->src[2]; // 2*sigmoid(inject/hc): scale <- sigmoid <- scale <- inject
            ggml_tensor * inj = w && w->src[0] && w->src[0]->src[0] ? w->src[0]->src[0]->src[0] : nullptr;
            ggml_tensor * keep[] = { x->src[0], x->src[1], inj };
            int slot = 2;
            for (ggml_tensor * t : keep) {
                if (t != nullptr && slot < GGML_MAX_SRC) {
                    xn->src[slot++] = t;
                }
            }
        }
    }
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // a merged [down | inject] weight (newer files): one matmul over xn, its two parts copied out, so that the nodes
    // after it are those of the separate weights (the HC_POST_GATE fusion reads the injection as one block)
    ggml_tensor * lo        = nullptr;
    ggml_tensor * inject_mm = nullptr;
    if (w_down_inject) {
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo = ggml_cont(ctx0, ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0));
        if (inject) {
            inject_mm = ggml_cont(ctx0, ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo)));
        }
    } else {
        lo = build_lora_mm(w_down, xn);
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (inject) {
        // hc is 4, so the plain [hc_dim, hc] x [hc_dim, nt] product fills 4 rows of a matmul tile.
        // Swapped it is [nt, hc], which backends can run as a mat-vec over nt rows; the transpose
        // back is a few KiB. No lora support here, the hc weights are not adapter targets.
        // swapping puts the weight in the src1 slot, which the backends read as f32 only, so a
        // quantized gamma (the MTP head carries one) keeps the plain order.
        // a few tokens keep it too: swapped, a decode step is a mat-vec over 1 row with 4 columns, one
        // block for 10240 x 4 products. CUDA on the 3090 takes its f32 mat-vec only up to 3 columns and
        // ran it at 67 us, 96 times per token (cuda_op_timing 11.10); plain it is 4 rows of 1 column.
        // LLAMA_HC_INJECT_SWAP_MIN: tokens from which the order is swapped (5, 0 = always)
        static const int64_t swap_min = [] {
            return llama_fork_env_int("LLAMA_HC_INJECT_SWAP_MIN", 5);
        }();
        if (inject_mm) {
            *inject = inject_mm;
        } else if (w_inject->type == GGML_TYPE_F32 && nt >= swap_min) {
            ggml_tensor * inj = ggml_mul_mat(ctx0, xn, w_inject);
            *inject = ggml_cont(ctx0, ggml_transpose(ctx0, inj));
        } else {
            *inject = ggml_mul_mat(ctx0, w_inject, xn);
        }
        cb(*inject, "hc_inject", il);

        // compute the injection right after the mix: xn ([hc_dim, nt] f32) is then freed before the
        // block, not kept until the combine (07.10, the 395 at -ub 4096: compute buffer 8441 -> 7945 MiB)
        ggml_build_forward_expand(gf, mixed);
        ggml_build_forward_expand(gf, *inject);
    }

    return mixed;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp_fork::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx_fork, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_fork_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor); with host embeddings the
    // REPEAT would otherwise stay on the CPU and the device gets hc copies of the embedding (upstream 10f340d1a)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, sections, il);
        }

        // an unmasked MTP export needs a hidden row for every token, so in that case the gather
        // is deferred until after t_h_nextn is taken below
        const bool gather_now = !cparams.embeddings_nextn || cparams.embeddings_nextn_masked;

        if (il == n_layer - 1 && inp_out_ids && gather_now) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    // The MTP head consumes the wide residual, before the head mixer collapses it. Export the
    // combine result itself rather than a reshape of it: a pure view gets no backend assignment
    // from the scheduler, and the readback in llama_context looks one up. It is contiguous, so
    // [n_embd, hc, rows] already has the [n_embd_out, rows] layout the reader expects, and it
    // carries exactly the right rows either way - gathered above when masked, ungathered when not.
    if (cparams.embeddings_nextn) {
        cb(res_hc, "h_nextn", -1);
        res->t_h_nextn = res_hc;

        // deferred from the last layer: collapse to the output rows now that the export is taken
        if (!cparams.embeddings_nextn_masked && inp_out_ids) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for qwen4exp.
//
// The head folds the next token's embedding into the trunk's wide hyper-connection residual,
// runs one trunk-style block over it, and collapses the result with its own mixer before
// reusing the trunk's LM head. The wide post-block residual is exported as t_h_nextn so the
// speculative driver can feed it straight back in for the next draft step.
//
// The block attends densely: the trunk's QSA only prunes context past a 2048-token budget, so dense is a numerical
// superset, and drafts are verified by the target either way (a QSA block, as upstream and the reference have it, gave
// the same TG on the 395 and was removed 30.10).
llama_model_qwen4exp_fork::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, no_build_t{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN4EXP MTP supports a single MTP block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) hc_dim && "QWEN4EXP MTP hidden width mismatch");

    const int    il    = hparams.n_layer();
    const auto & layer = model.layers[il];

    // a trunk-only file declares the block without its tensors (load_arch_tensors): an error for the context, not an abort
    if (!layer.nextn.eh_proj || !layer.nextn.enorm || !layer.nextn.hnorm || !layer.nextn.hc_head_norm) {
        throw std::runtime_error("qwen4exp: the file has no MTP block tensors, load the MTP head with -md");
    }

    const llama_model & emb_src  = model.tok_embd ? model : qwen4exp_target_model(cparams, model, "token_embd.weight");
    const llama_model & head_src = model.output   ? model : qwen4exp_target_model(cparams, model, "output.weight");

    GGML_ASSERT(head_src.output && "MTP block missing the LM head");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hc_dim);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // the target h rows straight from its device buffer when the draft reads them there (upstream a8fad21e9)
    inp->h = build_inp_embd_state(inp.get(), hc_dim);

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, emb_src.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h; // [hc_dim, n_tokens]
    cb(h, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    llm_graph_input_attn_kv * inp_attn  = build_attn_inp_kv();
    bool                      rows_only = false; // the attention ran for the output rows only

    // one RMSNorm per hc stream: on this checkpoint the joint norm of upstream 0a069810e (#33778) costs 8.7 %
    // of the draft acceptance (MERGE-1212), so the fork keeps the stream-wise norm for this model
    ggml_tensor * h_state = ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens);
    ggml_tensor * h_norm  = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_state, hparams.f_norm_rms_eps), layer.nextn.hnorm);
    cb(h_norm, "mtp_hnorm", il);

    // the token embedding is shared across the streams, so broadcast it to hc copies
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // eh_proj holds fc_embedding and fc_hidden side by side, so this one matmul is
    // fc_embedding @ e_norm + fc_hidden @ h_norm, applied to each stream independently.
    // Keeping the streams distinct here is the point of the hyper-connection residual:
    // pooling them before the projection would throw that away.
    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    // one matmul over hc*n_tokens columns: as n_tokens batches of hc columns, Vulkan runs a full
    // tile per batch and sizes the src1 copy for it (8x the data, 2.5 GiB at -ub 8192)
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, concat, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject,
            &inject, il);
    cb(cur, "mtp_hc_attn_pre", il);

    // dense self-attention, mirroring the trunk's full-attention branch
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // wq holds [q|gate] interleaved per head; build_qkv also covers a merged qkv weight (upstream 218c576c8)
    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    // IMRoPE, same convention and freq_base as the trunk
    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Qcur, "mtp_Qcur", il);
    cb(Kcur, "mtp_Kcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    // the K and V of a row depend on the target's hidden state and the next token only, not on the attention
    // output, so a batch that needs fewer outputs than rows (the catch-up over a prompt: none, or the last row)
    // stores K and V of every row and attends for the output rows alone; the MoE and the head already run on
    // those. at a 118K prompt on the 395 the draft context took 55 s of attention for all rows (09.10).
    // LLAMA_MTP_ROWS_ALL=1: attend for every row, as before
    static const bool rows_all = [] {
        return llama_fork_env_int("LLAMA_MTP_ROWS_ALL", 0) != 0;
    }();
    ggml_tensor * kq_mask = inp_attn->self_attn_mask.raw;
    const bool manual_ok = !cparams.training && inp_attn->self_k_rot[il] == nullptr && inp_attn->self_v_rot[il] == nullptr &&
        kq_mask != nullptr && kq_mask->ne[2] == 1 && kq_mask->ne[3] == 1 && ggml_is_contiguous(kq_mask);

    // LLAMA_MTP_WINDOW=<cells> (16384; 0: the whole context): the draft attends to the last <cells> cells of its KV
    // only. its dense attention reads the whole context per draft step: on the 395 the step took 3.7 ms at depth 0
    // and 5.6 at ~195K (05, 15.10). the drafts are verified by the target, a window changes the acceptance only. the
    // cells of the draft memory follow the positions (one sequence, filled in order), so the last ones are the
    // nearest. the 395 (15.10 night, chats to 213K): 16384 against the whole context TG 38.64 / 36.39 / 36.84
    // against 37.08 / 34.76 / 35.37 at 120-160K / 160-200K / 200K+, acceptance 0.719 against 0.723
    // by default (LLAMA_MTP_WINDOW_KV=1, and -1 with several slots) the cache itself is the window (mtp_window_kv) and
    // its mask has the positions; its cells are reused out of order, so the last ones are not the nearest. the view
    // below is for one slot with the whole cache (LLAMA_MTP_WINDOW_KV=-1 or 0).
    // n_kv is padded to a multiple of 256 (llama_kv_cache::get_n_kv, the graph stays the same across ubatches),
    // so its last up to 255 cells are empty: the view starts that much earlier and takes the window and up to 255
    // older cells. a view of the last <cells> of n_kv lost up to 255 cells of the window, and a window below the
    // padding could hold no cell in use at all (24.10). the window KV is the exact window
    static constexpr int64_t mtp_window_pad = 255;
    const int64_t mtp_window = llama_model_qwen4exp_fork::mtp_window();
    // the cache as it was made, not the rule again
    const bool window_kv = inp_attn->mctx->get_n_swa_fork() > 0;
    ggml_tensor * k_all = inp_attn->mctx->get_k(ctx0, il);
    ggml_tensor * v_all = inp_attn->mctx->get_v(ctx0, il);
    const bool windowed = mtp_window > 0 && !window_kv && manual_ok && cparams.n_seq_max == 1 && kq_mask->ne[0] > mtp_window + mtp_window_pad &&
        k_all->ne[2] == kq_mask->ne[0] && v_all->nb[1] <= v_all->nb[2];

    rows_only = manual_ok && ((!rows_all && inp_out_ids != nullptr && inp_out_ids->ne[0] < n_tokens) || windowed);

    if (rows_only) {
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));

        const int64_t n_out = inp_out_ids ? inp_out_ids->ne[0] : n_tokens;

        ggml_tensor * q_out = ggml_reshape_2d(ctx0, Qcur, n_embd_head*n_head, n_tokens);
        if (inp_out_ids) {
            q_out = ggml_get_rows(ctx0, q_out, inp_out_ids);
            gate  = ggml_get_rows(ctx0, gate, inp_out_ids);
        }

        if (n_out > 0) {
            // the mask rows of the output tokens; get_rows of an f16 source gives f32, the attention reads f16
            ggml_tensor * mask_out = ggml_reshape_2d(ctx0, kq_mask, kq_mask->ne[0], kq_mask->ne[1]);
            if (inp_out_ids) {
                mask_out = ggml_get_rows(ctx0, mask_out, inp_out_ids);
            }
            ggml_tensor * k = k_all;
            ggml_tensor * v = v_all;
            if (windowed) {
                const int64_t n_kv  = kq_mask->ne[0];
                const int64_t n_win = mtp_window + mtp_window_pad;
                const int64_t off   = n_kv - n_win;
                k = ggml_view_4d(ctx0, k_all, k_all->ne[0], k_all->ne[1], n_win, k_all->ne[3], k_all->nb[1], k_all->nb[2], k_all->nb[3], off*k_all->nb[2]);
                v = ggml_view_4d(ctx0, v_all, v_all->ne[0], v_all->ne[1], n_win, v_all->ne[3], v_all->nb[1], v_all->nb[2], v_all->nb[3], off*v_all->nb[2]);
                mask_out = ggml_cont(ctx0, ggml_view_2d(ctx0, mask_out, n_win, n_out, mask_out->nb[1], off*ggml_element_size(mask_out)));
            }
            if (mask_out->type != GGML_TYPE_F16) {
                mask_out = ggml_cast(ctx0, mask_out, GGML_TYPE_F16);
            }

            cur = build_attn_mha(ggml_reshape_3d(ctx0, q_out, n_embd_head, n_head, n_out),
                    k, v, mask_out, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        } else {
            // no output row: the rows below are empty and nothing reads the attention
            cur = q_out;
        }
    } else {
        cur = build_attn(inp_attn,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cb(cur, "mtp_attn_gated", il);

    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    if (inp_out_ids) {
        if (!rows_only) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, inject, il);
    cb(res_hc, "mtp_hc_attn_post", il);

    // MoE, identical to the trunk's build_layer_ffn
    cur = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject,
            &inject, il);
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, inject, il);
    cb(res_hc, "mtp_hc_ffn_post", il);

    // The next draft step re-enters here, so export the wide stream before it is collapsed.
    // As in the trunk, export the combine result rather than a reshape view of it.
    cb(res_hc, "h_nextn", -1);
    res->t_h_nextn = res_hc;

    // the head's own mixer collapses the streams and doubles as the output norm
    cur = build_hc_mix(res_hc,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "mtp_hc_head", -1);

    // deliberately no res->t_embd: it would be n_embd wide while the context sizes its
    // embedding buffer by n_embd_out (the wide stream). The driver reads t_h_nextn instead.

    // LLAMA_MTP_VOCAB: the logits of the subset, -inf for the other tokens (see mtp_vocab_for). not with an adapter on
    // the LM head, which the copy of its rows would leave out
    auto * sub = (loras && !loras->empty()) ? nullptr :
            static_cast<const llama_model_qwen4exp_fork &>(model).mtp_vocab_for(head_src.output);
    if (sub) {
        ggml_tensor * logits_sub = build_lora_mm(sub->w, cur);
        cb(logits_sub, "mtp_vocab_logits", -1);

        const int64_t n_vocab = head_src.output->ne[1];
        const int64_t n_out   = logits_sub->ne[1];

        // in place: one [n_vocab, n_out] tensor, as the full head has
        ggml_tensor * logits = ggml_fill_inplace(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_out), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, logits_sub, 1,        sub->cap, n_out),
                ggml_reshape_3d(ctx0, sub->ids,   sub->cap, 1,        1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_out);

        res->add_input(std::make_unique<llm_graph_input_mtp_vocab_fork>(sub, sched));
    } else {
        cur = build_lora_mm(head_src.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp_fork::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // a merged [qkv | z] weight (newer files): one matmul, the parts copied out for the nodes that take them whole
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_qkv, qkvz->ne[1], qkvz->nb[1], 0));
        qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, n_qkv, n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_cont(ctx0, ggml_view_2d(ctx0, qkvz, n_z, qkvz->ne[1], qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv)));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// 12.11: whether the indexer of a unified cache scores each slice of the ubatch against the blocks of its own sequences
// (qsa_plan, set_input_qsa rows), and the length of the lists; 0: against all blocks. the lists cost a gather of the
// listed keys per layer (a read, a write and the read of the indexer: 3 per listed block and slice) against one read of
// every key, and each pair of a token and a scored block costs about 0.12 of a key read in the indexer, its top-k and the
// bias the host fills (395: a key of 256 bytes at ~200 GB/s; a pair ~1 KFLOP of the indexer and 4 passes of 4 bytes of
// top-k). so a prompt takes the lists whenever its sequence holds fewer blocks than the cache, a decode of a few tokens
// when its sequences hold well under half. a list holds at least the selection, as top-k needs that many entries, and
// is padded to LLAMA_QSA_ROWS_PAD (256) blocks, so the graph holds still while the sequences grow. LLAMA_QSA_ROWS=2: the
// lists whenever they fit (tests), 0: never. one_group: a single slice only. Vulkan scores one group on its head matmul
// (qsa_use_lid) and several with the matmuls in the graph, which round differently, so there several slices would
// change the selection against the scores over all blocks
static int64_t qsa_rows_width(const llama_memory_hybrid_idx_fork::qsa_plan & plan, int64_t n_blocks, int64_t width_blk, int64_t n_tokens,
        bool one_group) {
    static const int64_t mode = llama_fork_env_int("LLAMA_QSA_ROWS", 1);
    static const int64_t pad  = std::max<int64_t>(1, llama_fork_env_int("LLAMA_QSA_ROWS_PAD", 256));
    if (mode == 0 || plan.n_slices == 0 || n_tokens % plan.n_slices != 0 || (one_group && plan.n_slices > 1)) {
        return 0;
    }
    const int64_t n_rows = std::max<int64_t>(width_blk, ((int64_t) plan.n_own_max + pad - 1)/pad*pad);
    if (n_rows >= n_blocks) {
        return 0;
    }
    if (mode == 2) {
        return n_rows;
    }
    const double c = 0.12;
    return (double) n_rows*(3.0*plan.n_slices + c*n_tokens) < (double) n_blocks*(1.0 + c*n_tokens) ? n_rows : 0;
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
class llama_model_qwen4exp_fork::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_fork_context * mctx, uint32_t ratio, bool blk_bias, bool causal_attn) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias), causal_attn(causal_attn) {}
    virtual ~llm_graph_input_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);

        if (bypass) {
            // the indexer was skipped, so nothing but k_idxs was ever built or allocated
            return;
        }

        mctx->set_input_qsa(cell_blk, blk_cells, bias, rows, ubatch, ratio, blk_bias, causal_attn);
        mctx->set_input_qsa_dirty(dirty_cells, dirty_pos, dirty_rows, ratio);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_fork_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv     = idx->get_n_kv();
        const int64_t n_stream = mctx->get_n_stream();
        const int64_t n_blocks = (n_kv + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        res &= k_idxs->ne[0] == params.ubatch.n_tokens;

        // the graph keeps the indexer only while the budget fails to cover the cache
        const int64_t width     = std::min<int64_t>(n_kv, budget);
        const int64_t width_blk = std::min<int64_t>(n_blocks, (width + ratio - 1)/ratio);

        res &= bypass == (blk_bias ? width_blk >= n_blocks : width >= n_kv);

        if (bypass) {
            return res;
        }

        if (cell_blk) {
            res &= cell_blk->ne[0] == n_kv;
            res &= cell_blk->ne[1] == n_stream;
        }

        if (blk_cells) {
            res &= blk_cells->ne[0] == (int64_t) ratio*n_blocks;
            res &= blk_cells->ne[1] == n_stream;
        }

        const auto plan = mctx->qsa_prepare(&params.ubatch, ratio, blk_bias, rows_one_group ? 1 : UINT32_MAX);

        // the block lists of the slices, decided again for this ubatch (qsa_rows_width)
        const int64_t n_rows_cur = blk_bias && n_stream == 1 ?
            qsa_rows_width(plan, n_blocks, width_blk, params.ubatch.n_tokens, rows_one_group) : 0;
        const int64_t n_grp_cur  = n_rows_cur > 0 ? (int64_t) plan.n_slices : n_stream;

        res &= n_rows_cur == n_rows;
        res &= (rows != nullptr) == (n_rows > 0);
        if (rows) {
            res &= rows->ne[0] == n_rows && rows->ne[1] == n_grp_cur;
        }

        if (bias) {
            res &= bias->ne[0] == (blk_bias ? (n_rows_cur > 0 ? n_rows_cur : n_blocks) : n_kv);
            res &= bias->ne[1] == params.ubatch.n_tokens/n_grp_cur;
            res &= bias->ne[2] == n_grp_cur;
        }

        // how many block keys this pass has to rebuild decides the shape of the dirty list
        res &= dirty_rows->ne[0] == (int64_t) plan.n_dirty;
        res &= dirty_rows->ne[1] == n_stream;

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream], only without blk_bias
    ggml_tensor * blk_cells = nullptr;   // I32 [ratio*n_blocks, n_stream], only with blk_bias
    ggml_tensor * bias      = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]; with rows [n_rows, n_tokens/n_grp, n_grp]

    // the blocks the indexer scores per slice of the ubatch (qsa_rows_width), only with rows
    ggml_tensor * rows      = nullptr;   // I32 [n_rows, n_grp]
    ggml_tensor * rows_3d   = nullptr;   // I32 [1, n_rows, n_grp], the view of the list-to-block lookup
    int64_t       n_rows    = 0;
    int64_t       n_grp     = 1;         // the slices with rows
    bool          rows_one_group = false; // see qsa_rows_width

    // the blocks whose pooled key this pass rebuilds, padded to a size that holds still
    ggml_tensor * dirty_cells = nullptr; // I32 [ratio*n_dirty, n_stream]
    ggml_tensor * dirty_pos   = nullptr; // I32 [4*n_dirty*n_stream]
    ggml_tensor * dirty_rows  = nullptr; // I32 [n_dirty, n_stream], rows of the pool view

    // the views of the inputs that every layer of this ratio reads, built once by the first layer: an input sits on the
    // CPU, and the scheduler copies each distinct source of a node on another backend, so a view per layer was a copy
    // per layer (see qsa_kq_mask_rows)
    ggml_tensor * blk_cells_3d = nullptr; // I32 [ratio, n_blocks, n_stream]
    ggml_tensor * bias_lid     = nullptr; // F16 [n_blocks, n_tokens/n_stream, 1, n_stream], the lightning indexer's mask

    // when the budget covers the cache the indexer is skipped and only k_idxs is built
    bool    bypass = false;
    int64_t budget = 0;

    const llama_memory_hybrid_idx_fork_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;

    // this is fixed for the graph's lifetime, as causal_attn is part of the reuse key (llm_graph_params::allow_reuse)
    const bool causal_attn;
};

// the rule of the KQ mask is one rule over the rows of a ubatch: a cell is visible to a row when the row's sequence
// holds it and the cell's position is not above the row's, with the M-RoPE tie-break where the positions are equal (the
// tokens of an image share one temporal position, the cells of a text ubatch do not). it does not look at whether a row
// holds a token or an embedding, so a ubatch of either, or of both mixed (25.11), takes the mask values from positions
//
// what bars them: several sequences of a unified cache in one ubatch, where each sequence gets a range of positions of
// its own (qsa_pos_multi, 23.10) unless a cell is held by two sequences (qsa_pos_multi_ok: the dense mask then)
//
// whether the tie-break of the equal positions has to be built at all: see qsa_pos_2d_needed. it costs two reads of the
// cache per cell and a few ops per pair, which text alone does not need
static bool qsa_mask_tie(const llama_memory_hybrid_idx_fork_context * mctx, const llama_ubatch & ubatch) {
    return ubatch.is_pos_2d() && mctx->qsa_pos_2d_needed(&ubatch);
}

static bool qsa_pos_multi(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return cparams.kv_unified && ubatch.n_seqs_unq > 1;
}

// the mask values of the cells QSA picks, from positions instead of the dense KQ mask (see build_attn_qsa): the position
// of every attention cell of a stream's sequence (+inf for the rest), the position of every token, and the -inf that
// fills the mask before the picked cells get their values
class llama_model_qwen4exp_fork::llm_graph_input_qsa_pos : public llm_graph_input_i {
public:
    explicit llm_graph_input_qsa_pos(const llama_memory_hybrid_idx_fork_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_qsa_pos() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_qsa_pos(cell_pos, tok_pos, tok_half, cell_y, cell_x, tok_y, tok_x, ubatch);

        if (dbg) {
            check_against_mask(ubatch);
        }

        // with LLAMA_QSA_FA_LIST no mask is filled and nothing reads the -inf, so it is never allocated
        if (neg_inf->buffer) {
            const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
            ggml_backend_tensor_set(neg_inf, &drop, 0, sizeof(drop));
        }
    }

    // LLAMA_QSA_MASK_DBG=2: fill the dense KQ mask of the same ubatch on the host and compare it with what the
    // positions say, pair by pair (the instrument that looks for the difference of the two on the image ubatches)
    void check_against_mask(const llama_ubatch * ubatch) const {
        if (!dbg_mask || !dbg_mask->raw || !dbg_mask->raw->buffer) {
            return;
        }
        if (dbg_mask->rows) {
            // the mask of a fused pass covers the cell lists of the rows, not the cells: the columns of the
            // comparison would name the wrong cells. the mask of the QSA path does not use rows (the dense mask
            // of the field config is n_kv x n_batch); say so once instead of comparing the wrong pairs
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                LLAMA_LOG_WARN("%s: the mask takes rows of a fused pass, the comparison of the positions is off\n", __func__);
            }
            return;
        }

        // the reference of the dense path, filled here rather than read as the attention input filled it, so that
        // the order of the inputs of the graph cannot decide what the comparison sees
        mctx->get_attn()->set_input_attn_mask(*dbg_mask, ubatch, true);

        const int64_t n_kv  = cell_pos->ne[1];
        const int64_t n_ns  = cell_pos->ne[3];
        const int64_t n_tps = ubatch->n_tokens / n_ns;

        const float * cpos = (const float *) cell_pos->data;
        const float * tpos = (const float *) tok_pos->data;
        const float * chlf = tok_half ? (const float *) tok_half->data : nullptr;
        const float * cy   = cell_y   ? (const float *) cell_y->data   : nullptr;
        const float * cx   = cell_x   ? (const float *) cell_x->data   : nullptr;
        const float * ty   = tok_y    ? (const float *) tok_y->data    : nullptr;
        const float * tx   = tok_x    ? (const float *) tok_x->data    : nullptr;

        const ggml_fp16_t * mdense = (const ggml_fp16_t *) dbg_mask->raw->data;
        const int64_t       ne0    = dbg_mask->raw->ne[0];

        uint64_t n_diff = 0;

        for (int64_t s = 0; s < n_ns; ++s) {
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t i = s*n_tps + ii;

                for (int64_t j = 0; j < n_kv && j < ne0; ++j) {
                    const float pc = cpos[s*n_kv + j];
                    const float pt = tpos[i];

                    // the same as the graph: step(cell - token) with the tie of the equal positions added before it
                    float x = pc - pt;
                    if (chlf) {
                        x = fabsf(x) - chlf[i];
                    }

                    float tie = 0.0f;
                    if (cy) {
                        tie = 2.0f*(cy[s*n_kv + j] - ty[i]) + (cx[s*n_kv + j] > tx[i] ? 1.0f : 0.0f) > 0.0f ? 1.0f : 0.0f;

                        if (chlf) {
                            tie *= pc - pt + 0.25f > 0.0f ? 1.0f : 0.0f;
                        }
                    }

                    const bool mine = !(x + tie > 0.0f);
                    const bool dens = ggml_fp16_to_fp32(mdense[ne0*i + j]) == 0.0f;

                    if (mine != dens) {
                        if (n_diff < 6) {
                            LLAMA_LOG_WARN("%s: row %d of %d, cell %d: the mask %d, the positions %d | cell p %g y %g x %g | row p %g y %g x %g | seq %d\n",
                                    __func__, (int) i, (int) ubatch->n_tokens, (int) j, (int) dens, (int) mine,
                                    pc, cy ? cy[s*n_kv + j] : 0.0f, cx ? cx[s*n_kv + j] : 0.0f,
                                    pt, ty ? ty[i] : 0.0f, tx ? tx[i] : 0.0f, (int) ubatch->seq_id[i][0]);
                        }
                        n_diff++;
                    }
                }
            }
        }

        // printed also when it is clean: the instrument has to say that it looked at the ubatch. the running totals go
        // on every line, so that the last line of a log also tells what the instrument did not look at at all
        static std::atomic<uint64_t> dbg_pairs { 0 };
        static std::atomic<uint64_t> dbg_diff  { 0 };
        static std::atomic<uint64_t> dbg_rows  { 0 };

        const uint64_t n_pairs  = (uint64_t) n_ns*n_tps*n_kv;
        const uint64_t all      = dbg_pairs.fetch_add(n_pairs) + n_pairs;
        const uint64_t all_diff = dbg_diff.fetch_add(n_diff)    + n_diff;
        const uint64_t all_rows = dbg_rows.fetch_add(1)         + 1;

        if (n_diff || ubatch->n_tokens >= 8) {
            LLAMA_LOG_WARN("%s: %llu of %llu pairs differ, a ubatch of %d tokens (embd %d, mixed %d, tie %d); %llu ubatches, %llu pairs, %llu differ\n", __func__,
                    (unsigned long long) n_diff, (unsigned long long) n_pairs,
                    (int) ubatch->n_tokens, ubatch->embd != nullptr, ubatch->is_mixed(), cy ? 1 : 0,
                    (unsigned long long) all_rows, (unsigned long long) all, (unsigned long long) all_diff);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_fork_context *>(params.mctx);

        const int64_t n_stream = mctx->get_n_stream();

        bool res = qsa_mask_tie(mctx, params.ubatch) == (cell_y != nullptr); // the rule of the equal positions takes four more inputs and five more ops

        // the ranges of several sequences in one stream take one more input and two more ops
        const bool multi = qsa_pos_multi(params.cparams, params.ubatch);
        res &= multi == (tok_half != nullptr);
        res &= !multi || mctx->qsa_pos_multi_ok(&params.ubatch);

        res &= params.ubatch.n_tokens % n_stream == 0;
        res &= cell_pos->ne[1] == (int64_t) mctx->get_attn()->get_n_kv();
        res &= cell_pos->ne[3] == n_stream;
        res &= tok_pos->ne[2] == params.ubatch.n_tokens/n_stream;

        return res;
    }

    ggml_tensor * cell_pos = nullptr; // F32 [1, n_kv, 1, n_stream]
    ggml_tensor * tok_pos  = nullptr; // F32 [1, 1, n_tokens/n_stream, n_stream]; the mid of a range with several sequences
    ggml_tensor * tok_half = nullptr; // F32 [1, 1, n_tokens/n_stream, n_stream]: the half width, only with several sequences
    ggml_tensor * cell_y   = nullptr; // F32 [1, n_kv, 1, n_stream]: the (y, x) of the rule of the equal positions, only
    ggml_tensor * cell_x   = nullptr; //        with an M-RoPE model that has a row with y != x (see qsa_mask_tie)
    ggml_tensor * tok_y    = nullptr; // F32 [1, 1, n_tokens/n_stream, n_stream]
    ggml_tensor * tok_x    = nullptr; // F32 [1, 1, n_tokens/n_stream, n_stream]
    ggml_tensor * neg_inf  = nullptr; // F16 [1, 1, 1, 1]

    // LLAMA_QSA_MASK_DBG=2: the KQ mask of the attention input of this graph, which the check fills and reads. a view
    // of it is what makes the scheduler give the mask a buffer in this mode (see build_attn_qsa)
    const llm_attn_mask * dbg_mask = nullptr;
    bool                  dbg      = false;

    const llama_memory_hybrid_idx_fork_context * mctx;
};

// the lightning indexer for the block scores. its CUDA and Vulkan kernels take a head size of 128.
// 08.10, 395 (Vulkan): a 4096-token prompt 6 percent slower than MUL_MAT_HEADSUM, with a larger compute buffer; a
// decode step at 122880 0.77 ms faster. Since 31.10 the Vulkan op runs on the head matmul at every token count
// (ggml_vk_fork_lid_headsum: 4 heads, one stream) and its bias is one input: the 395 (31.10 evening) had the same prompt
// and verify speed as with the head matmul in the graph (742 t/s at 252161 tokens, a verify of 4 tokens 55.6 ms), the
// same KL, and a compute buffer of 2704 against 4124 MiB; the Mac (01.11, test models with 4 heads) the same block
// selection and logits bit for bit. So Vulkan takes it where it runs on the head matmul, and the head matmul in the
// graph elsewhere (lightning_indexer.comp is slower); every other backend takes the lightning indexer (3090: the prompt
// the same, TG +1.7 percent). LLAMA_QSA_LID=1: always, 0: never
static bool qsa_use_lid(int64_t idx_dim, int64_t n_idx_h, int64_t n_tps, int64_t n_stream, bool is_vulkan) {
    GGML_UNUSED(n_tps);
    static const int mode = [] {
        // unset (or -1): the default of the backend
        const int64_t v = llama_fork_env_int("LLAMA_QSA_LID", -1);
        return v < 0 ? -1 : (int) (v != 0);
    }();
    if (idx_dim != 128 || mode == 0) {
        return false;
    }
    return mode == 1 || !is_vulkan || (n_idx_h == 4 && n_stream == 1);
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_fork_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    GGML_ASSERT(r > 0);

    const int64_t n_blocks = (n_kv + r - 1)/r;

    // the reference returns indexer_top_k + compress_ratio - 1 cells: whole blocks plus the tail
    const int64_t top_k_tok = hparams.indexer_top_k;
    const int64_t width     = std::min<int64_t>(n_kv, top_k_tok + r - 1);
    const int64_t width_blk = std::min<int64_t>(n_blocks, (width + r - 1)/r);

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask, so it opts out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        !hparams.use_alibi;

    // when the budget already covers the cache, top_k names every cell and set_rows restores the
    // whole mask, which leaves the plain causal mask: the scoring below cannot change the result.
    // only k_idxs is built then - a tensor no node reads is never allocated, so building the rest
    // would leave set_input writing into null buffers.
    const bool bypass = blk_bias ? width_blk >= n_blocks : width >= n_kv;

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, blk_bias, cparams.causal_attn);

        qsa->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        qsa->bypass = bypass;
        qsa->budget = top_k_tok + r - 1;

        if (!bypass) {
            // only one of the two is ever read: the per-block selection turns chosen blocks back
            // into cells, the per-cell one spreads a block score over its cells. an input no node
            // reads is never allocated, so building both would leave set_input writing into null
            if (blk_bias) {
                qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);

                ggml_set_input(qsa->blk_cells);
            } else {
                qsa->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);

                ggml_set_input(qsa->cell_blk);
            }

            // the lightning indexer takes the per-block bias as its f16 mask, see the scores below
            ggml_backend_dev_t dev_l = model.dev_layer(il);
            const bool vk_l = qwen4exp_dev_is_vulkan(dev_l);

            const auto plan = mctx_hyb->qsa_prepare(&ubatch, (uint32_t) r, blk_bias, vk_l ? 1 : UINT32_MAX);

            // the block list of each slice of the ubatch, when it pays (qsa_rows_width)
            qsa->rows_one_group = vk_l;
            qsa->n_rows = blk_bias && n_stream == 1 ? qsa_rows_width(plan, n_blocks, width_blk, n_tokens, vk_l) : 0;
            qsa->n_grp  = qsa->n_rows > 0 ? (int64_t) plan.n_slices : n_stream;
            if (qsa->n_rows > 0) {
                qsa->rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, qsa->n_rows, qsa->n_grp);

                ggml_set_input(qsa->rows);

                // once per process, so that a log shows the lists at work; WARN, as the server shows no INFO of llama
                static std::atomic<bool> logged { false };
                if (!logged.exchange(true)) {
                    LLAMA_LOG_WARN("%s: QSA scores the blocks of each slice's own sequences: %lld slices, lists of %lld of %lld "
                            "blocks (LLAMA_QSA_ROWS=0: all blocks)\n", __func__, (long long) qsa->n_grp, (long long) qsa->n_rows,
                            (long long) n_blocks);
                }
            }

            const int64_t n_tpg = n_tokens/qsa->n_grp;

            qsa->bias = ggml_new_tensor_3d(ctx0, blk_bias && qsa_use_lid(idx_dim, n_idx_h, n_tpg, qsa->n_grp, vk_l) ? GGML_TYPE_F16 : GGML_TYPE_F32,
                    blk_bias ? (qsa->n_rows > 0 ? qsa->n_rows : n_blocks) : n_kv, n_tpg, qsa->n_grp);

            ggml_set_input(qsa->bias);

            // the pooled block keys are kept across passes, so only the moved ones are rebuilt
            const int64_t n_dirty = plan.n_dirty;

            qsa->dirty_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_dirty, n_stream);
            qsa->dirty_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_dirty*n_stream);
            qsa->dirty_rows  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_dirty, n_stream);

            ggml_set_input(qsa->dirty_cells);
            ggml_set_input(qsa->dirty_pos);
            ggml_set_input(qsa->dirty_rows);
        }

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // the indexer scores n_cols blocks for each of the n_tpg tokens of n_grp groups: the streams, or with rows the slices
    // of the ubatch against their lists (one stream then)
    const int64_t n_rows = bypass ? 0 : inp->n_rows;
    const int64_t n_grp  = n_rows > 0 ? inp->n_grp : n_stream;
    const int64_t n_cols = n_rows > 0 ? n_rows : n_blocks;
    const int64_t n_tpg  = n_tokens/n_grp;
    GGML_ASSERT(n_rows == 0 || n_stream == 1);

    // the per-block selection: the top width_blk blocks of each token, turned back into cells
    auto select_blocks = [&](ggml_tensor * score) {
        ggml_tensor * top_k_blk = ggml_top_k(ctx0, score, width_blk);

        ggml_tensor * ids = ggml_reshape_2d(ctx0, top_k_blk, width_blk*n_tpg, n_grp);
        if (n_rows > 0) {
            // places in the lists of the slices, turned into blocks
            if (!inp->rows_3d) {
                inp->rows_3d = ggml_reshape_3d(ctx0, inp->rows, 1, n_rows, n_grp);
            }
            ids = ggml_get_rows(ctx0, inp->rows_3d, ids);
            ids = ggml_reshape_2d(ctx0, ids, width_blk*n_tps, n_stream);
        }

        // blk_cells row b lists the cells of block b, so this turns the chosen blocks into cells
        // an i32 source keeps get_rows in i32, which is what the mask build wants
        if (!inp->blk_cells_3d) {
            inp->blk_cells_3d = ggml_reshape_3d(ctx0, inp->blk_cells, r, n_blocks, n_stream);
        }
        ggml_tensor * gathered = ggml_get_rows(ctx0, inp->blk_cells_3d, ids);

        // [r, width_blk*n_tps, n_stream] -> [n_top_k, n_batch, 1, n_stream], as build_attn_qsa reads it
        ggml_tensor * top_k = ggml_reshape_4d(ctx0, gathered, r*width_blk, n_tps, 1, n_stream);

        cb(top_k, "indexer_top_k", il);

        // into the graph here, so the indexer runs and frees its block scores (n_blocks x n_tps f32, 1 GiB at 262144 x
        // 4096) before the attention builds its mask. reached only through the attention, the selection came after
        // the -inf fill of the mask and both were alive at once: the 395 compute buffer took +4.5 GiB with the
        // lightning indexer (08.10 and 12.10), where the matmul path had its score in the graph already
        ggml_build_forward_expand(gf, top_k);

        return top_k;
    };

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    // the indexer keys still have to reach the cache, so the bypass returns only after cpy_k
    if (bypass) {
        return nullptr;
    }

    // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il);
    k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);

    // the pooled keys of a block only change where its cells do, so the whole set is kept in the
    // memory module and this pass rebuilds the dirty ones. set_input pads the list to a size that
    // holds still, so the graph stays reusable
    const int64_t n_dirty = inp->dirty_rows->ne[0];

    // gathers per stream: dirty_cells row s indexes stream s's own cells
    ggml_tensor * members = ggml_get_rows(ctx0, k_all, inp->dirty_cells);
    members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_dirty, n_stream);

    // mean over the block members; r is small, so summing slices beats a transpose plus sum_rows.
    // the slices stay views: add takes its own strides on every backend, while materializing them
    // costs a read and a write of the whole gather per slice
    std::vector<ggml_tensor *> slices(r);
    for (int64_t i = 0; i < r; ++i) {
        slices[i] = ggml_view_3d(ctx0, members, idx_dim, n_dirty, n_stream,
                members->nb[2], members->nb[3], i*members->nb[1]);

        // the views go into the graph first, so the adds below end up next to each other.
        // vulkan folds a run of adds into one multi_add, and a view in between cuts the run
        ggml_build_forward_expand(gf, slices[i]);
    }

    ggml_tensor * vals = slices[0];
    for (int64_t i = 1; i < r; ++i) {
        vals = ggml_add(ctx0, vals, slices[i]);
    }

    // a one-member block leaves vals a view, and scale wants a contiguous source
    if (!ggml_is_contiguous(vals)) {
        vals = ggml_cont(ctx0, vals);
    }

    vals = ggml_scale(ctx0, vals, 1.0f/(float) r);
    cb(vals, "indexer_k_pooled", il);

    // count blocks along ne1: rms_norm launches gridDim.y = ne2, capped at 65535, and 262144/4 = 65536
    vals = ggml_reshape_3d(ctx0, vals, idx_dim, n_dirty*n_stream, 1);
    vals = build_norm(vals, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
    vals = ggml_reshape_3d(ctx0, vals, idx_dim, 1, n_dirty*n_stream);
    vals = ggml_rope_multi(ctx0, vals, inp->dirty_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    // store the rebuilt keys, then read the whole range back through the store: the read is a
    // view of it, so nothing below can be scheduled before the write
    ggml_tensor * pool = mctx_hyb->get_pool(ctx0, il);
    GGML_ASSERT(pool != nullptr);

    const int64_t n_pool = pool->ne[1];

    pool = ggml_set_rows(ctx0,
            ggml_reshape_2d(ctx0, pool, idx_dim, n_pool*n_stream),
            ggml_reshape_2d(ctx0, vals, idx_dim, n_dirty*n_stream),
            ggml_reshape_1d(ctx0, inp->dirty_rows, n_dirty*n_stream));

    // blocks past the live ones keep an old key. they are never picked on their score: the bias
    // hides a block with no cells, and always takes one whose cells no block pools
    cb(pool, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h*n_tpg, n_grp);

    // rows: the keys of the listed blocks of each slice, in the type of the pool, so that the indexer gets the values it
    // read in place before (get_rows hands out f32)
    ggml_tensor * k_rows = nullptr;
    if (n_rows > 0) {
        k_rows = ggml_get_rows(ctx0, pool, ggml_reshape_1d(ctx0, inp->rows, n_rows*n_grp));
        if (k_rows->type != pool->type) {
            k_rows = ggml_cast(ctx0, k_rows, pool->type);
        }
        cb(k_rows, "indexer_k_rows", il);
    }

    ggml_backend_dev_t dev = model.dev_layer(il);

    // the lightning indexer computes sum_h relu(q_h.k) + mask in one op: one [n_blocks, n_tokens] f32 output and an
    // f16 bias, where the matmul paths below hold a score per head (a head score is 1 GiB at n_kv 262144 with a
    // 4096-token ubatch). the reference sums the heads unweighted, so the weights are 1 (upstream scales by
    // 1/sqrt(d), which keeps the ranking). LLAMA_QSA_LID=0: the matmul paths
    ggml_tensor * bias = inp->bias;
    if (blk_bias && bias->type == GGML_TYPE_F16) {
        ggml_tensor * q4 = ggml_reshape_4d(ctx0, q, idx_dim, n_idx_h, n_tpg, n_grp);
        ggml_tensor * k4 = n_rows > 0 ? ggml_reshape_4d(ctx0, k_rows, idx_dim, 1, n_rows, n_grp) :
            ggml_view_4d(ctx0, pool, idx_dim, 1, n_blocks, n_stream, pool->nb[1], pool->nb[1], n_pool*pool->nb[1], 0);
        ggml_tensor * w  = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_idx_h, n_tpg, 1, n_grp), 1.0f);

        // one view for all layers, as upstream passes its mask input itself: with a view per layer the 395 held 12
        // copies of the bias at once with LLAMA_QSA_LID=1 (512 MiB each at 262144 x 4096, compute buffer 9720 MiB
        // against 3931 for the head matmul, 31.10); with the experts on the CPU (the 3090) each copy was an upload
        if (!inp->bias_lid) {
            inp->bias_lid = ggml_reshape_4d(ctx0, bias, n_cols, n_tpg, 1, n_grp);
        }
        ggml_tensor * m  = inp->bias_lid;

        ggml_tensor * lid = ggml_lightning_indexer(ctx0, q4, k4, w, m); // [n_cols, n_tpg, 1, n_grp]

        if (ggml_backend_dev_supports_op(dev, lid)) {
            ggml_tensor * score = ggml_reshape_3d(ctx0, lid, n_cols, n_tpg, n_grp);
            cb(score, "indexer_score_blocks", il);

            return select_blocks(score);
        }

        // a device without the op reads the same bias in f32 (0, -inf and +inf are exact in f16)
        bias = ggml_cast(ctx0, bias, GGML_TYPE_F32);
    }

    // Vulkan fuses split heads into one matmul with the sum at its store. Other backends batch the heads.
    const bool is_vulkan = qwen4exp_dev_is_vulkan(dev);
    bool split_heads = llama_fork_env_int("LLAMA_QSA_SPLIT_HEADS", is_vulkan ? 1 : 0) != 0;

    // Use the full pool size so reserve and execution choose the same graph at every KV depth.
    const size_t max_size = ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev));
    const size_t score_row_size = ggml_row_size(GGML_TYPE_F32, n_pool);
    if ((uint64_t) n_idx_h*n_tps*n_stream > max_size / score_row_size) {
        split_heads = true;
    }

    std::vector<ggml_tensor *> ks(n_grp);
    for (int64_t s = 0; s < n_grp; ++s) {
        ks[s] = n_rows > 0 ? ggml_view_2d(ctx0, k_rows, idx_dim, n_rows, k_rows->nb[1], s*n_rows*k_rows->nb[1]) :
            ggml_view_2d(ctx0, pool, idx_dim, n_blocks, pool->nb[1], s*n_pool*pool->nb[1]);
    }

    ggml_tensor * score = nullptr;
    if (!split_heads) {
        for (int64_t s = 0; s < n_grp; ++s) {
            ggml_tensor * qs = ggml_view_2d(ctx0, q, idx_dim, n_idx_h*n_tpg, q->nb[1], s*q->nb[2]);
            ggml_tensor * sc = ggml_mul_mat(ctx0, ks[s], qs);
            if (n_grp > 1) {
                sc = ggml_reshape_3d(ctx0, sc, n_cols, n_idx_h*n_tpg, 1);
            }
            score = score ? ggml_concat(ctx0, score, sc, 2) : sc;
        }
        score = ggml_relu(ctx0, score);
        score = ggml_reshape_4d(ctx0, score, n_cols, n_idx_h, n_tpg, n_grp);

        ggml_tensor * summed = nullptr;
        for (int64_t h = 0; h < n_idx_h; ++h) {
            ggml_tensor * head = ggml_view_3d(ctx0, score, n_cols, n_tpg, n_grp, score->nb[2], score->nb[3], h*score->nb[1]);
            summed = summed ? ggml_add(ctx0, summed, head) : ggml_cont(ctx0, head);
        }
        score = summed;
    } else {
        // each head joins the sum right after it is computed: the allocator then holds two head scores at most, not
        // all of them. a head score is 1 GiB at n_kv 262144 with a 4096-token ubatch, and with all four alive the
        // compute buffer of the 395 grew to 10.5 GB and put the device at the edge of its memory (06.10)
        for (int64_t h = 0; h < n_idx_h; ++h) {
            ggml_tensor * head = nullptr;

            for (int64_t s = 0; s < n_grp; ++s) {
                ggml_tensor * qs = ggml_view_2d(ctx0, q, idx_dim, n_tpg, n_idx_h*q->nb[1], s*q->nb[2] + h*q->nb[1]);
                ggml_tensor * sc = ggml_mul_mat(ctx0, ks[s], qs);

                if (n_grp > 1) {
                    sc = ggml_reshape_3d(ctx0, sc, n_cols, n_tpg, 1);
                }
                head = head ? ggml_concat(ctx0, head, sc, 2) : sc;
            }

            head  = ggml_relu(ctx0, head);
            score = score ? ggml_add(ctx0, score, head) : head;
            ggml_build_forward_expand(gf, score);
        }
    }
    cb(score, "indexer_score", il);

    // the per-block bias already says which blocks the query can see at all, so the selection can
    // run on the block scores. expanding them to a score per cell first would cost n_kv floats per
    // token instead of n_blocks, and the same again for the mask add - the bulk of the indexer.
    if (blk_bias) {
        score = ggml_add(ctx0, score, bias);
        cb(score, "indexer_score_blocks", il);

        // the head scores, their sum and the bias add in a row in the graph: a backend can do them in one matmul
        ggml_build_forward_expand(gf, score);

        return select_blocks(score);
    }

    // every token of a block gets the block score; the budget is whole blocks, so top-k cuts on a block boundary
    ggml_tensor * expanded = ggml_get_rows(ctx0,
            ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)), inp->cell_blk);
    expanded = ggml_cont(ctx0, ggml_permute(ctx0, expanded, 1, 0, 2, 3));

    expanded = ggml_add(ctx0, expanded, inp->bias);
    cb(expanded, "indexer_score_tokens", il);

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, expanded, width));

    // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
    top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);

    return top_k;
}

static void qsa_pack_kv(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * k    = dst->src[0];
    const ggml_tensor * v    = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    GGML_ASSERT(mask->type == GGML_TYPE_F16 && ids->type == GGML_TYPE_I32);

    const int64_t width = ids->ne[0];
    const int64_t n_tps = ids->ne[1];
    const size_t k_bytes = k->ne[0]*k->ne[1]*sizeof(ggml_fp16_t);
    const size_t v_bytes = v->ne[0]*v->ne[1]*sizeof(ggml_fp16_t);
    const ggml_fp16_t masked = ggml_fp32_to_fp16(-INFINITY);
    std::vector<int32_t> cells(width);

    for (int64_t i = ith; i < n_tps*ids->ne[3]; i += nth) {
        const int64_t t = i % n_tps;
        const int64_t s = i / n_tps;
        for (int64_t j = 0; j < width; ++j) {
            cells[j] = *(const int32_t *) ((const char *) ids->data + j*ids->nb[0] + t*ids->nb[1] + s*ids->nb[3]);
        }
        // The dense mask visits a cell once, in cell order, even if top_k names it twice.
        std::sort(cells.begin(), cells.end());
        for (int64_t j = 0; j < dst->ne[1]; ++j) {
            char * row = (char *) dst->data + j*dst->nb[1] + t*dst->nb[2] + s*dst->nb[3];
            if (j >= width) {
                memset(row, 0, k_bytes + v_bytes);
                memcpy(row + k_bytes + v_bytes, &masked, sizeof(ggml_fp16_t));
                continue;
            }
            const int32_t cell = cells[j];
            GGML_ASSERT(cell >= 0 && cell < k->ne[2]);
            memcpy(row,           (const char *) k->data + cell*k->nb[2] + s*k->nb[3], k_bytes);
            memcpy(row + k_bytes, (const char *) v->data + cell*v->nb[2] + s*v->nb[3], v_bytes);
            const void * bias = j > 0 && cell == cells[j - 1] ? (const void *) &masked :
                (const char *) mask->data + cell*mask->nb[0] + t*mask->nb[1] + s*mask->nb[3];
            memcpy(row + k_bytes + v_bytes, bias, sizeof(ggml_fp16_t));
        }
    }
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp_fork::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_fork_context * mctx_hyb,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        bool                      kv_host,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    ggml_tensor * k_store;
    ggml_tensor * v_store;
    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        k_store = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        v_store = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
        if (kv_host) {
            ggml_backend_sched_set_tensor_backend(sched, k_store, backend_cpu);
            ggml_backend_sched_set_tensor_backend(sched, v_store, backend_cpu);
        }
        ggml_build_forward_expand(gf, k_store);
        ggml_build_forward_expand(gf, v_store);
    }

    if (kv_host && n_tokens < 32) {
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        k = ggml_view_4d(ctx0, k_store, k->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], k->view_offs);
        v = ggml_view_4d(ctx0, v_store, v->ne[0], v->ne[1], v->ne[2], v->ne[3], v->nb[1], v->nb[2], v->nb[3], v->view_offs);
        GGML_ASSERT(k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
        GGML_ASSERT(k->nb[1] == k->ne[0]*sizeof(ggml_fp16_t) && v->nb[1] == v->ne[0]*sizeof(ggml_fp16_t));

        const int64_t width = GGML_PAD(top_k->ne[0], 256);
        const int64_t n_tps = top_k->ne[1];
        const int64_t ns    = top_k->ne[3];
        const int64_t nk    = k->ne[0]*k->ne[1];
        const int64_t nv    = v->ne[0]*v->ne[1];
        ggml_tensor * args[] = { k, v, top_k, inp->self_attn_mask.raw };
        ggml_tensor * pack = ggml_custom_4d(ctx0, GGML_TYPE_F16, GGML_PAD(nk + nv + 1, 64), width, n_tps, ns,
                args, 4, qsa_pack_kv, GGML_N_TASKS_MAX, nullptr);
        cb(pack, "qsa_kv_pack", il);

        auto extract = [&](int64_t ne0, size_t offset) {
            ggml_tensor * t = ggml_view_4d(ctx0, pack, ne0, width, n_tps, ns, pack->nb[1], pack->nb[2], pack->nb[3], offset);
            t = ggml_cont(ctx0, t);
            ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu);
            return t;
        };
        ggml_tensor * mask = extract(1, (nk + nv)*sizeof(ggml_fp16_t));
        k = ggml_reshape_4d(ctx0, extract(nk, 0), k->ne[0], k->ne[1], width, n_tps*ns);
        v = ggml_reshape_4d(ctx0, extract(nv, nk*sizeof(ggml_fp16_t)), v->ne[0], v->ne[1], width, n_tps*ns);
        mask = ggml_reshape_4d(ctx0, mask, width, 1, 1, n_tps*ns);

        ggml_tensor * cur = build_attn_mha(q_cur, k, v, mask, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cb(cur, "kqv_out", il);
        return cur;
    }

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * kq_mask = inp->self_attn_mask.raw;
    const int64_t n_kv_m  = kq_mask->ne[0];
    const int64_t n_tps_m = kq_mask->ne[1];
    const int64_t n_str_m = kq_mask->ne[3];

    // the mask values of the selected cells. from positions (LLAMA_QSA_MASK_POS, default 1): a cell is visible to a token
    // when the token's sequence holds it and its position is not above the token's, which is what the KQ mask says
    // for a ubatch of tokens or of embeddings, mixed or not, causal, without ALiBi or SWA; several sequences in one
    // stream (the
    // slots of a unified cache) through a range of positions per sequence (qsa_pos_multi). the dense mask then is never
    // built: it took n_kv x n_batch f16 twice, pinned on the host and as its copy on the device (2 GiB each at
    // 262144 x 4096, the 395 11.10), and as much host time to fill and copy per ubatch. otherwise, and with 0, the
    // values are read out of the KQ mask
    static const bool pos_mode = [] {
        return llama_fork_env_int("LLAMA_QSA_MASK_POS", 1) != 0;
    }();
    const bool pos_multi = qsa_pos_multi(cparams, ubatch);
    const bool pos_tie   = qsa_mask_tie(mctx_hyb, ubatch);
    const bool from_pos  = pos_mode && cparams.causal_attn && !hparams.use_alibi && hparams.swa_type == LLAMA_SWA_TYPE_NONE &&
        (!pos_multi || mctx_hyb->qsa_pos_multi_ok(&ubatch));

    // LLAMA_QSA_MASK_DBG=1: which way a ubatch went and, for the dense mask, which door sent it there; printed once
    // per state change (the mask and its copy are the two largest tensors of the graph, n_kv x n_tokens of f16 each)
    static const int mask_dbg = (int) llama_fork_env_int("LLAMA_QSA_MASK_DBG", 0);
    static int mask_dbg_last = -1;

    if (mask_dbg) {
        const int why = (!pos_mode || !cparams.causal_attn || hparams.use_alibi || hparams.swa_type != LLAMA_SWA_TYPE_NONE ? 1 : 0)
            | ( pos_multi && !mctx_hyb->qsa_pos_multi_ok(&ubatch) ? 4 : 0);

        const int now = (from_pos ? 1000 : 0) | (pos_tie ? 16 : 0) | why;

        if (now != mask_dbg_last) {
            mask_dbg_last = now;
            LLAMA_LOG_WARN("%s: %s for a ubatch of %d tokens (embd %d, mixed %d): mode %d, tie %d, ranges %d\n",
                           __func__, from_pos ? "the mask from positions" : "the dense mask", (int) ubatch.n_tokens,
                           ubatch.embd != nullptr, ubatch.is_mixed(), why & 1, pos_tie ? 1 : 0, (why & 4) ? 1 : 0);
        }
    }

    // fork: on Vulkan the attention can take the selected cells and their values as a list (GGML_OP_FLASH_ATTN_LIST):
    // no -inf mask of n_kv x n_batch (2 GiB at 262144 x 4096), no set_rows into it and no pre-pass of the sparse path
    // that finds the cells in it again; on the 395 (13.10, 122880, ubatch 4096) the pre-pass took ~90 ms and the fill
    // of the mask 52 ms, both growing with the depth. only where Vulkan takes the sparse path anyway (KV at least
    // 2 x n_top_k and 4096), the dense attention over the mask is faster below (13.10: dense 821.7 against 878.2 t/s
    // at depth 4096, equal at 2048). 13.10 on the 395: PP at 122880 810.4 against 781.8 t/s, the attention 810 against
    // 909 ms, the mask fill 52 -> 3 ms, TG 25.74 against 25.39, KLD 0.015593 against 0.015741, FLASH_ATTN_LIST 7/7;
    // the compute buffer stays (its peak is in the indexer). LLAMA_QSA_FA_LIST: 1 = on (default), 0 = the mask
    static const int list_mode = [] {
        return (int) llama_fork_env_int("LLAMA_QSA_FA_LIST", 1);
    }();
    // LLAMA_QSA_FA_LIST_MIN: the KV size from which, -1 (default) = the sparse threshold of Vulkan above
    static const int64_t list_min = [] {
        return llama_fork_env_int("LLAMA_QSA_FA_LIST_MIN", -1);
    }();
    bool use_list = false;
    // A partial final block can need repeated live cells when every cache cell is occupied.
    // the gate looks at the backend only. Vulkan refuses FLASH_ATTN_LIST on coopmat2 devices (NVIDIA,
    // ggml_backend_vk_device_supports_op: only the scalar and coopmat1 paths walk the list), and the scheduler then
    // runs the attention of every such layer on the CPU: right, but slow. TODO: a coopmat2 list path, or ask
    // ggml_backend_dev_supports_op() with a probe node here and keep the mask when the device refuses
    if (list_mode == 1 && from_pos && cparams.flash_attn && n_kv_m % hparams.dsv4_compress_ratios[il] == 0) {
        ggml_backend_dev_t dev_l = model.dev_layer(il);
        const bool vk_l = qwen4exp_dev_is_vulkan(dev_l);
        use_list = vk_l && n_kv_m >= (list_min >= 0 ? list_min : std::max<int64_t>(4096, 2*top_k->ne[0]));
    }

    ggml_tensor * kq_mask_all = nullptr;
    ggml_tensor * kept        = nullptr;

    // the values go into the graph before the mask they are scattered into (see the expand below): the -inf mask is
    // the largest tensor of the layer and should be the last thing allocated before the attention
    if (from_pos) {
        if (!qsa_pos_inp) {
            auto pos_inp = std::make_unique<llm_graph_input_qsa_pos>(mctx_hyb);

            pos_inp->cell_pos = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_kv_m, 1, n_str_m);
            pos_inp->tok_pos  = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, n_tps_m, n_str_m);
            pos_inp->neg_inf  = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, 1, 1, 1, 1);

            ggml_set_input(pos_inp->cell_pos);
            ggml_set_input(pos_inp->tok_pos);
            ggml_set_input(pos_inp->neg_inf);

            if (pos_multi) {
                pos_inp->tok_half = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, n_tps_m, n_str_m);
                ggml_set_input(pos_inp->tok_half);
            }

            if (pos_tie) {
                pos_inp->cell_y = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_kv_m, 1, n_str_m);
                pos_inp->cell_x = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_kv_m, 1, n_str_m);
                pos_inp->tok_y  = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, n_tps_m, n_str_m);
                pos_inp->tok_x  = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, 1, n_tps_m, n_str_m);

                ggml_set_input(pos_inp->cell_y);
                ggml_set_input(pos_inp->cell_x);
                ggml_set_input(pos_inp->tok_y);
                ggml_set_input(pos_inp->tok_x);
            }

            if (mask_dbg >= 2) {
                // the KQ mask of the dense path, which the check of the instrument fills and reads. in this mode
                // nothing else looks at the mask, and a tensor no node reads gets no buffer at all, so the graph
                // takes a view of it (the view of qsa_kq_mask_rows does the same for the dense path). backend_cpu:
                // the mask is filled on the host, a view of it there costs nothing
                ggml_tensor * dbg_view = ggml_view_4d(ctx0, kq_mask, kq_mask->ne[0], kq_mask->ne[1], 1, kq_mask->ne[3],
                        kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[3], 0);

                ggml_backend_sched_set_tensor_backend(sched, dbg_view, backend_cpu);
                ggml_build_forward_expand(gf, dbg_view);

                pos_inp->dbg_mask = &inp->self_attn_mask;
                pos_inp->dbg      = true;
            }

            if (mask_dbg >= 4 && !qsa_kq_mask_rows) {
                // LLAMA_QSA_MASK_DBG=4: the values of the selected cells are read out of that mask (as the dense path
                // does) instead of the chain, everything else of the mode stays. the answer of the dense path with it
                // says whether the two differ in the values of the rule or in what stands after them
                qsa_kq_mask_rows = ggml_view_4d(ctx0, kq_mask, 1, kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[3],
                        kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[2], 0);

                ggml_build_forward_expand(gf, qsa_kq_mask_rows);
            }

            qsa_pos_inp = pos_inp.get();
            res->add_input(std::move(pos_inp));
        }

        // positions of the selected cells: [1, n_top_k*n_batch, 1, n_stream] -> [1, n_top_k, n_batch, n_stream]
        // LLAMA_QSA_MASK_DBG=3: every node of the chain on the CPU, to tell a wrong value of the rule from a wrong
        // value of one of its ops on the backend (check_against_mask emulates the chain on the host already)
        auto dbg_cpu = [&](ggml_tensor * t) {
            if (mask_dbg >= 3) {
                ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu);
            }
            return t;
        };

        ggml_tensor * idx = ggml_is_contiguous(top_k) ? top_k : ggml_cont(ctx0, top_k);
        idx = ggml_reshape_3d(ctx0, idx, top_k->ne[0]*top_k->ne[1], 1, top_k->ne[3]);

        ggml_tensor * cell_pos = dbg_cpu(ggml_get_rows(ctx0, qsa_pos_inp->cell_pos, idx));
        cell_pos = dbg_cpu(ggml_reshape_4d(ctx0, cell_pos, 1, top_k->ne[0], top_k->ne[1], top_k->ne[3]));

        // 0 where the cell is not after the token, -inf where it is (or holds another sequence, or nothing):
        // log(1 - step(cell - token)). with several sequences in the stream: log(1 - step(|cell - mid| - half)), 0 inside
        // the range of the token's sequence up to the token, -inf outside it
        ggml_tensor * d = nullptr;

        if (qsa_pos_inp->tok_half) {
            d = dbg_cpu(ggml_sub(ctx0, cell_pos, qsa_pos_inp->tok_pos));
            kept = dbg_cpu(ggml_abs(ctx0, d));
            kept = dbg_cpu(ggml_sub(ctx0, kept, qsa_pos_inp->tok_half));
        } else {
            kept = dbg_cpu(ggml_sub(ctx0, cell_pos, qsa_pos_inp->tok_pos));
        }

        // the rule of an M-RoPE mask at an equal temporal position (llama_kv_cache::set_input_kq_mask): a cell whose y is
        // above the row's is hidden, and so is a cell with an equal y whose x is above the row's. twice the difference of
        // the y is above 1 for any y above and the step of the difference of the x is 0 or 1, so one step over their sum
        // reads the pair. the two of them are the position plus a grid offset, which is too wide to pack into one f32.
        // what stands before the step of the positions is an integer or +inf, so adding that 1 moves the step over a 0
        // alone, which is where the rule speaks, and a cell below the row stays visible as it was
        if (qsa_pos_inp->cell_y) {
            ggml_tensor * cell_y = dbg_cpu(ggml_get_rows(ctx0, qsa_pos_inp->cell_y, idx));
            cell_y = dbg_cpu(ggml_reshape_4d(ctx0, cell_y, 1, top_k->ne[0], top_k->ne[1], top_k->ne[3]));

            ggml_tensor * cell_x = dbg_cpu(ggml_get_rows(ctx0, qsa_pos_inp->cell_x, idx));
            cell_x = dbg_cpu(ggml_reshape_4d(ctx0, cell_x, 1, top_k->ne[0], top_k->ne[1], top_k->ne[3]));

            ggml_tensor * after = dbg_cpu(ggml_sub(ctx0, cell_y, qsa_pos_inp->tok_y));
            after = dbg_cpu(ggml_scale_bias(ctx0, after, 2.0f, 0.0f));
            after = dbg_cpu(ggml_add(ctx0, after, dbg_cpu(ggml_step(ctx0, dbg_cpu(ggml_sub(ctx0, cell_x, qsa_pos_inp->tok_x))))));
            after = dbg_cpu(ggml_step(ctx0, after));

            if (d) {
                // the range |cell - mid| <= half of a stream of several sequences is 0 at the position of the row and at
                // position 0 of its sequence alike. the rule speaks of the first, which is not below the mid
                after = dbg_cpu(ggml_mul(ctx0, after, dbg_cpu(ggml_step(ctx0, dbg_cpu(ggml_scale_bias(ctx0, d, 1.0f, 0.25f))))));
            }

            kept = dbg_cpu(ggml_add(ctx0, kept, after));
        }

        kept = dbg_cpu(ggml_step(ctx0, kept));
        kept = dbg_cpu(ggml_scale_bias(ctx0, kept, -1.0f, 1.0f));
        kept = dbg_cpu(ggml_log(ctx0, kept));
        ggml_build_forward_expand(gf, kept);

        if (mask_dbg >= 4) {
            // the values of the dense mask instead of the chain: the chain stays built (an input that nobody reads gets
            // no buffer), what changes is only what the scatter below writes
            kept = ggml_get_rows(ctx0, qsa_kq_mask_rows, top_k_3d);
            ggml_build_forward_expand(gf, kept);
        }

        // a node, so that the allocator frees it after the attention as it did the fill of the mask view
        if (!use_list) {
            kq_mask_all = ggml_repeat_4d(ctx0, qsa_pos_inp->neg_inf, 1, n_kv_m, n_tps_m, n_str_m);
        }
    } else {
        // view of the mask with rows of size 1, to read the selected rows out of:
        // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream].
        // built once for all QSA layers: the mask sits on the CPU, so a view per layer makes the
        // scheduler copy the whole mask to the backend per layer, n_kv*n_batch*2 bytes each time
        if (!qsa_kq_mask_rows) {
            qsa_kq_mask_rows = ggml_view_4d(ctx0, kq_mask, 1, kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[3], kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[2], 0);
        }

        ggml_tensor * kq_mask_rows = qsa_kq_mask_rows;

        // gather the mask value of each selected cell: [1, n_top_k, n_batch, n_stream]
        // scattering these back beats unmasking with zeros and adding the whole mask afterwards,
        // which reads and writes n_kv values per token where only n_top_k of them can change
        kept = ggml_get_rows(ctx0, kq_mask_rows, top_k_3d);
        ggml_build_forward_expand(gf, kept);

        // prepare new kq mask - starts filled with -INFINITY. fill the row view and not the mask, so
        // that both readers take the same copy
        // LLAMA_QSA_MASK_DBG=7: the -inf of the path of the positions instead (a scalar repeated), the values of the
        // cells still read out of the dense mask: what is left between the two arms is then the node that makes the -inf
        if (mask_dbg >= 7) {
            ggml_tensor * ninf = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, kq_mask->type, 1, 1, 1, 1), -INFINITY);

            kq_mask_all = ggml_repeat_4d(ctx0, ninf, 1, n_kv_m, n_tps_m, n_str_m);
        } else {
            kq_mask_all = ggml_fill(ctx0, kq_mask_rows, -INFINITY);
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    if (use_list) {
        // the values f16 as the attention reads them, [1, n_top_k, n_batch, n_stream] -> [n_top_k, n_batch, 1, n_stream]
        ggml_tensor * vals = ggml_cast(ctx0, kept, GGML_TYPE_F16);
        vals = ggml_reshape_4d(ctx0, vals, top_k->ne[0], top_k->ne[1], 1, top_k->ne[3]);
        ggml_tensor * idx = ggml_is_contiguous(top_k_3d) ? top_k_3d : ggml_cont(ctx0, top_k_3d);

        // the attention as build_attn_mha does it for ggml_flash_attn_ext
        const bool v_trans  = v->nb[1] > v->nb[2];
        const auto n_stream = k->ne[3];
        q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }
        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }
        ggml_tensor * cur = ggml_flash_attn_list(ctx0, q, k, v, vals, idx, kq_scale);
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }
        return cur;
    }

    // modify KQ mask by restoring the elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, kept, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // kq_mask_all starts at -inf and only the top_k cells get their mask value back, so a row can
    // never hold more than top_k->ne[0] finite entries - the bound ggml_flash_attn_ext_set_n_kv_max wants.
    // Backends without a sparse path ignore it and run the same dense masked attention.
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, nullptr, nullptr, nullptr, nullptr, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_fork_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * top_k = qsa ? build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->self_attn_mask.raw, sections, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate. build_qkv also covers a file
    // that merged q, k and v into one weight, which leaves wq, wk and wv null (upstream 218c576c8)
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    // the sigmoid reads the gate in place from the q projection (no copy of n_embd_head * n_head floats per token) and
    // goes into the graph here, before the attention: the projection (twice the gate) can then be freed after the q
    // norm instead of living through the attention (11.10: the 395 compute buffer 7905 -> 8121 MiB with the sigmoid at
    // the end). the MUL below takes the attention output in the same [n_embd_head, n_head, n_tokens] shape
    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);
    ggml_build_forward_expand(gf, gate_sigmoid);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k) {
        cur = build_attn_qsa(inp, mctx_hyb, Qcur, Kcur, Vcur, top_k, kq_scale, mctx_hyb->is_kv_host(), il);
    } else {
        cur = build_attn(inp, nullptr, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    if (ggml_is_contiguous(cur)) {
        cur = ggml_mul(ctx0, ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens), gate_sigmoid);
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    } else {
        cur = ggml_mul(ctx0, cur, ggml_reshape_2d(ctx0, gate_sigmoid, n_embd_head * n_head, n_tokens));
    }
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // a merged [beta | alpha] weight (newer files): one matmul, the two parts copied out
    ggml_tensor * beta_alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        beta_alpha = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(beta_alpha, "beta_alpha", il);
    }

    ggml_tensor * beta = beta_alpha
        ? ggml_cont(ctx0, ggml_view_2d(ctx0, beta_alpha, num_v_heads, beta_alpha->ne[1], beta_alpha->nb[1], 0))
        : build_lora_mm(model.layers[il].ssm_beta, cur);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = beta_alpha
        ? ggml_cont(ctx0, ggml_view_2d(ctx0, beta_alpha, num_v_heads, beta_alpha->ne[1], beta_alpha->nb[1],
                ggml_row_size(beta_alpha->type, num_v_heads)))
        : build_lora_mm(model.layers[il].ssm_alpha, cur);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    // deferred rollback (llm_graph_input_rs::lazy_mode): a short batch runs the net that records instead of writing
    // snapshots and reads its states from their rows itself; any other first replays the records the states still
    // carry, in place, so the gather and the plain net see the states they expect
    const int lazy_mode = inp->lazy_mode;

    ggml_tensor * state = nullptr;
    if (lazy_mode != 1) {
        ggml_tensor * ssm_src = ssm_states_all;
        if (lazy_mode == 2) {
            ssm_src = ggml_gated_delta_net_replay(ctx0, ssm_states_all, mctx_cur->get_rec_l(il), inp->lazy_info,
                    (int) head_v_dim, (int) num_v_heads, (int) num_k_heads);
        }
        state = build_rs(inp, ssm_src, hparams.n_embd_s(), n_seqs);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);
    }

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    // the GDN is always fused since upstream ccd360f06: no repeat when head keys != value keys

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (lazy_mode == 1) {
        output = ggml_gated_delta_net_lazy(ctx0, q_conv, k_conv, v_conv, gate, beta, ssm_states_all,
                mctx_cur->get_rec_l(il), inp->lazy_info);
        output = ggml_reshape_4d(ctx0, output, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
        cb(output, "attn_output", il);
    } else {
        output = build_recurrent_attn_snapshots(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    }

    // the gate of the output norm goes into the graph here, after the GDN and before the norm: its matmul and reshape
    // would otherwise land between the norm and the sigmoid (Vulkan runs RMS_NORM, MUL, SIGMOID, MUL as one shader when
    // they are adjacent), and through the GDN only the layer input stays alive (n_embd floats a token, not d_inner)
    ggml_build_forward_expand(gf, z_2d);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    // the down projection of the experts reads its activation in f16 (LLAMA_MOE_DOWN_F16, 0 = f32 as upstream) on Vulkan
    // from LLAMA_MOE_DOWN_F16_MIN_TOKENS tokens (2048, where Vulkan fuses gate/up with the GLU): the fused kernel writes
    // the f16 cast itself and the down reads it in place, the same f16 values its kernel made from the f32 before. the
    // 395 (08.11): an f16 copy made in the down op cost more than it gained (400.8 -> 412.9 ms a 4010-token ubatch).
    // the rows of cur, not n_tokens: the last layer and the MTP head keep only the output rows here
    static const bool down_f16 = llama_fork_env_int("LLAMA_MOE_DOWN_F16", 1) != 0;
    static const int64_t down_f16_min = llama_fork_env_int("LLAMA_MOE_DOWN_F16_MIN_TOKENS", 2048);
    moe_down_f16_fork = down_f16 && ggml_nrows(cur) >= down_f16_min && qwen4exp_dev_is_vulkan(model.dev_layer(il));

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    moe_down_f16_fork = false;
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp,   NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple_fork : public llm_graph_input_i {
public:
    llm_graph_input_ple_fork(const llama_model_qwen4exp_fork & pmodel,
                        const llama_kv_cache_context * mctx) : pmodel(pmodel), mctx(mctx) {}
    virtual ~llm_graph_input_ple_fork() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_fork_context *>(params.mctx)->get_attn();
        const int64_t n_tokens = params.ubatch.n_tokens;
        return rows ? rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * n_tokens
                    : emb->ne[1] == n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens], table in memory
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim * ple_n_heads, n_tokens], table on disk

    const llama_model_qwen4exp_fork & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<float>       gathered;
};

// the PLE table rows of a ubatch: n_heads per token, from the token and its n_gram - 1 predecessors (prev, oldest
// first, LLAMA_TOKEN_NULL where missing)
static void qwen4exp_ple_rows(const llama_hparams & hp, const llama_ubatch & ub, const std::vector<llama_token> & prev,
                              std::vector<int32_t> & idx) {
    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    // a mixed ubatch has token ids and embd rows, its embd rows hold a placeholder token (upstream 0bb496dbd)
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ub.token || (ub.is_mixed() && ub.type[k]);
        return is_embd ? img_tok : ub.token[k];
    };

    const int64_t n_tokens = ub.n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    const int64_t eos      = hp.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx.assign(n_heads * n_tokens, 0);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }
}

void llm_graph_input_ple_fork::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_prev   = hp.ple_ngram_size - 1;

    std::vector<int32_t> idx;

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    qwen4exp_ple_rows(hp, *ubatch, prev, idx);

    if (rows) {
        // a lazily mapped table: ask the OS for the rows before the gather reads them (upstream 185103dcf). the
        // row cache of -lzm dio reads the file itself, the tensor does not exist then
        if (pmodel.can_prefetch.count(pmodel.per_layer_tok_embd)) {
            llama_prefetch_rows(pmodel.per_layer_tok_embd, idx.data(), idx.size());
        }
        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
        return;
    }

    // the table was never loaded: gather the rows here, the graph gets them ready to use
    GGML_ASSERT(pmodel.ple_cache && "PLE row cache is missing");

    // gathered while the ubatch before ran, when the row list matches (see ple_prefetch_start)
    if (!pmodel.ple_prefetch_take(idx, gathered)) {
        gathered.resize(idx.size()*hp.ple_head_dim);
        pmodel.ple_cache->get_rows(idx.data(), (int64_t) idx.size(), gathered.data());
    }

    ggml_backend_tensor_set(emb, gathered.data(), 0, ggml_nbytes(emb));
}

// the PLE rows of a ubatch that is not stored yet: the predecessors before its start from the cells (get_prev, as
// llama_kv_cache::get_prev_tokens), the ones inside it from its own tokens. 0 when done, else why not: 1 not tokens
// only (an image or a mixed ubatch orders its predecessors by position runs this cannot see), 2 a token in several
// sequences, 3 a gap in its positions
template <typename F>
static int qwen4exp_ple_rows_ahead(const llama_hparams & hp, const llama_ubatch & next, F && get_prev,
                                   std::vector<int32_t> & idx) {
    if (next.token == nullptr || next.embd != nullptr || next.is_mixed()) {
        return 1;
    }

    const int64_t n_tokens = next.n_tokens;
    const int64_t n_prev   = hp.ple_ngram_size - 1;

    std::vector<llama_token> prev;
    get_prev(next, (uint32_t) n_prev, prev);

    std::unordered_map<llama_seq_id, std::unordered_map<llama_pos, llama_token>> own;
    std::unordered_map<llama_seq_id, llama_pos> pos_min;
    for (int64_t i = 0; i < n_tokens; ++i) {
        if (next.n_seq_id[i] != 1) {
            return 2;
        }
        const llama_seq_id s = next.seq_id[i][0];
        own[s][next.pos[i]] = next.token[i];
        auto it = pos_min.find(s);
        if (it == pos_min.end() || next.pos[i] < it->second) {
            pos_min[s] = next.pos[i];
        }
    }
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = next.seq_id[i][0];
        for (int64_t j = 0; j < n_prev; ++j) {
            const llama_pos p = next.pos[i] - (llama_pos) (n_prev - j);
            if (p < pos_min[s]) {
                continue;
            }
            const auto it = own[s].find(p);
            if (it == own[s].end()) {
                return 3;
            }
            prev[i*n_prev + j] = it->second;
        }
    }

    qwen4exp_ple_rows(hp, next, prev, idx);
    return 0;
}

void llama_model_qwen4exp_fork::ple_prefetch_start(const llama_ubatch & next, const llama_kv_cache_context * mctx) const {
    static const bool enabled = [] {
        return llama_fork_env_int("LLAMA_PLE_PREFETCH", 1) != 0;
    }();
    // why a prefetch did not start, once per reason: on the 395 (12.10 night, -b 16384 -ub 4096) the take never logged
    auto skip = [](int reason, const char * what) {
        static std::atomic<uint32_t> seen { 0 };
        if (!(seen.fetch_or(1u << reason) & (1u << reason))) {
            LLAMA_LOG_INFO("ple_prefetch_start: no prefetch: %s\n", what);
        }
    };
    if (!enabled) {
        return;
    }
    if (!ple_cached || !ple_cache) {
        skip(0, "the PLE table is loaded, the graph gathers its rows");
        return;
    }
    if (mctx == nullptr) {
        skip(1, "the next ubatch is not one of tokens only");
        return;
    }

    std::vector<int32_t> idx;
    const int why = qwen4exp_ple_rows_ahead(hparams, next,
        [mctx](const llama_ubatch & ub, uint32_t n, std::vector<llama_token> & res) { mctx->get_prev_tokens(ub, n, res); }, idx);
    if (why != 0) {
        static const char * what[] = { "", "the next ubatch is not one of tokens only",
            "a token of the next ubatch is in several sequences", "a gap in the positions of the next ubatch" };
        skip(why, what[why]);
        return;
    }

    ple_prefetch_launch(std::move(idx), false);
}

void llama_model_qwen4exp_fork::ple_prefetch_first(const llama_ubatch & first, const llama_kv_cache & kv) const {
    static const bool enabled = [] {
        return llama_fork_env_int("LLAMA_PLE_PREFETCH", 1) != 0 && llama_fork_env_int("LLAMA_PLE_PREFETCH_FIRST", 1) != 0;
    }();
    if (!enabled || !ple_cached || !ple_cache) {
        return;
    }

    std::vector<int32_t> idx;
    if (qwen4exp_ple_rows_ahead(hparams, first,
            [&kv](const llama_ubatch & ub, uint32_t n, std::vector<llama_token> & res) { kv.get_prev_tokens(ub, n, res); }, idx) != 0) {
        return;
    }

    ple_prefetch_launch(std::move(idx), true);
}

void llama_model_qwen4exp_fork::ple_prefetch_launch(std::vector<int32_t> && idx, bool keep) const {
    if (!ple_pf) {
        ple_pf = std::make_unique<ple_prefetch>();
    }
    ple_prefetch & pf = *ple_pf;

    std::lock_guard<std::mutex> lock(pf.mutex);
    // the decode before read the first ubatch ahead already (llama_set_next_tokens), as large as the phase step had it
    if (keep && pf.active) {
        const size_t n = std::min(pf.idx.size(), idx.size());
        if (std::equal(idx.begin(), idx.begin() + n, pf.idx.begin())) {
            return;
        }
    }
    pf.finish();
    pf.idx = std::move(idx);
    pf.rows.resize(pf.idx.size()*hparams.ple_head_dim);
    pf.active = true;
    pf.ok     = true;
    pf.n_started++;
    // a read error would end the process from a thread; the input gathers the rows itself then, and reports it
    pf.worker = std::thread([this, &pf] {
        try {
            ple_cache->get_rows(pf.idx.data(), (int64_t) pf.idx.size(), pf.rows.data());
        } catch (const std::exception &) {
            pf.ok = false;
        }
    });
}

void llama_model_qwen4exp_fork::ple_warm(const llama_ubatch & next, const llama_kv_cache & kv, int64_t n_new) const {
    static const bool enabled = [] {
        return llama_fork_env_int("LLAMA_PLE_WARM", 1) != 0;
    }();
    if (!enabled || !ple_cached || !ple_cache || n_new <= 0) {
        return;
    }

    std::vector<int32_t> idx;
    if (qwen4exp_ple_rows_ahead(hparams, next,
            [&kv](const llama_ubatch & ub, uint32_t n, std::vector<llama_token> & res) { kv.get_prev_tokens(ub, n, res); }, idx) != 0) {
        return;
    }
    // the last n_new tokens: the ones before were read by an earlier call
    const int64_t n_heads = hparams.ple_n_heads;
    const int64_t n_skip  = std::max<int64_t>(0, (int64_t) next.n_tokens - n_new);
    idx.erase(idx.begin(), idx.begin() + n_skip*n_heads);

    if (!ple_wm) {
        ple_wm = std::make_unique<ple_warmer>();
        ple_warmer * wm = ple_wm.get();
        // one worker for the life of the model; a read of a few rows is a few page faults or block reads
        wm->worker = std::thread([this, wm] {
            std::vector<float> scratch;
            std::unique_lock<std::mutex> lock(wm->mutex);
            while (true) {
                wm->cv.wait(lock, [wm] { return wm->stop || !wm->queue.empty(); });
                if (wm->stop) {
                    return;
                }
                std::vector<int32_t> rows = std::move(wm->queue.front());
                wm->queue.erase(wm->queue.begin());
                lock.unlock();
                try {
                    scratch.resize(rows.size()*hparams.ple_head_dim);
                    ple_cache->get_rows(rows.data(), (int64_t) rows.size(), scratch.data());
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("%s: PLE read-ahead disabled: %s\n", __func__, e.what());
                    lock.lock();
                    wm->stop = true;
                    wm->queue.clear();
                    return;
                }
                lock.lock();
                wm->n_rows += (int64_t) rows.size();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lock(ple_wm->mutex);
        if (!ple_wm->stop) {
            // a worker behind the drafts (a slow disk): the oldest reads are for tokens verified by now, and they would
            // hold the row cache (one lock) from the gather a verify waits for. more than a round of drafts is kept
            static constexpr size_t QUEUE_MAX = 8;
            if (ple_wm->queue.size() >= QUEUE_MAX) {
                ple_wm->queue.erase(ple_wm->queue.begin());
            }
            ple_wm->queue.push_back(std::move(idx));
        }
    }
    ple_wm->cv.notify_one();
}

bool llama_model_qwen4exp_fork::ple_prefetch_take(const std::vector<int32_t> & idx, std::vector<float> & dst) const {
    if (!ple_pf) {
        return false;
    }
    ple_prefetch & pf = *ple_pf;

    std::lock_guard<std::mutex> lock(pf.mutex);
    if (!pf.active) {
        return false;
    }
    // the rows read ahead for the first ubatch of a decode are those of the largest one it can have
    // (ple_prefetch_first), the phase step may cut it shorter: a row list that starts with this one serves too
    if (pf.idx.size() < idx.size() || !std::equal(idx.begin(), idx.end(), pf.idx.begin())) {
        static std::atomic<bool> logged { false };
        if (!logged.exchange(true)) {
            LLAMA_LOG_INFO("%s: the PLE rows gathered ahead are not the ones of this ubatch (%zu against %zu rows)\n",
                    __func__, pf.idx.size(), idx.size());
        }
        return false;
    }
    pf.finish();
    pf.active = false;
    if (!pf.ok) {
        return false;
    }
    if (pf.n_used++ == 0) {
        // the server kills its process at the end, so the count at unload rarely makes it to the log
        LLAMA_LOG_INFO("%s: the PLE rows of a ubatch were gathered while the one before computed\n", __func__);
    }
    std::swap(dst, pf.rows);
    dst.resize(idx.size()*hparams.ple_head_dim);
    return true;
}

// the fork's step before the graph of a ubatch runs (llama_context::process_ubatch): the PLE rows of the next ubatch,
// or for the last ubatch of a decode those of hint, the first ubatch of the next decode (llama_set_next_tokens).
// true when the hint was taken
bool llama_fork_before_compute(const llama_model & model, llama_memory_context_i * mctx, const llama_ubatch * hint) {
    const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_fork_context *>(mctx);
    if (hyb == nullptr) {
        return false;
    }
    const auto * qm = dynamic_cast<const llama_model_qwen4exp_fork *>(&model);
    if (qm == nullptr || !qm->ple_cached) {
        return false;
    }
    const llama_ubatch * next = hyb->peek_next();
    if (next != nullptr) {
        qm->ple_prefetch_start(*next, hyb->get_attn());
        return false;
    }
    if (hint != nullptr) {
        qm->ple_prefetch_start(*hint, hyb->get_attn());
        return true;
    }
    return false;
}

bool llama_fork_gdn_lazy(const llama_model & model) {
    return dynamic_cast<const llama_model_qwen4exp_fork *>(&model) != nullptr;
}

void llama_fork_prefetch_first(const llama_model & model, llama_memory_i * mem, const llama_ubatch & first) {
    const auto * qm  = dynamic_cast<const llama_model_qwen4exp_fork *>(&model);
    const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_fork *>(mem);
    if (qm == nullptr || hyb == nullptr || hyb->get_mem_attn() == nullptr) {
        return;
    }
    qm->ple_prefetch_first(first, *hyb->get_mem_attn());
}

void llama_fork_prefetch_tokens(const llama_model & model, llama_memory_i * mem, const llama_ubatch & next, int64_t n_new) {
    const auto * qm  = dynamic_cast<const llama_model_qwen4exp_fork *>(&model);
    const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_fork *>(mem);
    if (qm == nullptr || hyb == nullptr || hyb->get_mem_attn() == nullptr) {
        return;
    }
    qm->ple_warm(next, *hyb->get_mem_attn(), n_new);
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp_fork::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        // the state is stored before the caller runs its conv over the concat, so it has to be a copy: read in place,
        // the store would already have overwritten the columns the conv reads
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs, nullptr, true)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;

    // when every slot ends inside x, the tails are read from x: the conv is then the only reader of the concat, which
    // Vulkan runs inside the conv (CONCAT_SSM_CONV, the conv reads the state and x where they are)
    const int64_t n_seq_tokens = x->ne[1];
    const bool tail_from_x = n_seq_tokens >= state_cols + n_slots - 1;

    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = nullptr;
        if (tail_from_x) {
            // columns s_idx - state_cols .. s_idx - 1 of x, the same as columns s_idx .. of the concat
            tail = ggml_view_3d(ctx0, x, channels, state_cols, n_seqs, x->nb[1], x->nb[2],
                    (s_idx - state_cols) * x->nb[1]);
            tail = ggml_transpose(ctx0, tail);
        } else {
            tail = ggml_view_3d(ctx0, conv_input,
                    state_cols, channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
        }

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst));
    }

    return conv_input;
}

// the delta net with the state snapshots of n_rs_seq + 1 slots, the rollback this graph has always used. the shared
// helper of upstream rolled the states back by replaying their inputs and asserts without rs_replay, and the conv
// history of the fork above keeps the snapshot rows, so the two layouts cannot be mixed in one graph
ggml_tensor * llama_model_qwen4exp_fork::graph::build_recurrent_attn_snapshots(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto     kv_head    = inp->mctx->get_head();
    const uint32_t mem_size   = inp->mctx->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    if (cparams.n_rs_seq == 0) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    // the K slots come from the sweep of one call, the replay of upstream writes one state: measured 14.12 at 74K of
    // depth, +11.6% a token (MERGE-1212). the fork's own name keeps the dependency in one place
    ggml_tensor * gdn_out = ggml_gated_delta_net_slots(ctx0, q, k, v, g, b, s, K);

    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
            S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
            0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // slot i of the group of the cell holds the state i tokens back, the trailing slots the op did not reach stay as they are
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
            D, n_seqs, n_written,
            ggml_row_size(gdn_out->type, D),
            ggml_row_size(gdn_out->type, state_size_per_snap),
            ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
            D, n_seqs, n_written,
            ssm_states_all->nb[1],
            (size_t) mem_size * row_size,
            (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    return output;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_inp_ple(
        const llama_memory_hybrid_idx_fork_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_ple_fork>(
            static_cast<const llama_model_qwen4exp_fork &>(model), mctx_hyb->get_attn());

    ggml_tensor * emb = nullptr;

    if (static_cast<const llama_model_qwen4exp_fork &>(model).ple_cached) {
        // set_input reads the rows off disk, so the graph only sees the result
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->emb);
        emb = ple_inp->emb;
    } else {
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);

        // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, ple_inp->rows);
        if (model.per_layer_tok_embd_s) {
            emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
        }
        emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    }

    res->add_input(std::move(ple_inp));
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp_fork::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
