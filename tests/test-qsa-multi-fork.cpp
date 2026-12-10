// QSA with several sequences in one unified KV cache, as the slots of a server hold them
// (src/fork/llama-memory-hybrid-idx-fork.cpp, src/fork/qwen4exp-fork.cpp). the model is the qwen4exp of
// test-llama-archs with an indexer top-k of 16, so that QSA selects (the 131072 of the file covers every cell):
// - the groupings carried from one ubatch to the next across the tail rollbacks of drafts (qsa_group_update_multi).
//   LLAMA_QSA_CHECK=1, which this test sets, compares each one with a full grouping and aborts on a difference. a
//   carry that finds its state does not add up falls back to a full grouping, right but slow, so every round of
//   several sequences must have carried. the rounds allocate more cells than the cache has, so that the cells freed by
//   rollbacks are taken again, by other sequences too
// - the mask values from positions with a range of its own for each sequence (qsa_pos_multi_ok, set_input_qsa_pos):
//   every round of several sequences must take them (the graph shows |cell - mid|, an ABS of a SUB; the gate of the
//   PLE takes the ABS of a SCALE), and the logits must equal bit for bit those of the same run with the values read
//   out of the dense mask. LLAMA_QSA_MASK_POS is read once per process, so that run is a second one: --dense-out
//   writes its logits, --dense-in compares with them (ctest runs both)
// - the logits of every sequence close to those of the same sequence decoded alone, with the same tokens, positions
//   and rollbacks (its cells lie elsewhere then, so not bit for bit; the attention of the model moves its logits little)
// - a sequence whose positions cross the stride of the ranges: its range would reach into the next rank, so a round
//   with a position at or past it in a cell or a token takes the dense mask, every other one the mask from positions,
//   both with the logits of the dense run. QSA keeps its positions below n_kv, so the 2^18 of the default takes a
//   cache of more than 262144 cells to cross: the test lowers the stride to 2^7 (LLAMA_QSA_POS_STRIDE_LOG2)
// - no repeated cells in a selection: the padding of a partial block is empty cells hidden from every sequence (Vulkan
//   FLASH_ATTN_LIST counts every entry of its list)
// - a prompt copied to other sequences: shared cells, so the dense mask and nothing carried, the logits as alone
// - the block lists of the slices (12.11, LLAMA_QSA_ROWS, set_input_qsa rows): the indexer of a slice scores the blocks
//   of its own sequences only. the run with the dense mask scores all blocks (LLAMA_QSA_ROWS=0), the other one takes
//   the lists wherever they fit (2, padded to 4 blocks), and the logits must be the same bit for bit; a scenario of
//   steps of one sequence while the others keep their cells (a prompt of one slot) must take them
// - sequences removed whole while others stay (15.11: the server clears a slot for a new prompt): the tokens after it
//   take their cells, so that the cells of an old block are a full group of other positions or of another sequence. the
//   carried grouping gives that group the place of the old block, as the full one does
// - an image in one sequence (15.11): its patches share one temporal position, so each sequence ranks its own cells; the
//   logits of the steps after the image must be those of the same sequence with no other one in the cache
// - --mask-check, a run of its own (08.12): LLAMA_QSA_MASK_DBG=2 fills the dense mask of every ubatch and compares it
//   with the mask from positions pair by pair. a stream per sequence (no --kv-unified), an image in the cells of one
//   sequence, a state read into the other one: the (y, x) rule must stay built for the stream of the image. and the
//   image of the unified cache above, next to another sequence, with its drafts and rollbacks
//
// usage: test-qsa-multi-fork -m <dir>/qwen4exp-moe.gguf [--dense-out <file> | --dense-in <file> | --mask-check] [-ngl <n>]

#include "llama.h"
#include "llama-ext.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what, int line) {
    if (!ok) {
        fprintf(stderr, "line %d: %s\n", line, what);
        n_fail++;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// the log, for the count of LLAMA_QSA_CHECK; errors go on to stderr
static std::mutex  g_log_mutex;
static std::condition_variable g_log_cv;
static std::string g_log;

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log += text;
    g_log_cv.notify_all();
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static size_t log_size() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_log.size();
}

// the device the weights of the run went to: the load names it in its own log lines, which the callback above keeps
// instead of showing, so an arm with -ngl cannot tell a GPU from the CPU by its output
static void log_devices(size_t from) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    for (size_t line = from; line < g_log.size();) {
        const size_t end = g_log.find('\n', line);
        const std::string s = g_log.substr(line, end == std::string::npos ? std::string::npos : end - line);
        if (s.find("layers to GPU") != std::string::npos || s.find("model buffer size") != std::string::npos) {
            printf("%s\n", s.c_str());
        }
        if (end == std::string::npos) {
            break;
        }
        line = end + 1;
    }
}

// the carried groupings LLAMA_QSA_CHECK compared, from the line a cache prints when it goes, in the log from `from` on
static long long qsa_checked_since(size_t from) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const char * key = "LLAMA_QSA_CHECK: ";
    long long n = 0;
    for (size_t at = g_log.find(key, from); at != std::string::npos; at = g_log.find(key, at + 1)) {
        long long groups = 0;
        long long pools  = 0;
        if (sscanf(g_log.c_str() + at + strlen(key), "%lld carried groupings and %lld kept pool prefixes compared",
                    &groups, &pools) == 2) {
            n = groups;
        }
    }
    return n;
}

// the nodes |cell - mid| of the graphs a context computed, see the top
static int g_n_abs = 0;
static int g_n_rows = 0; // the indexers that scored block lists (indexer_k_rows)
static int g_n_selections = 0;
static int g_n_duplicate_rows = 0;

// the most blocks a token had to take whatever their score (the bias of a forced block: +inf for the lightning indexer,
// 1e9 on the scores of the matmul paths), while g_forced_on
static bool g_forced_on  = false;
static int  g_forced_max = 0;

static bool eval_cb(ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (g_forced_on && strncmp(t->name, "indexer_score_blocks-", 21) == 0 && strchr(t->name, ' ') == nullptr &&
            t->type == GGML_TYPE_F32) {
        if (ask) {
            return true;
        }
        std::vector<float> row(t->ne[0]);
        for (int64_t i = 0; i < ggml_nrows(t); ++i) {
            const size_t offset = (i % t->ne[1])*t->nb[1] + (i/t->ne[1] % t->ne[2])*t->nb[2] + (i/(t->ne[1]*t->ne[2]))*t->nb[3];
            ggml_backend_tensor_get(t, row.data(), offset, row.size()*sizeof(float));
            const int n = (int) std::count_if(row.begin(), row.end(), [](float v) { return v > 1e8f; });
            g_forced_max = std::max(g_forced_max, n);
        }
        return true;
    }
    if (ask && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_ABS && t->src[0] != nullptr &&
            t->src[0]->op == GGML_OP_SUB) {
        g_n_abs++;
    }
    if (ask && strncmp(t->name, "indexer_k_rows-", 15) == 0) {
        g_n_rows++;
    }
    if (strncmp(t->name, "indexer_top_k-", 14) == 0 && strchr(t->name, ' ') == nullptr) {
        if (ask) {
            return true;
        }
        std::vector<int32_t> ids(t->ne[0]);
        for (int64_t row = 0; row < ggml_nrows(t); ++row) {
            const size_t offset = (row % t->ne[1])*t->nb[1] + (row/t->ne[1] % t->ne[2])*t->nb[2] + (row/(t->ne[1]*t->ne[2]))*t->nb[3];
            ggml_backend_tensor_get(t, ids.data(), offset, ids.size()*sizeof(int32_t));
            std::sort(ids.begin(), ids.end());
            g_n_duplicate_rows += std::adjacent_find(ids.begin(), ids.end()) != ids.end();
            g_n_selections++;
        }
        return true;
    }
    return false;
}

static const int      N_SEQ    = 4;
static const uint32_t N_DRAFT  = 4;   // the longest draft, the recurrent states kept for its rollback
static const uint32_t N_CELLS  = 256; // the cache of a run of several sequences
static const int      N_ROUNDS = 40;
static const int      STRIDE_LOG2 = 7; // LLAMA_QSA_POS_STRIDE_LOG2, above every position of the other scenarios
static const llama_pos STRIDE     = llama_pos(1) << STRIDE_LOG2;

// one step of a run: the tokens of every active sequence (the same count for each: an uneven batch splits into several
// ubatches, whose rollbacks llama_memory_recurrent does not support yet), then how many of them each one keeps
struct step {
    std::vector<int>                      seqs;
    std::vector<std::vector<llama_token>> tokens; // per entry of seqs
    std::vector<int>                      keep;   // per entry of seqs, 0 = all (a prompt)
    std::vector<int>                      restart; // the sequences removed whole before the step, they start at 0 again
};

enum scenario_kind {
    SC_INDEPENDENT, // every sequence from position 0
    SC_STRIDE,      // the last sequence from just below the stride, past it after some rounds
    SC_COPIES,      // sequence 0 decodes the prompt, sequences 1 and 2 copy its cells
    SC_SINGLE,      // steps of one sequence while the others keep their cells, a round of all of them now and then
    SC_RESTART,     // sequences removed whole, the next tokens take their cells (a server clears a slot for a new prompt)
};

struct scenario {
    const char *           name;
    scenario_kind          kind   = SC_INDEPENDENT;
    bool                   copies = false;
    int                    n_seq  = 0;
    std::vector<llama_pos> pos0; // the first position of each sequence
    std::vector<step>      steps;
};

static scenario make_scenario(const char * name, scenario_kind kind, int n_vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    auto tok = [&]() { return (llama_token) (rng() % (uint32_t) n_vocab); };

    const bool copies = kind == SC_COPIES;

    scenario sc;
    sc.name   = name;
    sc.kind   = kind;
    sc.copies = copies;
    sc.n_seq  = copies ? 3 : N_SEQ;
    sc.pos0.assign(N_SEQ, 0);
    if (kind == SC_STRIDE) {
        // 20 below the stride after the prompt: the rounds cross it about halfway
        sc.pos0[N_SEQ - 1] = STRIDE - 36;
    }

    // the prompt: one batch of all the sequences, or of sequence 0 alone when the others copy it
    {
        step st;
        for (int s = 0; s < (copies ? 1 : sc.n_seq); ++s) {
            st.seqs.push_back(s);
            st.tokens.emplace_back();
            for (int i = 0; i < 16; ++i) {
                st.tokens.back().push_back(tok());
            }
            st.keep.push_back(0);
        }
        sc.steps.push_back(st);
    }

    if (kind == SC_RESTART) {
        // sequences 1 to 3 go, and the cache is searched from its start again: the next 8 tokens of sequence 0 (positions
        // 16 to 23) take the cells of the first two blocks sequence 1 had, its new prompt the cells of its other two.
        // the blocks of the old rows are then full groups of other positions or of another sequence
        auto chunk = [&](step & st, int s, int n, int keep) {
            st.seqs.push_back(s);
            st.tokens.emplace_back();
            for (int i = 0; i < n; ++i) {
                st.tokens.back().push_back(tok());
            }
            st.keep.push_back(keep);
        };
        {
            step st;
            st.restart = { 1, 2, 3 };
            chunk(st, 0, 8, 0);
            chunk(st, 1, 8, 0);
            sc.steps.push_back(st);
        }
        {
            step st;
            for (int s = 0; s < sc.n_seq; ++s) {
                chunk(st, s, 8, 0);
            }
            sc.steps.push_back(st);
        }
        // rounds of drafts, a sequence starts again every fourth round
        for (int r = 0; r < 16; ++r) {
            step st;
            const int n_tok = 1 + (int) (rng() % N_DRAFT);
            if (r % 4 == 3) {
                st.restart = { 1 + (r/4) % 3 };
            }
            for (int s = 0; s < sc.n_seq; ++s) {
                const bool again = !st.restart.empty() && st.restart[0] == s;
                chunk(st, s, n_tok, again ? 0 : 1 + (int) (rng() % n_tok));
            }
            sc.steps.push_back(st);
        }
        return sc;
    }

    if (kind == SC_SINGLE) {
        // a chunk of a prompt or the drafts of one sequence per step, each fifth step a round of all of them
        for (int r = 0; r < 20; ++r) {
            step st;
            const bool all   = r % 5 == 4;
            const bool chunk = !all && rng() % 2 == 0;
            const int  n_tok = chunk ? 8 : 1 + (int) (rng() % N_DRAFT);
            const int  s0    = all ? 0 : r % sc.n_seq;
            for (int s = s0; s < (all ? sc.n_seq : s0 + 1); ++s) {
                st.seqs.push_back(s);
                st.tokens.emplace_back();
                for (int i = 0; i < n_tok; ++i) {
                    st.tokens.back().push_back(tok());
                }
                st.keep.push_back(chunk ? 0 : 1 + (int) (rng() % n_tok));
            }
            sc.steps.push_back(st);
        }
        return sc;
    }

    // the rounds of drafts, most of them rejected after the first token: some sequences sit a round out, at least two
    // take part
    for (int r = 0; r < N_ROUNDS; ++r) {
        step st;
        const int n_tok = 1 + (int) (rng() % N_DRAFT);
        for (int s = 0; s < sc.n_seq; ++s) {
            if (rng() % 4 == 0 && (int) st.seqs.size() + (sc.n_seq - s) > 2) {
                continue;
            }
            st.seqs.push_back(s);
            st.tokens.emplace_back();
            for (int i = 0; i < n_tok; ++i) {
                st.tokens.back().push_back(tok());
            }
            st.keep.push_back(rng() % 3 == 0 ? 1 + (int) (rng() % n_tok) : 1);
        }
        sc.steps.push_back(st);
    }

    return sc;
}

static llama_context * make_ctx(llama_model * model, uint32_t n_seq_max, uint32_t n_ctx, bool count_abs, bool unified = true) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 256;
    cp.n_ubatch        = 256;
    cp.n_seq_max       = n_seq_max;
    cp.n_rs_seq        = N_DRAFT;
    cp.kv_unified      = unified;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.no_perf         = true;
    if (count_abs) {
        cp.cb_eval           = eval_cb;
        cp.cb_eval_user_data = nullptr;
    }
    return llama_init_from_model(model, cp);
}

// the logits of a run: per step, per entry of its seqs, per token
using logits_t = std::vector<std::vector<std::vector<std::vector<float>>>>;

// runs the steps of the sequences in a context of several (only < 0), or of sequence `only` as the sequence 0 of a
// context of one. abs_steps gets the count of |cell - mid| of each step
static bool run(llama_context * ctx, const scenario & sc, int only, logits_t & out, std::vector<int> * abs_steps) {
    const int      n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    llama_memory_t mem     = llama_get_memory(ctx);

    auto seq_of = [&](int s) { return only < 0 ? s : 0; };

    std::vector<llama_pos> pos = sc.pos0;

    llama_batch batch = llama_batch_init(256, 0, 1);

    auto add = [&](llama_token t, llama_pos p, llama_seq_id s, bool logits) {
        const int b = batch.n_tokens++;
        batch.token[b]     = t;
        batch.pos[b]       = p;
        batch.n_seq_id[b]  = 1;
        batch.seq_id[b][0] = s;
        batch.logits[b]    = logits;
    };

    out.assign(sc.steps.size(), {});

    bool ok = true;
    for (size_t si = 0; si < sc.steps.size() && ok; ++si) {
        const step & st = sc.steps[si];

        for (const int s : st.restart) {
            if (only < 0 || s == only) {
                llama_memory_seq_rm(mem, seq_of(s), -1, -1);
            }
            pos[s] = 0;
        }

        batch.n_tokens = 0;
        std::vector<std::pair<size_t, int>> at; // entry, batch index of its first token
        for (size_t e = 0; e < st.seqs.size(); ++e) {
            const int s = st.seqs[e];
            if (only >= 0 && s != only) {
                continue;
            }
            at.push_back({ e, batch.n_tokens });
            for (size_t i = 0; i < st.tokens[e].size(); ++i) {
                // a prompt needs its last logits only
                add(st.tokens[e][i], pos[s] + (llama_pos) i, seq_of(s), st.keep[e] != 0 || i + 1 == st.tokens[e].size());
            }
        }

        // a sequence that copies the prompt of sequence 0, alone: it decodes the prompt itself
        if (only > 0 && si == 0 && sc.copies) {
            for (size_t i = 0; i < st.tokens[0].size(); ++i) {
                add(st.tokens[0][i], sc.pos0[0] + (llama_pos) i, 0, false);
            }
            pos[only] = sc.pos0[0] + (llama_pos) st.tokens[0].size();
        }

        const int n_abs0 = g_n_abs;
        if (batch.n_tokens > 0 && llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "%s: decode of step %zu failed\n", sc.name, si);
            ok = false;
            break;
        }
        if (abs_steps) {
            abs_steps->push_back(g_n_abs - n_abs0);
        }

        out[si].assign(st.seqs.size(), {});
        for (const auto & [e, b0] : at) {
            const int s = st.seqs[e];
            const int n = (int) st.tokens[e].size();
            for (int i = 0; i < n; ++i) {
                if (batch.logits[b0 + i]) {
                    const float * lg = llama_get_logits_ith(ctx, b0 + i);
                    out[si][e].emplace_back(lg, lg + n_vocab);
                }
            }
            // the rollback of the draft tokens past those kept, a prompt keeps all
            const int keep = st.keep[e] == 0 ? n : st.keep[e];
            if (keep < n && !llama_memory_seq_rm(mem, seq_of(s), pos[s] + keep, -1)) {
                fprintf(stderr, "%s: rollback of sequence %d at step %zu failed\n", sc.name, s, si);
                ok = false;
            }
            pos[s] += keep;
        }

        if (si == 0 && only < 0 && sc.copies) {
            for (int s = 1; s < sc.n_seq; ++s) {
                llama_memory_seq_cp(mem, 0, s, -1, -1);
                pos[s] = pos[0];
            }
        }
    }

    llama_batch_free(batch);
    return ok;
}

// the largest difference of a logit relative to the largest logit of its row, over the rows of sequence s (all for
// s < 0) that both runs have
static double compare(const logits_t & a, const logits_t & b, const scenario & sc, int s, int & n_rows) {
    double worst = 0.0;
    for (size_t si = 0; si < sc.steps.size(); ++si) {
        const step & st = sc.steps[si];
        for (size_t e = 0; e < st.seqs.size(); ++e) {
            if (s >= 0 && st.seqs[e] != s) {
                continue;
            }
            if (si >= a.size() || si >= b.size() || e >= a[si].size() || e >= b[si].size() ||
                    a[si][e].size() != b[si][e].size()) {
                fprintf(stderr, "%s: sequence %d step %zu: the runs have different rows\n", sc.name, st.seqs[e], si);
                return INFINITY;
            }
            const auto & ra = a[si][e];
            const auto & rb = b[si][e];
            for (size_t i = 0; i < ra.size(); ++i) {
                if (ra[i].size() != rb[i].size()) {
                    return INFINITY;
                }
                double scale = 1.0;
                double diff  = 0.0;
                for (size_t j = 0; j < ra[i].size(); ++j) {
                    scale = std::max(scale, (double) std::fabs(rb[i][j]));
                    diff  = std::max(diff, (double) std::fabs(ra[i][j] - rb[i][j]));
                }
                worst = std::max(worst, diff/scale);
                n_rows++;
            }
        }
    }
    return worst;
}

// the logits of the runs with the dense mask in a file: the count of runs, then per run, per step, per entry, the rows
// and their width, then the values
static bool write_runs(const char * path, const std::vector<logits_t> & runs) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        return false;
    }
    auto put = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, f); };
    put((uint32_t) runs.size());
    for (const auto & lg : runs) {
        put((uint32_t) lg.size());
        for (const auto & st : lg) {
            put((uint32_t) st.size());
            for (const auto & e : st) {
                put((uint32_t) e.size());
                for (const auto & row : e) {
                    put((uint32_t) row.size());
                    fwrite(row.data(), sizeof(float), row.size(), f);
                }
            }
        }
    }
    return fclose(f) == 0;
}

static bool read_runs(const char * path, std::vector<logits_t> & runs) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    bool ok = true;
    auto get = [&]() {
        uint32_t v = 0;
        ok = ok && fread(&v, sizeof(v), 1, f) == 1 && v < (1u << 20);
        return ok ? v : 0u;
    };
    runs.assign(get(), {});
    for (auto & lg : runs) {
        lg.assign(get(), {});
        for (auto & st : lg) {
            st.assign(get(), {});
            for (auto & e : st) {
                e.assign(get(), {});
                for (auto & row : e) {
                    row.assign(get(), 0.0f);
                    ok = ok && fread(row.data(), sizeof(float), row.size(), f) == row.size();
                }
            }
        }
    }
    fclose(f);
    return ok;
}

// per step, whether every position the cells hold once its tokens are in, those of the tokens included, is below the
// stride: the mask from positions then, the dense mask otherwise (qsa_pos_multi_ok)
static std::vector<bool> below_stride(const scenario & sc) {
    std::vector<llama_pos> pos = sc.pos0;
    std::vector<bool>      held(N_SEQ, false);
    std::vector<bool>      res;
    for (const step & st : sc.steps) {
        for (const int s : st.restart) {
            pos[s]  = 0;
            held[s] = false;
        }
        llama_pos top = -1;
        for (int s = 0; s < N_SEQ; ++s) {
            if (held[s]) {
                top = std::max(top, pos[s] - 1);
            }
        }
        for (size_t e = 0; e < st.seqs.size(); ++e) {
            top = std::max(top, pos[st.seqs[e]] + (llama_pos) st.tokens[e].size() - 1);
        }
        res.push_back(top < STRIDE);
        for (size_t e = 0; e < st.seqs.size(); ++e) {
            const int s = st.seqs[e];
            pos[s] += st.keep[e] == 0 ? (llama_pos) st.tokens[e].size() : st.keep[e];
            held[s] = true;
        }
    }
    return res;
}

struct multi_run {
    logits_t         logits;
    std::vector<int> abs_steps; // the count of |cell - mid| of each step
    long long        n_checked = 0;
    int              n_multi   = 0; // rounds of several sequences
    int              n_abs     = 0; // of them, those with the mask from positions per sequence
    int              n_rows    = 0; // indexers over block lists
};

static bool run_multi(llama_model * model, const scenario & sc, multi_run & res) {
    llama_context * ctx = make_ctx(model, N_SEQ, N_CELLS, true);
    if (ctx == nullptr) {
        return false;
    }
    const int n_selections = g_n_selections;
    const int n_duplicates = g_n_duplicate_rows;
    const int n_rows0      = g_n_rows;
    const bool ok = run(ctx, sc, -1, res.logits, &res.abs_steps);
    res.n_rows = g_n_rows - n_rows0;
    printf("%s: %d QSA selections, %d rows with repeated cells, %d indexers over block lists\n", sc.name,
           g_n_selections - n_selections, g_n_duplicate_rows - n_duplicates, res.n_rows);
    CHECK(g_n_selections > n_selections);
    CHECK(g_n_duplicate_rows == n_duplicates);

    // the cache reports what LLAMA_QSA_CHECK compared as it goes
    const size_t from = log_size();
    llama_free(ctx);
    res.n_checked = qsa_checked_since(from);

    for (size_t si = 1; si < res.abs_steps.size(); ++si) {
        res.n_multi += sc.steps[si].seqs.size() > 1;
        res.n_abs   += sc.steps[si].seqs.size() > 1 && res.abs_steps[si] > 0;
    }
    printf("%s: LLAMA_QSA_CHECK compared %lld carried groupings, %d of %d rounds of several sequences took the mask "
           "from positions per sequence\n", sc.name, res.n_checked, res.n_abs, res.n_multi);
    return ok;
}

static void test_scenario(llama_model * model, const scenario & sc, const logits_t * dense) {
    multi_run multi;
    const bool ok = run_multi(model, sc, multi);
    CHECK(ok);
    if (!ok) {
        return;
    }
    CHECK(multi.n_multi > 0);

    // the mask of each round of several sequences: from positions below the stride, dense past it or with shared cells
    const std::vector<bool> below = below_stride(sc);
    int n_below = 0;
    int n_wrong = 0;
    for (size_t si = 1; si < sc.steps.size(); ++si) {
        if (sc.steps[si].seqs.size() < 2) {
            continue;
        }
        const bool want = below[si] && !sc.copies;
        n_below += want;
        n_wrong += want != (multi.abs_steps[si] > 0);
    }
    CHECK(n_wrong == 0);

    switch (sc.kind) {
        case SC_INDEPENDENT:
            CHECK(n_below == multi.n_multi);
            CHECK(multi.n_checked >= multi.n_multi);
            break;
        case SC_STRIDE:
            // rounds on both sides of the stride. the positions past the cells group by rank, which carries nothing
            printf("%s: %d of %d rounds below the stride\n", sc.name, n_below, multi.n_multi);
            CHECK(n_below > 0 && n_below < multi.n_multi);
            break;
        case SC_COPIES:
            // shared cells: every pass groups in full and the mask is the dense one
            CHECK(multi.n_checked == 0);
            CHECK(multi.n_abs == 0);
            break;
        case SC_SINGLE:
            CHECK(n_below == multi.n_multi);
            // the lists: forced in the run that compares with the dense one (LLAMA_QSA_ROWS=2)
            CHECK(dense == nullptr || multi.n_rows > 0);
            break;
        case SC_RESTART:
            // every round carries its grouping, the ones after a sequence went too (LLAMA_QSA_CHECK aborts on a
            // carried grouping that differs from the full one)
            CHECK(n_below == multi.n_multi);
            CHECK(multi.n_checked >= multi.n_multi);
            break;
    }

    // the same run with the values out of the dense mask (--dense-out): the same logits, bit for bit
    if (dense) {
        int n_rows = 0;
        const double worst = compare(multi.logits, *dense, sc, -1, n_rows);
        printf("%s: against the dense mask, %d rows of logits, largest difference %.3g\n", sc.name, n_rows, worst);
        CHECK(n_rows > 0);
        CHECK(worst == 0.0);
    } else if (!sc.copies) {
        printf("%s: no run with the dense mask to compare with (--dense-in)\n", sc.name);
    }

    for (int s = 0; s < sc.n_seq; ++s) {
        llama_context * ctx = make_ctx(model, 1, N_CELLS, false);
        CHECK(ctx != nullptr);
        if (!ctx) {
            return;
        }
        logits_t   ref;
        const bool ok_ref = run(ctx, sc, s, ref, nullptr);
        CHECK(ok_ref);
        llama_free(ctx);
        if (!ok_ref) {
            continue;
        }

        int n_rows = 0;
        const double worst = compare(multi.logits, ref, sc, s, n_rows);
        printf("%s: sequence %d alone, %d rows of logits, largest difference %.3g of the largest logit\n", sc.name, s, n_rows, worst);
        CHECK(n_rows > 0);
        CHECK(worst < 1e-3);
    }
}

// the steps of a sequence that holds an image: text, the patches (M-RoPE: one temporal position, y and x from it, as
// mtmd sets them), text, then drafts with rollbacks. with `other`, sequence 1 takes cells before the image
static bool run_image(llama_model * model, bool other, std::vector<std::vector<float>> & out, int & n_forced) {
    llama_context * ctx = make_ctx(model, N_SEQ, N_CELLS, true);
    if (ctx == nullptr) {
        return false;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_embd  = llama_model_n_embd_inp(model);

    std::mt19937 rng(97531);
    std::mt19937 rng_other(8642);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    bool ok = true;

    // n tokens of a sequence in one batch, the logits of all of them or of none
    auto text = [&](llama_seq_id s, llama_pos pos, int n, std::mt19937 & r, bool logits) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const int32_t   idx = llama_batch_ext_add_token(batch, s, (llama_token) (r() % (uint32_t) n_vocab));
            const llama_pos p   = pos + i;
            ok = ok && idx >= 0 && llama_batch_ext_set_pos(batch, idx, &p) && llama_batch_ext_set_output_logits(batch, idx, logits);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    };

    llama_pos pos = 0;

    text(0, pos, 24, rng, false);
    pos += 24;

    if (other) {
        text(1, 0, 32, rng_other, false);
    }

    // 96 patches, 12 rows of 8: 95 of them shared the block slot of their position before the sequences ranked their cells
    {
        const int nx = 8;
        const int ny = 12;

        std::vector<float> embd((size_t) nx*ny*n_embd);
        std::normal_distribution<float> dist(0.0f, 0.05f);
        for (float & v : embd) {
            v = dist(rng);
        }

        llama_batch_ext_clear(batch);
        for (int i = 0; i < nx*ny; ++i) {
            const int32_t   idx  = llama_batch_ext_add_embd(batch, 0, { embd.data() + (size_t) i*n_embd, 1, (size_t) n_embd });
            const llama_pos p[4] = { pos, pos + i/nx, pos + i%nx, 0 };
            ok = ok && idx >= 0 && llama_batch_ext_set_pos(batch, idx, p) && llama_batch_ext_set_output_logits(batch, idx, false);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;

        pos += std::max(nx, ny);
    }

    text(0, pos, 24, rng, false);
    pos += 24;

    // the forced blocks of the tokens after the image
    g_forced_max = 0;
    g_forced_on  = true;

    for (int st = 0; st < 10 && ok; ++st) {
        text(0, pos, 3, rng, true);
        for (int i = 0; i < 3 && ok; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            out.emplace_back(lg, lg + n_vocab);
        }
        ok = ok && llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + 1, -1);
        pos += 1;
    }

    g_forced_on = false;
    n_forced    = g_forced_max;

    llama_batch_ext_free(batch);
    llama_free(ctx);

    return ok;
}

// an image in one sequence of a unified cache: the logits of its later steps do not depend on another sequence that holds
// cells. each sequence ranks its own cells (group_full); by the position, with several sequences, all patches but one went
// to spare blocks, which every later token of the sequence had to select in place of scored ones (15.11, --kv-unified
// with 4 slots: an answer to the wrong context, then a loop)
static void test_image(llama_model * model) {
    std::vector<std::vector<float>> alone;
    std::vector<std::vector<float>> next;

    int n_forced_alone = 0;
    int n_forced_next  = 0;

    const bool ok_alone = run_image(model, false, alone, n_forced_alone);
    const bool ok_next  = run_image(model, true,  next,  n_forced_next);
    CHECK(ok_alone);
    CHECK(ok_next);

    // a token must take its incomplete tail and the full blocks in it, a few blocks. the logits alone do not show the
    // patches in spare blocks: the attention of this model moves them little (1.2e-4 of the largest logit, 15.11)
    printf("image: at most %d forced blocks for a token alone, %d next to another sequence\n", n_forced_alone, n_forced_next);
    CHECK(n_forced_alone > 0 && n_forced_alone <= 4);
    CHECK(n_forced_next  > 0 && n_forced_next  <= 4);
    CHECK(!alone.empty() && alone.size() == next.size());
    if (!ok_alone || !ok_next || alone.empty() || alone.size() != next.size()) {
        return;
    }

    double worst = 0.0;
    for (size_t i = 0; i < alone.size(); ++i) {
        double scale = 1.0;
        double diff  = 0.0;
        for (size_t j = 0; j < alone[i].size(); ++j) {
            scale = std::max(scale, (double) std::fabs(alone[i][j]));
            diff  = std::max(diff, (double) std::fabs(alone[i][j] - next[i][j]));
        }
        worst = std::max(worst, diff/scale);
    }
    printf("image: next to another sequence against alone, %zu rows of logits, largest difference %.3g of the largest logit\n",
           alone.size(), worst);
    CHECK(worst < 1e-3);
}

// the lines of LLAMA_QSA_MASK_DBG=2 in the log from `from` on (check_against_mask in src/fork/qwen4exp-fork.cpp): the
// ubatches it compared and the pairs that differ, as the last line counts them for the process, and the lines of a
// ubatch that differs. a ubatch of fewer than 8 rows prints no line of its own unless it differs
struct mask_check {
    long long n_ubatches  = -1;
    long long n_differ    = -1;
    int       n_bad_lines = 0;
};

static mask_check mask_check_since(size_t from) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const char * key = "check_against_mask: ";
    mask_check res;
    for (size_t at = g_log.find(key, from); at != std::string::npos; at = g_log.find(key, at + 1)) {
        long long diff = 0, pairs = 0, ubatches = 0, all_pairs = 0, all_diff = 0;
        int tok = 0, embd = 0, mixed = 0, tie = 0;
        if (sscanf(g_log.c_str() + at + strlen(key),
                   "%lld of %lld pairs differ, a ubatch of %d tokens (embd %d, mixed %d, tie %d); %lld ubatches, %lld pairs, %lld differ",
                   &diff, &pairs, &tok, &embd, &mixed, &tie, &ubatches, &all_pairs, &all_diff) == 9) {
            res.n_ubatches = ubatches;
            res.n_differ   = all_diff;
            res.n_bad_lines += diff != 0;
        }
    }
    return res;
}

// the lines of LLAMA_QSA_MASK_DBG that say a ubatch went without the (y, x) rule, in the log from `from` on. a line is
// printed when the way of the ubatches changes
static int mask_tie_off_since(size_t from) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    int n = 0;
    for (size_t at = g_log.find("build_attn_qsa: ", from); at != std::string::npos; at = g_log.find("build_attn_qsa: ", at + 1)) {
        const size_t end = g_log.find('\n', at);
        n += g_log.substr(at, end - at).find(", tie 0,") != std::string::npos;
    }
    return n;
}

// a stream per sequence (no --kv-unified), as the slots of a server without it: sequence 1 holds the patches of an
// image, a state is read into sequence 0 (a slot restored from the prompt cache), and sequence 0 goes on with text. the
// state read voids what the rows of the ubatches told of the cells, and the one look at the cells that follows has to
// see the image of the other stream: it looked at the stream of the ubatch that asked, sequence 0, and that answer
// stood for sequence 1 as well (08.12). the rule speaks for a row with y = x only when a cell of its temporal position
// lies above it in (y, x): the first patch of the image comes last here, alone in its ubatch, after the others
static void test_image_streams(llama_model * model) {
    llama_context * ctx = make_ctx(model, 2, 2*N_CELLS, false, false);
    CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_embd  = llama_model_n_embd_inp(model);

    std::mt19937 rng(24680);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    bool ok          = true;
    int  n_processed = 0;

    auto text = [&](llama_seq_id s, llama_pos pos, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const int32_t   idx = llama_batch_ext_add_token(batch, s, (llama_token) (rng() % (uint32_t) n_vocab));
            const llama_pos p   = pos + i;
            ok = ok && idx >= 0 && llama_batch_ext_set_pos(batch, idx, &p) && llama_batch_ext_set_output_logits(batch, idx, i + 1 == n);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
        n_processed++;
    };

    const int       nx = 4;
    const int       ny = 3;
    const llama_pos t  = 8; // the temporal position of the image

    std::vector<float> embd((size_t) nx*ny*n_embd);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (float & v : embd) {
        v = dist(rng);
    }

    // the patches [first, last) of the image, for sequence 1
    auto patches = [&](int first, int last) {
        llama_batch_ext_clear(batch);
        for (int i = first; i < last; ++i) {
            const int32_t   idx  = llama_batch_ext_add_embd(batch, 1, { embd.data() + (size_t) i*n_embd, 1, (size_t) n_embd });
            const llama_pos p[4] = { t, t + i/nx, t + i%nx, 0 };
            ok = ok && idx >= 0 && llama_batch_ext_set_pos(batch, idx, p) && llama_batch_ext_set_output_logits(batch, idx, false);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
        n_processed++;
    };

    const size_t from = log_size();

    text(0, 0, 24);
    text(1, 0, t);
    patches(1, nx*ny); // every patch but the first one

    // the cells of the image came with rows of y != x: the rule is on from here
    const size_t from_image = log_size();

    // a state read into sequence 0, as a slot restored from the prompt cache
    {
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        CHECK(!state.empty());
        const size_t n_got = llama_state_seq_get_data(ctx, state.data(), state.size(), 0);
        CHECK(n_got == state.size());
        const size_t n_set = llama_state_seq_set_data(ctx, state.data(), n_got, 0);
        CHECK(n_set == n_got);
    }

    // text of sequence 0: the first ubatch after the state read, the one that looks at the cells
    text(0, 24, 8);

    // the first patch, y = x = t: a row that says nothing of an image by itself. the other patches lie above it
    patches(0, 1);

    text(1, t + std::max(nx, ny), 8);

    CHECK(ok);

    const mask_check res = mask_check_since(from);
    printf("image streams: %lld ubatches compared with the dense mask, %lld pairs differ, %d ubatches without the rule after the image\n",
           res.n_ubatches, res.n_differ, mask_tie_off_since(from_image));
    // every ubatch was compared, the lone patch among them, and the positions said what the dense mask says
    CHECK(res.n_ubatches == n_processed);
    CHECK(res.n_differ == 0);
    CHECK(res.n_bad_lines == 0);
    CHECK(mask_tie_off_since(from_image) == 0);

    llama_batch_ext_free(batch);
    llama_free(ctx);
}

// the image of test_image (a unified cache, another sequence next to it, drafts with rollbacks) under the instrument:
// every ubatch of it says what the dense mask says
static void test_image_mask(llama_model * model) {
    // the totals of the instrument are those of the process: what the scenarios before this one left is taken off
    const mask_check before = mask_check_since(0);
    const size_t     from   = log_size();

    std::vector<std::vector<float>> logits;
    int n_forced = 0;
    CHECK(run_image(model, true, logits, n_forced));

    const mask_check after      = mask_check_since(from);
    const long long  n_ubatches = after.n_ubatches - std::max<long long>(before.n_ubatches, 0);
    const long long  n_differ   = after.n_differ - std::max<long long>(before.n_differ, 0);
    printf("image mask: %lld ubatches compared with the dense mask, %lld pairs differ\n", n_ubatches, n_differ);
    CHECK(after.n_ubatches >= 0 && n_ubatches > 0);
    CHECK(n_differ == 0);
    CHECK(after.n_bad_lines == 0);
}

static void test_ple_read_error(const char * source) {
    const auto path = std::filesystem::temp_directory_path() / "llama-ple-read-error.gguf";
    std::filesystem::copy_file(std::filesystem::u8path(source), path, std::filesystem::copy_options::overwrite_existing);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_DIO;
    llama_model * model = llama_model_load_from_file(path.u8string().c_str(), mp);
    CHECK(model != nullptr);
    if (model) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 8;
        cp.n_threads = cp.n_threads_batch = 2;
        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr);
        if (ctx) {
            const size_t from = log_size();
            std::filesystem::resize_file(path, 0);
            llama_token tokens[] = {1, 2, 3};
            llama_prefetch_tokens(ctx, tokens, 3, 3, 0, 0);
            {
                std::unique_lock<std::mutex> lock(g_log_mutex);
                CHECK(g_log_cv.wait_for(lock, std::chrono::seconds(30), [from] {
                    return g_log.find("PLE read-ahead disabled:", from) != std::string::npos;
                }));
            }
            // A disabled warmer must also tolerate another request and a normal shutdown.
            llama_prefetch_tokens(ctx, tokens, 3, 3, 0, 0);
            llama_free(ctx);
        }
        llama_model_free(model);
    }
    std::filesystem::remove(path);
}

int main(int argc, char ** argv) {
    const char * path      = nullptr;
    const char * dense_out = nullptr;
    const char * dense_in  = nullptr;
    int          n_gpu_layers = 0; // -ngl: the layers on a GPU (a Vulkan build: GGML_VK_VISIBLE_DEVICES picks the device)
    bool         mask_check_run = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mask-check") == 0) {
            mask_check_run = true;
        }
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0) {
            path = argv[++i];
        } else if (strcmp(argv[i], "--dense-out") == 0) {
            dense_out = argv[++i];
        } else if (strcmp(argv[i], "--dense-in") == 0) {
            dense_in = argv[++i];
        } else if (strcmp(argv[i], "-ngl") == 0) {
            n_gpu_layers = atoi(argv[++i]);
        }
    }
    if (path == nullptr) {
        fprintf(stderr, "usage: %s -m <dir>/qwen4exp-moe.gguf [--dense-out <file> | --dense-in <file> | --mask-check] [-ngl <n>]\n", argv[0]);
        return 1;
    }

    // the runs are compared bit for bit: Metal on an AMD GPU (the 5500M of a MacBook) computes run-to-run different
    // values with concurrent dispatch, upstream as well (1.5e-8 apart there); ordered dispatch, no effect elsewhere
    if (getenv("GGML_METAL_CONCURRENCY_DISABLE") == nullptr) {
        set_env("GGML_METAL_CONCURRENCY_DISABLE", "1");
    }

    // read once, before the first context
    set_env("LLAMA_QSA_CHECK", "1");
    set_env("LLAMA_QSA_MASK_POS", dense_out ? "0" : "1");
    set_env("LLAMA_QSA_ROWS", dense_out ? "0" : "2");
    set_env("LLAMA_QSA_ROWS_PAD", "4");
    set_env("LLAMA_QSA_POS_STRIDE_LOG2", std::to_string(STRIDE_LOG2).c_str());
    if (mask_check_run) {
        // the dense mask of every ubatch against the positions, pair by pair (read once, before the first context)
        set_env("LLAMA_QSA_MASK_DBG", "2");
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    if (argc > 1 && strcmp(argv[1], "--ple-read-error") == 0) {
        test_ple_read_error(path);
        llama_backend_free();
        return n_fail == 0 ? 0 : 1;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;

    llama_model_kv_override kvo[2];
    memset(kvo, 0, sizeof(kvo));
    kvo[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    snprintf(kvo[0].key, sizeof(kvo[0].key), "%s", "qwen4exp.attention.indexer.top_k");
    kvo[0].val_i64 = 16;
    mp.kv_overrides = kvo;

    const size_t log_load = log_size();
    llama_model * model = llama_model_load_from_file(path, mp);
    if (model == nullptr) {
        fprintf(stderr, "cannot load %s\n", path);
        return 1;
    }
    log_devices(log_load);

    if (mask_check_run) {
        test_image_streams(model);
        test_image_mask(model);
        llama_model_free(model);
        llama_backend_free();
        if (n_fail > 0) {
            fprintf(stderr, "%d checks failed\n", n_fail);
            return 1;
        }
        printf("OK\n");
        return 0;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // the scenarios the run with the dense mask covers, in the order of its file
    const std::vector<scenario> compared = {
        make_scenario("independent",     SC_INDEPENDENT, n_vocab, 1234),
        make_scenario("past the stride", SC_STRIDE,      n_vocab, 5678),
        make_scenario("one at a time",   SC_SINGLE,      n_vocab, 2468),
        make_scenario("started again",   SC_RESTART,     n_vocab, 1357),
    };

    if (dense_out) {
        // the runs of several sequences with the values out of the dense mask, for the other run to compare with: the
        // groupings carried as there, no mask from positions
        std::vector<logits_t> runs;
        for (const scenario & sc : compared) {
            multi_run dense;
            const bool ok = run_multi(model, sc, dense);
            CHECK(ok);
            CHECK(dense.n_abs == 0);
            if (sc.kind == SC_INDEPENDENT) {
                CHECK(dense.n_checked >= dense.n_multi);
            }
            runs.push_back(std::move(dense.logits));
        }
        CHECK(write_runs(dense_out, runs));
    } else {
        std::vector<logits_t> dense;
        if (dense_in) {
            const bool ok_read = read_runs(dense_in, dense);
            CHECK(ok_read && dense.size() == compared.size());
            if (!ok_read || dense.size() != compared.size()) {
                dense.clear();
            }
        }
        for (size_t i = 0; i < compared.size(); ++i) {
            test_scenario(model, compared[i], dense.empty() ? nullptr : &dense[i]);
        }
        test_scenario(model, make_scenario("copied prompt", SC_COPIES, n_vocab, 4321), nullptr);
        test_image(model);
    }

    llama_model_free(model);
    llama_backend_free();

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }

    printf("OK\n");

    return 0;
}
