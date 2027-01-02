#pragma once

// the fork's speculative decoding additions: the cost-aware draft length (--spec-auto) and the per-cycle trace

#include "llama.h"
#include "common.h"
#include "speculative.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// draft length cap of --spec-auto when --spec-draft-n-max is not given. 7 since 09.11 (the user's call): on the 395
// (06-decode, decode-20261109-203021, temperature 0) the cap 7 ran code 69.85 t/s against 60.74 with 3 (+15%: a file
// edit +23%, JSON +19%, new code +10%), prose 42.66 against 44.28 (-3.7%), all +9.6%, with the dense int8 mat-vec of
// 5-8 columns keeping its rows (ggml_vk_fork_mmvq_n5_rows4; with upstream's 4 rows the verify of 5 tokens cost 12 ms
// more than 4) and a calibration row per draft position. 3 from 12.10 to 09.11: the cap 6 had run 35.87 against 37.43
// on prose prompts before both changes (verify 7.7 ms per token against 6.5). The rollback states take ~0.45 GiB more
// than at 3 (788 MiB at 6 against 450 at 3); the 3090 had 3 ahead on 12.10 and is not measured since (its harness
// config pins 3). ngram-mod drafts are not bound by it
#define COMMON_SPECULATIVE_AUTO_N_MAX 7
// the cap of --spec-auto for a DFlash / DSpark draft without --spec-draft-n-max (the draft clamps it to its block size
// - 1). 7 measured 22.10 with the gate (chats to 213K): the 395 36.91 against 36.60 t/s at 3 (the block of 8 drafts in
// 10.8 against 7.2 ms), the 3090 26.42 against 28.02 (the 7 rollback states of the target take 450 MiB more VRAM from
// the expert cache, 49 slots per layer against 53, and the verifies get longer). so 3, as the MTP head
#define COMMON_SPECULATIVE_AUTO_N_MAX_DFLASH 3

struct common_speculative_impl;

// the type of an implementation (defined in speculative.cpp, where the struct is)
common_speculative_type common_speculative_impl_type(const common_speculative_impl * impl);

// the ubatch of an MTP draft context. it holds as many cells as the target, and its dense KQ mask is n_ctx x n_ubatch
// f16 both in the host compute buffer and on the device: 2 GiB each at 262144 x 4096 (the 395 11.10: compute buffers
// of the MTP context 2800 MiB on the device and 2248 MiB pinned on the host). the catch-up over a prompt goes in
// chunks of this size, llama_decode splits the target ubatch. LLAMA_MTP_UBATCH: tokens (default 1024), 0 = the target's.
// a --spec-draft-n-ubatch of the user is taken as given, without the cap (25.10: it was cut to the cap without a word)
uint32_t common_speculative_fork_mtp_ubatch(uint32_t n_ubatch);

// the ubatch of a DFlash / DSpark draft context. its decoder graph is reserved for n_ubatch tokens and computes the
// logits of all of them, [n_vocab, n_ubatch] f32: 3.8 GiB at 248320 x 4096, while a draft decodes one block (8
// positions per sequence) and the KV injection of the target features goes in chunks of this size anyway. on the 395
// (22.10) the reserve put the LM head of the draft on the CPU, with a 644 MiB copy of the target's output.weight and a
// 4564 MiB host compute buffer. LLAMA_DFLASH_UBATCH: tokens (default 512), 0 = the target's. a --spec-draft-n-ubatch of
// the user is taken as given, without the cap (25.10: it was cut to 512 without a word); the fit below still raises it
uint32_t common_speculative_fork_dflash_ubatch(uint32_t n_ubatch);

// a non-causal draft (DFlash, unless its model says dflash.attention.causal) decodes the blocks of all drafting
// sequences as one batch, which llama_decode takes only as one ubatch: n_seq_max blocks of n_max + 1 tokens, at most of
// the trained block size, to which the impl clamps n_max (LiliCorr: of its block size). its context then gets at least
// that many tokens per ubatch and per batch, over the cap above and
// over a smaller -ub; the assert of a larger batch was reached from 129 slots at n_max 3, from 33 at a block of 16
void common_speculative_fork_dflash_fit(const llama_model * model_dft, int32_t n_max, llama_context_params & cparams);

// the drafts of several generating slots (23.10, after Rulith Inference's apply_spec_draft_by_slots and
// apply_spec_even_drafts). the hybrid memory splits a verify batch into ubatches of equal tokens per sequence, so
// drafts of different lengths verify in two or three passes of the whole model (Rulith, three conversations at 4K:
// 34.3 -> 45.7 tok/s summed once even); and in this MoE a verified token reads ~10 more experts, which conversations
// decoding together cannot share (Rulith, four: 37.9 -> 47.4 tok/s with the cap).
// even: the MTP drafter keeps a sequence whose confident run ended drafting while another one is still confident and
// cuts all of them to the longest confident run; common_speculative_draft cuts what is left uneven to the shortest.
// only for a target that splits such a batch equally (params.tgt_split_equal): a KV cache of attention alone in one
// stream verifies drafts of any lengths in one pass, and there the cut only loses drafts. LLAMA_SPEC_EVEN=0: per
// sequence, as upstream
bool    common_speculative_fork_even_drafts(const common_params_speculative & params);
// the draft cap of a step with n_gen generating slots, -1 for none. default since 09.11: the most drafts a slot can
// take while the verify of all of them stays within LLAMA_SPEC_SLOT_BATCH (8) tokens, the mat-vec path of the expert
// matmuls (ggml_vk_use_mul_mat_vec_id: up to 8 tokens; a 9th moves them to the prompt kernels): 2 slots 3, 3 and 4
// slots 1, 5+ none. Before, "3,3,2,2,2,1" (Rulith's adaptation: two conversations three drafts, four two, eight one)
// verified 12 tokens with 4 slots: on the 395 4 streams ran 45.3 t/s together against 53.6 for one (06-decode,
// decode-20261109-211519; --spec-auto fit 30.4 ms per verified token at 4 slots against 5.2 at 1-2).
// LLAMA_SPEC_DRAFT_BY_SLOTS: an explicit list of the caps for 1, 2, ... slots, the last one for more ("3,3,2,2,2,1"
// is the old default), "0" or "" = no cap; LLAMA_SPEC_SLOT_BATCH=0: no cap either. one slot keeps --spec-auto as it is
int32_t common_speculative_fork_draft_by_slots(int n_gen);

// the width at which the device of the target model stops answering a thin matmul with the vec kernels
// (common_fork_mat_vec_max_cols), handed to the gate of --spec-auto before the first reply. 0 or less means nobody
// answered and the gate keeps its own ceiling; an explicit LLAMA_SPEC_AUTO_ROWS wins over the device either way
void common_speculative_fork_rows_ceiling(common_speculative * spec, int rows);

// the catch-up of the MTP head over a decoded batch (process of the MTP implementation): in chunks of the draft
// ubatch, so that the rows of the next chunk are rendered while the GPU computes the last one, and a batch longer than
// a verify keeps only its last row of hidden state (drafting goes on from it; accept follows verify batches only).
// on the 395 (14.10, GGML_TIMELINE) a 16384-token prompt batch stood the GPU 772 ms before the catch-up (the batch of
// 16384 rows of 40 KiB rendered in one piece) and 288 ms after it (all rows copied for the verify). false with
// LLAMA_SPEC_CATCHUP_FORK=0: one decode call of the whole batch and every row kept (upstream)
bool common_speculative_fork_catchup();

// ngram-cache: begin() of a prompt clears the context cache of the slot (the default since cca809f46), the prompt is
// indexed again in full from cache_size 0, so the n-grams of a chat history are counted once. upstream (since 83c2d012a)
// keeps the context cache across prompts, the history of a chat counted again with every prompt of it, and merges it
// into the dynamic cache file when the implementation goes. LLAMA_NGRAM_CACHE_KEEP=1: upstream
bool common_speculative_fork_ngram_cache_keep();

// LLAMA_DRAFT_LOAD_FIRST (1 by default since 15.10 night, 0: upstream order): the server loads the weights of the draft
// model (-md) before the target model and its context, and common_speculative_init_result takes them. the 395 (15.10
// night): PP 728.1 against 727.2, TG 37.75 against 37.55 in the chats to 213K; in 10 starts each, the head buffer past
// the carve-out failed to allocate once in the upstream order, never loaded first. on the 395 the head loaded last, after the KV
// and the compute buffers of the target, at ~99.2 GB of the device heap: past the 96 GiB carve-out, and its first
// upload stalled in some starts (15.10: the first start of each of three profile arms, exit 75 after 181 s). loaded
// first, its buffer is placed while the device is nearly empty and what goes past the carve-out is a compute buffer
void          common_speculative_fork_preload_draft(const common_params & params_base);
// the preloaded draft model of this path, once, nullptr when there is none
llama_model * common_speculative_fork_take_draft(const std::string & path);

// a drafted token stays in the draft while the acceptance of its own position is above thr_keep, and the drafter runs
// one more step while the acceptance predicted for the next position clears thr_step. both bars are numbers of the
// acceptance, so the width is a function of the text and the same prompt gives the same reply. before 31.12 the bars
// were the current rate times the fitted cost of a token, which made the answer depend on wall-clock times: two
// identical arms gave different text (three tasks of four in the band of 31.12, repeats of one arm 15,0% apart on the
// copying task), and on four slots the fit never settled, so 39% of the cycles ran with no policy at all. the cost fit
// is still kept and traced, it only decides nothing now. the acceptance comes from the head probability of the draft,
// calibrated against what the target accepted, or for drafts without probabilities (ngram) from the acceptance per
// position
struct common_speculative_auto {
    using draft_params_vec = std::vector<common_speculative_draft_params>;

    enum mode_t {
        MODE_OFF,   // no cap and no gate
        MODE_PROBE, // rotating cap on model drafts and no gate, keeps the fit and the calibration alive
        MODE_GATE,
    };

    static constexpr int    n_depth = 4;     // rows of the acceptance by position (drafts without probabilities): 0, 1, 2, 3+
    // calibration rows of the gated drafts: draft position 0..6, 7+. Rows 0-2 start from the draft probability as the
    // acceptance (worth two observations); the deeper rows start empty and lean on the row before them with the weight of
    // two observations: one row for 3+ (before 09.11) gave positions 4-6 the acceptance of position 3, and with a cap of 7
    // the head drafted 5-8 tokens in 32% of the cycles where positions 4-7 were accepted in 0.7-6% (395, 09.11)
    static constexpr int    n_depth_cal   = 8;
    static constexpr int    n_depth_prior = 3;
    static constexpr double w_lean        = 2.0;
    static constexpr int    n_bins  = 10;    // calibration columns: draft probability in steps of 0.1
    static constexpr double f_cal   = 0.99;  // forgetting factor of the acceptance estimates, per update
    static constexpr double f_cycle = 0.995; // forgetting factor of the cost and rate fits, per cycle
    static constexpr int    n_hist  = 17;

    struct seq_state {
        int8_t  st    = 0; // 0 idle, 1 waits for accept, 2 done
        int32_t n_drf = 0;
        int32_t n_acc = 0;
        double  pcum  = 1.0;

        common_speculative_type type = COMMON_SPECULATIVE_TYPE_NONE;

        std::vector<float> hp; // draft probability of each drafted token: the MTP head, the DFlash selector or sampler

        // trace only
        std::vector<std::vector<llama_token_data>> q; // draft candidates per position
        std::vector<uint8_t> q_dist; // per position: 1 when the logits of q are a token distribution of the drafter
        std::vector<float> pt; // target probability of the drafted token
        std::vector<float> pm; // highest target probability
        std::vector<float> ov; // sum of min(target, draft), the acceptance of exact speculative sampling with the drafter
                               // sampling at the target temperature; -1 where the drafter has no token distribution (the
                               // candidates of a DFlash2 lattice carry selector scores, not logits)
    };

    bool   enabled = false;
    FILE * trace   = nullptr;

    // per draft type: the probabilities of the gated drafts mean different things (the MTP head: its confidence, the
    // DFlash2 lattice: the share of the pick among the top_k of its selector row), so each type has its own table
    double cal_acc[COMMON_SPECULATIVE_TYPE_COUNT][n_depth_cal][n_bins] = {};
    double cal_n  [COMMON_SPECULATIVE_TYPE_COUNT][n_depth_cal][n_bins] = {};

    std::vector<double> pos_acc[COMMON_SPECULATIVE_TYPE_COUNT];
    std::vector<double> pos_n  [COMMON_SPECULATIVE_TYPE_COUNT];

    // mean conditional acceptance of the gated positions per type, predicts the next position before it is drafted
    double acc_sum[COMMON_SPECULATIVE_TYPE_COUNT] = {};
    double acc_n  [COMMON_SPECULATIVE_TYPE_COUNT] = {};
    // the same per position for positions 3+ (acc_next): position 4 of a draft is accepted less often than the mean
    double acc_sum_d[COMMON_SPECULATIVE_TYPE_COUNT][n_depth_cal] = {};
    double acc_n_d  [COMMON_SPECULATIVE_TYPE_COUNT][n_depth_cal] = {};

    // LLAMA_SPEC_AUTO_POOL3=1: one calibration row for positions 3+ with the draft probability as its prior and the mean
    // of all positions for the next one, as before 09.11
    bool pool3 = false;

    // the implementation whose draft keep() and pad() see, set by cap_begin
    common_speculative_type drafting = COMMON_SPECULATIVE_TYPE_NONE;

    // verify time [us] = t0 + t1 * n_tokens, least squares with forgetting
    double s0 = 0.0, sx = 0.0, sxx = 0.0, sy = 0.0, sxy = 0.0;
    double t0 = 0.0, t1 = 0.0;
    bool   fit_ok = false;

    double t_step = 0.0; // one draft decode step [us]
    double r_tok  = 0.0; // decayed totals of the tokens and the time, for the rate
    double r_us   = 0.0;

    double thr_keep = 0.0; // keep a drafted token while P > thr_keep
    double thr_step = 0.0; // run one more draft step while P * acc_mean > thr_step

    int32_t n_cap_probe = 1;
    // LLAMA_SPEC_AUTO_WARM, _PROBE, _ROWS, _THR, _STEP, read in init(). the warm up is the only probing left: one cycle
    // in 32 stayed a probe until the server died, which cost 8,6% of the cycles of an arm and changed nothing (84,0
    // against 85,6 on the copying task, inside the spread of the arm), while 24 cycles of warm up are too few (71,6).
    // the rows are the widest verify pass any drafter may ask for: the product of the acceptance per position that
    // impl_cap uses to bound the ngram draft has no ceiling of its own, and the first pass at a width the backend has
    // not drawn costs seconds (31.12: 9-16 rows cost 2,7-3,7 s against 96-264 ms for their repeats)
    int n_warm  = 64; // cycles that calibrate before the first gated one
    int n_probe = 0;  // after the warm up, one cycle in n_probe is a probe, 0 = never
    // the widest verify pass the gate may ask for. 8 as the fallback since 01.01: the backend switches the mat-vec kernel
    // above mul_mat_vec_max_cols (8 on this device, 4 where coopmat2 is on), and past that switch a pass costs 16,52 ms
    // per verified token instead of 7,01. The server asks the device and replaces it (common_fork_mat_vec_max_cols), see
    // set_rows_ceiling. LLAMA_SPEC_AUTO_ROWS=0 turns it off, another value also binds the drafters the gate
    // leaves alone - see rows_all
    int n_rows  = 8;
    bool rows_all = false; // the ceiling was asked for in the environment, so it binds every drafter and not the gate only
    // the two bars of the gate in per mille: LLAMA_SPEC_AUTO_THR, LLAMA_SPEC_AUTO_STEP. thr_keep is the acceptance a
    // drafted token needs at its own position, thr_step the predicted acceptance the next position needs for one more
    // draft step. 500 since 01.01: on the text the arms share it measured 4,3-9,4% ahead of every fixed floor, the ladder
    // showed nothing between 0,50 and 0,70 deciding anything, and 0,85 already starves the draft.
    // thr_step is off by default, and off means off: at 0,30 and 0,10 the arms were identical down to the cycle count
    // (1138 in four traces), so the rule does not fire in that range at all, while the 0,70 this defaulted to cost 4,6% on
    // the same text and ended 190 cycles of draft early on Russian. It is a knob for a drafter whose tail really is bad,
    // not a default
    int thr_p_keep = 500;
    int thr_p_step = 0;
    int64_t n_cycle  = 0;
    int64_t n_valid  = 0;
    int64_t n_probes = 0;
    mode_t  mode     = MODE_OFF;
    int32_t cap      = -1; // draft cap of a probe cycle

    int64_t hist[n_hist] = {}; // draft lengths of the gated cycles

    // the cycle in progress
    bool    open    = false;
    bool    valid   = false;
    int64_t t_start = 0;
    int64_t t_draft = 0;

    std::vector<seq_state> seqs;

    // per implementation in common_speculative_draft: the n_max to restore after a cap, the sequences skipped by a cap of 0
    std::vector<int32_t> n_max_save;
    std::vector<uint8_t> skipped;

    ~common_speculative_auto();

    void init(bool enabled, uint32_t n_seq, int32_t n_cap, const char * path_trace);

    // the width at which this device stops answering a thin matmul with the vec kernels, asked of it when the server
    // loads the model (common_fork_mat_vec_max_cols). It can only tighten what is already here, never loosen it: past 8
    // rows the tile of MUL_MAT_ID is numerically coarse, so a backend that answers wider does not get permission to
    // verify wider, it only keeps the floor. An explicit LLAMA_SPEC_AUTO_ROWS wins over the device: whoever typed that
    // number knows something the machine does not
    void set_rows_ceiling(int rows) {
        if (!rows_all && rows > 0 && rows < n_rows) {
            n_rows = rows;
        }
    }

    bool active() const {
        return enabled || trace;
    }

    // tokens per us
    double rate() const {
        return r_us > 0.0 ? r_tok / r_us : 0.0;
    }

    double acc_mean(common_speculative_type type) const {
        return acc_n[type] > 0.0 ? acc_sum[type] / acc_n[type] : 0.5;
    }

    // the predicted conditional acceptance of draft position j before it is drafted: the mean of all positions for
    // positions 0-2, deeper ones lean on the position before them
    double acc_next(common_speculative_type type, int j) const;

    // the calibration row of draft position j
    int cal_row(int j) const {
        return std::min(j, pool3 ? n_depth_prior : n_depth_cal - 1);
    }

    // the calibrated acceptance of a draft of this type at position j with probability p, 0 for a p that is not a
    // number (a DFlash selector row of -inf only)
    double acc_head(common_speculative_type type, int j, float p) const;
    double acc_pos(common_speculative_type type, int j) const;

    // draft cap for an implementation in this cycle: -1 keeps the caller's cap, 0 skips the implementation
    int32_t impl_cap(common_speculative_type type) const;

    // common_speculative_draft: begin the cycle and return the start time, end it after the drafts
    int64_t draft_begin(const draft_params_vec & dparams);
    void    draft_done(const draft_params_vec & dparams, const std::vector<common_speculative_impl *> & impl_last, int64_t t_start_us);

    // common_speculative_draft, per implementation: apply the cap before its draft and return it (-1 = none),
    // let the skipped sequences draft again after it, restore n_max after its drafts are taken
    int32_t cap_begin(common_speculative_type type, draft_params_vec & dparams);
    void    cap_drafted(int32_t cap_impl, draft_params_vec & dparams);
    void    cap_end(int32_t cap_impl, draft_params_vec & dparams);

    void cancel() {
        open = false;
    }

    void cycle_begin(const draft_params_vec & dparams);

    void draft_end(const draft_params_vec & dparams, const std::vector<common_speculative_impl *> & impl_last, int64_t t_us);

    // MTP and DFlash: called for each drafted token. false drops the token and ends the draft,
    // `more` = false keeps the token but ends the draft (MTP: no next head step; a DFlash block costs one decode)
    bool keep(llama_seq_id seq_id, const llama_token_data_array * cur_p, bool & more);

    void on_steps(int n_steps, int64_t t_us);

    // MTP with even drafts: a token drafted after the sequence's confident run, to the length of another sequence's
    // run (common_speculative_fork_even_drafts). its probability goes to the calibration with the verify result, the
    // gate does not decide it
    void pad(llama_seq_id seq_id, const llama_token_data_array * cur_p);

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted);

    void on_verify(llama_seq_id seq_id, size_t i, const llama_token_data_array * cur_p, llama_token id_draft, float temp);

    void fit();

    void cycle_end(int64_t now);

    void print() const;
};

// a DFlash2 / LiLiCorr lattice position for the gate of --spec-auto: the candidate ids and their scores given the
// pick at the position before, the softmax over them as the draft probabilities (the pick first). sampled: the pick was
// drawn from the softmax of the scores at the target temperature (--spec-draft-sampling probabilistic), so they are the
// token distribution of the drafter, and the gate judges the argmax of the row instead of the draw. false ends the draft
bool common_speculative_fork_lattice_keep(common_speculative_auto * ctl, llama_seq_id seq_id, const float * ids,
        const float * scores, int32_t top_k, int32_t chosen, bool sampled);
