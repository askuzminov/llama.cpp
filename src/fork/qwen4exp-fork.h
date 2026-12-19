#pragma once

// the fork's qwen4exp: QSA over pooled block keys kept across passes (llama-memory-hybrid-idx-fork), the MTP draft
// head, PLE rows read on demand (llama_row_cache). models.h keeps the upstream struct; llama_model_create picks this
// one unless LLAMA_UPSTREAM lists qwen4exp (see llama-fork.h)

#include "models/models.h"
#include "llama-row-cache-fork.h"

class llama_memory_hybrid_idx_fork_context;
class llama_kv_cache_context;
class llama_kv_cache;
struct llama_ubatch;

struct llama_model_qwen4exp_fork : public llama_model_base {
    // out of line: the members hold types complete only in qwen4exp-fork.cpp
    llama_model_qwen4exp_fork(const struct llama_model_params & params);
    ~llama_model_qwen4exp_fork() override;

    class llm_graph_input_qsa;
    class llm_graph_input_qsa_pos;

    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    // upstream 652d559ed moved the node budget out of the arch switch in graph_max_nodes into this virtual: the base
    // gives 8 where the arch switch gave qwen4exp 32, and past the budget ggml_graph_add_node asserts
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    // upstream b8cf501a3 moved the memory layer filters out of llama_model::create_memory into this virtual: the base
    // returns none, and without the idx filter the fork would get a plain llama_memory_hybrid, not the idx one
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    // under -lzm dio the PLE table is never loaded: per_layer_tok_embd stays null and the rows
    // are read from the file on demand instead
    bool                             ple_cached = false;
    std::unique_ptr<llama_row_cache> ple_cache;

    // the PLE rows of the next ubatch of a prompt, gathered from the row cache while the current one computes: the
    // gather took 170-178 ms of each 4096-token ubatch on the 395 (12.10), in series with the graph. start() is called
    // before the graph of a ubatch runs, take() by the PLE input of the next one, which uses the rows only when its
    // row list is the one gathered. LLAMA_PLE_PREFETCH=0: off
    struct ple_prefetch;
    mutable std::unique_ptr<ple_prefetch> ple_pf;
    void ple_prefetch_start(const llama_ubatch & next, const llama_kv_cache_context * mctx) const;
    bool ple_prefetch_take(const std::vector<int32_t> & idx, std::vector<float> & dst) const;

    // the first ubatch of a decode that no call before it read ahead (llama_fork_prefetch_first, 27.10), from the top of
    // the decode: its gather runs during the phase step and the reserve, a median 0.21 s a prompt turn on the 3090,
    // instead of before the graph (205 ms of each 3923-token turn there). keeps a gather in flight that covers it.
    // LLAMA_PLE_PREFETCH_FIRST=0: off
    void ple_prefetch_first(const llama_ubatch & first, const llama_kv_cache & kv) const;
    // the gather of idx in the background, in place of the one before it; keep: not when the one in flight covers idx
    void ple_prefetch_launch(std::vector<int32_t> && idx, bool keep) const;

    // the PLE rows of tokens a coming decode will hold, read from the row cache by a worker now, so that the input
    // of that decode finds them in the page cache: the draft tokens of a speculative round while the next ones are
    // drafted (llama_prefetch_tokens). only the last n_new tokens of next are read. LLAMA_PLE_WARM=0: off
    struct ple_warmer;
    mutable std::unique_ptr<ple_warmer> ple_wm;
    void ple_warm(const llama_ubatch & next, const llama_kv_cache & kv, int64_t n_new) const;

    // LLAMA_MTP_WINDOW: the cells the dense MTP head attends to, 0 for the whole context
    static int64_t mtp_window();

    // the LM head of the MTP head over a subset of the vocabulary (09.11, on by default since 10.11, LLAMA_MTP_VOCAB=0
    // for the whole head): the head's LM head was 2.29 of its 2.43 ms a draft step on the 395 (248320 rows). The base is
    // the LLAMA_MTP_VOCAB_BASE (32768) most frequent tokens of a counts file, then the first ids (byte-level BPE gives
    // the earlier merges, the frequent pieces, the lower ids; 31860 of the first 32768 are ASCII, 142 Cyrillic), the
    // tokens of the scripts in LLAMA_MTP_VOCAB_SCRIPTS (cyrillic: 18580 tokens of the Qwen vocabulary) and the control
    // tokens; LLAMA_MTP_VOCAB_RING slots (16384) hold the tokens the head's batches bring - every prompt token on the
    // catch-up and every accepted one - that the base has not, in CLOCK order. The counts file (LLAMA_MTP_VOCAB_STATS,
    // src/fork/llama-mtp-vocab-stats-fork.h): by default mtp-vocab-stats-<hash of the vocabulary>.txt in the llama.cpp
    // cache, "none" for no file; the tokens of the head's batches are counted and added to it when the model is freed
    // (a killed server writes nothing; LLAMA_MTP_VOCAB_STATS_SAVE=0: never). The draft logits are -inf outside the
    // subset, as an EAGLE3 draft vocabulary; the target verifies every draft. null when off or for a head it cannot take
    struct mtp_vocab;
    mutable std::unique_ptr<mtp_vocab> mtp_vocab_sub;
    mutable bool                       mtp_vocab_failed = false; // the subset could not be made: once, not per graph
    mtp_vocab * mtp_vocab_for(const ggml_tensor * output) const;

    // whether the draft context keeps the KV of the dense MTP head as a window of mtp_window() positions per sequence
    // (a SWA cache of window*n_seq + n_ubatch cells). with several slots the last cells of a shared cache are not
    // the last positions of each slot, which the window over the last cells needs; with one slot it is the exact window
    // in a small cache, and the states of every slot count have the same layout (a pool moves them between nodes).
    // LLAMA_MTP_WINDOW_KV: 1 (default) always, -1 with several sequences only, 0 never. when true, sets the size and
    // the SWA of the cache
    static bool mtp_window_kv(const llama_cparams & cparams, uint32_t & kv_size, uint32_t & n_swa, llama_swa_type & swa_type);

    struct graph : public llm_build_delta_net_base {
        graph(const llama_model & model, const llm_graph_params & params);
    protected:
        // tag-dispatched ctor for graph_mtp: binds the members without building the trunk
        struct no_build_t {};
        graph(const llama_model & model, const llm_graph_params & params, no_build_t) :
            llm_build_delta_net_base(params), model(model) {}

        // HC replaces every layer norm: residual is [n_embd, hc, n_tokens]
        // w_down_inject: the merged [w_down | w_inject] weight of newer files, w_down and w_inject are null then
        ggml_tensor * build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor * w_down_inject,
                    ggml_tensor ** inject,
                            int   il);

        ggml_tensor * build_hc_combine(
                    ggml_tensor * residual,
                    ggml_tensor * block_out,
                    ggml_tensor * inject,
                            int   il);

        ggml_tensor * build_layer_attn(
              llm_graph_input_attn_kv * inp_attn,
  const llama_memory_hybrid_idx_fork_context * mctx_hyb,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int * sections,
                            int   il);

        // dense self-attention restricted to the cells that top_k names
        ggml_tensor * build_attn_qsa(
        llm_graph_input_attn_kv * inp,
  const llama_memory_hybrid_idx_fork_context * mctx_hyb,
                    ggml_tensor * q_cur,
                    ggml_tensor * k_cur,
                    ggml_tensor * v_cur,
                    ggml_tensor * top_k,
                          float   kq_scale,
                           bool   kv_host,
                            int   il);

        // the QSA cache layout inputs do not depend on the layer, only on its compress ratio,
        // so the layers sharing a ratio share one input set
        std::map<uint32_t, llm_graph_input_qsa *> qsa_inps;

        // row view of the KQ mask input, shared by the QSA layers - see build_attn_qsa
        ggml_tensor * qsa_kq_mask_rows = nullptr;

        // the positions the QSA layers take their mask values from instead of the KQ mask - see build_attn_qsa
        llm_graph_input_qsa_pos * qsa_pos_inp = nullptr;

        // QSA: token indices this layer's queries may attend to, or nullptr for dense
        ggml_tensor * build_qsa_top_k(
  const llama_memory_hybrid_idx_fork_context * mctx_hyb,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor * kq_mask,
                            int * sections,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // build_rs writes the state tensor in place, so one gather per cache tensor is reused
        std::map<ggml_tensor *, ggml_tensor *> rs_rows;

        // one conv history per cache tensor: delta-net and PLE each have their own
        ggml_tensor * build_conv_state_at(
             llm_graph_input_rs * inp,
                    ggml_tensor * conv_states_all,
                    ggml_tensor * x,
                        int64_t   state_cols,
                        int64_t   channels,
                            int   il);

        // the delta net of the graph of the fork, with the state snapshots of n_rs_seq + 1 slots. upstream reads and
        // writes those slots through its own replay layout, which the conv history of the fork is not
        ggml_tensor * build_recurrent_attn_snapshots(
             llm_graph_input_rs * inp,
                    ggml_tensor * ssm_states_all,
                    ggml_tensor * q,
                    ggml_tensor * k,
                    ggml_tensor * v,
                    ggml_tensor * g,
                    ggml_tensor * b,
                    ggml_tensor * s,
                            int   il);

        ggml_tensor * build_inp_ple(
  const llama_memory_hybrid_idx_fork_context * mctx_hyb);

        ggml_tensor * build_ple(
             llm_graph_input_rs * inp,
                    ggml_tensor * emb,
                    ggml_tensor * hidden,
                            int   il);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);

        const llama_model & model;
    };

    // LLM_GRAPH_TYPE_DECODER_MTP draft head: one HC-wrapped dense-attention + MoE block
    struct graph_mtp : public graph {
        graph_mtp(const llama_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
