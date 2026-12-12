#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // fork: deferred rollback of the gated delta net (ggml_gated_delta_net_lazy, 24.10, after Rulith Inference's
    // apply_gdn_deferred_rollback; LLAMA_GDN_LAZY=0: off). a short batch leaves the state row of its cell as it found it
    // and records per token what a replay needs, the next batch replays the records its rollback kept. per recurrent
    // layer a record buffer [rec_floats, 1 + n_rs_seq, 2 * size] (two sets a cell: the next batch reads one and writes
    // the other), per cell the records its last batch left - 0: its rows hold the state as the plain net leaves them,
    // plane rs_idx of the cell - and the set that holds them
    uint32_t rec_floats = 0;
    int32_t  gdn_s  = 0; // S_v = S_k
    int32_t  gdn_hv = 0; // value heads
    int32_t  gdn_hk = 0; // key heads
    std::vector<ggml_tensor *> rec_l;
    std::vector<uint32_t>      rec_n;
    std::vector<uint8_t>       rec_set;

    bool lazy_on() const { return rec_floats > 0; }

    // the records of a cell turned into the snapshot planes the plain net would have written for its last batch, the
    // records dropped: what a state save reads (plane rs_idx) and what two sequences sharing the cell read from then on.
    // The replay runs on the device of each layer (rec_backends, made on first use), so the planes have the bits the
    // plain net leaves there
    void rec_flatten(uint32_t cell);
    std::map<ggml_backend_dev_t, ggml_backend_ptr> rec_backends;

    // the info rows of the replay per buffer type of the state rows, [5, n_rs_seq] and [5, 1], allocated with the RS
    // buffers: a replay allocated them on each flatten, and a refused allocation of 256 bytes aborted the server on a
    // full card (12.11, the 3090 with LLAMA_MOE_CACHE_MARGIN_MIB=512 and the CUDA guard of the free memory)
    std::map<ggml_backend_buffer_type_t, std::pair<ggml_tensor *, ggml_tensor *>> rec_info;

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

    // fork: a ubatch that fails (llama-memory-recurrent-fork.cpp). find_slot() moves the cells of the sequences of a
    // ubatch together and names for each cell of that range the row its state comes from, the graph then moves the
    // states. when the graph did not run the cells named rows that held other states: a sequence outside the ubatch
    // whose cell had moved went on with the state of another sequence, and the records and the pending rollback of the
    // cells of the range were gone (16.11). ubatch_save() keeps what apply() and the fill of the inputs change
    struct ubatch_undo {
        bool                  valid = false;
        std::vector<mem_cell> cells;
        uint32_t              head = 0;
        uint32_t              used = 0;
        std::vector<uint32_t> rs_idx;
        std::vector<uint32_t> rec_n;
        std::vector<uint8_t>  rec_set;

        // the sequences of the ubatch, each with its lowest position
        std::vector<std::pair<llama_seq_id, llama_pos>> seqs;
    };

    ubatch_undo undo;

    void ubatch_save(const llama_ubatch & ubatch);

    // puts the cells back and returns the sequences whose state is lost, removed from this memory already. started
    // (the graph was submitted): the sequences of the ubatch and every other one with a row the graph writes. else
    // only a sequence of the ubatch whose new positions do not come after its state (the next patches of an image):
    // seq_rm cannot tell them from the positions the state holds
    std::vector<llama_seq_id> ubatch_restore(bool started);

    void ubatch_failed(bool started) override;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

    // fork: deferred rollback of the gated delta net (llama_memory_recurrent::rec_l)
    ggml_tensor * get_rec_l(int32_t il) const;
    bool     lazy_on() const;
    uint32_t get_n_rs_seq() const;
    int32_t  gdn_s() const;
    int32_t  gdn_hv() const;
    int32_t  gdn_hk() const;

    // whether every i < n reads its state from its own cell (head + i)
    bool s_copy_own_cell(int n) const;

    // the per-cell input of the net with deferred rollback (lazy, n = n_seqs) or of the replay before the plain net
    // (n = n_rs, the extras build_rs copies along included): row read, row written, records replayed, set read, set
    // written. reads the rollback index without consuming it (s_copy does that) and moves the cells on: after the
    // lazy net they hold n_seq_tokens records in the other set, after the plain one none
    void lazy_info(int32_t * info, int n, bool lazy, uint32_t n_seq_tokens) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
