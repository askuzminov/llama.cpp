#pragma once

#include "server-common.h"
#include "server-task.h"
#include "fork/server-task-fork.h"

#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
        n_used   = 0;
        n_prompt = 0; // fork
        n_turns  = 0; // fork
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
            n_used,
            n_prompt, // fork
            n_turns,  // fork
        };
    }

    // fork: how many times this prompt was restored from the prompt cache. Travels with the prompt in
    // and out of the cache and survives a restart via the spill file, so the disk budget can keep
    // the most frequently used prompts.
    uint32_t n_used = 0;

    // fork: the tokens of the prompt of the last task on this state, the answer comes after them; 0: not known (a state
    // from disk). what the next request leaves of it tells the tail it rewrote (server_ckpt_tail_fork)
    int32_t n_prompt = 0;

    // fork: the tasks that went on from this state one after another, 0: not known. 1 is a request nothing continued
    // yet: its slot gives way before the slot of a conversation (server_context_impl::evict_before_fork)
    int32_t n_turns = 0;

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }

    // fork: spill bookkeeping. size() counts RAM-resident bytes: a spilled state contributes 0 for
    // `data` (written out and freed), but its checkpoints stay in RAM until free_ram drops them.

    // on_disk means a file named after `uid` holds this exact state and disk_bytes is what it
    // occupies there. `data` may be freed from RAM or kept alongside it.
    uint64_t uid        = 0;
    bool     on_disk    = false;
    size_t   disk_bytes = 0;
    bool     disk_evicted = false; // the shared budget removed its file: writing it back would only fight the budget
    uint32_t used_unsaved = 0;     // fork: restores the header of the file does not count yet (spill_note_used)

    // context checkpoints the file holds. The RAM copy is complete only when the list matches it,
    // and only then is dropping the list free
    size_t   ckpt_on_disk = 0;

    // fork: the checkpoints the file holds, as marks (server_prompt_cache::ckpt_marks)
    std::vector<server_ckpt_mark_fork> ckpt_marks = {};

    // the disk copy is up to date and the blobs are still in RAM: dropping the RAM costs no I/O,
    // and a cache hit needs no read back
    bool is_clean() const { return on_disk && data.size() > 0; }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    // limit_size_mib 0 = no size limit; --cache-ram -1 (auto) is resolved to a positive size by the
    // caller, and --cache-ram 0 means the cache is never created
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, size_t reserve_bytes = 0,
                        const std::string & spill_dir = "", size_t spill_limit_bytes = 0,
                        uint64_t signature = 0, uint64_t owner = 0, bool has_mtmd = false);

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot);

    // may_write = false (fork): the RAM limit kept only as far as no disk write is needed, see free_ram
    void update(bool may_write = true);

    // fork: host-RAM reserve and disk spill, defined in fork/server-task-fork.cpp
    ~server_prompt_cache();

    // the smallest piece of work worth a disk write: a shorter state stays in RAM only, and a state
    // whose front is already on disk is not written again until it grows this much past it (0 = no
    // minimum)
    size_t min_tokens = 0;
    // prompts shorter than this are not kept in RAM at all (--cache-ram-min-tokens, 0 = no minimum)
    size_t ram_min_tokens = 0;

    // keep at least this much host RAM free by evicting cached prompts, in bytes (0 = disabled)
    size_t reserve_size = 0;

    // fork: the host RAM is below the reserve and the cache had nothing in RAM to give back; when that was last logged
    bool    reserve_short    = false;
    int64_t t_reserve_log_us = 0;

    // [experimental] disk spill: when spill_dir is set, cold states are written to disk instead of
    // being dropped under memory pressure; spill_limit caps the shared directory across models (0 = unlimited).
    std::string spill_dir;
    size_t      spill_limit = 0;
    uint64_t    next_uid    = 1;
    // the directory budget removed a file of another model once: the rest say the same thing
    bool        spill_warned_shared = false;

    // identifies the model / context configuration the spilled states belong to. Only files with
    // this signature can be restored.
    uint64_t signature = 0;

    // identifies the model file. A file of this owner with another signature is this model under an
    // old configuration and is removed on load; files of other owners are left alone
    uint64_t owner = 0;

    // an mmproj is loaded, so a spilled prompt may hold media chunks and can be restored with them
    bool has_mtmd = false;

    size_t disk_size() const; // completed cache bytes in the shared directory

    // what the spill dir did, counted here because the counters of the disk cache do not see these files
    server_prompt_cache_spill_stats get_spill_stats();

    server_prompt_cache_spill_stats spill_stats;

    // the directory is only walked again when its mtime moved: a scrape of /metrics must not open every file
    uint64_t                            spill_dir_n    = 0;
    uint64_t                            spill_dir_size = 0;
    std::filesystem::file_time_type     spill_dir_mtime;

    // the cached state that load() restores for tokens_new: it keeps more of itself and of tokens_new than tokens_cur does. states.end() when there is none
    // fork: prompt_cur with its checkpoints (find_best_fork)
    std::list<server_prompt_cache_state>::iterator find_best(const server_prompt & prompt_cur, const server_tokens & tokens_new);
    // fork: lora_new is the config of the new prompt, the states made with another one are skipped
    std::list<server_prompt_cache_state>::iterator find_best(const server_prompt & prompt_cur, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new);

    // fork: LLAMA_CACHE_BEST (16.11, 1 by default, 0: upstream). the state a request goes on from the furthest: the
    // tokens it takes from the state as the slot restores it (n_reuse), of equal ones the state in RAM, then the one
    // that keeps more of itself. upstream wants a state to keep more of itself and of the request at once: a client
    // that rewrites the tail of its last message (the 395, 14.11: three images that end every request) then gets an
    // older state, whose lost tail is shorter, in place of the one saved last (3770 tokens read again in one turn),
    // and of two states that the request continues in full (a record on disk and the fresh state in RAM) the first
    std::list<server_prompt_cache_state>::iterator find_best_fork(const server_prompt & prompt_cur, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new);
    static bool find_best_fork_on();

    // fork: what the last load() took: 0 nothing, 1 a state in RAM, 2 a state read from disk
    int last_load = 0;

    // fork: the memory goes back only to a context checkpoint (recurrent, hybrid, SWA with its window n_swa)
    bool    need_ckpt = false;
    int32_t n_swa     = 0;

    // fork: the tokens a request of n_req tokens takes from a state of `tokens` that shares n_match of them, when a slot
    // restores the state as server_context_impl does: all it shares when the memory rolls back by itself or the request
    // goes on from the end of the state, else up to the checkpoint the slot goes back to (0: none)
    size_t n_reuse(const server_tokens & tokens, const std::vector<server_ckpt_mark_fork> & ckpts, size_t n_match, size_t n_req) const;

    // fork: the marks of the checkpoints of a state: of its file, unless RAM holds more of them
    std::vector<server_ckpt_mark_fork> ckpt_marks(const server_prompt_cache_state & st) const;
    static std::vector<server_ckpt_mark_fork> ckpt_marks(const std::list<std::shared_ptr<const common_prompt_checkpoint>> & ckpts);

    // evict oldest cached prompts until host RAM stays above the reserve, assuming `extra`
    // more bytes are about to be allocated. No-op when the reserve is disabled/unknown.
    // fork: may_write = false (a slot runs and its decode must not wait for the disk): what a write would relieve is
    // dropped instead, host RAM below the reserve costs more than a cache miss. false when the cache could not cover
    // the deficit
    bool evict_for_reserve(size_t extra, bool may_write = true);

    // fork: room in host RAM for `bytes` more above the reserve before a state comes from another node (--pool): older
    // states go to disk (the --cache-min-tokens step still holds), shorter ones are dropped. false when the cache could
    // not make that room. true where the free host RAM is unknown
    bool make_room(size_t bytes);

    // spill support (no-ops when spill_dir is empty)
    // paths are std::filesystem::path rather than std::string: spill_dir arrives as UTF-8, and the
    // narrow filesystem APIs on Windows interpret narrow strings in the ANSI codepage instead
    std::filesystem::path spill_dir_path() const;
    std::filesystem::path spill_path(uint64_t uid) const;
    // RAM -> disk, keeps st.data (the state becomes clean). `cancel` is polled between device
    // transfers: when it fires the partial file is removed and the state stays dirty. A state whose
    // file would not fit in `disk_free` bytes is skipped, so is one below the --cache-min-tokens step.
    // The disk-only prefixes the new file covers are erased from `states`
    bool write_state(server_prompt_cache_state & st, const std::function<bool()> * cancel = nullptr, size_t disk_free = SIZE_MAX);
    // the state is not worth a disk write: shorter than --cache-min-tokens, or grown less than it past a front on disk
    bool below_step(const server_prompt_cache_state & st) const;
    void evict_state(server_prompt_cache_state & st);   // free st.data of a clean state, no I/O
    bool spill_state(server_prompt_cache_state & st, size_t disk_free = SIZE_MAX); // write_state + evict_state, keeps st in the list
    bool unspill_state(server_prompt_cache_state & st); // disk -> RAM (reads st.data back, keeps the file)

    // write dirty states to disk while nothing else runs, then enforce the RAM budget without more writes. all: every
    // dirty state (write-behind, --cache-idle-write); else only those the RAM limit pushes out (fork default).
    // `interrupted` is polled between states so a request that arrives does not wait for the rest.
    // Returns the number of states written.
    size_t write_behind(const std::function<bool()> & interrupted, bool all);
    void erase_spill(const server_prompt_cache_state & st); // delete the backing file, if any
    // fork: a restore of a state into the count in the header of its file, under the directory lock that the budget
    // prunes under. A busy directory keeps the restores in used_unsaved, they go in at the next hold of the lock
    void spill_note_used(server_prompt_cache_state & st);
    void spill_flush_used();                                                      // the caller holds the directory lock
    bool spill_add_used(const server_prompt_cache_state & st, uint32_t n_hits);  // the caller holds the directory lock
    bool spill_exists(server_prompt_cache_state & st); // refresh after another process evicts a file
    void enforce_disk_limit(); // global LRU over spill_limit
    bool prune_disk(size_t limit); // the caller holds the directory lock

    // cold start: adopt the spill files left by a previous run whose signature matches. Returns
    // the number of states adopted.
    size_t restore_spilled();

    // shutdown: push everything still resident to disk and keep the files for the next run
    void persist();
    // spill oldest resident states, discarding RAM that cannot be saved, until at least `need` bytes are relieved.
    // Returns RAM bytes relieved. Also enforces the disk budget.
    // may_write = false: only what needs no write (states write_behind already put on disk)
    size_t free_ram(size_t need, bool may_write = true);
    size_t drop_resident(size_t need); // discard RAM copies, keeping valid spill files

    // fork: while set, a save keeps the RAM limit only as far as no disk write is needed - the cache can stay above it
    // until the next update(), and write_behind writes the new states out while the server is idle. set around the
    // saves made while other slots run, which must not wait for the disk; the host RAM reserve then drops what it
    // would have written (evict_for_reserve). it defers only with a disk cache: without one free_ram never
    // writes and drops the oldest states to the limit at once, and the idle write_behind and update(false) run only
    // with a spill dir
    bool defer_writes = false;

    // fork: defer_writes for a scope, the value before it back on the way out: a save or a load that throws (no host
    // memory for a state) must not leave the cache dropping what it would write for the rest of the process
    struct defer_scope {
        server_prompt_cache * cache;
        bool                  prev;

        defer_scope(server_prompt_cache * cache, bool defer) : cache(cache), prev(cache ? cache->defer_writes : false) {
            if (cache) {
                cache->defer_writes = defer;
            }
        }
        ~defer_scope() {
            if (cache) {
                cache->defer_writes = prev;
            }
        }
        defer_scope(const defer_scope &) = delete;
        defer_scope & operator=(const defer_scope &) = delete;
    };

    // fork: host RAM the server holds outside the cache within the cache's RAM limit - the states of slots paused for
    // room (room_pause_fork): the limit counts them, the cache gives way. empty = none
    std::function<size_t()> ram_outside;

    // fork: --pool, a conversation moves to another node with its state. the signature without the machine (no path
    // or file time of the model): another node of the same model and configuration has the same
    uint64_t signature_portable = 0;
    // the state `it` for a request of `n_req` tokens that shares `n_match` with it: `plan` sends its file (linked at
    // `link`) or a copy of its blobs, with the checkpoint the request goes back to. need_ckpt: the memory cannot roll
    // back part of a sequence; n_swa: its window, 0 = none. false, with plan.n_reuse below min_reuse, when the request
    // takes less from the state
    bool pool_export(std::list<server_prompt_cache_state>::iterator it, const std::filesystem::path & link, size_t n_match,
                     size_t n_req, bool need_ckpt, int32_t n_swa, size_t min_reuse, server_pool_plan_fork & plan,
                     std::string & error);
    // a state another node of `signature_from` sent joins this cache in RAM
    bool pool_import(server_pool_inbox_fork & inbox, uint64_t signature_from, size_t & n_tokens, std::string & error);

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    // true if a copy of the state is left outside the RAM: a dropped state without one is computed again
    bool save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
