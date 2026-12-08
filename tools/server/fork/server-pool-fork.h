#pragma once

// fork: a pool, the routers of a local network that share a model (pool = on in models.ini) (server-pool-fork.cpp)

#include "server-common.h" // json
#include "server-http.h"
#include "server-task.h"   // server_pool_plan_fork

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct common_params;
struct common_preset;
struct server_routes;
struct server_models_routes;

// the time something was busy with reads that overlap (the streams of a move over one link): the length of the union
// of their intervals, not the sum of the reads. Every read adds its own interval, so the order the readers report in
// does not matter: a clock closed by the last reader to report took the stamp of that reader for the end, which is not
// the latest one when a reader that ended earlier gets the lock later (08.12)
struct server_pool_busy_fork {
    std::vector<std::pair<int64_t, int64_t>> spans; // a read, from and to (us)

    void add(int64_t t_from, int64_t t_to) {
        spans.emplace_back(t_from, std::max(t_from, t_to));
    }

    double seconds() const {
        std::vector<std::pair<int64_t, int64_t>> sorted = spans;
        std::sort(sorted.begin(), sorted.end());
        int64_t total = 0;
        int64_t done  = INT64_MIN; // counted up to here
        for (const auto & span : sorted) {
            if (span.second > done) {
                total += span.second - std::max(span.first, done);
                done   = span.second;
            }
        }
        return total / 1e6;
    }
};

struct server_pool_fork {
    // a pool for each model with pool = on in the presets of the router, nullptr when there is none
    static std::unique_ptr<server_pool_fork> create(const common_params & params, server_models_routes & models_routes);

    server_pool_fork(const common_params & params, server_models_routes & models_routes, const std::vector<std::string> & models);
    ~server_pool_fork();

    // the requests for a model of a pool go through it; /pool (the dashboard, ?model= for one of several pools),
    // /pool/status, /pool/drain, /pool/reprobe and the routes of the other routers of the pools (/pool/router,
    // /pool/pull, /pool/probe) are added
    void attach(server_http_context & ctx_http, server_routes & routes);

    // the discovery of the other routers and the polling of the nodes
    void start();
    void stop();

    struct impl;
    std::vector<std::unique_ptr<impl>> pools; // one per model

    struct discovery_t;
    std::unique_ptr<discovery_t> disc; // one for all the pools; after them, so that it goes first
};

// the node side; server_routes in server-context.cpp has the handlers (*_pool_*_fork)

// the routes of the node side (/pool/node, /pool/export*, /pool/import*, /pool/probe) are only on an instance that a
// router started for a model with pool = on: the router sets LLAMA_SERVER_POOL_NODE=1 in its environment
// (server_pool_child_env_fork). any other server does not have them (404)
bool server_pool_node_fork();
void server_pool_child_env_fork(const common_preset & preset, std::vector<std::string> & env);

// GET /pool/node: the devices with their memory, for the dashboard of a pool
json server_pool_node_devices_fork();

// GET /pool/node: the temperature, power and fan of the GPUs as the system reports them, [] where it does not
// (server-gpu-sensors-fork.cpp)
json server_gpu_sensors_fork();

// a conversation moves to another node with its cached state, read and written in chunks by the HTTP threads, with
// nothing written to disk: the export sends the file of a state on disk (a hard link pool-export-<id>.bin next to it in
// the --cache-spill-dir) or a copy of a state in RAM, the import parses the chunks into RAM
std::string           server_pool_xfer_id_fork();
// the link of an export: empty when `id` is not one of 1 to 32 lowercase hex digits or the node has no spill dir
std::filesystem::path server_pool_xfer_path_fork(const std::string & spill_dir, const char * kind, const std::string & id);
// the pieces an export sends (server_prompt_cache::pool_export), kept until POST /pool/export/done
void server_pool_xfer_plan_fork(const std::string & id, server_pool_plan_fork plan);
void server_pool_xfer_forget_fork(const std::string & id);
// a reader of an export: it keeps the plan and its file open, so that reading a state in chunks does not look the plan
// up and open the file again for every chunk; the bytes are copied once, into `out` of read()
struct server_pool_xfer_reader_fork {
    virtual ~server_pool_xfer_reader_fork() = default;

    // appends `n` bytes of what is left of the export, fewer when the export ends: an empty `out` after a call means
    // its end. false only when a read failed, with `error` set
    virtual bool read(std::string & out, uint64_t n, std::string & error) = 0;
};

// nullptr with `error` set when `id` is not an export of this node; the reader starts at `offset`
std::shared_ptr<server_pool_xfer_reader_fork> server_pool_xfer_open_fork(const std::string & id, uint64_t offset,
                                                                         std::string & error);
// the chunks of import `id` come in order, offset 0 starts it. max_bytes: the largest state the node takes
// (server_context_meta::pool_import_max_fork), 0 = any
bool server_pool_inbox_write_fork(const std::string & id, uint64_t offset, const std::string & data, uint64_t max_bytes,
                                  std::string & error);
// the import `id`, no longer kept here; nullptr when there is none
std::shared_ptr<server_pool_inbox_fork> server_pool_inbox_take_fork(const std::string & id);
// what a pool that stopped midway left: exports and imports untouched for `idle_s`, and the links older than that
void server_pool_xfer_clean_fork(const std::string & spill_dir, int idle_s);

// a request a pool makes itself (the polls of the nodes, the probes, the chunks of a move): the router logs it at the
// debug level only. a request of a client the pool sends on is logged as any other
bool server_pool_quiet_fork(const server_http_req & req);

// a router as a node: POST /pool/import/data goes to the instance of ?model=, the chunks are not JSON
server_http_context::handler_t server_pool_router_post_fork(server_models_routes & routes);
