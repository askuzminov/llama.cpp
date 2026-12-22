#pragma once

// the fork's command line options and its additions to the argument handling in arg.cpp

#include "arg.h"
#include "common.h"

#include "ggml-backend.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

// the fork's options are registered at fixed points of common_params_parser_init, so that --help keeps its order
enum common_arg_fork_at {
    COMMON_ARG_FORK_AT_CTX_CHECKPOINTS,  // after --ctx-checkpoints: --cache-ram-reserve
    COMMON_ARG_FORK_AT_CACHE_RAM,        // after --cache-ram: --cache-min-tokens, --cache-ram-min-tokens, --cache-idle-write
    COMMON_ARG_FORK_AT_CACHE_DISK,       // after --cache-disk: --cache-disk-mode
    COMMON_ARG_FORK_AT_N_CPU_MOE,        // after --n-cpu-moe: --moe-cache, --phase-mem
    COMMON_ARG_FORK_AT_SPEC_SYNTH_RATES, // after --spec-synth-rates: --spec-auto
};

void common_fork_add_args(common_arg_fork_at at, const common_params & params, const std::function<void(common_arg)> & add_opt);

// the fork's preset-only options of a model in models.ini, after those of common_params_add_preset_options: pool, and the
// options of the pool (pool-<key>) under COMMON_ARG_PRESET_POOL_FORK "_<KEY>"
#define COMMON_ARG_PRESET_POOL_FORK "__PRESET_POOL"

void common_fork_add_preset_options(std::vector<common_arg> & args);

// the options whose value is a key or a token (--api-key, --hf-token), by their environment variables: such a value is
// not printed and not listed, and the router gives it to an instance in its environment, not in its arguments
const std::vector<std::string> & common_fork_secret_envs();

// the value of an option as a log may print it: a key or a token is not printed. The preset loader prints every option
// it reads at the debug level, models.ini included
std::string common_fork_arg_log_value(const common_arg & opt, const std::string & value);

// --spec-auto in common_models_handler_apply, after the speculative type is inferred:
// spec_types_given - a type was requested, spec_types_default - no type is set (none requested, none inferred)
void common_fork_spec_auto_apply(common_params & params, bool spec_types_given, bool spec_types_default);

// add the extra buffer types of a device to the list that --override-tensor resolves names in
void common_fork_buft_list_add_extra(ggml_backend_dev_t dev, std::map<std::string, ggml_backend_buffer_type_t> & buft_list);
