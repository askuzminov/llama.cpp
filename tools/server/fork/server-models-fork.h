#pragma once

// fork: what the router gives an instance in its environment and not in its arguments (server_models::load). The
// arguments are printed at every spawn and listed by GET /models, a key or a token must not be there

#include "fork/arg-fork.h" // common_fork_secret_envs
#include "preset.h"

#include <algorithm>
#include <string>
#include <vector>

// Windows takes the names of the environment without their case (LLAMA_API_KEY and llama_api_key are one variable, and
// the CRT of the router reads either), every other system with it
#if defined(_WIN32)
constexpr bool SERVER_CHILD_ENV_IGNORE_CASE_FORK = true;
#else
constexpr bool SERVER_CHILD_ENV_IGNORE_CASE_FORK = false;
#endif

// `entry` of an environment ("NAME=value") is the variable `key`
inline bool server_child_env_is_fork(const std::string & entry, const std::string & key,
                                     bool ignore_case = SERVER_CHILD_ENV_IGNORE_CASE_FORK) {
    if (entry.size() <= key.size() || entry[key.size()] != '=') {
        return false;
    }
    const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? (char) (c - 'A' + 'a') : c; };
    for (size_t i = 0; i < key.size(); ++i) {
        if (ignore_case ? lower(entry[i]) != lower(key[i]) : entry[i] != key[i]) {
            return false;
        }
    }
    return true;
}

// the inherited value of `key` in a child environment, empty when it has none
inline std::string server_child_env_get_fork(const std::vector<std::string> & env, const std::string & key,
                                             bool ignore_case = SERVER_CHILD_ENV_IGNORE_CASE_FORK) {
    for (const std::string & e : env) {
        if (server_child_env_is_fork(e, key, ignore_case)) {
            return e.substr(key.size() + 1);
        }
    }
    return "";
}

// replace any inherited value of `key`, under whatever spelling of the name the system takes for it
inline void server_child_env_set_fork(std::vector<std::string> & env, const std::string & key, const std::string & value,
                                      bool ignore_case = SERVER_CHILD_ENV_IGNORE_CASE_FORK) {
    env.erase(std::remove_if(env.begin(), env.end(), [&](const std::string & e) {
        return server_child_env_is_fork(e, key, ignore_case);
    }), env.end());
    env.push_back(key + "=" + value);
}

// the preset of an instance without its keys and tokens: for its arguments and for the listing of GET /models.
// --api-key-file stays: it names a file, not a key
inline common_preset server_child_preset_public_fork(const common_preset & preset) {
    common_preset out = preset;
    for (const std::string & name : common_fork_secret_envs()) {
        out.unset_option(name);
    }
    return out;
}

// the keys and tokens of the preset into the environment of the instance. The api keys add up: the option adds the keys
// of --api-key to those of the router's own environment, and the router shows the instance the first of them all, so
// the instance gets both rows, as it did with the argument next to the inherited variable. A token replaces the
// inherited one, as its argument did
inline void server_child_secrets_fork(const common_preset & preset, std::vector<std::string> & env,
                                      bool ignore_case = SERVER_CHILD_ENV_IGNORE_CASE_FORK) {
    for (const std::string & name : common_fork_secret_envs()) {
        std::string value;
        if (!preset.get_option(name, value)) {
            continue;
        }
        if (name == "LLAMA_API_KEY") {
            const std::string inherited = server_child_env_get_fork(env, name, ignore_case);
            if (!inherited.empty()) {
                value = inherited + "," + value;
            }
        }
        server_child_env_set_fork(env, name, value, ignore_case);
    }
}
