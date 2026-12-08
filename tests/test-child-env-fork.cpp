// the keys and tokens the router gives an instance in its environment and not in its arguments, and the names of the
// environment as Windows takes them, without their case (fork/server-models-fork.h). no model

#include "arg.h"
#include "common.h"
#include "fork/arg-fork.h"
#include "fork/server-models-fork.h"
#include "preset.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static size_t count_of(const std::vector<std::string> & env, const std::string & key, bool ignore_case) {
    size_t n = 0;
    for (const std::string & e : env) {
        n += server_child_env_is_fork(e, key, ignore_case);
    }
    return n;
}

static bool has(const std::vector<std::string> & list, const std::string & text) {
    for (const std::string & e : list) {
        if (e.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

int main() {
    // a name is the whole of what stands before the first '=', with or without its case
    assert( server_child_env_is_fork("LLAMA_API_KEY=a", "LLAMA_API_KEY", false));
    assert(!server_child_env_is_fork("LLAMA_API_KEY_FILE=a", "LLAMA_API_KEY", false));
    assert(!server_child_env_is_fork("LLAMA_API_KEY_FILE=a", "LLAMA_API_KEY", true));
    assert(!server_child_env_is_fork("LLAMA_API_KEY", "LLAMA_API_KEY", true));
    assert(!server_child_env_is_fork("llama_api_key=a", "LLAMA_API_KEY", false));
    assert( server_child_env_is_fork("llama_api_key=a", "LLAMA_API_KEY", true));
    assert( server_child_env_is_fork("Llama_Api_Key=", "LLAMA_API_KEY", true));
    assert(!server_child_env_is_fork("=C:=C:\\models", "LLAMA_API_KEY", true));

    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset preset;
    preset.set_option(ctx, "LLAMA_API_KEY", "sk-arg");
    preset.set_option(ctx, "HF_TOKEN", "hf_arg");
    preset.set_option(ctx, "LLAMA_ARG_CTX_SIZE", "4096");
    preset.set_option(ctx, "LLAMA_ARG_API_KEY_FILE", "keys.txt");

    // the arguments and the listing: no key, no token, the rest as it was
    {
        const std::vector<std::string> args = server_child_preset_public_fork(preset).to_args("llama-server");
        assert(!has(args, "sk-arg") && !has(args, "--api-key=") && !has(args, "hf_arg") && !has(args, "--hf-token"));
        bool api_key_arg = false;
        for (const std::string & a : args) {
            api_key_arg = api_key_arg || a == "--api-key";
        }
        assert(!api_key_arg);
        assert(has(args, "4096") && has(args, "keys.txt"));
        const std::string ini = server_child_preset_public_fork(preset).to_ini();
        assert(ini.find("sk-arg") == std::string::npos && ini.find("hf_arg") == std::string::npos);
        assert(ini.find("4096") != std::string::npos);
        // the preset itself keeps them
        assert(has(preset.to_args("llama-server"), "sk-arg") && has(preset.to_args("llama-server"), "hf_arg"));
    }

    // the keys of the router's environment and those of the preset add up, the token of the preset replaces
    {
        std::vector<std::string> env = { "PATH=/bin", "LLAMA_API_KEY=sk-env-1,sk-env-2", "HF_TOKEN=hf_env" };
        server_child_secrets_fork(preset, env, false);
        assert(count_of(env, "LLAMA_API_KEY", false) == 1 && count_of(env, "HF_TOKEN", false) == 1);
        assert(server_child_env_get_fork(env, "LLAMA_API_KEY", false) == "sk-env-1,sk-env-2,sk-arg");
        assert(server_child_env_get_fork(env, "HF_TOKEN", false) == "hf_arg");
        assert(server_child_env_get_fork(env, "PATH", false) == "/bin");
    }
    // nothing inherited
    {
        std::vector<std::string> env = { "PATH=/bin" };
        server_child_secrets_fork(preset, env, false);
        assert(server_child_env_get_fork(env, "LLAMA_API_KEY", false) == "sk-arg");
        assert(server_child_env_get_fork(env, "HF_TOKEN", false) == "hf_arg");
    }
    // a preset without them leaves the inherited ones alone
    {
        common_preset plain;
        plain.set_option(ctx, "LLAMA_ARG_CTX_SIZE", "4096");
        std::vector<std::string> env = { "LLAMA_API_KEY=sk-env-1", "HF_TOKEN=hf_env" };
        server_child_secrets_fork(plain, env, false);
        assert(env == std::vector<std::string>({ "LLAMA_API_KEY=sk-env-1", "HF_TOKEN=hf_env" }));
    }
    // Windows: the router read llama_api_key from its environment, and that is the variable the instance reads too.
    // one entry for it, with both rows of keys; another spelling left next to the new one would be a second entry
    // for the same variable
    {
        std::vector<std::string> env = { "llama_api_key=sk-env-1", "Hf_Token=hf_env", "Path=C:\\bin" };
        server_child_secrets_fork(preset, env, true);
        assert(count_of(env, "LLAMA_API_KEY", true) == 1 && count_of(env, "HF_TOKEN", true) == 1);
        assert(server_child_env_get_fork(env, "LLAMA_API_KEY", true) == "sk-env-1,sk-arg");
        assert(server_child_env_get_fork(env, "HF_TOKEN", true) == "hf_arg");
        assert(env.size() == 3);
    }
    // the other systems: a name of another case is another variable and stays
    {
        std::vector<std::string> env = { "llama_api_key=other" };
        server_child_secrets_fork(preset, env, false);
        assert(env.size() == 3);
        assert(server_child_env_get_fork(env, "llama_api_key", false) == "other");
        assert(server_child_env_get_fork(env, "LLAMA_API_KEY", false) == "sk-arg");
    }
    // the case of the names follows the system this was built for
#if defined(_WIN32)
    assert(SERVER_CHILD_ENV_IGNORE_CASE_FORK);
#else
    assert(!SERVER_CHILD_ENV_IGNORE_CASE_FORK);
#endif

    printf("OK\n");
    return 0;
}
