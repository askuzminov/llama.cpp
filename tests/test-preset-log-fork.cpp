// the preset loader prints every option it reads at the debug level (models.ini included): a key or a token is not
// printed there, and still reaches the preset. no model

#include "arg.h"
#include "common.h"
#include "fork/arg-fork.h"
#include "log.h"
#include "preset.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "llama-preset-log-fork";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto ini = dir / "models.ini";
    const auto log = dir / "log.txt";

    const std::string key_all   = "sk-preset-secret-of-all";
    const std::string key_model = "sk-preset-secret-of-a-model";
    const std::string token     = "hf_preset_secret_token";
    {
        std::ofstream f(ini);
        f << "[*]\n"
          << "api-key = " << key_all << "\n"
          << "ctx-size = 4096\n"
          << "[model-a]\n"
          << "LLAMA_API_KEY = " << key_model << "\n"
          << "hf-token = " << token << "\n";
    }

    common_log_set_file(common_log_main(), log.string().c_str());
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);

    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset  global;
    common_presets presets = ctx.load_from_ini(ini, global);

    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);

    std::string text;
    {
        std::ifstream f(log);
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }

    // the options are printed at this level, an ordinary one with its value
    assert(text.find("option: ctx-size = 4096") != std::string::npos);
    assert(text.find("accepted option: ctx-size = 4096") != std::string::npos);
    assert(text.find("option: api-key = <hidden>") != std::string::npos);
    assert(text.find("accepted option: LLAMA_API_KEY = <hidden>") != std::string::npos);
    assert(text.find("accepted option: hf-token = <hidden>") != std::string::npos);
    for (const std::string & secret : { key_all, key_model, token }) {
        assert(text.find(secret) == std::string::npos);
    }

    // and the preset holds them
    std::string value;
    assert(global.get_option("LLAMA_API_KEY", value) && value == key_all);
    assert(presets.count("model-a") == 1);
    assert(presets.at("model-a").get_option("LLAMA_API_KEY", value) && value == key_model);
    assert(presets.at("model-a").get_option("HF_TOKEN", value) && value == token);

    std::filesystem::remove_all(dir);
    printf("OK\n");
    return 0;
}
