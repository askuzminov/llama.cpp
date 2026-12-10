// which shapes the fused shader of the shared expert's gate takes on Vulkan (MUL_GATE_ADD, mul_gate_add.comp), and
// whether it writes every element of the sum. the result alone cannot tell the fused path from mul.comp and add.comp,
// so the count of its dispatches comes from GGML_VK_MUL_GATE_ADD_LOG. -ub 8192 of the model is 2560 columns by 8192
// tokens: the shape that left the fusion for the workgroups one dispatch may have along x (08.12), and stays in it
// since the shader takes the columns along x and the tokens along y (09.12). no model

// run: test-mul-gate-add-fork [--off] [<Vulkan device>]
//   --off: GGML_VK_MUL_GATE_ADD=0, read once per process, so the way without the fusion is a run of its own

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <vector>

static std::mutex  g_log_mutex;
static std::string g_log;

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log += text;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static size_t log_size() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_log.size();
}

// the dispatches of the fused shader over `from`: its line names the columns and the tokens it took
static int dispatches_since(size_t from, int64_t ne0, int64_t nt) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const std::string key = "MUL_GATE_ADD " + std::to_string(ne0) + " x " + std::to_string(nt) + " on mul_gate_add_f32";
    int               n   = 0;
    for (size_t at = g_log.find(key, from); at != std::string::npos; at = g_log.find(key, at + 1)) {
        n++;
    }
    return n;
}

// out = moe + ffn_shexp * gate over ne0 columns by nt tokens, the gate one value per token: as qwen4exp builds it, with
// the sigmoid away from the product so that the pair reaches mul_gate_add.comp and not SIGMOID_MUL
struct outcome {
    int   n_go    = 0;
    int   n_bad   = 0;
    float max_err = 0.0f;
};

static outcome run(ggml_backend_t backend, int64_t ne0, int64_t nt, const char * what) {
    std::mt19937 rng((unsigned) (ne0 * 65537 + nt));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> shexp((size_t) ne0 * nt);
    std::vector<float> moe((size_t) ne0 * nt);
    std::vector<float> gate((size_t) nt);
    for (float & v : shexp) {
        v = dist(rng);
    }
    for (float & v : moe) {
        v = dist(rng);
    }
    for (float & v : gate) {
        v = dist(rng);
    }

    outcome out;

    ggml_init_params ip  = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    assert(ctx != nullptr);

    ggml_tensor * t_shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
    ggml_tensor * t_moe   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
    ggml_tensor * t_gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);

    // the graph first, then the buffers: a tensor of the context gets its buffer only if it is there when they go out
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_tensor * mul = ggml_mul(ctx, t_shexp, t_gate);
    ggml_tensor * sum = ggml_add(ctx, t_moe, mul);
    ggml_build_forward_expand(gf, sum);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        printf("  %lld x %lld: no buffer on the device\n", (long long) ne0, (long long) nt);
        ggml_free(ctx);
        out.n_bad = 1;
        return out;
    }

    ggml_backend_tensor_set(t_shexp, shexp.data(), 0, ggml_nbytes(t_shexp));
    ggml_backend_tensor_set(t_moe, moe.data(), 0, ggml_nbytes(t_moe));
    ggml_backend_tensor_set(t_gate, gate.data(), 0, ggml_nbytes(t_gate));

    const size_t from = log_size();
    const bool   ran  = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    out.n_go          = dispatches_since(from, ne0, nt);

    std::vector<float> got(ran ? (size_t) ne0 * nt : 1, 0.0f);
    if (ran) {
        ggml_backend_tensor_get(sum, got.data(), 0, ggml_nbytes(sum));
    }

    for (int64_t i1 = 0; ran && i1 < nt; ++i1) {
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            const size_t at  = (size_t) i1 * ne0 + i0;
            const float  ref = moe[at] + shexp[at] * gate[i1];
            // the fused shader may contract a*g+b into one fma where the two shaders round twice
            const float tol = 1e-5f * (1.0f + std::fabs(ref));
            const float err = std::fabs(got[at] - ref);
            if (err > out.max_err) {
                out.max_err = err;
            }
            if (err > tol) {
                out.n_bad++;
            }
        }
    }

    printf("  %5lld x %-6lld %s: %d dispatch%s, %d of %lld elements outside 1e-5, worst %.1e\n", (long long) ne0,
           (long long) nt, what, out.n_go, out.n_go == 1 ? "" : "es", out.n_bad, (long long) ne0 * nt, out.max_err);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    return out;
}

int main(int argc, char ** argv) {
    bool         off        = false;
    const char * dev_name   = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--off") == 0) {
            off = true;
        } else {
            dev_name = argv[i];
        }
    }

    // the line of every dispatch, so that the test counts them instead of guessing by the result
    set_env("GGML_VK_MUL_GATE_ADD_LOG", "1");
    if (off) {
        set_env("GGML_VK_MUL_GATE_ADD", "0");
    }
    ggml_log_set(log_cb, nullptr);

    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    if (dev_name != nullptr) {
        dev = ggml_backend_dev_by_name(dev_name);
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (strncmp(ggml_backend_dev_name(d), "Vulkan", 6) == 0) {
                dev = d;
                break;
            }
        }
    }
    if (dev == nullptr || strncmp(ggml_backend_dev_name(dev), "Vulkan", 6) != 0) {
        printf("%s: SKIPPED, no Vulkan device%s%s\n", argv[0], dev_name ? " " : "", dev_name ? dev_name : "");
        return 0;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        printf("%s: cannot init %s\n", argv[0], ggml_backend_dev_name(dev));
        return 1;
    }

    printf("%s on %s, MUL_GATE_ADD %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
           off ? "off" : "on");

    // a decode step, a short check, the ubatches of a prompt. 100 and 257 columns are a row of one workgroup's worth
    // and one past it: the last workgroup of those rows is only partly used
    int       n_fail = 0;
    const int want   = off ? 0 : 1;
    auto      expect = [&](const outcome & o) { n_fail += (o.n_go != want) + (o.n_bad != 0); };

    for (const int64_t nt : { 1, 33, 4096, 8192, 16384 }) {
        expect(run(backend, 2560, nt, off ? "off" : "fused"));
    }
    for (const int64_t ne0 : { 100, 257 }) {
        expect(run(backend, ne0, 5, off ? "off" : "fused"));
    }

    ggml_backend_free(backend);

    if (n_fail != 0) {
        printf("FAIL %d\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
