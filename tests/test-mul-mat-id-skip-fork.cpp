// the skip vector of the expert cache (ggml_mul_mat_id_add_skip, src[5] of MUL_MAT_ID) is read by the cpu alone: the
// rows of the experts that are not in place have to be zeroed there, and a backend that ignores the vector multiplies
// them by whatever the slot of the cache holds and sums that into the answer. so every other backend has to refuse the
// node. this prints who of the devices of the machine takes MUL_MAT_ID and who takes the same node with the vector, and
// it fails on a device that takes the vector. six backends carry the refusal in their supports_op (CUDA, Vulkan, SYCL,
// ZenDNN, Hexagon, OpenCL), Metal and WebGPU got it on 17.12: a machine shows the rows it has built, and the Metal row
// appears on the macs, where no gate of the expert cache runs. on the cpu it also checks what the vector does: the row
// of the expert it names becomes zero, the row of the one it does not name stays as it was

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static const int K  = 32;  // columns of an expert
static const int M  = 4;   // rows of an expert
static const int NE = 6;   // experts
static const int NU = 2;   // experts of one token

static int n_fail = 0;

static void check(bool ok, const char * what, int line) {
    if (!ok) {
        fprintf(stderr, "%s, line %d: %s\n", __func__, line, what);
        n_fail++;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

// one MUL_MAT_ID of a cached layer: NU experts of one token, the expert `skipped` named by the vector or none of them.
// the expert e holds e+1 in every column, so its row of the answer is (e+1) times the sum of x
struct answer {
    ggml_context *          ctx = nullptr;
    ggml_backend_buffer_t   buf = nullptr;
    std::vector<float>      c;

    ~answer() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

static answer compute(ggml_backend_t backend, int skipped, const std::vector<float> & x) {
    answer a;

    std::vector<uint16_t> w((size_t) K*M*NE);
    for (int e = 0; e < NE; ++e) {
        std::fill_n(w.begin() + (size_t) e*K*M, (size_t) K*M, ggml_fp32_to_fp16((float) (e + 1)));
    }

    std::vector<int32_t> ids(NU);
    for (int e = 0; e < NU; ++e) {
        ids[e] = e + 1; // experts 1 and 2, so that skipping 2 leaves 1 to compare with
    }

    std::vector<int32_t> skip(NE, 0);
    if (skipped >= 0) {
        skip[skipped] = 1;
    }

    ggml_init_params ip  = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    a.ctx = ggml_init(ip);
    assert(a.ctx != nullptr);

    ggml_tensor * t_w    = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F16, K, M, NE);
    ggml_tensor * t_x    = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, K, NU, 1);
    ggml_tensor * t_ids  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_I32, NU, 1);
    ggml_tensor * t_skip = skipped >= 0 ? ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, NE) : nullptr;

    ggml_cgraph * gf = ggml_new_graph(a.ctx);
    ggml_tensor * mm = ggml_mul_mat_id(a.ctx, t_w, t_x, t_ids);
    if (t_skip) {
        ggml_mul_mat_id_add_skip(mm, t_skip);
    }
    ggml_build_forward_expand(gf, mm);

    // the graph first, then the buffers: a tensor gets its buffer only if it is in the graph when they go out
    a.buf = ggml_backend_alloc_ctx_tensors(a.ctx, backend);
    if (a.buf == nullptr) {
        fprintf(stderr, "%s: no memory for the tensors of the test\n", __func__);
        n_fail++;
        return a;
    }

    ggml_backend_tensor_set(t_w,   w.data(),    0, ggml_nbytes(t_w));
    ggml_backend_tensor_set(t_x,   x.data(),    0, ggml_nbytes(t_x));
    ggml_backend_tensor_set(t_ids, ids.data(),  0, ggml_nbytes(t_ids));
    if (t_skip) {
        ggml_backend_tensor_set(t_skip, skip.data(), 0, ggml_nbytes(t_skip));
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: the compute failed\n", __func__);
        n_fail++;
        return a;
    }

    a.c.resize(ggml_nelements(mm));
    ggml_backend_tensor_get(mm, a.c.data(), 0, ggml_nbytes(mm));

    return a;
}

// one row of the answer against the value it has to hold, naming what was found when it is not that value
static bool row_is(const char * what, const std::vector<float> & c, int e, float want) {
    if (c.size() != (size_t) M*NU) {
        fprintf(stderr, "%s: %s: no answer of %d floats\n", __func__, what, M*NU);
        return false;
    }

    for (int i = 0; i < M; ++i) {
        const float got = c[(size_t) e*M + i]; // the answer is [M, NU, 1]
        if (got != want) {
            fprintf(stderr, "%s: %s: the row of expert %d holds %.3f at %d, want %.3f\n",
                    __func__, what, e, got, i, want);
            fprintf(stderr, "%s: %s: the whole answer:", __func__, what);
            for (float v : c) {
                fprintf(stderr, " %.3f", v);
            }
            fprintf(stderr, "\n");
            return false;
        }
    }

    return true;
}

int main(void) {
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev_cpu == nullptr) {
        fprintf(stderr, "%s: no cpu device\n", __func__);
        return 1;
    }

    // the node of a cached layer, as build_moe_cache builds it
    ggml_init_params ip  = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);

    ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, M, NE);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, NU, 1);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NU, 1);
    ggml_tensor * skip = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NE);

    ggml_tensor * plain = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_tensor * with  = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_mul_mat_id_add_skip(with, skip);

    printf("%s: which of the devices of this machine take a MUL_MAT_ID that carries the skip vector\n", __func__);

    int n_took = 0;
    int n_dev  = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        // the backend is what the scheduler asks; a device that does not give one is asked itself
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

        const bool a = backend ? ggml_backend_supports_op(backend, plain) : ggml_backend_dev_supports_op(dev, plain);
        const bool b = backend ? ggml_backend_supports_op(backend, with)  : ggml_backend_dev_supports_op(dev, with);

        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        const char * kind = type == GGML_BACKEND_DEVICE_TYPE_CPU    ? "cpu" :
                            type == GGML_BACKEND_DEVICE_TYPE_ACCEL ? "accel" :
                            type == GGML_BACKEND_DEVICE_TYPE_META  ? "meta" : "device";

        printf("  %-10s %-8s mul_mat_id %-3s with the vector %-3s\n", ggml_backend_dev_name(dev), kind,
                a ? "yes" : "no", b ? "yes" : "no");

        if (backend) {
            ggml_backend_free(backend);
        }

        // nobody may take what it refuses without the vector
        CHECK(!b || a);
        if (b) {
            n_took++;
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                fprintf(stderr, "%s: %s takes the skip vector, but nothing there zeroes the rows it names: refuse the "
                        "node in its supports_op (ggml_get_src_skip) or zero them in the kernel\n",
                        __func__, ggml_backend_dev_name(dev));
                n_fail++;
            }
        }
        n_dev++;
    }

    CHECK(ggml_backend_dev_supports_op(dev_cpu, plain));
    CHECK(ggml_backend_dev_supports_op(dev_cpu, with));
    CHECK(n_took == 1); // the cpu alone

    ggml_free(ctx);

    // and what the vector does where it is read
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (cpu == nullptr) {
        fprintf(stderr, "%s: the cpu backend is not there\n", __func__);
        return 1;
    }

    const std::vector<float> ones((size_t) K*NU, 1.0f); // one column per expert of the token

    answer none = compute(cpu, /* skipped */ -1, ones);
    answer one  = compute(cpu, /* skipped */  2, ones);

    const float want1 = (float) K * 2.0f; // expert 1: (1+1) times the sum of the columns
    const float want2 = (float) K * 3.0f; // expert 2

    bool ok_none = row_is("without the vector", none.c, 0, want1) && row_is("without the vector", none.c, 1, want2);
    bool ok_one  = row_is("with the vector",    one.c,  0, want1) && row_is("with the vector",    one.c,  1, 0.0f);

    CHECK(ok_none);
    CHECK(ok_one);

    if (ok_none && ok_one) {
        printf("  expert 2 gives %.0f without the vector and 0 with it, expert 1 stays %.0f in both\n", want2, want1);
    }
    printf("%s: %d device%s, %d take the vector\n", __func__, n_dev, n_dev == 1 ? "" : "s", n_took);

    ggml_backend_free(cpu);

    if (n_fail) {
        fprintf(stderr, "%s: %d checks failed\n", __func__, n_fail);
        return 1;
    }

    return 0;
}
