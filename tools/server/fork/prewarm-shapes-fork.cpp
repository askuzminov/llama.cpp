#include "prewarm-shapes-fork.h"

#include "common.h"
#include "ggml.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

// one pass of n rows. Logits stay on the last row only: the batch of a verified draft asks for one output per row, and
// the backend sampling of the context refuses more than that, so the shape that gets drawn here is the transformer pass
// of n rows without the extra rows of the lm_head
static bool server_prewarm_rows_fork(llama_context * ctx, llama_token token, int n_rows) {
    common_batch batch = common_batch_get_one(ctx, llama_tokens(n_rows, token));

    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// the passes below are the shape of a decode, not a reply, so nothing may be left behind in the memory of the sequence
static double server_prewarm_one_fork(llama_context * ctx, int n_rows) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_token token         = llama_vocab_bos(vocab);

    if (token == LLAMA_TOKEN_NULL) {
        token = 0;
    }

    const int64_t t_start = ggml_time_us();

    // widest first: the order was measured to be irrelevant, every number of rows draws a shape of its own
    int n_drawn = 0;

    for (int n = n_rows; n >= 1; n--) {
        const int64_t t_pass = ggml_time_us();

        if (!server_prewarm_rows_fork(ctx, token, n)) {
            LOG_WRN("%s: the pass of %d rows failed after %.2f s, the widths below it stay drawn on first use\n",
                    __func__, n, (ggml_time_us() - t_pass) / 1e6);
            break;
        }

        const double s_pass = (ggml_time_us() - t_pass) / 1e6;

        // a pass here can abort (the graph of a context may ask for inputs a bare batch does not carry), and without the
        // flush the seconds of the passes that did work are lost with the buffer
        LOG_INF("%s: %d rows drawn in %.2f s\n", __func__, n, s_pass);
        fflush(stdout);

        n_drawn++;
    }

    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);

    LOG_INF("%s: %d of %d shapes, %.1f s\n", __func__, n_drawn, n_rows, (ggml_time_us() - t_start) / 1e6);
    fflush(stdout);

    return (ggml_time_us() - t_start) / 1e6;
}

double server_prewarm_spec_shapes_fork(llama_context * ctx_tgt, int32_t draft_n_max) {
    const char * LLAMA_PREWARM_SHAPES = getenv("LLAMA_PREWARM_SHAPES");
    if (LLAMA_PREWARM_SHAPES && atoi(LLAMA_PREWARM_SHAPES) == 0) {
        return 0.0;
    }

    if (!ctx_tgt || draft_n_max < 1) {
        return 0.0;
    }

    // the widest shape to draw, on its own: under the draft cap it is where the drawing stops, over it is what a wide
    // ngram draft needs. every row costs about a second of load, so a run that knows its widths can stop early
    const char * LLAMA_PREWARM_ROWS = getenv("LLAMA_PREWARM_ROWS");
    const int    n_rows             = std::max(1, LLAMA_PREWARM_ROWS ? atoi(LLAMA_PREWARM_ROWS) : (int) draft_n_max + 1);

    // the pass that verifies a draft carries the draft plus the token it is checked against
    const double t_prewarm = server_prewarm_one_fork(ctx_tgt, n_rows);

    LOG_INF("%s: up to %d rows, %.1f s in all (LLAMA_PREWARM_SHAPES)\n", __func__, n_rows, t_prewarm);
    fflush(stdout);

    return t_prewarm;
}
