#include "loop-detector-fork.h"

#include "fork/env-fork.h"

#include <algorithm>
#include <climits>

namespace {

int32_t loop_env_int(const char * name, int32_t def) {
    return (int32_t) std::clamp<int64_t>(common_fork_env_int(name, def), 0, INT_MAX);
}

bool loop_on() {
    static const bool value = loop_env_int("LLAMA_LOOP_DETECT", 1) != 0;
    return value;
}

int loop_run() {
    static const int value = std::max(2, loop_env_int("LLAMA_LOOP_RUN", 128));
    return value;
}

int loop_period() {
    // the window is read backwards, so a block longer than half of it cannot be told from its own tail
    static const int value = std::min(std::max(2, loop_env_int("LLAMA_LOOP_PERIOD", 64)), server_loop_fork::ring_half());
    return value;
}

int loop_tokens() {
    static const int value = std::min(std::max(4, loop_env_int("LLAMA_LOOP_TOKENS", 96)), server_loop_fork::ring_half());
    return value;
}

int loop_report() {
    static const int value = std::max(1, loop_env_int("LLAMA_LOOP_REPORT", 512));
    return value;
}

} // namespace

void server_loop_fork::reset() {
    n    = 0;
    run  = 0;
    last = 0;
    seen = 0;
    told = 0;
}

auto server_loop_fork::feed(llama_token tok) -> event {
    event ev = { 0, 0, false };

    if (!loop_on()) {
        return ev;
    }

    run = (n > 0 && ring_[n - 1] == tok) ? run + 1 : 1;

    if (n == (int) ring_.size()) {
        // keep the newer half: a loop that is going stays in view, the older tokens are already reported
        const int keep = (int) ring_.size()/2;
        for (int i = 0; i < keep; i++) {
            ring_[i] = ring_[n - keep + i];
        }
        n = keep;
    }

    ring_[n++] = tok;
    seen++;

    int span = 0;
    const int period = period_at_tail(&span);

    if (period == 0) {
        last = 0;
        return ev;
    }

    ev.period  = period;
    ev.n_tokens = span;

    if (last != period || seen - told >= loop_report()) {
        last = period;
        told = seen;
        ev.report = true;
    }

    return ev;
}

int server_loop_fork::period_at_tail(int * span) const {
    if (run >= loop_run()) {
        *span = run;
        return 1;
    }

    // the smallest period that fits is the block itself: a loop of 6 also matches 12 and 18
    const int max_period = std::min(loop_period(), n/2);

    for (int p = 2; p <= max_period; p++) {
        int m = 0;
        while (m < n - p && ring_[n - 1 - m] == ring_[n - 1 - m - p]) {
            m++;
        }

        // m tokens match the ones p before them, so the tail holds (m + p)/p copies of a block of p tokens
        const int copies = (m + p)/p;

        if (copies >= 2 && m + p >= loop_tokens()) {
            *span = m + p;
            return p;
        }
    }

    return 0;
}
