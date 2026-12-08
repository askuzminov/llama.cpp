// the time a link of a pool was busy with the reads of a move (server_pool_busy_fork): the streams over one link read
// at the same time, and the speed of the link is its bytes over the time one of them was in flight. no model

#include "fork/server-pool-fork.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>

static bool is(double seconds, double ms) {
    return std::fabs(seconds * 1e3 - ms) < 1e-6;
}

int main() {
    const int64_t ms = 1000;

    {
        server_pool_busy_fork busy;
        assert(busy.seconds() == 0.0);
    }
    // two streams, their reads overlap: the union, not the sum (17)
    {
        server_pool_busy_fork busy;
        busy.add(0*ms, 10*ms);
        busy.add(5*ms, 12*ms);
        assert(is(busy.seconds(), 12));
    }
    // the reader that ended first reports last: the end of the busy time is the latest end, not the last one reported
    {
        server_pool_busy_fork busy;
        busy.add(5*ms, 12*ms);
        busy.add(0*ms, 10*ms);
        assert(is(busy.seconds(), 12));
    }
    // a read inside another one adds nothing and does not pull the end back
    {
        server_pool_busy_fork busy;
        busy.add(0*ms, 30*ms);
        busy.add(5*ms, 10*ms);
        busy.add(28*ms, 40*ms);
        assert(is(busy.seconds(), 40));
    }
    // the link idle between two reads (the writer held the readers back): the idle time is not the link's
    {
        server_pool_busy_fork busy;
        busy.add(20*ms, 30*ms);
        busy.add(0*ms, 10*ms);
        assert(is(busy.seconds(), 20));
    }
    // four streams, each chunk of 50 ms, three rounds one after another: 150, not 600
    {
        server_pool_busy_fork busy;
        for (int round = 2; round >= 0; --round) {
            for (int s = 0; s < 4; ++s) {
                busy.add(round*50*ms + s, (round + 1)*50*ms + s);
            }
        }
        assert(is(busy.seconds(), 150.003));
    }
    // a clock that stepped back gives no negative time
    {
        server_pool_busy_fork busy;
        busy.add(10*ms, 5*ms);
        assert(busy.seconds() == 0.0);
    }

    printf("OK\n");
    return 0;
}
