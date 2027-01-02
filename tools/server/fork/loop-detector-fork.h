#pragma once

// fork: the server names a degenerate reply in the log instead of running it to the token limit. two shapes, both
// read off the tokens of the reply as they come: one token over and over, and a short block of tokens that repeats.
// The reply is not touched - no penalty, no stop - so a session that went into a loop can be found afterwards, and a
// run of the rigs can count how often it happens. The prompt is not watched: tables and base64 blobs repeat on
// purpose, only the generated tokens can be a loop.
//
// LLAMA_LOOP_DETECT=0 turns the watch off, it is on by default. LLAMA_LOOP_RUN (128) is how many times the same
// token has to come before it is a loop. LLAMA_LOOP_PERIOD (64) is the longest block to look for, LLAMA_LOOP_TOKENS
// (96) is how many tokens of the reply a block has to fill, so a markdown rule or a run of spaces stays quiet.
// LLAMA_LOOP_REPORT (512) is how often a loop that is still going is written again.

#include "llama.h"

#include <array>

class server_loop_fork {
public:
    // the window of tokens a loop has to fill; half of it stays after a compaction
    static constexpr int ring_n = 768;

    // a block longer than half of the window cannot be told from its own tail, so neither knob goes past it
    static constexpr int ring_half() { return ring_n/2; }

    struct event {
        int  period;    // tokens in the repeating block, 1 for one token over and over, 0 for no loop
        int  n_tokens;  // tokens of the reply the loop covers
        bool report;    // write it: the first token of a loop, then every LLAMA_LOOP_REPORT tokens
    };

    void reset();

    // one token of the reply, newest last
    event feed(llama_token tok);

private:
    // the period of the block that repeats at the tail, 0 for none. span gets the tokens it covers
    int period_at_tail(int * span) const;

    std::array<llama_token, ring_n> ring_;
    int n    = 0;  // tokens kept
    int run  = 0;  // how many of the last token there were in a row
    int last = 0;  // period written last, 0: none written
    int seen = 0;  // tokens of the reply
    int told = 0;  // token of the reply the loop was written at
};
