#pragma once

// fork: the first decode with a number of rows that the context has not run yet costs about a second on this backend, so
// a drafter whose width changes pays it once for every width it reaches, in the middle of a reply. Measured on the 395
// (gfx1151, Vulkan) the 31.12.2026: a draft capped at 7 with --spec-draft-p-min 0.5 spent 4,5 s of a 49,6 s run in six
// such cycles (470,7 to 996,7 ms against 66 ms for a width that is already drawn), the shipped --spec-auto in six cycles
// at the start of the session and again for every ngram width above 8 rows. A run at one fixed width pays ~80 ms once.
// Drawing the shapes while the server still loads moves those seconds out of the reply.
//
// on by default since the 31.12.2026, LLAMA_PREWARM_SHAPES=0 turns it off.
// LLAMA_PREWARM_ROWS is the widest shape to draw, under the draft cap as well: 1 draws a single row, 64 covers a wide
// ngram draft. Every row costs about a second of load.
//
// Measured on the decode rig the 31.12.2026 (the same binary, prose and ru of 1024 tokens at temperature 0): with
// --spec-draft-p-min 0.5 the first task of the session went 34,41 -> 39,69 t/s (+15,4%) and the second one 48,23 ->
// 48,17 (-0,1%), the shapes of the second drawn by the first; the replies of the two arms were identical. The seconds
// are paid once per server: the slots share the target context.

#include "llama.h"

// draws the decode shapes of the target context: 1..n_max+1 rows, the draft plus the token it is verified against, then
// removes what those passes wrote from the memory. The context of the head is not touched - its graph asks the batch for
// the state embedding of the target and aborts without one. Returns the seconds spent, 0.0 when nothing was drawn.
//
// what these passes cost is the drawing of a shape, not the price of a verified draft, and the two must not be read as
// one: with the logits on the last row only, the ladder of widths read at load the 01.01 went 0,032 s at 1 row to 0,056 s
// at 9 - 3,4 ms a row with no step in it - while a verify of 9 rows costs about 150 ms (7,53 ms per verified token up to
// 8 rows, 16,52 past them), and the pass of 10 rows timed 0,018 s, which is no work at all. So the ceiling of the verify
// pass cannot come from here; the gate asks the backend for it, see common_fork_mat_vec_max_cols
double server_prewarm_spec_shapes_fork(llama_context * ctx_tgt, int32_t draft_n_max);
