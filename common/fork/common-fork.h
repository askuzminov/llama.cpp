#pragma once

// the fork's helpers of common.h (common.h includes this header)

#include "ggml-backend.h"

#include <cstddef>
#include <vector>

// Host (system) RAM introspection. Returns 0 when the value cannot be determined.
// Unlike ggml's CPU device query, these report the real available memory on all platforms.
size_t common_host_mem_total();     // total physical RAM in bytes
size_t common_host_mem_available(); // currently available/free RAM in bytes

// the width at which a thin matmul stops being a mat-vec on this machine: 8 columns on the 395 (gfx1151), 4 where
// coopmat2 is on. Past it a verify pass costs about twice as much per token (7,53 -> 16,52 ms) and reads the quantized
// weights through a numerically coarser tile (GUFO-395-20261112 13.14), so the number is a limit of quality and not of
// time only. It belongs to the device, which is why it is asked through the proc address
// ggml_backend_mat_vec_max_cols_fork rather than written down: a constant that was measured on one GPU is a wrong
// number on the next one. `devices` is the list the model was loaded onto; empty means every graphics device the
// registry reports. The narrowest answer wins, 0 when no backend answers and the caller has to keep its own number
int common_fork_mat_vec_max_cols(const std::vector<ggml_backend_dev_t> & devices);
