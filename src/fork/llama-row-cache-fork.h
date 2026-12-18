#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// On-demand row reader for a tensor that is never loaded: the rows asked for are read from the
// file, buffered, so the page cache of the system is what holds them. Each distinct row of a
// gather is read once by one of the readers (LLAMA_ROW_CACHE_SLICES=0: the older path through a
// pool of aligned blocks). Used for tensors marked TENSOR_READ_LAZY when the lazy mode is
// LLAMA_LAZY_MODE_DIO, where the mmap path would instead fault the table in page by page. See
// llama_model_loader::lazy_read.
struct llama_row_cache {
    // n_cols/n_rows are the tensor dimensions, offs the start of its data in the file
    // n_threads is the read queue depth, 0 lets the cache size it from the machine
    // scale: the value the stored rows of an FP8 table are missing. It is read on every gather, because the
    // loader fills it only after the arch has built the cache
    llama_row_cache(const std::string & path, size_t offs, ggml_type type,
                    int64_t n_cols, int64_t n_rows, int n_threads, const float * scale = nullptr);
    ~llama_row_cache();

    llama_row_cache(const llama_row_cache &) = delete;
    llama_row_cache & operator=(const llama_row_cache &) = delete;

    // gathers n rows into dst, dequantized: dst holds n*n_cols floats
    void get_rows(const int32_t * rows, int64_t n, float * dst);

    void print_stats(const char * tag) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
