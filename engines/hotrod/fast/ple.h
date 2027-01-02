#pragma once
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
# if !defined(__clang__) && !defined(__GNUC__)
#  error This interface requires the x86_64 System V ABI
# endif
# define MI50_PLE_CALL __attribute__((sysv_abi))
#else
# define MI50_PLE_CALL
#endif

struct PleLayoutV1 {
    uint64_t multipliers[3], offsets[16], sizes[16], table_rows;
    int32_t eos, image;
};

#ifdef __cplusplus
static_assert(sizeof(PleLayoutV1) == 296 && sizeof(size_t) == 8);
static_assert(offsetof(PleLayoutV1, offsets) == 24 && offsetof(PleLayoutV1, sizes) == 152);
static_assert(offsetof(PleLayoutV1, table_rows) == 280 && offsetof(PleLayoutV1, eos) == 288);
extern "C" {
#endif
// Status 0 success, 1 pointer or length, 2 layout, 3 token, 4 table index.
// row_count = 16 * tokens. Counts are elements unless marked bytes.
// stride 1 means a chronological vector of length tokens+2 starting with
// the older and newer predecessors. Stride 3 means independent triples.
// The table pointer begins at the tensor, excluding the GGUF header.
int32_t MI50_PLE_CALL mi50_ple_prepare_v1(
    const struct PleLayoutV1 *layout, size_t layout_bytes,
    const int64_t *all, size_t all_count, size_t stride,
    uint64_t *rows, size_t row_count);
int32_t MI50_PLE_CALL mi50_ple_gather_v1(
    const uint8_t *table, size_t table_bytes, const uint64_t *rows, size_t row_count,
    float *dst, size_t dst_count);
#ifdef __cplusplus
}
#endif
#undef MI50_PLE_CALL
