// ple.cpp: the rows of the n-gram table for a run of tokens, and those rows as floats (IQ4_NL, 128 values in 72 bytes)
#include "ple.h"
#include "ggml.h"
#include <cstring>

int32_t mi50_ple_prepare_v1(const PleLayoutV1 * L, size_t bytes, const int64_t * all, size_t count, size_t stride, uint64_t * rows, size_t row_count) {
    if (!L || !all || !rows || bytes != sizeof *L || stride != 1 || count < 3 || row_count != 16 * (count - 2)) return 1;
    for (size_t i = 0; i + 2 < count; ++i, rows += 16) {
        // a text end cuts the context: nothing before it counts
        const int64_t t0 = all[i + 2], t1 = all[i + 1], t2 = all[i];
        const bool cut1 = t1 < 0 || t1 == L->eos, cut2 = cut1 || t2 < 0 || t2 == L->eos;
        const uint64_t two = (uint64_t) t0 * L->multipliers[0] ^ (uint64_t) (cut1 ? L->eos : t1) * L->multipliers[1];
        const uint64_t three = two ^ (uint64_t) (cut2 ? L->eos : t2) * L->multipliers[2];
        for (int h = 0; h < 16; ++h) {
            if (!L->sizes[h]) return 2;
            rows[h] = (h < 8 ? two : three) % L->sizes[h] + L->offsets[h];
            if (rows[h] >= L->table_rows) return 4;
        }
    }
    return 0;
}

int32_t mi50_ple_gather_v1(const uint8_t * table, size_t bytes, const uint64_t * rows, size_t n, float * dst, size_t dst_count) {
    static const float V[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    if (!table || !rows || !dst || dst_count != 128 * n) return 1;
    for (size_t r = 0; r < n; ++r) {
        if ((rows[r] + 1) * 72 > bytes) return 4;
        const uint8_t * b = table + rows[r] * 72;
        for (int k = 0; k < 4; ++k, b += 18, dst += 32) {
            uint16_t h; memcpy(&h, b, 2);
            const float d = ggml_fp16_to_fp32(h);
            float t[16];
            for (int j = 0; j < 16; ++j) t[j] = d * V[j];
            for (int j = 0; j < 16; ++j) { dst[j] = t[b[2 + j] & 15]; dst[16 + j] = t[b[2 + j] >> 4]; }
        }
    }
    return 0;
}

// Two entry points of the program this engine was measured in. The server never takes them: both answer "no"
struct RGraph122;
namespace q4tx { struct Request; struct Receipt; struct Plan; }
extern "C" int32_t mi50_graph_v2(RGraph122 *) { return -1; }
extern "C" int32_t mi50_q4_tx_v1(const q4tx::Request *, q4tx::Receipt *, void *, int32_t (*)(void *, uint32_t, const q4tx::Request *, const q4tx::Plan *)) { return -1; }
