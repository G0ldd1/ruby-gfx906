#pragma once
// The draft head's shortlist (G9_DRAFT_SHORTLIST; draft_short.hip): every row of the draft vocabulary is scored by the signs of
// its weights alone, 1 bit a weight, the 2 best rows of each run of 256 ids are kept, and those rows' logits are computed in full.
#include "device.h"
#include "mv.h"
#include "ggml.h"

namespace g9 {

struct DraftShort {
    static constexpr int RUN = 256, KEEP = 2, BITS = 4;   // rows a group, rows kept of each, bits a head input value
    int V = 0, K = 0;
    DevBuf tab;      // uint32 [K / 32 + 1][V]: the sign bits (1: >= 0) of 32 weights of every row, word after word; then mean |w| (float)
    DevBuf planes;   // uint32 [K / 32][BITS], then the sum of the BITS-bit input (int)
    DevBuf ids;      // the rows kept, int [groups x KEEP]
    int groups() const { return V / RUN; }
    static size_t bytes(int64_t V, int64_t K) { return (size_t) V * (size_t) (K / 32 + 1) * 4; }
};

// the lm heads it takes: Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_XS, either layout, one whole matrix
bool draft_short_ok(const DevMat & W);
// the sign table from the file's rows (host; some threads), then up. data: W's rows as the GGUF has them
void draft_short_build(DraftShort & S, ggml_type type, int64_t K, int64_t V, const uint8_t * data, hipStream_t s);
// the head input x [K] (and y, its q8_1) against ids 0 .. 256 cut - 1 and, tail > 0, 256 t0 .. 256 (t0 + tail) - 1: the exact logits
// of the rows kept in out, their ids in S.ids (queued). Returns how many
int draft_short(const DraftShort & S, const DevMat & W, const float * x, const void * y, int cut, int t0, int tail, float * out, hipStream_t s);

} // namespace g9
