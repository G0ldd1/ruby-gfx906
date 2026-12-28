#pragma once
// The draft head's shortlist (G9_DRAFT_SHORTLIST; draft_short.hip): every row of the draft vocabulary is scored by the signs of
// its weights alone, 1 bit a weight, the 2 best rows of each group of 256 are kept, and those rows' logits are computed in full.
// A group is 256 ids spread evenly over ids 0 .. CUT - 1, or over the rest: frequent tokens have ids close together, and as runs
// of ids they push each other out (measured on Qwen4: the best token lost 2.4 % of the time).
#include "device.h"
#include "mv.h"
#include "ggml.h"

namespace g9 {

struct DraftShort {
    static constexpr int GRP = 256, KEEP = 2, BITS = 4;   // rows a group, rows kept of each, bits a head input value
    static constexpr int CUT = 98304, TAIL = 256;         // the first part's ids (G9_SPEC_VOCAB's default); most rows asked for by id
    int V = 0, K = 0;
    DevBuf tab;      // uint32 [K / 32 + 1][V slots]: the sign bits (1: >= 0) of 32 weights of every row, word after word; then mean |w| (float)
    DevBuf planes;   // uint32 [K / 32][BITS], then the sum of the BITS-bit input (int)
    DevBuf ids;      // the rows kept, int [groups x KEEP + TAIL]
    int groups() const { return V / GRP; }
    // the id in place i of group g, of the cut's groups or of the rest's
    static constexpr int id(int V, int g, int i) {
        constexpr int A = CUT / GRP;
        return g < A ? i * A + g : CUT + i * (V / GRP - A) + g - A;
    }
    static size_t bytes(int64_t V, int64_t K) { return (size_t) V * (size_t) (K / 32 + 1) * 4; }
};

// the lm heads it takes: Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_XS, either layout, one whole matrix
bool draft_short_ok(const DevMat & W);
// the sign table from the file's rows (host; some threads), then up. data: W's rows as the GGUF has them
void draft_short_build(DraftShort & S, ggml_type type, int64_t K, int64_t V, const uint8_t * data, hipStream_t s);
// the head input x [K] (and y, its q8_1) against every id, or with cut those below CUT: the exact logits of the rows kept in out, then
// those of ids r0 .. r0 + nr - 1 (nr <= TAIL, not among the ids scored); the ids in S.ids. Queued. Returns how many
int draft_short(const DraftShort & S, const DevMat & W, const float * x, const void * y, bool cut, int r0, int nr, float * out, hipStream_t s);

} // namespace g9
