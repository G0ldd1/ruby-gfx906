#pragma once
#include "../qwen4-35b-a3b/dflash2.h"
#include "gemm.h"
#include "muse_block.h"

namespace g9 {
// Each verification batch has a provisional tap buffer. Only the committed
// prefix is ever projected into the drafter ring, even at a wrap.
class MuseDraft {
    friend struct MuseDraftFixture;
    static constexpr int E = 6656, F = 19968, T = 16, V = 202048, W = 2048;
    GGUFFile file;
    Weights weights;
    hipStream_t st;
    Gemm mm;
    DevBuf taps, x, norm, inter, dyn, q, k, v, o, gate, up, logits;
    MuseState state;
    int staged = 0, captured = 0;
    bool compact = false;
    void project(const std::string &, float *, float *, int);
    void project_group(const DevMat * const *, float * const *, int, float *, int);

  public:
    MuseDraft(const std::string &, hipStream_t, bool fast = false);
    void capture(int layer, const float *hidden, int rows);
    void muse_rewind(int pos);
    void feed(int pos);
    std::vector<int32_t> propose(int anchor, int pos, int count, const GGUFFile &, const TensorInfo &,
                                 const DevMat &);
};

// Snapshot the exact target bytes touched by a verification batch, including
// the separate scale arrays of quantized planes.
class MuseUndo {
    MuseKvCache &cache;
    hipStream_t st;
    int start, rows;
    DevBuf local_shadow;
    DevBuf &shadow;
    void transfer(bool restore, int keep);

  public:
    MuseUndo(MuseKvCache &, hipStream_t, int pos, int n, DevBuf * reusable = nullptr);
    void commit(int keep);
};
} // namespace g9
