#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace g9 {
// The attention of a prompt pass, out = softmax(q . k) v. q and out [nt][group * kv_heads][hd], group q heads a kv head; k and v [keys][ldk] in
// order, the pass's own row 0 at `first`. Query t sees the keys up to first + t, the last `window` of them if that is not 0; whole (a
// picture): up to the pass's last one. `slack` rows behind the last key of k are read and not used. tmp: bytes(...)
struct WideAttention {
    static constexpr int slack = 32;
    int nt, hd, group, kv_heads, ldk, first, window;
    bool whole;
    static size_t bytes(int nt, int hd, int group, int kv_heads, int window);
    void run(const float * q, const __half * k, const __half * v, float * out, void * tmp, hipStream_t s) const;
};
} // namespace g9
