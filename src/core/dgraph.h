// Decode graphs: one decode step captured once per (batch size, variant) and replayed every token, so the fixed launch
// cost of a step's kernels is paid once by the driver instead of once a token by the host. Engine-agnostic: an engine
// records its step through DGraphs::launch and keeps every per-token value in a DStep (see docs/dev/decode-graphs.md).
//
// Graph-safe step rules (a kernel recorded into a step must follow them):
//  1. No argument that changes from token to token: positions, lengths, ring offsets, slot ids, tokens and sampling
//     values come from the DStep on the device (or from buffers the step itself writes).
//  2. No host sync, no allocation, no host-side branching on device results inside the step.
//  3. Host -> device per-token values go in through DStepBuf::set (a kernel launch, ordered on the stream before the
//     replay), never a hipMemcpyAsync from pageable host memory (ROCm does not order such a copy before a replayed graph's
//     first kernel; the cause of the Inkling chain race fixed in a377662).
//  4. Anything that changes the recorded kernels or their pointers (buffer realloc, batch size, a kernel choice made from
//     the position) is either a different key (variant) or a DGraphs::invalidate().
#pragma once
#include "device.h"
#include <cstdint>
#include <functional>
#include <map>

namespace g9 {

// per-token values of one column (32 bytes). tok: the token this step embeds (a greedy chain's last kernel may write the
// next one here on the device); pos: its position; seq: the sequence length after it (pos + 1 unless an engine says
// otherwise); kv: the engine's state slot of this column (multi-sequence batches: which KV cache / conv state the
// column reads and writes); temp .. rng: sampling values, if the step samples on the device.
struct DStepSlot { int tok, pos, seq, kv; float temp, top_p; int top_k; uint32_t rng; };
constexpr int DSTEP_SLOTS = 32;
struct DStep { DStepSlot s[DSTEP_SLOTS]; int nslot, gen, pad0, pad1; };
static_assert(sizeof(DStepSlot) == 32, "DStepSlot layout");

// the device DStep and its graph-safe host updates
class DStepBuf {
public:
    void alloc();   // zeroed
    bool ok() const { return b_.p != nullptr; }
    DStep * dev() const { return (DStep *) b_.p; }
    int * tok(int slot = 0) const { return &dev()->s[slot].tok; }
    int * pos(int slot = 0) const { return &dev()->s[slot].pos; }
    // slot's token and position (seq = pos + 1), and nslot = max(nslot, slot + 1): one tiny kernel on s
    void set(hipStream_t s, int slot, int tok, int pos);
    // columns 0 .. n - 1 (n <= 8) and nslot = n, one kernel; kv: each column's state slot (null: the column index)
    void set_n(hipStream_t s, int n, const int * toks, const int * pos, const int * kv = nullptr);
private:
    DevBuf b_;
};

class DGraphs {
public:
    DGraphs() = default;
    ~DGraphs() { invalidate(); }
    DGraphs(const DGraphs &) = delete;
    DGraphs & operator=(const DGraphs &) = delete;
    // G9_GRAPH (default 1): 0 runs every step's kernels one by one (all engines)
    static bool enabled();
    // the key of a step shape: its batch size (columns / slots) and an engine-defined variant (kernel choices)
    static uint64_t key(int batch, int variant) { return ((uint64_t) (uint32_t) batch << 32) | (uint32_t) variant; }
    // replay key's graph on s; the first time, record(s) runs under stream capture (relaxed mode) and is instantiated.
    // record must launch the whole step on s and nothing else (see the rules above).
    void launch(uint64_t key, hipStream_t s, const std::function<void()> & record);
    bool has(uint64_t key) const { return m_.count(key) != 0; }
    // drop every graph (a structural change): each key is captured again on its next use
    void invalidate();
    int captures() const { return ncap_; }
    int64_t replays() const { return nrep_; }
private:
    struct G { hipGraph_t g = nullptr; hipGraphExec_t e = nullptr; };
    std::map<uint64_t, G> m_;
    int ncap_ = 0;
    int64_t nrep_ = 0;
};

} // namespace g9
