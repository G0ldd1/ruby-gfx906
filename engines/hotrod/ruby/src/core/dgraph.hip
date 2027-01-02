#include "dgraph.h"
#include <cstdlib>

namespace g9 {

namespace {
__global__ void k_dstep_set(DStep * d, int slot, int tok, int pos) {
    DStepSlot & s = d->s[slot];
    s.tok = tok; s.pos = pos; s.seq = pos + 1;
    if (d->nslot < slot + 1) d->nslot = slot + 1;
    d->gen += 1;
}
struct Set8 { int tok[8], pos[8], kv[8]; };
__global__ void k_dstep_set_n(DStep * d, int n, Set8 v) {
    const int i = threadIdx.x;
    if (i < n) { DStepSlot & s = d->s[i]; s.tok = v.tok[i]; s.pos = v.pos[i]; s.seq = v.pos[i] + 1; s.kv = v.kv[i]; }
    if (i == 0) { d->nslot = n; d->gen += 1; }
}
} // namespace

void DStepBuf::alloc() {
    if (b_.p) return;
    b_.alloc(sizeof(DStep));
    G9_CK(hipMemset(b_.p, 0, sizeof(DStep)));
}

void DStepBuf::set(hipStream_t s, int slot, int tok, int pos) {
    if (slot < 0 || slot >= DSTEP_SLOTS) throw std::runtime_error("dstep: slot out of range");
    k_dstep_set<<<1, 1, 0, s>>>(dev(), slot, tok, pos);
}

void DStepBuf::set_n(hipStream_t s, int n, const int * toks, const int * pos, const int * kv) {
    if (n < 1 || n > 8) throw std::runtime_error("dstep: set_n takes 1 .. 8 slots");
    Set8 v{};
    for (int i = 0; i < n; ++i) { v.tok[i] = toks[i]; v.pos[i] = pos[i]; v.kv[i] = kv ? kv[i] : i; }
    k_dstep_set_n<<<1, 64, 0, s>>>(dev(), n, v);
}

bool DGraphs::enabled() {
    static const bool on = !getenv("G9_GRAPH") || atoi(getenv("G9_GRAPH")) != 0;
    return on;
}

void DGraphs::launch(uint64_t key, hipStream_t s, const std::function<void()> & record) {
    G & g = m_[key];
    if (!g.e) {
        G9_CK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        record();
        G9_CK(hipStreamEndCapture(s, &g.g));
        G9_CK(hipGraphInstantiate(&g.e, g.g, nullptr, nullptr, 0));
        ++ncap_;
    }
    G9_CK(hipGraphLaunch(g.e, s));
    ++nrep_;
}

void DGraphs::invalidate() {
    for (auto & kv : m_) {
        if (kv.second.e) (void) hipGraphExecDestroy(kv.second.e);
        if (kv.second.g) (void) hipGraphDestroy(kv.second.g);
    }
    m_.clear();
}

} // namespace g9
