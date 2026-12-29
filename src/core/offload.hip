// The MoE offload engine (see the notes on its interface in offload.h): the routed experts of host-tier layers in
// pinned host RAM, the expert cache (the most-routed of them in the VRAM left), prefill staging and the CPU expert tier.
// Model-independent: a model gives an OffloadSpec (shape, tensor names, which layers are host-tier) and calls the hooks.
#include "offload.h"
#include "cpu_expert.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <hip/hip_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace g9 {

// merged gate + up experts (OffloadSpec::merged): matrix 1 is matrix 0's rows F .. 2 F, nothing of its own to cache or copy
static inline bool skip_up(const OffloadSpec & s, int j) { return s.merged && j == 1; }

// The expert cache (one card, the expert tier with the routed experts in pinned host RAM, G9_EXP_CACHE=1, set by fit when
// the model does not fit the card): what VRAM is left after everything else holds the most-routed experts of each host
// layer; the others are read over PCIe from the host arena. The kernels address an expert's matrix as W.d + id *
// mat_bytes, so a cached expert's id is remapped to off + slot: each layer's VRAM slab is placed so that its distance
// from the host tensor is a multiple of mat_bytes, and off is that distance in matrices (an int, negative or not; the
// kernels' size_t product wraps to the right address). The same bytes are read either way: the sums do not change.
// Routing counts (decode: on the device in the remap; prefill: from the host's copy of the ids) choose the cached set
// again after each prompt and every 256 decode steps. Prefill reads every expert straight from the host arena.

__global__ void k_xc_remap(const int * __restrict__ ids, int nz, const int * __restrict__ map, int NE, int * __restrict__ og,
                           int * __restrict__ ou, int * __restrict__ od, unsigned * __restrict__ cnt) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= nz) return;
    const int e = ids[z];
    og[z] = map[e]; ou[z] = map[NE + e]; od[z] = map[2 * NE + e];
    atomicAdd(cnt + e, 1u);
}

void ExpertOffload::xc_init() {
    const OffloadSpec & c = S_;
    const char * ce = getenv("G9_EXP_CACHE");
    if (!ce || !atoi(ce)) return;
    const int NE = c.n_expert;
    std::vector<int> ls;
    size_t per = 0;   // one cached expert in every host layer: its three matrices
    for (int il = 0; il < c.n_layer; ++il) {
        if (!S_.host_layer(il)) continue;
        bool ok = true;
        size_t b = 0;
        for (int j = 0; j < 3; ++j) {
            if (skip_up(S_, j)) continue;
            const DevMat * W = w_.find_mat(S_.name(il, j));
            ok = ok && W && w_.host_src(W->d) && W->L.n_mat == NE;
            if (W) b += W->L.mat_bytes;
        }
        if (!ok) continue;
        ls.push_back(il);
        per += b;
    }
    if (ls.empty()) return;
    const double res_mb = getenv("G9_EXP_CACHE_RESERVE_MB") ? atof(getenv("G9_EXP_CACHE_RESERVE_MB")) : 1024.0;
    const size_t fr = device_free_bytes(), res = (size_t) (res_mb * 1048576.0) + xc_keep;
    size_t budget = fr > res ? fr - res : 0;
    if (const char * g = getenv("G9_EXP_CACHE_GB")) budget = std::min(budget, (size_t) (atof(g) * 1e9));
    const int C = budget > per ? (int) std::min<size_t>((budget - per) / per, (size_t) NE) : 0;   // per: the slabs' alignment padding
    if (C < 1) { fprintf(stderr, "g9: expert cache: no VRAM left for it (%.2f GB free)\n", fr / 1e9); return; }
    // G9_EXP_PROFILE: a routing profile, every (layer, expert) pair ranked by how often it is routed ("STRP" v1: magic,
    // version, layers, experts, pairs, pairs; then the pairs as two uint16). A file for another model shape is ignored.
    std::vector<std::vector<int>> pref;
    if (const char * pp = getenv("G9_EXP_PROFILE"); pp && *pp) {
        if (FILE * pf = fopen(pp, "rb")) {
            uint32_t h[6] = {0};
            if (fread(h, 4, 6, pf) == 6 && !memcmp(h, "STRP", 4) && h[1] == 1 && (int) h[2] == c.n_layer && (int) h[3] == NE && h[4] <= (1u << 24)) {
                std::vector<uint16_t> pr((size_t) 2 * h[4]);
                if (fread(pr.data(), 2, pr.size(), pf) == pr.size()) {
                    pref.assign(c.n_layer, {});
                    std::vector<char> got((size_t) c.n_layer * NE, 0);
                    for (size_t i = 0; i < h[4]; ++i) {
                        const int l = pr[2 * i], e = pr[2 * i + 1];
                        if (l < c.n_layer && e < NE && !got[(size_t) l * NE + e]) { got[(size_t) l * NE + e] = 1; pref[l].push_back(e); }
                    }
                    fprintf(stderr, "g9: expert cache: first fill from the profile %s\n", pp);
                }
            } else fprintf(stderr, "g9: expert cache: %s is not a profile for this model (ignored)\n", pp);
            fclose(pf);
        } else fprintf(stderr, "g9: expert cache: cannot read %s (ignored)\n", pp);
    }
    xc_.clear();
    xc_.resize(c.n_layer);
    xc_map_h_.assign((size_t) c.n_layer * 3 * NE, 0);
    for (int il = 0; il < c.n_layer; ++il)
        for (int j = 0; j < 3; ++j)
            for (int e = 0; e < NE; ++e) xc_map_h_[((size_t) il * 3 + j) * NE + e] = e;
    for (int il : ls) {
        XCache & X = xc_[il];
        for (int j = 0; j < 3; ++j) {
            if (skip_up(S_, j)) continue;
            const DevMat & W = *w_.find_mat(S_.name(il, j));
            const int64_t mb = (int64_t) W.L.mat_bytes;
            X.W[j] = &W;
            X.slab[j].alloc((size_t) (C + 1) * mb);
            const int64_t H = (int64_t) (uintptr_t) W.d, B = (int64_t) (uintptr_t) X.slab[j].p;
            const int64_t pad = ((H - B) % mb + mb) % mb;
            X.base[j] = X.slab[j].as<uint8_t>() + pad;
            const int64_t q = ((int64_t) (uintptr_t) X.base[j] - H) / mb;
            if (q < -(int64_t) 1e9 || q > (int64_t) 1e9) throw std::runtime_error("expert cache: slab too far from the host arena");
            X.off[j] = (int) q;
        }
        X.C = C;
        X.slot_e.assign(C, -1);
        X.e_slot.assign(NE, -1);
        X.score.assign(NE, 0.f);
        // first fill: the profile's ranking (G9_EXP_PROFILE), then experts 0, 1, ...; the rank is a small prior in the
        // scores (below one routing), so real counts decide from the first prompt on
        std::vector<int> order = pref.empty() ? std::vector<int>() : pref[il];
        std::vector<char> seen(NE, 0);
        for (int e : order) seen[e] = 1;
        for (int e = 0; e < NE; ++e) if (!seen[e]) order.push_back(e);
        for (int s = 0; s < C; ++s) xc_fill(il, s, order[s]);
        for (int k = 0; k < NE; ++k) X.score[order[k]] = 0.5f * (float) (NE - k) / NE;
    }
    xc_map_.alloc(xc_map_h_.size() * 4);
    xc_cnt_.alloc((size_t) c.n_layer * NE * 4);
    G9_CK(hipMemset(xc_cnt_.p, 0, xc_cnt_.n));
    xc_ids_.alloc((size_t) 3 * c.max_rows * c.n_expert_used * 4 + 64);
    G9_CK(hipMemcpyAsync(xc_map_.p, xc_map_h_.data(), xc_map_h_.size() * 4, hipMemcpyHostToDevice, st_));
    G9_CK(hipStreamSynchronize(st_));
    xc_first_ = ls[0];
    xc_dirty_ = false;
    xc_steps_ = 0;
    G9_CK(hipStreamCreateWithFlags(&xc_cs_, hipStreamNonBlocking));
    G9_CK(hipEventCreateWithFlags(&xc_done_, hipEventDisableTiming));
    G9_CK(hipHostMalloc((void **) &xc_map_p_, xc_map_h_.size() * 4, hipHostMallocPortable));
    fprintf(stderr, "g9: expert cache: %d of %d experts a layer in VRAM (%.2f GB) for %zu layers, the rest read from host RAM\n", C, NE,
            (double) C * per / 1e9, ls.size());
}

// expert e of layer il into cache slot s (stream-ordered H2D from the pinned host arena); the map is uploaded by the caller
void ExpertOffload::xc_fill(int il, int s, int e) {
    XCache & X = xc_[il];
    const int NE = S_.n_expert;
    const int old = X.slot_e[s];
    for (int j = 0; j < 3; ++j) {
        if (!X.W[j]) continue;
        const DevMat & W = *X.W[j];
        const size_t mb = W.L.mat_bytes;
        G9_CK(hipMemcpyAsync(X.base[j] + (size_t) s * mb, w_.host_src(W.d) + (size_t) e * mb, mb, hipMemcpyHostToDevice, st_));
        int * m = xc_map_h_.data() + ((size_t) il * 3 + j) * NE;
        if (old >= 0) m[old] = old;
        m[e] = X.off[j] + s;
    }
    if (old >= 0) X.e_slot[old] = -1;
    X.slot_e[s] = e;
    X.e_slot[e] = s;
}

// the counts since the last call (device: decode; host: prefill, already in score) choose each layer's cached set again
void ExpertOffload::xc_rebalance() {
    const OffloadSpec & c = S_;
    const int NE = c.n_expert;
    static const bool quiet = !getenv("G9_EXP_CACHE_LOG");
    G9_CK(hipStreamSynchronize(st_));
    const auto t0 = std::chrono::steady_clock::now();
    static const bool async = !getenv("G9_EXP_ASYNC") || atoi(getenv("G9_EXP_ASYNC")) != 0;
    static const float decay = getenv("G9_EXP_DECAY") ? (float) atof(getenv("G9_EXP_DECAY")) : 0.5f;
    xc_finish(true);   // the last pick's copies: done (waited for if not), its final map uploaded
    G9_CK(hipStreamSynchronize(st_));   // ... before the mirror is written again
    std::vector<unsigned> h((size_t) c.n_layer * NE);
    G9_CK(hipMemcpy(h.data(), xc_cnt_.p, h.size() * 4, hipMemcpyDeviceToHost));
    G9_CK(hipMemsetAsync(xc_cnt_.p, 0, xc_cnt_.n, st_));
    long swaps = 0;
    double hit = 0, all = 0;
    std::vector<int> ord(NE);
    for (int il = 0; il < c.n_layer && il < (int) xc_.size(); ++il) {
        XCache & X = xc_[il];
        if (X.C <= 0) continue;
        for (int e = 0; e < NE; ++e) {
            X.score[e] += (float) h[(size_t) il * NE + e];
            all += h[(size_t) il * NE + e];
            if (X.e_slot[e] >= 0) hit += h[(size_t) il * NE + e];
        }
        for (int e = 0; e < NE; ++e) ord[e] = e;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return X.score[a] > X.score[b]; });
        std::vector<int> in, out;
        for (int k = 0; k < NE; ++k) {
            const int e = ord[k];
            if (k < X.C && X.e_slot[e] < 0) in.push_back(e);         // wanted, not cached (most routed first)
            if (k >= X.C && X.e_slot[e] >= 0) out.push_back(e);      // cached, not wanted
        }
        std::reverse(out.begin(), out.end());                        // least routed first
        // at most cap swaps a layer (each copies three matrices): measured 1,200-2,600 swaps a pick uncapped on the Coder
        // (several GB of copies a pick); G9_EXP_SWAPS sets the cap (after a prompt: 4x)
        static const int cap0 = getenv("G9_EXP_SWAPS") ? atoi(getenv("G9_EXP_SWAPS")) : 16;
        const size_t cap = (size_t) std::max(0, xc_dirty_ ? 4 * cap0 : cap0);
        for (size_t k = 0; k < in.size() && k < out.size() && k < cap; ++k) {
            if (X.score[in[k]] <= X.score[out[k]] * 1.5f + 2.f) break;   // hysteresis: no churn on near ties
            const int s = X.e_slot[out[k]];
            if (async) {   // both experts read from host RAM until the copy is done (xc_finish maps e to slot s)
                int * m = xc_map_h_.data() + (size_t) il * 3 * NE;
                const int old = X.slot_e[s];
                for (int j = 0; j < 3; ++j) { m[j * NE + old] = old; m[j * NE + in[k]] = in[k]; }
                X.e_slot[old] = -1; X.slot_e[s] = in[k]; X.e_slot[in[k]] = s;
                xc_pend_.insert(xc_pend_.end(), {il, s, in[k]});
            } else xc_fill(il, s, in[k]);
            ++swaps;
        }
        for (int e = 0; e < NE; ++e) X.score[e] *= decay;
    }
    if (swaps) {   // the stream is idle (synchronised above); nothing reads the map until this returns
        memcpy(xc_map_p_, xc_map_h_.data(), xc_map_h_.size() * 4);
        G9_CK(hipMemcpyAsync(xc_map_.p, xc_map_p_, xc_map_h_.size() * 4, hipMemcpyHostToDevice, st_));
        if (async) {   // the slots' old experts are no longer read by anything queued: copy the new ones in
            for (size_t i = 0; i < xc_pend_.size(); i += 3) {
                const XCache & X = xc_[xc_pend_[i]];
                const int s = xc_pend_[i + 1], e = xc_pend_[i + 2];
                for (int j = 0; j < 3; ++j) {
                    if (!X.W[j]) continue;
                    const DevMat & W = *X.W[j];
                    const size_t mb = W.L.mat_bytes;
                    G9_CK(hipMemcpyAsync(X.base[j] + (size_t) s * mb, w_.host_src(W.d) + (size_t) e * mb, mb, hipMemcpyHostToDevice, xc_cs_));
                }
            }
            G9_CK(hipEventRecord(xc_done_, xc_cs_));
            xc_inflight_ = true;
        }
    }
    G9_CK(hipStreamSynchronize(st_));
    if (!quiet) fprintf(stderr, "g9: expert cache: %ld swaps in %.0f ms; decode hit rate since the last pick %.1f %% (%.0f routings)\n", swaps,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), all > 0 ? 100.0 * hit / all : 0.0, all);
    xc_hit_ += hit; xc_all_ += all;
    xc_dirty_ = false;
    xc_steps_ = 0;
}

// Prefill staging (one card, host-tier layers, whole-layer tier or the cache): a prompt chunk's MoE of a host layer
// reads the layer's gate / up / down tensors from one of two VRAM buffers, copied whole from the pinned arena on a copy
// stream (DMA). When layer il's MoE starts, the next host layer's copy starts into the other buffer (after that buffer's
// last reader), so it runs under this MoE and the next mixer. Same bytes, same sums. G9_EXP_STAGE=0: off (the prefill
// kernels read the host arena over PCIe, once a tile: measured 24.5-47 tok/s on 3K prompts).
static size_t xs_bytes(const DevMat & W) { return (W.L.bytes + 255) / 256 * 256 + 256; }

void ExpertOffload::xs_init() {
    const OffloadSpec & c = S_;
    if (!c.prefill) return;
    if (getenv("G9_EXP_STAGE") && !atoi(getenv("G9_EXP_STAGE"))) return;
    size_t mx = 0;
    xs_is_.assign(c.n_layer, 0);
    for (int il = 0; il < c.n_layer; ++il) {
        if (!S_.host_layer(il)) continue;
        size_t s = 0;
        bool ok = true;
        for (int j = 0; j < 3; ++j) {
            if (skip_up(S_, j)) continue;
            const DevMat * W = w_.find_mat(S_.name(il, j));
            ok = ok && W && w_.host_src(W->d);
            if (W) s += xs_bytes(*W);
        }
        if (!ok) continue;
        xs_is_[il] = 1;
        xs_ls_.push_back(il);
        mx = std::max(mx, s);
    }
    if (xs_ls_.empty()) return;
    for (int b = 0; b < 2; ++b) {
        xs_buf_[b].alloc(mx);
        G9_CK(hipEventCreateWithFlags(&xs_ready_[b], hipEventDisableTiming));
        G9_CK(hipEventCreateWithFlags(&xs_free_[b], hipEventDisableTiming));
    }
    G9_CK(hipStreamCreateWithFlags(&xs_cs_, hipStreamNonBlocking));
    fprintf(stderr, "g9: prefill staging: the experts of %zu host layers streamed to 2 x %.2f GB of VRAM a prompt chunk\n", xs_ls_.size(), mx / 1e9);
}

// layer il's three tensors into buffer b, on the copy stream, after b's last reader
void ExpertOffload::xs_copy(int il, int b) {
    G9_CK(hipStreamWaitEvent(xs_cs_, xs_free_[b], 0));
    size_t o = 0;
    for (int j = 0; j < 3; ++j) {
        if (skip_up(S_, j)) continue;
        const DevMat & W = *w_.find_mat(S_.name(il, j));
        G9_CK(hipMemcpyAsync(xs_buf_[b].as<uint8_t>() + o, w_.host_src(W.d), W.L.bytes, hipMemcpyHostToDevice, xs_cs_));
        o += xs_bytes(W);
    }
    G9_CK(hipEventRecord(xs_ready_[b], xs_cs_));
    xs_layer_[b] = il;
}

// a prompt chunk's MoE of layer il: Wm pointed at the staged copies (true), the next host layer's copy started
bool ExpertOffload::xs_begin(int il, const DevMat ** Wm, DevMat * xs) {
    if (xs_ls_.empty() || il < 0 || il >= (int) xs_is_.size() || !xs_is_[il]) return false;
    int b = xs_layer_[0] == il ? 0 : xs_layer_[1] == il ? 1 : -1;
    if (b < 0) { b = xs_next_; xs_copy(il, b); }
    G9_CK(hipStreamWaitEvent(st_, xs_ready_[b], 0));
    const auto nx = std::upper_bound(xs_ls_.begin(), xs_ls_.end(), il);
    const int nl = nx == xs_ls_.end() ? xs_ls_.front() : *nx;   // past the last: the first (the next chunk's)
    if (nl != il && xs_layer_[1 - b] != nl) xs_copy(nl, 1 - b);
    size_t o = 0;
    for (int j = 0; j < 3; ++j) {
        if (skip_up(S_, j)) continue;
        xs[j] = *Wm[j];
        xs[j].d = xs_buf_[b].as<uint8_t>() + o;
        o += xs_bytes(*Wm[j]);
        Wm[j] = &xs[j];
    }
    if (S_.merged) { xs[1] = xs[0]; Wm[1] = &xs[1]; }
    xs_cur_ = b;
    return true;
}

// after the chunk's routed-expert kernels of the layer: its buffer may be refilled once they have run
void ExpertOffload::xs_end() {
    G9_CK(hipEventRecord(xs_free_[xs_cur_], st_));
    xs_next_ = 1 - xs_cur_;
}

// prefill (the host has the ids): routing counts into the layer's scores
void ExpertOffload::xc_count(int il, const int * ids, int nz) {
    if (!xc_on(il)) return;
    XCache & X = xc_[il];
    for (int i = 0; i < nz; ++i) X.score[ids[i]] += 1.f;
    xc_dirty_ = true;
}

// decode / forward_n: the three remapped id lists (gate, up, down) for the nz slots; null when the layer has no cache
const int * ExpertOffload::xc_remap(int il, const int * ids, int nz) {
    if (!xc_on(il)) return nullptr;
    static const int every = getenv("G9_EXP_PICK") ? std::max(1, atoi(getenv("G9_EXP_PICK"))) : 256;   // decode steps a pick
    if (il == xc_first_ && (xc_dirty_ || ++xc_steps_ >= every)) xc_rebalance();
    else if (il == xc_first_ && xc_inflight_) xc_finish(false);
    int * o = xc_ids_.as<int>();
    k_xc_remap<<<(nz + 63) / 64, 64, 0, st_>>>(ids, nz, xc_map_.as<int>() + (size_t) il * 3 * S_.n_expert, S_.n_expert, o, o + nz, o + 2 * nz,
                                                xc_cnt_.as<unsigned>() + (size_t) il * S_.n_expert);
    return o;
}

// the swaps in flight: once their copies are done (wait: block for them), the swapped-in experts map to their slots;
// the map goes up from the pinned mirror in stream order (the mirror is next written after a pick's synchronise)
void ExpertOffload::xc_finish(bool wait) {
    if (!xc_inflight_) return;
    if (wait) G9_CK(hipEventSynchronize(xc_done_));
    else if (hipEventQuery(xc_done_) != hipSuccess) return;
    const int NE = S_.n_expert;
    for (size_t i = 0; i < xc_pend_.size(); i += 3) {
        const int il = xc_pend_[i], s = xc_pend_[i + 1], e = xc_pend_[i + 2];
        if (xc_[il].slot_e[s] != e) continue;
        int * m = xc_map_h_.data() + (size_t) il * 3 * NE;
        for (int j = 0; j < 3; ++j) if (!skip_up(S_, j)) m[j * NE + e] = xc_[il].off[j] + s;
    }
    xc_pend_.clear();
    xc_inflight_ = false;
    memcpy(xc_map_p_, xc_map_h_.data(), xc_map_h_.size() * 4);
    G9_CK(hipMemcpyAsync(xc_map_.p, xc_map_p_, xc_map_h_.size() * 4, hipMemcpyHostToDevice, st_));
}

// decode (one card, the whole-layer tier): a host layer one of the staging buffers holds is read from that copy, so the
// two buffers act as two more device layers between prompts. Returns the buffer (xs_free_ is recorded after the reads),
// or -1. G9_EXP_STAGE_DEC=0: off
int ExpertOffload::xs_dec(int il, DevMat * xd) {
    static const bool on = !getenv("G9_EXP_STAGE_DEC") || atoi(getenv("G9_EXP_STAGE_DEC")) != 0;
    if (!on || xs_ls_.empty() || il < 0 || il >= (int) xs_is_.size() || !xs_is_[il]) return -1;
    const int b = xs_layer_[0] == il ? 0 : xs_layer_[1] == il ? 1 : -1;
    if (b < 0) return -1;
    G9_CK(hipStreamWaitEvent(st_, xs_ready_[b], 0));
    size_t o = 0;
    for (int j = 0; j < 3; ++j) {
        if (skip_up(S_, j)) continue;
        const DevMat & W = *w_.find_mat(S_.name(il, j));
        xd[j] = W;
        xd[j].d = xs_buf_[b].as<uint8_t>() + o;
        o += xs_bytes(W);
    }
    if (S_.merged) xd[1] = xd[0];
    return b;
}

// CPU expert tier (G9_CPU_TIER=1; one card, decode / forward_n columns): the routed experts that are in host RAM and not
// in VRAM are computed by the CPU (ggml-cpu's vec_dot on the host copy, AVX2) instead of the GPU reading them over PCIe
// (measured 11.5 GB/s: the decode limit of the tier, ~60 ms a token for 27 host layers of UD-IQ4_XS). As Strata's CPU
// pool. Whole-layer tier: every slot of a host layer on the CPU; expert cache: the misses on the CPU, the hits on the GPU
// (the misses' GPU rows read a cached expert and are overwritten). Each slot's expert output (unweighted) goes into
// mdn_, so the weighted sum (k_moe_out) is the GPU path's. Deterministic: which device runs an expert depends only on
// the cache's set, which the tier freezes (no rebalance; the first fill: G9_EXP_PROFILE), and a slot's CPU sums do not
// depend on the other columns, so concurrent == solo. Not the GPU path's bits (x is quantised to q8_K / q8_0, not q8_1):
// gated by KLD. G9_CPU_TIER_THREADS (default 8).

struct CtPool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, dn;
    uint64_t gen = 0;
    std::function<void(int)> fn;
    std::atomic<int> next{0};
    int cnt = 0, left = 0, busy = 0;   // busy: workers inside a generation (start / wait wait for none)
    bool stop = false;
    explicit CtPool(int n) { for (int i = 0; i < n; ++i) th.emplace_back([this] { work(); }); }
    ~CtPool() {
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        cv.notify_all();
        for (auto & t : th) t.join();
    }
    void work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                ++busy;
            }
            int k, mine = 0;
            while ((k = next.fetch_add(1)) < cnt) { fn(k); ++mine; }
            {
                std::lock_guard<std::mutex> l(mu);
                left -= mine;
                --busy;
                if (!left && !busy) dn.notify_all();
            }
        }
    }
    void start(int n, std::function<void(int)> f) {
        std::unique_lock<std::mutex> l(mu);
        dn.wait(l, [&] { return left == 0 && busy == 0; });
        fn = std::move(f);
        cnt = n;
        left = n;
        next.store(0);
        ++gen;
        l.unlock();
        if (n) cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> l(mu);
        dn.wait(l, [&] { return left == 0 && busy == 0; });
    }
};

struct CpuTier {
    std::unique_ptr<CtPool> pool;
    int * ids_h = nullptr, * gid_h = nullptr;   // pinned: the step's expert ids; the GPU's remapped ids (cache layers)
    float * x_h = nullptr, * out_h = nullptr;   // pinned: x (nt E), the CPU slots' outputs (nz E)
    std::vector<float> gu;                      // gate / up rows of the CPU slots (2 F each)
    std::vector<uint8_t> qx, qh;                // x of each token, h of each slot, quantised for vec_dot
    std::vector<int> zs;                        // the CPU slots of the step
    size_t qx_row = 0, qh_row = 0;
    int nt = 0;
    double share = 0.3;    // measured on the Coder at 16 / 32 (0.3: 18.7 tok/s, 0.45: 17.5, off: 16.9)
    double share_host = 0.3;   // layers without a cache (whole layers in host RAM): the same split, G9_CPU_TIER_SHARE_HOST
    DevBuf dmy, gids;          // whole host layers: a zeroed device stand-in expert for the CPU slots; the ids the GPU reads
    std::vector<int> dmy_id;   // per layer and matrix (gate, up, down): the stand-in's id against that matrix's host arena
    const int * gp = nullptr;  // the ids of the step's GPU launches (xc_ids_ or gids)   // cache layers: this part of the misses on the CPU, the rest read by the GPU over PCIe
    double ms = 0;
    long steps = 0, slots = 0, gslots = 0;
    ~CpuTier() {
        if (steps) fprintf(stderr, "g9: CPU expert tier: %ld layer steps, %ld slots on the CPU, %ld on the GPU, %.1f ms waited for the CPU\n",
                            steps, slots, gslots, ms);
        pool.reset();   // the threads first; the pinned buffers are left to process exit (HIP may be torn down already)
    }
};

static int ct_dbg() { static const int d = getenv("G9_CT_DBG") ? atoi(getenv("G9_CT_DBG")) : 0; return d; }   // 1 / 2 / 4: zero gate-up / down / x

// the share of the misses the CPU takes, by measured cost: the pool's time an expert (S = 8 at a time, as a decode step,
// over 32 distinct experts of the first host layer: past the L3) against the GPU's PCIe time for the same bytes (an H2D
// copy of 8 experts from the pinned arena: the rate the GPU's zero-copy reads get, measured 11.4 vs 11.5 GB/s). Both
// sides then finish together: share = pcie / (cpu + pcie), in steps of 0.05 (runs on one machine agree)
double ExpertOffload::ct_share(CpuTier & T, double & cpu_ms, double & pcie_ms) {
    const OffloadSpec & c = S_;
    int il = -1;
    for (int l = 0; l < c.n_layer && il < 0; ++l) if (S_.host_layer(l)) il = l;
    const DevMat & Wg = *w_.find_mat(S_.name(il, 0)), & Wu = *w_.find_mat(S_.name(il, 1)), & Wd = *w_.find_mat(S_.name(il, 2));
    const V4Layout Lg = Wg.L, Lu = Wu.L, Ld = Wd.L;
    const uint8_t * hg = w_.host_src(Wg.d), * hu = w_.host_src(Wu.d), * hd = w_.host_src(Wd.d);
    const int E = c.n_embd, F = c.expert_ff, NX = std::min(c.n_expert, 32), S = 8, ROUNDS = 8;
    std::vector<float> x(E);
    for (int i = 0; i < E; ++i) x[i] = 0.01f * (float) ((i * 37) % 101 - 50);
    std::vector<uint8_t> qx(cx_qx_bytes(Lg, Lu));
    cx_quant_x(Lg, Lu, x.data(), qx.data());
    const size_t rh = cx_qh_bytes(Ld), qu = cx_qx_up(Lg);
    const int uo = c.merged ? F : 0;   // merged gate + up: the up rows start at row F
    std::vector<float> gu((size_t) S * 2 * F), out((size_t) S * E);
    std::vector<uint8_t> qh((size_t) S * rh);
    const int RC1 = 64, n1 = (F + RC1 - 1) / RC1, RC2 = 128, n2 = (E + RC2 - 1) / RC2;
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < ROUNDS; ++r) {
            const int base = r * S;
            T.pool->start(S * 2 * n1, [&, base](int k) {
                const int i = k / (2 * n1), j = (k / n1) % 2, r0 = (k % n1) * RC1, r1 = std::min(F, r0 + RC1), ex = (base + i) % NX;
                const V4Layout & Lm = j ? Lu : Lg;
                cx_rows(Lm, (j ? hu : hg) + (size_t) ex * Lm.mat_bytes, r0 + (j ? uo : 0), r1 + (j ? uo : 0), qx.data() + (j ? qu : 0), gu.data() + ((size_t) i * 2 + j) * F - (j ? uo : 0));
            });
            T.pool->wait();
            for (int i = 0; i < S; ++i) cx_swiglu_q(Ld, gu.data() + (size_t) i * 2 * F, gu.data() + (size_t) i * 2 * F + F, qh.data() + (size_t) i * rh);
            T.pool->start(S * n2, [&, base](int k) {
                const int i = k / n2, r0 = (k % n2) * RC2, r1 = std::min(E, r0 + RC2), ex = (base + i) % NX;
                cx_rows(Ld, hd + (size_t) ex * Ld.mat_bytes, r0, r1, qh.data() + (size_t) i * rh, out.data() + (size_t) i * E);
            });
            T.pool->wait();
        }
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (ROUNDS * S));
    }
    cpu_ms = best;
    const size_t eb = Lg.mat_bytes + Lu.mat_bytes + Ld.mat_bytes;
    DevBuf tmp(8 * eb);
    best = 1e30;
    for (int rep = 0; rep < 4; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t o = 0;
        for (int e = 0; e < 8; ++e) {
            G9_CK(hipMemcpyAsync(tmp.as<uint8_t>() + o, hg + (size_t) e * Lg.mat_bytes, Lg.mat_bytes, hipMemcpyHostToDevice, st_)); o += Lg.mat_bytes;
            G9_CK(hipMemcpyAsync(tmp.as<uint8_t>() + o, hu + (size_t) e * Lu.mat_bytes, Lu.mat_bytes, hipMemcpyHostToDevice, st_)); o += Lu.mat_bytes;
            G9_CK(hipMemcpyAsync(tmp.as<uint8_t>() + o, hd + (size_t) e * Ld.mat_bytes, Ld.mat_bytes, hipMemcpyHostToDevice, st_)); o += Ld.mat_bytes;
        }
        G9_CK(hipStreamSynchronize(st_));
        if (rep) best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8);
    }
    pcie_ms = best;
    const double sh = pcie_ms / (cpu_ms + pcie_ms);
    return std::min(1.0, std::max(0.0, std::round(sh * 20.0) / 20.0));
}

void ExpertOffload::ct_init() {
    const OffloadSpec & c = S_;
    const char * e = getenv("G9_CPU_TIER");
    if (!e || !atoi(e)) return;
    int n = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        if (!S_.host_layer(il)) continue;
        for (int j = 0; j < 3; ++j) {
            const DevMat * W = w_.find_mat(S_.name(il, j));
            if (!W || !w_.host_src(W->d) || !cx_supported(W->L)) {
                fprintf(stderr, "g9: CPU expert tier: blk.%d %s not readable by the CPU (layout / type): off\n", il, S_.name(il, j).c_str());
                return;
            }
        }
        ++n;
    }
    if (!n) return;
    for (int il = 0; il < c.n_layer; ++il)
        if (S_.host_layer(il)) {
            for (int j = 0; j < 3; ++j) {
                const V4Layout & Lj = w_.find_mat(S_.name(il, j))->L;
                fprintf(stderr, "g9: CPU expert tier: %s %s K %lld row %d row_bytes %zu W %d nsb_full %lld rem %d W_tail %d ggml row %zu\n", S_.name(il, j).c_str(),
                        ggml_type_name(Lj.type), (long long) Lj.K, (int) Lj.row, Lj.row_bytes, Lj.W, (long long) Lj.nsb_full, Lj.rem, Lj.W_tail,
                        ggml_row_size(Lj.type, Lj.K));
            }
            break;
        }
    ggml_cpu_init();
    auto t = std::make_shared<CpuTier>();
    const int nth = getenv("G9_CPU_TIER_THREADS") ? std::max(1, atoi(getenv("G9_CPU_TIER_THREADS"))) : 8;
    t->pool = std::make_unique<CtPool>(nth);
    if (const char * cs = getenv("G9_CPU_TIER_CPUS")) {   // "a-b": the pool's threads pinned to these CPUs (round robin)
        int a = 0, b = -1;
        if (sscanf(cs, "%d-%d", &a, &b) == 2 && b >= a)
            for (size_t i = 0; i < t->pool->th.size(); ++i) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(a + (int) (i % (size_t) (b - a + 1)), &set);
                pthread_setaffinity_np(t->pool->th[i].native_handle(), sizeof set, &set);
            }
    }
    const char * shv = getenv("G9_CPU_TIER_SHARE");
    std::string how = "set";
    if (shv && strcmp(shv, "auto")) t->share = t->share_host = std::min(1.0, std::max(0.0, atof(shv)));
    else {   // auto (default): by measured cost (ct_share)
        double cpu_ms = 0, pcie_ms = 0;
        t->share = t->share_host = ct_share(*t, cpu_ms, pcie_ms);
        char b[160];
        snprintf(b, sizeof b, "measured: an expert %.3f ms on the CPU, %.3f ms over PCIe", cpu_ms, pcie_ms);
        how = b;
    }
    if (const char * sh = getenv("G9_CPU_TIER_SHARE_HOST")) t->share_host = std::min(1.0, std::max(0.0, atof(sh)));
    {   // whole host layers: the stand-in expert, placed in a 2-matrix buffer so its offset from each host arena is a multiple of mat_bytes
        size_t mb = 0;
        for (int il = 0; il < c.n_layer; ++il)
            if (S_.host_layer(il) && !xc_on(il))
                for (int j = 0; j < 3; ++j) mb = std::max(mb, w_.find_mat(S_.name(il, j))->L.mat_bytes);
        if (mb && t->share_host < 1.0) {
            t->dmy.alloc(2 * mb);
            G9_CK(hipMemset(t->dmy.p, 0, t->dmy.n));
            t->gids.alloc((size_t) 3 * std::max(c.max_cols, 1) * c.n_expert_used * 4 + 64);
            t->dmy_id.assign((size_t) c.n_layer * 3, 0);
            for (int il = 0; il < c.n_layer; ++il)
                if (S_.host_layer(il) && !xc_on(il))
                    for (int j = 0; j < 3; ++j) {
                        const DevMat & W = *w_.find_mat(S_.name(il, j));
                        const int64_t m = (int64_t) W.L.mat_bytes, H = (int64_t) (uintptr_t) W.d, B = (int64_t) (uintptr_t) t->dmy.p;
                        const int64_t q = (B + (((H - B) % m + m) % m) - H) / m;
                        if (q < -(int64_t) 1e9 || q > (int64_t) 1e9) throw std::runtime_error("CPU expert tier: stand-in too far from the host arena");
                        t->dmy_id[(size_t) il * 3 + j] = (int) q;
                    }
        }
    }
    const int K = c.n_expert_used, E = c.n_embd, NB = std::max(c.max_cols, 1);
    G9_CK(hipHostMalloc((void **) &t->ids_h, (size_t) NB * K * 4));
    G9_CK(hipHostMalloc((void **) &t->gid_h, (size_t) 3 * NB * K * 4));
    G9_CK(hipHostMalloc((void **) &t->x_h, (size_t) NB * E * 4));
    G9_CK(hipHostMalloc((void **) &t->out_h, (size_t) NB * K * E * 4));
    ct_ = t;
    fprintf(stderr, "g9: CPU expert tier: the host-RAM experts of %d layers computed by %d CPU threads in decode%s\n", n, nth,
            (" (" + std::to_string((int) (t->share * 100 + 0.5)) + " % of the cache misses, " + std::to_string((int) (t->share_host * 100 + 0.5)) +
             " % of the slots of whole host layers; " + how + ")").c_str());
}

// decode step of layer il: 0 the GPU path as before; 1 every slot on the CPU (no GPU expert kernels); 2 the misses on the
// CPU, the GPU runs the hits from ct_gids() (cache layer). The CPU work starts here and runs while the host queues the
// GPU kernels; ct_end waits for it and puts its rows into mdn_.
int ExpertOffload::ct_begin(int il, int nt, const int * ids, const float * x_dev) {
    if (!ct_ || !S_.host_layer(il)) return 0;
    const OffloadSpec & c = S_;
    CpuTier & T = *ct_;
    const int K = c.n_expert_used, E = c.n_embd, NE = c.n_expert, nz = nt * K, F = c.expert_ff;
    (void) xc_remap(il, ids, nz);   // cache layers: routings counted and the set picked again as without the tier
    G9_CK(hipMemcpyAsync(T.ids_h, ids, (size_t) nz * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(T.x_h, x_dev, (size_t) nt * E * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    const bool cache = xc_on(il);
    T.zs.clear();
    std::vector<char> oncpu(nz, 0);
    {   // per token: the first round(share x its misses) of its misses (in its own slot order) on the CPU, the rest read
        // over PCIe by the GPU. A token's choice depends only on its own routing, so a (token, expert) is on the same unit
        // in decode, forward_n and decode_batch (check-n), and every step sends about the share to the CPU (no idle /
        // overloaded steps, as a per-expert hash gave: 16.9 vs 18.5 tok/s on the Coder at 16 / 32)
        const double sh = cache ? T.share : T.dmy.p ? T.share_host : 1.0;
        for (int t = 0; t < nt; ++t) {
            int m = 0;
            for (int k = 0; k < K; ++k) m += !cache || xc_[il].e_slot[T.ids_h[t * K + k]] < 0;
            int q = (int) (m * sh + 0.5);
            for (int k = 0; k < K && q > 0; ++k) {
                const int z = t * K + k;
                if (cache && xc_[il].e_slot[T.ids_h[z]] >= 0) continue;
                T.zs.push_back(z); oncpu[z] = 1; --q;
            }
        }
    }
    ++T.steps;
    T.slots += (long) T.zs.size();
    T.gslots += nz - (long) T.zs.size();
    if (cache) {   // hits: their slots; GPU misses: the host arena (PCIe); CPU slots: a cached expert (rows overwritten by ct_end)
        const int dmy = xc_[il].slot_e[0];
        for (int j = 0; j < 3; ++j) {
            const int * m = xc_map_h_.data() + ((size_t) il * 3 + j) * NE;
            for (int z = 0; z < nz; ++z) T.gid_h[j * nz + z] = m[oncpu[z] ? dmy : T.ids_h[z]];
        }
        G9_CK(hipMemcpyAsync(xc_ids_.p, T.gid_h, (size_t) 3 * nz * 4, hipMemcpyHostToDevice, st_));
        T.gp = xc_ids_.as<int>();
    } else if ((int) T.zs.size() < nz) {   // whole host layer, split: GPU slots read their experts over PCIe, CPU slots the stand-in
        for (int j = 0; j < 3; ++j)
            for (int z = 0; z < nz; ++z) T.gid_h[j * nz + z] = oncpu[z] ? T.dmy_id[(size_t) il * 3 + j] : T.ids_h[z];
        G9_CK(hipMemcpyAsync(T.gids.p, T.gid_h, (size_t) 3 * nz * 4, hipMemcpyHostToDevice, st_));
        T.gp = T.gids.as<int>();
    }
    T.nt = nt;
    const int split = cache || (int) T.zs.size() < nz ? 2 : 1;
    if (T.zs.empty()) return split;
    const DevMat & Wg = *w_.find_mat(S_.name(il, 0)), & Wu = *w_.find_mat(S_.name(il, 1));
    const V4Layout Lg = Wg.L, Lu = Wu.L;
    // x of each token in the gate's and the up's vec_dot types (the same type in practice)
    T.qx_row = cx_qx_bytes(Lg, Lu);
    T.qx.resize((size_t) nt * T.qx_row);
    for (int t = 0; t < nt; ++t) {
        if (ct_dbg() & 4) { memset(T.qx.data() + (size_t) t * T.qx_row, 0, T.qx_row); continue; }
        cx_quant_x(Lg, Lu, T.x_h + (size_t) t * E, T.qx.data() + (size_t) t * T.qx_row);
    }
    T.gu.resize(T.zs.size() * 2 * F);
    // phase 1: gate and up rows of every CPU slot, in tasks of 64 rows
    const int RC = 64, nrc = (F + RC - 1) / RC, ntask = (int) T.zs.size() * 2 * nrc;
    const uint8_t * hg = w_.host_src(Wg.d), * hu = w_.host_src(Wu.d);
    const size_t qu = cx_qx_up(Lg);
    const int uo = S_.merged ? F : 0;   // merged gate + up: the up rows start at row F
    CpuTier * tp = &T;
    T.pool->start(ntask, [=](int k) {
        const int s = k / (2 * nrc), j = (k / nrc) % 2, r0 = (k % nrc) * RC, r1 = std::min(F, r0 + RC);
        const int z = tp->zs[s], t = z / K, ex = tp->ids_h[z];
        const V4Layout & Lm = j ? Lu : Lg;
        float * o = tp->gu.data() + ((size_t) s * 2 + j) * F;
        if (ct_dbg() & 1) { for (int r = r0; r < r1; ++r) o[r] = 0.f; return; }
        cx_rows(Lm, (j ? hu : hg) + (size_t) ex * Lm.mat_bytes, r0 + (j ? uo : 0), r1 + (j ? uo : 0), tp->qx.data() + (size_t) t * tp->qx_row + (j ? qu : 0), o - (j ? uo : 0));
    });
    return split;
}

const int * ExpertOffload::ct_gids() const { return ct_->gp; }

void ExpertOffload::ct_end(int il, int nt, float * out_dev) {
    const OffloadSpec & c = S_;
    CpuTier & T = *ct_;
    const int K = c.n_expert_used, E = c.n_embd, F = c.expert_ff, nz = nt * K;
    if (T.zs.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    T.pool->wait();
    const DevMat & Wd = *w_.find_mat(S_.name(il, 2));
    const V4Layout Ld = Wd.L;
    const size_t rh = cx_qh_bytes(Ld);
    T.qh.resize(T.zs.size() * rh);
    for (size_t s = 0; s < T.zs.size(); ++s) {   // SwiGLU as k_swiglu_q8, then the down's vec_dot type
        const float * g = T.gu.data() + s * 2 * F;
        if (ct_dbg() & 4) memset(T.qh.data() + s * rh, 0, rh); else cx_swiglu_q(Ld, g, g + F, T.qh.data() + s * rh);
    }
    // phase 2: the down rows (E of them) of every CPU slot, in tasks of 128 rows
    const int RC = 128, nrc = (E + RC - 1) / RC, ntask = (int) T.zs.size() * nrc;
    const uint8_t * hd = w_.host_src(Wd.d);
    CpuTier * tp = &T;
    T.pool->start(ntask, [=](int k) {
        const int s = k / nrc, r0 = (k % nrc) * RC, r1 = std::min(E, r0 + RC);
        const int z = tp->zs[s], ex = tp->ids_h[z];
        float * o = tp->out_h + (size_t) z * E;
        if (ct_dbg() & 2) { for (int r = r0; r < r1; ++r) o[r] = 0.f; return; }
        cx_rows(Ld, hd + (size_t) ex * Ld.mat_bytes, r0, r1, tp->qh.data() + s * rh, o);
    });
    T.pool->wait();
    T.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    float * md = out_dev;
    if (T.zs.size() == (size_t) nz) G9_CK(hipMemcpyAsync(md, T.out_h, (size_t) nz * E * 4, hipMemcpyHostToDevice, st_));
    else for (int z : T.zs) G9_CK(hipMemcpyAsync(md + (size_t) z * E, T.out_h + (size_t) z * E, (size_t) E * 4, hipMemcpyHostToDevice, st_));
}

ExpertOffload::~ExpertOffload() {
    int cur = 0;
    (void) hipGetDevice(&cur);
    (void) hipSetDevice(dev_);
    if (xc_cs_) { (void) hipStreamSynchronize(xc_cs_); (void) hipStreamDestroy(xc_cs_); }
    if (xc_done_) (void) hipEventDestroy(xc_done_);
    if (xc_map_p_) (void) hipHostFree(xc_map_p_);
    xc_.clear(); xc_map_ = DevBuf(); xc_cnt_ = DevBuf(); xc_ids_ = DevBuf(); xs_buf_[0] = DevBuf(); xs_buf_[1] = DevBuf();
    (void) hipSetDevice(cur);
}

}  // namespace g9
