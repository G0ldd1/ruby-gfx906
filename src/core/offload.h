// The MoE offload engine: a model whose routed experts do not all fit in VRAM. The routed experts of the host-tier layers
// (fit: exp_host) are in pinned host RAM; on top of that:
//   expert cache   the most-routed experts of each host layer in the VRAM left (G9_EXP_CACHE, set by fit), picked again
//                  from the routing counts (G9_EXP_PICK / _SWAPS / _DECAY; swaps copied on a copy stream, G9_EXP_ASYNC)
//   staging        a prompt chunk reads a host layer's experts from a VRAM copy streamed in under the previous layer
//   CPU tier       part of the cache misses computed by the CPU (G9_CPU_TIER, G9_CPU_TIER_SHARE: a number or auto)
// Model-independent: the model gives an OffloadSpec and calls the hooks below from its MoE layer (the notes in the
// session folder: offload-engine.md). The expert kernels address expert e of a matrix as W.d + e * mat_bytes; the
// cache's remapped ids point the same kernels at VRAM slots, so the sums do not change.
#pragma once
#include "device.h"
#include "model.h"
#include <hip/hip_runtime.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace g9 {

struct OffloadSpec {
    int n_layer = 0, n_expert = 0, n_expert_used = 0, n_embd = 0, expert_ff = 0;
    int max_cols = 1;      // token columns of a decode / forward_n step (the CPU tier's buffers)
    int max_rows = 1;      // token rows of a step through the remapped ids
    bool prefill = false;  // the model has a prefill chunk path (the staging buffers)
    bool merged = false;   // gate and up in one tensor, 2 F rows an expert (gate first): name(il, 1) == name(il, 0)
    std::function<std::string(int il, int j)> name;   // layer il's routed-expert tensor; j: 0 gate, 1 up, 2 down
    std::function<bool(int il)> host_layer;           // layer il's routed experts are in the pinned host arena
};

struct CpuTier;

class ExpertOffload {
public:
    ExpertOffload(Weights & w, hipStream_t st, const OffloadSpec & s) : w_(w), st_(st), S_(s) { G9_CK(hipGetDevice(&dev_)); }
    ~ExpertOffload();
    ExpertOffload(const ExpertOffload &) = delete;
    ExpertOffload & operator=(const ExpertOffload &) = delete;
    // load, in this order, after every other VRAM allocation of the model (the cache takes the VRAM left)
    void xs_init();   // prefill staging buffers
    void xc_init();   // the expert cache (G9_EXP_CACHE=1)
    size_t xc_keep = 0;   // VRAM the cache leaves on this card besides its reserve (the GPU vision encoder: fit_vision)
    void ct_init();   // the CPU tier (G9_CPU_TIER=1)
    // decode / forward_n, ids on the device: ct_begin 0 (no tier), 1 (every slot on the CPU) or 2 (the misses on the CPU,
    // the GPU's ids from ct_gids()); otherwise xc_remap: the gate / up / down id lists, or null (no cache for the layer).
    // ct_end puts the CPU slots' unweighted expert rows into out_dev (E floats a slot) after the GPU's.
    bool xc_on(int il) const { return il >= 0 && il < (int) xc_.size() && xc_[il].C > 0; }
    const int * xc_remap(int il, const int * ids, int nz);
    int ct_begin(int il, int nt, const int * ids, const float * x_dev);
    const int * ct_gids() const;
    void ct_end(int il, int nt, float * out_dev);
    // a host layer a staging buffer still holds (decode): read there; xs_dec_done after the layer's expert kernels
    int xs_dec(int il, DevMat * xd);
    void xs_dec_done(int b) { G9_CK(hipEventRecord(xs_free_[b], st_)); }
    // a prompt chunk (ids on the host): the staged copy of the layer's three matrices, the routing counts
    bool xs_begin(int il, const DevMat ** Wm, DevMat * xs);
    void xs_end();
    void xc_count(int il, const int * ids, int nz);

private:
    Weights & w_;
    hipStream_t st_;   // the card's stream (created with the card current: dev_)
    int dev_ = 0;
    OffloadSpec S_;
    // the expert cache: per host-tier layer, C slots of experts in VRAM (gate, up, down slabs)
    struct XCache {
        int C = 0;
        const DevMat * W[3] = {nullptr, nullptr, nullptr};
        DevBuf slab[3];
        uint8_t * base[3] = {nullptr, nullptr, nullptr};
        int off[3] = {0, 0, 0};
        std::vector<int> slot_e, e_slot;
        std::vector<float> score;
    };
    std::vector<XCache> xc_;
    DevBuf xc_map_, xc_cnt_, xc_ids_;
    std::vector<int> xc_map_h_;
    int xc_first_ = -1, xc_steps_ = 0;
    bool xc_dirty_ = false;
    // swaps copied on a copy stream while decode goes on (G9_EXP_ASYNC, default 1): the swapped experts read from host
    // RAM until their copies are done, then the final map (xc_map_p_, pinned) is uploaded in stream order
    hipStream_t xc_cs_ = nullptr;
    hipEvent_t xc_done_ = nullptr;
    bool xc_inflight_ = false;
    std::vector<int> xc_pend_;             // (layer, slot, expert) triples of the swaps in flight
    int * xc_map_p_ = nullptr;
    double xc_hit_ = 0, xc_all_ = 0;
    void xc_fill(int il, int s, int e);
    void xc_rebalance();
    void xc_finish(bool wait);
    // prefill staging: two VRAM buffers a host layer's expert tensors stream into, a copy stream
    DevBuf xs_buf_[2];
    hipEvent_t xs_ready_[2] = {nullptr, nullptr}, xs_free_[2] = {nullptr, nullptr};
    hipStream_t xs_cs_ = nullptr;
    int xs_layer_[2] = {-1, -1}, xs_next_ = 0, xs_cur_ = 0;
    std::vector<int> xs_ls_;
    std::vector<char> xs_is_;
    void xs_copy(int il, int b);
    // the CPU tier
    std::shared_ptr<CpuTier> ct_;
    double ct_share(CpuTier & T, double & cpu_ms, double & pcie_ms);
};

}  // namespace g9
