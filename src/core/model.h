// Weights on the device: matrices in v4 layout, everything else as fp32.
#pragma once
#include <functional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "gguf_file.h"
#include "mv.h"
#include "device.h"

namespace g9 {

// half of a tensor for the two-card tensor split: every `chunk` consecutive rows (dim 1) or row elements (dim 0) are cut
// in two and one half kept. dim -1: the whole tensor.

class Weights {
public:
    // is_mat: tensors multiplied as matrices (v4 layout); others with n_dims <= 2 become fp32 arrays.
    // skip: tensors not uploaded at all (e.g. the token embedding, looked up on the host).
    // r11: complete routed expert triples validated by the Qwen4 loader.
    void load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
              const std::function<bool(const TensorInfo &)> & skip, bool verbose = true,
              const std::function<TensorSlice(const TensorInfo &)> & slice = nullptr, int part = 0,
              const std::set<std::string> & r11 = {},
              const std::function<V4Layout(const TensorInfo &)> & layout_fn = nullptr);

    // rows [r0, r0 + n) of a loaded matrix under a new name (qwen4exp's merged attn_qkv_gate / ssm_beta_alpha). v4: r0
    // a multiple of 64 (whole row groups, rg-major: v4_word_offset); ROW: any r0. One matrix (no experts).
    void add_row_view(const std::string & src, const std::string & name, int64_t r0, int64_t n);
    const DevMat & mat(const std::string & name) const;
    const DevMat * find_mat(const std::string & name) const;
    const float * vec(const std::string & name) const;
    const float * find_vec(const std::string & name) const;
    size_t bytes() const { return arena_.n; }
    void share(const Weights & o) { mats_ = o.mats_; vecs_ = o.vecs_; }   // o's tensors, no copy: o must outlive this
    size_t host_bytes() const { return harena_.n; }
    // the host address of device pointer d into the host arena (H2D copies from the pinned pages), or null
    const uint8_t * host_src(const uint8_t * d) const {
        return harena_.n && d >= harena_.d && d < harena_.d + harena_.n ? (const uint8_t *) harena_.p + (d - harena_.d) : nullptr;
    }

    // matrices load() puts in pinned, mapped host RAM instead of VRAM (the kernels read them over PCIe through the
    // mapped pointer): the expert tier of a model bigger than the cards (fit: exp_host)
    std::function<bool(const TensorInfo &)> host;

private:
    struct HostArena {
        void * p = nullptr; uint8_t * d = nullptr; size_t n = 0;
        HostArena() = default;
        HostArena(const HostArena &) = delete;
        HostArena & operator=(const HostArena &) = delete;
        HostArena(HostArena && o) noexcept : p(o.p), d(o.d), n(o.n) { o.p = nullptr; o.d = nullptr; o.n = 0; }
        ~HostArena() { if (p) (void) hipHostFree(p); }
    };
    DevBuf arena_;
    HostArena harena_;
    std::unordered_map<std::string, DevMat> mats_;
    std::unordered_map<std::string, const float *> vecs_;
};

// the layout Weights::load uploads matrix t in: pick_layout, or raw bf16 / fp32 rows for the GDN alpha / beta (gdn_ab_raw)
V4Layout weight_layout(const TensorInfo & t);

// "" when the engine has a decode and a prefill kernel for matrix t as Weights::load uploads it, else why not. Experts
// (n_mat > 1): a quantised v4 type (grouped decode, MoE prefill items); a dense matrix multiplied in prefill: a type on
// the caller's prefill route. output.weight / token_embd.weight (decode-only matvecs) and the raw GDN alpha / beta rows
// are not prefill matrices, and stay exempt whatever prefill_ok says.
// prefill_ok is a ROUTE table, not the dequantiser's capability. gemm.h dq_supported answers what can be built; an
// engine whose wide-batch route for a newly capable type has not been measured passes its own table (qwen35.h
// qwen35_prefill_route) and keeps the refusal it has today. nullptr means dq_supported. Only the last line below
// consults it; every branch above answers the same question either way.
std::string matrix_kernel_gap(const TensorInfo & t, bool (*prefill_ok)(ggml_type) = nullptr);

// one embedding row on the host, from the mmapped GGUF (ggml's dequantiser)
void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out);

} // namespace g9
