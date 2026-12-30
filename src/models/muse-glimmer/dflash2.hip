// DFlash-2 drafter for Muse Glimmer 1.5 (dflash2.h). The graph follows llama.cpp's llama_model_dflash (MIT): build_inject
// (the ring), build_layers with build_dflash2_conv, build_logits and build_dflash2_selector; the walk follows
// common_speculative_impl_draft_dflash2::draft. The window attention, norms and q8_1 packing follow ruby's Qwen4 DFlash2
// (src/models/qwen4-35b-a3b/dflash2.hip), widened to 16 rows, 32 / 8 heads, a 2304-row ring and no causal mask.
#include "dflash2.h"
#include "gl_dpp.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "gemm.h"
#include "model.h"

namespace g9 {

using namespace dfl2;

static std::string B(int l, const char * s) { return "blk." + std::to_string(l) + "." + s; }

// ---------------------------------------------------------------------------------------------------------------------
// metadata

DFlash2Spec DFlash2Spec::read(const GGUFFile & f) {
    auto need = [&](bool ok, const std::string & what) { if (!ok) throw std::runtime_error("dflash2: " + f.path() + ": " + what); };
    need(f.arch() == "dflash", "architecture '" + f.arch() + "', not dflash");
    need(f.find("selector_hidden.weight") && f.find(B(0, "attn_conv_proj.weight")), "a DFlash drafter without the DFlash-2 selector / convolutions");
    DFlash2Spec s;
    s.n_layer = (int) f.get_int(".block_count");
    s.n_embd = (int) f.get_int(".embedding_length");
    s.n_ff = (int) f.get_int(".feed_forward_length");
    s.n_head = (int) f.get_int(".attention.head_count");
    s.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    s.head_dim = (int) f.get_int(".attention.key_length");
    s.block_size = (int) f.get_int(".block_size");
    s.conv_kernel = (int) f.get_int(".conv_kernel_size");
    s.conv_group = (int) f.get_int(".conv_group_size");
    s.sel_rank = (int) f.get_int(".selector_rank");
    s.sel_top_k = (int) f.get_int(".selector_top_k");
    s.swa = (int) f.get_int(".attention.sliding_window", 0);
    s.causal = f.get_int(".attention.causal", 1) != 0;
    s.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    s.rope_base = (float) f.get_f(".rope.freq_base");
    s.logit_scale = (float) f.get_f(".logit_scale", 0.0);
    s.softcap = (float) f.get_f(".final_logit_softcapping", 0.0);
    s.softcap_post = f.get_int(".selector_softcap_after_correction", 0) != 0;
    s.mask_token = (int) f.get_int("tokenizer.ggml.mask_token_id", -1);
    const auto want = [&](int v, int w, const char * k) { need(v == w, std::string(k) + " = " + std::to_string(v) + ", this build expects " + std::to_string(w)); };
    want(s.n_layer, NL, "block_count"); want(s.n_embd, E, "embedding_length"); want(s.n_ff, F, "feed_forward_length");
    want(s.n_head, NH, "head_count"); want(s.n_head_kv, NKV, "head_count_kv"); want(s.head_dim, HD, "key_length");
    want((int) f.get_int(".attention.value_length", HD), HD, "value_length");
    want(s.block_size, T, "block_size"); want(s.conv_kernel, KC, "conv_kernel_size"); want(s.conv_group, GS, "conv_group_size");
    want(s.sel_rank, RK, "selector_rank"); want(s.sel_top_k, TOP, "selector_top_k"); want(s.swa, WIN, "sliding_window");
    need(!s.causal, "a causal drafter (this one attends to the whole block)");
    need(s.mask_token >= 0, "no tokenizer.ggml.mask_token_id");
    const auto pat = f.get_int_arr(".attention.sliding_window_pattern", NL);
    for (int l = 0; l < NL; ++l) need(pat[l] != 0, "layer " + std::to_string(l) + " is not a sliding-window layer");
    const auto tl = f.get_int_arr(".target_layers");
    need((int) tl.size() == NTAP, "target_layers: " + std::to_string(tl.size()) + " entries, expected 5");
    for (int i = 0; i < NTAP; ++i) { need(tl[i] >= 0, "a negative target layer"); s.taps[i] = (int) tl[i]; }
    // graph options llama.cpp would apply that this port does not: refuse rather than draft from a different graph
    for (const char * k : {".embedding_scale", ".attention.scale", ".attention.value_scale", ".rope.dimension_sections", ".attention.rope_pattern",
                           ".rope.scaling.type", ".rope.scale_linear", ".dsv4.hc_mult", ".hyper_connection.count", ".attention.kv_lora_rank"})
        need(!f.has(k), std::string("key ") + k + " (not supported by this port)");
    const std::string act = f.get_str(".hidden_activation", "silu");
    need(act == "silu", "hidden_activation " + act);
    const std::string tap = f.get_str(".target_feature_tap", "layer_input");
    need(tap == "layer_input", "target_feature_tap " + tap);
    const TensorInfo * pr = f.find("selector_predecessor.weight");
    s.n_vocab = pr ? pr->ne[1] : 0;
    return s;
}

const std::vector<Dfl2Expect> & dflash2_expected() {
    static const std::vector<Dfl2Expect> v = [] {
        std::vector<Dfl2Expect> e;
        const ggml_type Q = GGML_TYPE_Q4_K, BF = GGML_TYPE_BF16, TQ = GGML_TYPE_TQ1_0, F32 = GGML_TYPE_F32, NO = GGML_TYPE_COUNT;
        e.push_back({"selector_hidden.weight", {E, RK, 1}, BF, TQ, Dfl2Role::Small});
        e.push_back({"selector_predecessor.weight", {RK, -1, 1}, BF, TQ, Dfl2Role::SelRows});   // -1: the vocabulary
        e.push_back({"selector_successor.weight", {RK, -1, 1}, BF, TQ, Dfl2Role::SelRows});
        e.push_back({"fc.weight", {TW, E, 1}, Q, NO, Dfl2Role::MatQ4K});
        e.push_back({"enc.output_norm.weight", {E, 1, 1}, F32, NO, Dfl2Role::Vec});
        e.push_back({"output_norm.weight", {E, 1, 1}, F32, NO, Dfl2Role::Vec});
        for (int l = 0; l < NL; ++l) {
            e.push_back({B(l, "attn_conv_base"), {E, KC, 2}, F32, NO, Dfl2Role::ConvBase});
            e.push_back({B(l, "attn_conv_proj.weight"), {E, NPROJ, 1}, BF, TQ, Dfl2Role::Small});
            e.push_back({B(l, "attn_norm.weight"), {E, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "ffn_down.weight"), {F, E, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_gate.weight"), {E, F, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_up.weight"), {E, F, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_conv_base"), {E, KC, 2}, F32, NO, Dfl2Role::ConvBase});
            e.push_back({B(l, "ffn_conv_proj.weight"), {E, NPROJ, 1}, BF, TQ, Dfl2Role::Small});
            e.push_back({B(l, "ffn_norm.weight"), {E, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_k_norm.weight"), {HD, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_k.weight"), {E, NKV * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_output.weight"), {NH * HD, E, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_q_norm.weight"), {HD, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_q.weight"), {E, NH * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_v.weight"), {E, NKV * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
        }
        return e;
    }();
    return v;
}

Dfl2Manifest dflash2_manifest(const GGUFFile & f) {
    Dfl2Manifest m;
    std::map<std::string, const Dfl2Expect *> want;
    for (const auto & e : dflash2_expected()) want[e.name] = &e;
    int64_t vocab = -1;
    for (const TensorInfo & t : f.tensors()) {
        m.type_counts[type_name(t.type)]++;
        m.bytes += t.nbytes;
        auto it = want.find(t.name);
        if (it == want.end()) { m.unexpected.push_back(t.name); continue; }
        const Dfl2Expect & e = *it->second;
        std::string why;
        if (t.type != e.type && t.type != e.alt)
            why = std::string("type ") + type_name(t.type) + ", expected " + type_name(e.type) + (e.alt != GGML_TYPE_COUNT ? std::string(" or ") + type_name(e.alt) : "");
        for (int d = 0; d < 3 && why.empty(); ++d) {
            int64_t w = e.ne[d];
            if (w == -1) { if (vocab < 0) vocab = t.ne[d]; w = vocab; }
            if (t.ne[d] != w) why = "ne[" + std::to_string(d) + "] = " + std::to_string(t.ne[d]) + ", expected " + std::to_string(w);
        }
        if (why.empty() && t.ne[3] != 1) why = "4-d";
        if (why.empty()) m.matched.push_back(t.name); else m.bad.push_back(t.name + ": " + why);
        want.erase(it);
    }
    for (auto & kv : want) m.missing.push_back(kv.first);
    return m;
}

DFlash2Host DFlash2Host::build(const GGUFFile & f, const DFlash2Spec & s) {
    const Dfl2Manifest m = dflash2_manifest(f);
    if (!m.ok()) {
        std::string why = "dflash2: " + f.path() + ": tensors do not match the Muse Glimmer 1.5 drafter:";
        for (auto & n : m.missing) why += " missing " + n + ";";
        for (auto & n : m.unexpected) why += " unexpected " + n + ";";
        for (auto & n : m.bad) why += " " + n + ";";
        throw std::runtime_error(why);
    }
    DFlash2Host h;
    for (const auto & e : dflash2_expected()) {
        const TensorInfo & t = f.at(e.name);
        if (e.role == Dfl2Role::Small) {
            h.small[e.name] = dflash2_small(t.type, f.data(t), t.ne[0], t.ne[1]);
        } else if (e.role == Dfl2Role::SelRows) {
            if (h.sel_type != GGML_TYPE_COUNT && h.sel_type != t.type) throw std::runtime_error("dflash2: selector tables of two types");
            h.sel_type = t.type;
            auto & dst = e.name == "selector_predecessor.weight" ? h.sel_pred : h.sel_succ;
            dst.assign(f.data(t), f.data(t) + t.nbytes);
            if (t.ne[1] != s.n_vocab) throw std::runtime_error("dflash2: selector tables of different vocabularies");
        }
    }
    h.conv_base.resize((size_t) NL * 2 * 2 * KC * E);
    for (int l = 0; l < NL; ++l)
        for (int k = 0; k < 2; ++k) {
            const TensorInfo & t = f.at(B(l, k ? "ffn_conv_base" : "attn_conv_base"));
            memcpy(h.conv_base.data() + ((size_t) l * 2 + k) * 2 * KC * E, f.data(t), t.nbytes);   // [side][tap][E]: the file's order
        }
    return h;
}

Dfl2Small dflash2_small(ggml_type t, const uint8_t * src, int64_t K, int64_t N) {
    if (K % TQ1_QK || N % 32) throw std::runtime_error("dflash2: a small matrix of " + std::to_string(K) + " x " + std::to_string(N));
    Dfl2Small r;
    r.type = t; r.K = K; r.N = N;
    if (t == GGML_TYPE_BF16) {
        r.bf.resize((size_t) K * N);
        memcpy(r.bf.data(), src, r.bf.size() * 2);
    } else if (t == GGML_TYPE_TQ1_0) {
        r.codes.resize(tq1r_code_bytes(K, N) / 4);
        r.d.resize(tq1r_scale_bytes(K, N) / 4);
        tq1r_pack(src, K, N, r.codes.data(), r.d.data());
    } else throw std::runtime_error(std::string("dflash2: small matrices are BF16 or TQ1_0, not ") + type_name(t));
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// the target's helpers

std::function<void(int32_t, float *)> DFlash2Target::embed_from(const GGUFFile & f, const TensorInfo & te) {
    const GGUFFile * pf = &f; const TensorInfo * pt = &te;
    return [pf, pt](int32_t id, float * row) { embed_row(*pf, *pt, id, row); };
}

std::function<void(const float *, const void *, int, float *, int64_t, hipStream_t)> DFlash2Target::lm_head_from(const DevMat & W) {
    const DevMat * pw = &W;
    return [pw](const float *, const void * hq8, int rows, float * logits, int64_t ld, hipStream_t st) {
        mv_q8(*pw, 0, hq8, E / 32, logits, ld, rows, st);
    };
}

// ---------------------------------------------------------------------------------------------------------------------
// kernels

namespace {

struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36, "q8_1");
constexpr int PW = 2 + HD;                                   // attention partial: max, sum, HD values
constexpr size_t PLANE = (size_t) CAP * HD;                  // halves of one [CAP][HD] ring plane

// element i (i % 32 = the thread's place in its half wave) of a row -> its q8_1 block (quantize_q8_1's numbers)
__device__ __forceinline__ void q8_lane(float v, block_q8_1 * y, int i) {
    const float amax = gl_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = gl_sum32(q);
    block_q8_1 * b = y + i / 32;
    b->qs[i % 32] = q;
    if (i % 32 == 0) b->ds = make_half2(d, d * sum);
}
__device__ __forceinline__ float wsum(float s) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    return s;
}
__device__ __forceinline__ float bsum256(float s, float * sh) {
    s = wsum(s);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

constexpr int EJ = E / 256;   // 26 elements a thread in the row kernels

__global__ void __launch_bounds__(256) k_fill_mask(const float * __restrict__ m, float * __restrict__ x) {   // grid (EJ, T - 1): rows 1..
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[(size_t) (blockIdx.y + 1) * E + i] = m[i];
}

// rows: xn = rms(x) w (xn may be null), q = its q8_1. A block a row
__global__ void __launch_bounds__(256) k_norm(const float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                              block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const float * xr = x + (size_t) blockIdx.x * E;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) { v[j] = xr[j * 256 + threadIdx.x]; s += v[j] * v[j]; }
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        if (xn) xn[(size_t) blockIdx.x * E + i] = y;
        q8_lane(y, q + (size_t) blockIdx.x * (E / 32), i);
    }
}

// The two conv kernels: grid (rows, pieces). Block y of a row stores the elements 256 j .. of j % pieces == y, so that a pass's few
// rows fill the card; loads come first, all together. Any number of pieces gives the same bits.
inline int conv_pieces(int rows, int most) { return std::max(1, std::min(most, 56 / rows)); }
// conv side 0 of xn -> q8_1 (the next matvecs' input)
__global__ void __launch_bounds__(256) k_conv0(const float * __restrict__ xn, const float * __restrict__ dyn, const float * __restrict__ base,
                                               block_q8_1 * __restrict__ q) {
    const int nb = gridDim.y, y = blockIdx.y;
    float v[EJ];
#pragma unroll
    for (int j = 0; j < EJ; ++j) if (j % nb == y) v[j] = conv_elem(xn, dyn, base, blockIdx.x, 0, j * 256 + threadIdx.x);
#pragma unroll
    for (int j = 0; j < EJ; ++j) if (j % nb == y) q8_lane(v[j], q + (size_t) blockIdx.x * (E / 32), j * 256 + threadIdx.x);
}
// xo = x + conv side 1 of o; xn = rms(xo) w and its q8_1. Every block of a row works out the whole row's rms: x and xo are two buffers
__global__ void __launch_bounds__(256) k_conv1(const float * __restrict__ o, const float * __restrict__ dyn, const float * __restrict__ base,
                                               const float * __restrict__ x, float * __restrict__ xo, const float * __restrict__ w, float eps,
                                               float * __restrict__ xn, block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const int row = blockIdx.x, nb = gridDim.y, yb = blockIdx.y;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) v[j] = x[(size_t) row * E + j * 256 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < EJ; ++j) v[j] += conv_elem(o, dyn, base, row, 1, j * 256 + threadIdx.x);
#pragma unroll
    for (int j = 0; j < EJ; ++j) s += v[j] * v[j];
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) if (j % nb == yb) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        xo[(size_t) row * E + i] = v[j];
        xn[(size_t) row * E + i] = y;
        q8_lane(y, q + (size_t) row * (E / 32), i);
    }
}
// strided taps [n][TW] -> q8_1 of slice [k_off, k_off + k_loc) per row: grid ((k_loc + 255) / 256, n)
__global__ void __launch_bounds__(256) k_taps_q8(const float * __restrict__ taps, int k_off, int k_loc, int ldt,
                                                 block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (i < k_loc) q8_lane(taps[(size_t) row * ldt + k_off + i], q + (size_t) row * (k_loc / 32), i);
}
__global__ void __launch_bounds__(256) k_glu(const float * __restrict__ g, const float * __restrict__ u, block_q8_1 * __restrict__ q,
                                             int f_loc) {   // grid (f_loc / 256, rows)
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t a = (size_t) blockIdx.y * f_loc + i;
    const float z = g[a];
    q8_lane(z / (1.0f + expf(-z)) * u[a], q + (size_t) blockIdx.y * (f_loc / 32), i);
}

// rms norm h w, then NeoX rope at pos (pairs r, r + 64) of one 128-wide head; 64 threads
__device__ __forceinline__ float2 norm_rope(const float * h, const float * w, float eps, float base, int pos) {
    const int r = threadIdx.x;
    const float a = h[r], b = h[r + 64], s = rsqrtf(wsum(a * a + b * b) / HD + eps);
    const float an = s * a * w[r], bn = s * b * w[r + 64];
    float sn, cs;
    sincosf((float) pos * powf(base, -2.0f * r / HD), &sn, &cs);
    return make_float2(an * cs - bn * sn, bn * cs + an * sn);
}
__global__ void __launch_bounds__(64) k_qk(float * __restrict__ q, const float * __restrict__ qw, float * __restrict__ k, const float * __restrict__ kw,
                                           float eps, float base, int pos, int nh, int nkv) {   // grid (nh + nkv, tb)
    const int hb = blockIdx.x, row = blockIdx.y;
    float * h = hb < nh ? q + ((size_t) row * nh + hb) * HD : k + ((size_t) row * nkv + hb - nh) * HD;
    const float2 v = norm_rope(h, hb < nh ? qw : kw, eps, base, pos + row);
    h[threadIdx.x] = v.x; h[threadIdx.x + 64] = v.y;
}

// ring rows of n fed rows at positions pos0 .. : grid (NL * nkv, n). fk / fv [NL][ING][nkv * HD]
struct KNorms { const float * w[NL]; };
__global__ void __launch_bounds__(64) k_store(const float * __restrict__ fk, const float * __restrict__ fv, KNorms kn, __half * __restrict__ ring,
                                              int pos0, float eps, float base, int nkv) {
    const int l = blockIdx.x / nkv, kv = blockIdx.x % nkv, r = blockIdx.y, t = threadIdx.x, pos = pos0 + r;
    const size_t src = (((size_t) l * ING + r) * nkv + kv) * HD;
    const float2 k = norm_rope(fk + src, kn.w[l], eps, base, pos);
    __half * K = ring + ((size_t) l * nkv + kv) * 2 * PLANE + (size_t) (pos % CAP) * HD, * V = K + PLANE;
    K[t] = __float2half_rn(k.x); K[t + 64] = __float2half_rn(k.y);
    V[t] = __float2half_rn(fv[src + t]); V[t + 64] = __float2half_rn(fv[src + t + 64]);
}

struct AttnA { const __half * ring; int pos, lo, n, cks, tb, nh, nkv; };
// window attention, no causal mask: grid (NSPL key ranges, nh ROWS / 32). 256 threads = 32 queries (32 / ROWS heads x ROWS rows, the
// block's tb <= ROWS of them used; the same numbers for any ROWS)
// x 8 lanes of 16 dims; keys 16 at a time through LDS: the ring rows [lo, lo + n) (positions), then the block's own tb
// rows. A ring key at position kp is seen by row r iff pos + r - kp < WIN; every block key is seen by every row.
template <int ROWS>
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const float * __restrict__ kb, const float * __restrict__ vb, int l,
                                              AttnA a, float * __restrict__ part) {
    __shared__ float4 ks[16][HD / 4], vs[16][HD / 4];
    const int sp = blockIdx.x;
    const int lo = a.lo, ns = a.n, tb = a.tb, total = ns + tb, cks = a.cks, nh = a.nh, nkv = a.nkv;
    const int th = threadIdx.x, qi = th >> 3, g = th & 7, r = qi % ROWS, rr = min(r, tb - 1), h = blockIdx.y * (32 / ROWS) + qi / ROWS, kv = blockIdx.y * (32 / ROWS) / GQA;
    const __half * K = a.ring + ((size_t) l * nkv + kv) * 2 * PLANE, * Vr = K + PLANE;
    const float4 * qr4 = (const float4 *) (q + ((size_t) rr * nh + h) * HD);
    constexpr float SC = 1.4426950408889634f / 11.313708498984761f;   // log2(e) / sqrt(128)
    float4 qr[4], acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float4 v = qr4[8 * j + g]; qr[j] = make_float4(v.x * SC, v.y * SC, v.z * SC, v.w * SC); acc[j] = make_float4(0, 0, 0, 0); }
    float m = -3e30f, sum = 0.0f;
    const int p_lo = sp * cks, p_hi = min(total, p_lo + cks), lt = th >> 4, lc = th & 15;
    for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
        const int p = p0 + lt;
        float k8[8] = {}, v8[8] = {};
        if (p < p_hi) {
            if (p >= ns) {
                const size_t o = ((size_t) (p - ns) * nkv + kv) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = kb[o + j]; v8[j] = vb[o + j]; }
            } else {
                const size_t o = (size_t) ((lo + p) % CAP) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = __half2float(K[o + j]); v8[j] = __half2float(Vr[o + j]); }
            }
        }
        __syncthreads();
        ks[lt][2 * lc] = make_float4(k8[0], k8[1], k8[2], k8[3]); ks[lt][2 * lc + 1] = make_float4(k8[4], k8[5], k8[6], k8[7]);
        vs[lt][2 * lc] = make_float4(v8[0], v8[1], v8[2], v8[3]); vs[lt][2 * lc + 1] = make_float4(v8[4], v8[5], v8[6], v8[7]);
        __syncthreads();
        float d[16], e8[8], e4[4], s[2];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float x = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float4 c = ks[k][8 * j + g]; x += qr[j].x * c.x; x += qr[j].y * c.y; x += qr[j].z * c.z; x += qr[j].w * c.w; }
            d[k] = x;
        }
        // reduce-scatter over the 8 lanes: lane g ends with the scores of keys 2 g and 2 g + 1
#pragma unroll
        for (int k = 0; k < 8; ++k) { const bool hi = g & 4; e8[k] = (hi ? d[8 + k] : d[k]) + __shfl_xor(hi ? d[k] : d[8 + k], 4, 8); }
#pragma unroll
        for (int k = 0; k < 4; ++k) { const bool hi = g & 2; e4[k] = (hi ? e8[4 + k] : e8[k]) + __shfl_xor(hi ? e8[k] : e8[4 + k], 2, 8); }
#pragma unroll
        for (int k = 0; k < 2; ++k) { const bool hi = g & 1; s[k] = (hi ? e4[2 + k] : e4[k]) + __shfl_xor(hi ? e4[k] : e4[2 + k], 1, 8); }
        float tm = -3e30f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int pk = p0 + 2 * g + k;
            const bool ok = pk < p_hi && (pk >= ns || a.pos + r - (lo + pk) < WIN);
            s[k] = ok ? s[k] : -3e30f;
            tm = fmaxf(tm, s[k]);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor(tm, o, 8));
        const float mn = fmaxf(m, tm), corr = m < -1e30f ? 0.0f : exp2f(m - mn);
        float pw[2], ls = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) { pw[k] = s[k] > -1e30f ? exp2f(s[k] - mn) : 0.0f; ls += pw[k]; }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 8);
        sum = sum * corr + ls;
        m = mn;
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr; }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w = __shfl(k & 1 ? pw[1] : pw[0], k >> 1, 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float4 c = vs[k][8 * j + g]; acc[j].x += w * c.x; acc[j].y += w * c.y; acc[j].z += w * c.z; acc[j].w += w * c.w; }
        }
    }
    if (r < tb) {
        float * o = part + (((size_t) sp * nh + h) * T + r) * PW;
        if (g == 0) { o[0] = m; o[1] = sum; }
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int b = 2 + (8 * j + g) * 4; o[b] = acc[j].x; o[b + 1] = acc[j].y; o[b + 2] = acc[j].z; o[b + 3] = acc[j].w; }
    }
}
__global__ void __launch_bounds__(128) k_merge(const float * __restrict__ part, block_q8_1 * __restrict__ q, int nsp, int nh) {   // grid (nh, tb)
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float * Bp = part + ((size_t) h * T + r) * PW;
    const size_t ST = (size_t) nh * T * PW;
    float m = -3e30f, l = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) m = fmaxf(m, Bp[s * ST]);
    for (int s = 0; s < nsp; ++s) {
        const float * p = Bp + s * ST;
        if (p[0] <= -1e30f) continue;
        const float e = exp2f(p[0] - m);
        l += p[1] * e; o += p[2 + d] * e;
    }
    q8_lane(o / l, q + (size_t) r * (nh * HD / 32), h * HD + d);
}

// small-matrix matvec of up to 16 fp32 columns: out[t][n] (ldo floats apart) = sum_k W[n][k] x[t][k]. grid (N / 32, KS),
// 256 threads = 32 rows x 8 lanes; a lane owns 32 of each 256 weights (TQ1R: two code dwords and the block scale; BF16: 64
// bytes of its row) and all 16 columns; x tiles through LDS. Per lane: sum of 32 in j order (x scale), blocks in order,
// then the 8 lanes by xor 1, 2, 4. Split K (KS > 1): blockIdx.y takes blocks [y nbk, y nbk + nbk) and writes its sums
// ps floats after the previous slice's (k_smv_sum adds the slices in order). The conv projections are 1664 rows (52
// blocks of 32 rows) and selector_hidden 256 (8 blocks): one block a CU at most, 26 dependent 256-weight steps each.
template <bool TQ>
__global__ void __launch_bounds__(256) k_smv(const uint32_t * __restrict__ codes, const float * __restrict__ dsc, const uint16_t * __restrict__ bf,
                                             int nb, int nbk, const float * __restrict__ x, int64_t ldx, int nt, float * __restrict__ out,
                                             int64_t ldo, int64_t ps) {
    __shared__ float xs[T][8][33];
    const int tid = threadIdx.x, s = tid & 7, row = blockIdx.x * 32 + (tid >> 3);
    const int b0 = blockIdx.y * nbk, b1 = min(nb, b0 + nbk);
    out += blockIdx.y * ps;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = b0; b < b1; ++b) {
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) xs[t][tid >> 5][tid & 31] = t < nt ? x[(size_t) t * ldx + (size_t) b * TQ1_QK + tid] : 0.0f;
        __syncthreads();
        if (TQ) {
            const uint2 c = *(const uint2 *) (codes + ((size_t) row * nb + b) * TQ1R_WORDS + 2 * s);
            const float dd = dsc[(size_t) row * nb + b];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += dd * tq1r_dot32(c.x, c.y, &xs[t][s][0]);
        } else {
            typedef uint32_t smv_u4 __attribute__((ext_vector_type(4)));
            const __attribute__((address_space(1))) smv_u4 * src =
                (const __attribute__((address_space(1))) smv_u4 *) (bf + (size_t) row * nb * TQ1_QK + (size_t) b * TQ1_QK);
            smv_u4 wq[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) wq[j] = __builtin_nontemporal_load(src + 8 * j + s);
            float wf[32];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v[4] = {wq[j].x, wq[j].y, wq[j].z, wq[j].w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    wf[8 * j + 2 * c]     = __uint_as_float(v[c] << 16);
                    wf[8 * j + 2 * c + 1] = __uint_as_float(v[c] & 0xFFFF0000u);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float * xp = &xs[t][2 * j + (s >> 2)][(s & 3) * 8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) sum = fmaf(wf[8 * j + e], xp[e], sum);
                }
                acc[t] += sum;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 1, 8); v += __shfl_xor(v, 2, 8); v += __shfl_xor(v, 4, 8);
        acc[t] = v;
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (t % 8 == s && t < nt) out[(size_t) t * ldo + row] = acc[t];
}
// 64-row coalesced BF16 small matvec: weights repacked as [N/64][K/8][64][8 bf16] on upload, x read via scalar cache
// (uniform across all 64 lanes), zero LDS or barriers in the K loop. ~283 GB/s on MI25 (4.5x faster than k_smv<false>).
template <int S>
__global__ void __launch_bounds__(S * 64)
k_bf16_v4(const uint32_t * __restrict__ Wp, const float * __restrict__ x, float * __restrict__ out,
          int N, int K, int x_off, int x_ld, int nt, int nbk, int64_t ldo, int64_t ps) {
    typedef uint32_t bf_u4 __attribute__((ext_vector_type(4)));
    typedef float bf_f4 __attribute__((ext_vector_type(4)));
    __shared__ float red[2][S * 64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int rg = blockIdx.x, row = rg * 64 + lane;
    const int nk8 = K >> 3;
    const int b0 = blockIdx.y * nbk, b1 = min(nk8, b0 + nbk);
    const __attribute__((address_space(1))) bf_u4 * wp =
        (const __attribute__((address_space(1))) bf_u4 *) ((const bf_u4 *) Wp + (size_t) rg * nk8 * 64 + lane);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = b0 + wv; b < b1; b += S) {
        const bf_u4 q = __builtin_nontemporal_load(wp + (size_t) b * 64);
        const float w0 = __uint_as_float(q.x << 16), w1 = __uint_as_float(q.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(q.y << 16), w3 = __uint_as_float(q.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(q.z << 16), w5 = __uint_as_float(q.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(q.w << 16), w7 = __uint_as_float(q.w & 0xFFFF0000u);
        const __attribute__((address_space(4))) bf_f4 * xp =
            (const __attribute__((address_space(4))) bf_f4 *) (x + x_off + (size_t) b * 8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int tt = t < nt ? t : 0;
            const bf_f4 x0 = xp[(size_t) tt * (x_ld / 4)];
            const bf_f4 x1 = xp[(size_t) tt * (x_ld / 4) + 1];
            float a = acc[t];
            a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a); a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
            a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a); a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
            acc[t] = a;
        }
    }
    out += (size_t) blockIdx.y * ps;
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += 2) {
        red[0][wv * 64 + lane] = acc[t0];
        red[1][wv * 64 + lane] = acc[t0 + 1];
        __syncthreads();
        if (wv == 0 && row < N) {
            if (t0 < nt) {
                float s0 = 0.0f;
#pragma unroll
                for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                out[(size_t) t0 * ldo + row] = s0;
            }
            if (t0 + 1 < nt) {
                float s1 = 0.0f;
#pragma unroll
                for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                out[(size_t) (t0 + 1) * ldo + row] = s1;
            }
        }
        if (t0 + 2 < T) __syncthreads();
    }
}
static int bf16_v4_ks(int64_t N, int64_t K, int & nbk) {
    static const int env = getenv("G9_DFL_SMV_KS") ? atoi(getenv("G9_DFL_SMV_KS")) : 0;
    const int nrg = (int) std::max<int64_t>(1, N / 64), nk8 = (int) (K / 8);
    int ks = env > 0 ? env : std::max(1, (104 + nrg - 1) / nrg);
    ks = std::max(1, std::min(ks, std::max(1, nk8 / 8)));
    nbk = (nk8 + ks - 1) / ks;
    return (nk8 + nbk - 1) / nbk;
}

// out[t][n] (ldo apart) = the ks slices' partials [k][T][N], added in slice order. grid (N / 256 rounded up, nt)
__global__ void __launch_bounds__(256) k_smv_sum(const float * __restrict__ part, int ks, int N, float * __restrict__ out, int64_t ldo) {
    const int n = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (n >= N) return;
    float s = 0.0f;
    for (int k = 0; k < ks; ++k) s += part[((size_t) k * T + t) * N + n];
    out[(size_t) t * ldo + n] = s;
}

// top-k, pass 1: grid (NSEG, rows). The TOP best (value after the logit transform, then id + v_off) of a segment of a row
// Two scans: the best of each lane first. The TOP-th best of those 256 is a bound the segment's TOP best all reach, so the second
// scan keeps only what does (about 20 of 12,600) and each works out its rank. Too many of them (equal values) or fewer than TOP
// numbers: every lane keeps its own TOP best, as before.
__global__ void __launch_bounds__(256) k_topk1(const float * __restrict__ logits, int64_t ld, int nv, int v_off, float scale, float cap,
                                               float * __restrict__ pv, int * __restrict__ pid) {
    __shared__ float sv[4]; __shared__ int si[4]; __shared__ int win;
    const int row = blockIdx.y, seg = blockIdx.x, tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
    const int L = (nv + NSEG - 1) / NSEG, beg = seg * L, end = min(nv, beg + L);
    {
        constexpr int CAP = 256;
        __shared__ float cv[CAP]; __shared__ int ci[CAP]; __shared__ float lim; __shared__ int n;
        const float * lr = logits + (size_t) row * ld;
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int j = beg + tid; j < end; j += 256) {
            const float xv = logit_xform(lr[j], scale, cap);
            if (better(xv, j, bv, bi)) { bv = xv; bi = j; }   // never a NaN
        }
        cv[tid] = bv; ci[tid] = bi;
        if (tid == 0) n = 0;
        __syncthreads();
        int rank = 0;
        for (int j = 0; j < 256; ++j) rank += better(cv[j], ci[j], bv, bi) || (cv[j] == bv && ci[j] == bi && j < tid);
        if (rank == TOP - 1) lim = bv;
        __syncthreads();
        const float lm = lim;
        if (lm > -INFINITY) {
            for (int j = beg + tid; j < end; j += 256) {
                const float xv = logit_xform(lr[j], scale, cap);
                if (xv >= lm) { const int p = atomicAdd(&n, 1); if (p < CAP) { cv[p] = xv; ci[p] = j; } }
            }
            __syncthreads();
            const int m = n;
            if (m <= CAP) {
                if (tid < m) {
                    const float v0 = cv[tid]; const int i0 = ci[tid];
                    int r = 0;
                    for (int j = 0; j < m; ++j) r += better(cv[j], ci[j], v0, i0);
                    if (r < TOP) { const size_t o = ((size_t) row * NSEG + seg) * TOP + r; pv[o] = v0; pid[o] = i0 + v_off; }
                }
                return;
            }
        }
    }
    float v[TOP]; int id[TOP];
#pragma unroll
    for (int j = 0; j < TOP; ++j) { v[j] = -INFINITY; id[j] = 0x7fffffff; }
    const float * lr = logits + (size_t) row * ld;
    for (int j = beg + tid; j < end; j += 256) {
        const float xv = logit_xform(lr[j], scale, cap);
        if (xv == xv) topk_push(v, id, xv, j + v_off);
    }
    for (int k = 0; k < TOP; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (tid == 0) {
            float cv = sv[0]; int ci = si[0];
            for (int q = 1; q < 4; ++q) if (better(sv[q], si[q], cv, ci)) { cv = sv[q]; ci = si[q]; }
            const size_t o = ((size_t) row * NSEG + seg) * TOP + k;
            pv[o] = cv; pid[o] = ci; win = ci;
        }
        __syncthreads();
        if (id[0] == win) topk_pop(v, id);
    }
}
// top-k, pass 2: grid rows, NSEG * TOP = 256 threads, one candidate each: its rank among the row's 256 is its place
__global__ void __launch_bounds__(256) k_topk2(const float * __restrict__ pv, const int * __restrict__ pid, int * __restrict__ cid,
                                               float * __restrict__ cval) {
    __shared__ float sv[NSEG * TOP]; __shared__ int si[NSEG * TOP];
    const int row = blockIdx.x, i = threadIdx.x;
    const float v = pv[(size_t) row * NSEG * TOP + i]; const int id = pid[(size_t) row * NSEG * TOP + i];
    sv[i] = v; si[i] = id;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < NSEG * TOP; ++j) rank += better(sv[j], si[j], v, id);
    if (rank < TOP) { cid[row * TOP + rank] = id; cval[row * TOP + rank] = v; }
}
// merge rank 0's TOP and rank 1's TOP candidates per row into the global TOP (grid rows, 2 * TOP = 32 threads)
__global__ void __launch_bounds__(2 * TOP) k_topk_merge(int * __restrict__ cid, float * __restrict__ cval,
                                                        const int * __restrict__ cid1, const float * __restrict__ cval1) {
    __shared__ float sv[2 * TOP]; __shared__ int si[2 * TOP];
    const int row = blockIdx.x, i = threadIdx.x;
    const float v = i < TOP ? cval[row * TOP + i] : cval1[row * TOP + (i - TOP)];
    const int id  = i < TOP ? cid[row * TOP + i]  : cid1[row * TOP + (i - TOP)];
    sv[i] = v; si[i] = id;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < 2 * TOP; ++j) rank += better(sv[j], si[j], v, id) || (j < i && sv[j] == v && si[j] == id);
    if (rank < TOP) { cid[row * TOP + rank] = id; cval[row * TOP + rank] = v; }
}

// the selector lattice: grid P positions (position i + 1 of the block), 256 threads. Predecessors: the anchor (i = 0)
// or position i's candidates; scores [pred][cand] = lattice_score(pred row * gate, succ row, unary)
__global__ void __launch_bounds__(256) k_lattice(const int * __restrict__ cid, const float * __restrict__ cval, const float * __restrict__ gate,
                                                 const uint8_t * __restrict__ tpred, const uint8_t * __restrict__ tsucc, bool tq1, int anchor,
                                                 float cap_post, LatticeRow * __restrict__ lat) {
    __shared__ float cond[TOP][RK + 1], succ[TOP][RK + 1];
    const int i = blockIdx.x, e = threadIdx.x, np = i == 0 ? 1 : TOP;
    const float gv = gate[(size_t) i * RK + e];
    for (int p = 0; p < np; ++p) {
        const int tok = i == 0 ? anchor : cid[(i - 1) * TOP + p];
        cond[p][e] = sel_value(tpred, tq1, tok, e) * gv;
    }
    for (int c = 0; c < TOP; ++c) succ[c][e] = sel_value(tsucc, tq1, cid[i * TOP + c], e);
    __syncthreads();
    const int p = e >> 4, c = e & 15;
    if (p < np) {
        const float s = lattice_score(cond[p], succ[c], cval[i * TOP + c], cap_post);
        if (np == 1) for (int pp = 0; pp < TOP; ++pp) lat[i].s[pp][c] = s;   // llama.cpp repeats the anchor's row
        else lat[i].s[p][c] = s;
    }
    if (e < TOP) lat[i].id[e] = cid[i * TOP + e];
}

// k_smv's split (smv_split; G9_DFL_SMV_KS=n: at most n slices, 1: no split)
static int smv_ks(int64_t N, int nb, int & nbk) {
    static const int env = getenv("G9_DFL_SMV_KS") ? atoi(getenv("G9_DFL_SMV_KS")) : 0;
    return smv_split(N, nb, env, nbk);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// G9_DFL_PROF: events between the kernels of a draft / an ingest, read after the draft's stream sync

struct DFlash2Drafter::Prof {
    enum { MM, SMV, ATTN, MISC, SELH, LMH, TOPK, LAT, COPY, FC, KV, ST, NCAT };
    int every = 16;
    std::vector<hipEvent_t> ev;   // a pool, used in order
    std::vector<int> cat;         // cat[i]: what ran between events i - 1 and i (-1: event i starts a sequence)
    int used = 0;
    double ms[NCAT] = {}, host_q = 0, wall = 0;
    long drafts = 0, ingests = 0, ing_rows = 0;
    std::chrono::steady_clock::time_point tq;
    ~Prof() { for (hipEvent_t e : ev) (void) hipEventDestroy(e); }
    void mark(int c, hipStream_t s) {
        if (used == (int) ev.size()) {
            hipEvent_t e;
            G9_CK(hipEventCreate(&e));
            ev.push_back(e); cat.push_back(-1);
        }
        cat[used] = c;
        G9_CK(hipEventRecord(ev[used], s));
        ++used;
    }
    void resolve() {   // every event recorded so far has completed
        for (int i = 1; i < used; ++i)
            if (cat[i] >= 0) {
                float t = 0;
                G9_CK(hipEventElapsedTime(&t, ev[i - 1], ev[i]));
                ms[cat[i]] += t;
            }
        used = 0;
    }
    void print() {
        const double d = drafts ? (double) drafts : 1.0, g = ingests ? (double) ingests : 1.0;
        const double layers = (ms[MM] + ms[SMV] + ms[ATTN] + ms[MISC]) / d, sel = (ms[SELH] + ms[LAT]) / d;
        const double gpu = layers + sel + (ms[LMH] + ms[TOPK] + ms[COPY]) / d;
        fprintf(stderr, "dflash2 prof: %ld drafts: GPU %.2f ms a draft = layers_ms %.2f (q4k %.2f, conv_proj %.2f, attn %.2f, other %.2f) + "
                        "lm_head_ms %.2f + topk_ms %.2f + selector_ms %.2f (hidden %.2f, lattice %.2f) + readback %.2f; host: queueing %.2f ms, "
                        "queue to walk %.2f ms | %ld ingests of %.1f rows: %.2f ms each = fc_ms %.2f + kv_ms %.2f + ring_ms %.2f\n",
                drafts, gpu, layers, ms[MM] / d, ms[SMV] / d, ms[ATTN] / d, ms[MISC] / d, ms[LMH] / d, ms[TOPK] / d, sel, ms[SELH] / d, ms[LAT] / d,
                ms[COPY] / d, host_q / d, wall / d, ingests, ingests ? (double) ing_rows / g : 0.0, (ms[FC] + ms[KV] + ms[ST]) / g, ms[FC] / g,
                ms[KV] / g, ms[ST] / g);
        for (double & x : ms) x = 0;
        host_q = wall = 0;
        drafts = ingests = ing_rows = 0;
    }
};

void DFlash2Drafter::pmark(int cat) {
    if (!prof_) return;
    if (cat < 0 && prof_->used >= 2048) {   // a long prefill's ingests: read what is there (profiling only)
        G9_CK(hipStreamSynchronize(st_));
        prof_->resolve();
    }
    prof_->mark(cat, st_);
}

// ---------------------------------------------------------------------------------------------------------------------
// the drafter

// Q4_K slice mode for two-card tensor split: 1 = dim-1 rows (q/k/v/gate/up), 2 = dim-0 cols (output/down/fc)
static int dfl_q4k_cut(const std::string & name) {
    if (name.find("attn_q.weight") != std::string::npos || name.find("attn_k.weight") != std::string::npos ||
        name.find("attn_v.weight") != std::string::npos || name.find("ffn_gate.weight") != std::string::npos ||
        name.find("ffn_up.weight") != std::string::npos) return 1;
    if (name.find("attn_output.weight") != std::string::npos || name.find("ffn_down.weight") != std::string::npos ||
        name == "fc.weight") return 2;
    return 0;
}

void DFlash2Drafter::load_q4k(const GGUFFile & f) {
    // v4 whatever pick_layout says (it puts most of these shapes in ROW): the packed 16-column kernel (mmqk_pk_items) and
    // mv_q8's two-column Q4_K kernel (mv_q4kn) both read v4 only
    struct QItem { const TensorInfo * t; V4Layout L; int cut; };
    std::vector<QItem> ql;
    size_t total = 0, stage = 0, raw_max = 0;
    for (const TensorInfo & t : f.tensors()) {
        if (t.type != GGML_TYPE_Q4_K) continue;
        if (t.ne[2] * t.ne[3] != 1) throw std::runtime_error("dflash2: " + t.name + " is not one matrix");
        const int cut = ts_ ? dfl_q4k_cut(t.name) : 0;
        const int64_t K = cut == 2 ? t.ne[0] / 2 : t.ne[0];
        const int64_t N = cut == 1 ? t.ne[1] / 2 : t.ne[1];
        const V4Layout L = v4_layout(t.type, K, N, 1);
        ql.push_back({&t, L, cut});
        total += (L.bytes + 255) / 256 * 256 + 256;   // slack, as Weights::load: kernels may read past a partial superblock
        stage = std::max(stage, L.bytes);
        if (cut == 2) raw_max = std::max(raw_max, (size_t) N * (size_t) (K / 256) * 144);
    }
    q4_.alloc(total);
    uint8_t * h = nullptr;
    G9_CK(hipHostMalloc((void **) &h, stage, hipHostMallocDefault));
    std::vector<uint8_t> raw(raw_max);
    size_t off = 0;
    try {
        for (auto & q : ql) {
            memset(h, 0, q.L.bytes);
            const uint8_t * src = f.data(*q.t);
            if (q.cut == 1) {
                const size_t half_bytes = (size_t) q.L.N * (size_t) (q.L.K / 256) * 144;
                src += rank_ * half_bytes;
            } else if (q.cut == 2) {
                const size_t rb_half = (size_t) (q.L.K / 256) * 144, rb_full = 2 * rb_half;
                for (int64_t r = 0; r < q.L.N; ++r)
                    memcpy(raw.data() + (size_t) r * rb_half, src + (size_t) r * rb_full + rank_ * rb_half, rb_half);
                src = raw.data();
            }
            v4_pack(q.L, src, h);
            uint8_t * d = q4_.as<uint8_t>() + off;
            G9_CK(hipMemcpy(d, h, q.L.bytes, hipMemcpyHostToDevice));
            qm_[q.t->name] = DevMat{q.L, d};
            off += (q.L.bytes + 255) / 256 * 256 + 256;
        }
    } catch (...) {
        (void) hipHostFree(h);
        throw;
    }
    G9_CK(hipHostFree(h));
}

void DFlash2Drafter::init_rank(const GGUFFile & f, const DFlash2Host & h) {
    G9_CK(hipSetDevice(dev_));
    // the F32 norm vectors through Weights; the Q4_K matrices in v4 (load_q4k); the BF16 / TQ1_0 small matrices and selector
    // tables only in the forms their kernels read (below). Weights::load would make an fp32 copy of every BF16 tensor it is
    // given (the 2 selector tables alone: 2 x 207 MB), none of which a kernel reads
    w_ = std::make_unique<Weights>();
    w_->load(f, [](const TensorInfo &) { return false; },
             [](const TensorInfo & t) { return t.type != GGML_TYPE_F32 || t.name.find("conv_base") != std::string::npos; }, false);
    load_q4k(f);
    size_t tb = 0;
    for (auto & kv : h.small) {
        if (rank_ == 1 && kv.first == "selector_hidden.weight") continue;
        const bool ksplit = ts_ && kv.second.type == GGML_TYPE_BF16 && kv.first != "selector_hidden.weight" &&
                            (kv.second.N % 64 == 0) && (kv.second.K % 16 == 0);
        tb += (ksplit ? kv.second.bytes() / 2 : kv.second.bytes()) + 768;
    }
    sm_arena_.alloc(tb);
    size_t off = 0;
    auto put = [&](const void * src, size_t n) {
        uint8_t * p = sm_arena_.as<uint8_t>() + off;
        if (n) G9_CK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
        off += (n + 255) / 256 * 256;
        return (const void *) p;
    };
    for (auto & kv : h.small) {
        if (rank_ == 1 && kv.first == "selector_hidden.weight") continue;
        const Dfl2Small & m = kv.second;
        SmallDev & d = sm_[kv.first];
        const bool ksplit = ts_ && m.type == GGML_TYPE_BF16 && kv.first != "selector_hidden.weight" && (m.N % 64 == 0) && (m.K % 16 == 0);
        d.type = m.type;
        d.N = m.N;
        d.K = ksplit ? m.K / 2 : m.K;
        d.k_off = ksplit && rank_ == 1 ? (int) d.K : 0;
        d.ldx = (int) m.K;
        d.ksplit = ksplit;
        if (m.type == GGML_TYPE_BF16 && d.N % 64 == 0 && d.K % 8 == 0) {
            // repack [N][K_loc] bf16 -> [N/64][K_loc/8][64][8] for coalesced k_bf16_v4 (same byte size)
            const int64_t nrg = d.N / 64, nk8 = d.K / 8;
            std::vector<uint16_t> pk((size_t) d.N * d.K);
            for (int64_t rg = 0; rg < nrg; ++rg)
                for (int64_t b = 0; b < nk8; ++b)
                    for (int64_t lane = 0; lane < 64; ++lane)
                        memcpy(&pk[((rg * nk8 + b) * 64 + lane) * 8], &m.bf[(rg * 64 + lane) * m.K + d.k_off + b * 8], 16);
            d.bf = (const uint16_t *) put(pk.data(), pk.size() * 2);
        } else {
            d.bf = (const uint16_t *) put(m.bf.data(), m.bf.size() * 2);
        }
        d.codes = (const uint32_t *) put(m.codes.data(), m.codes.size() * 4);
        d.d = (const float *) put(m.d.data(), m.d.size() * 4);
    }
    sel_tq1_ = h.sel_type == GGML_TYPE_TQ1_0;
    if (rank_ == 0) {
        sel_.alloc(h.sel_pred.size() + h.sel_succ.size());
        G9_CK(hipMemcpy(sel_.p, h.sel_pred.data(), h.sel_pred.size(), hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(sel_.as<uint8_t>() + h.sel_pred.size(), h.sel_succ.data(), h.sel_succ.size(), hipMemcpyHostToDevice));
    }
    cbase_.alloc(h.conv_base.size() * 4);
    G9_CK(hipMemcpy(cbase_.p, h.conv_base.data(), cbase_.n, hipMemcpyHostToDevice));

    x_.alloc((size_t) T * E * 4); x2_.alloc((size_t) T * E * 4); xn_.alloc((size_t) T * E * 4);
    qa_.alloc((size_t) T * (E / 32) * 36); qb_.alloc((size_t) T * (std::max(f_, E) / 32) * 36); dyn_.alloc((size_t) T * NPROJ * 4);
    q_.alloc((size_t) T * nh_ * HD * 4); k_.alloc((size_t) T * nkv_ * HD * 4); v_.alloc((size_t) T * nkv_ * HD * 4);
    part_.alloc((size_t) NSPL * nh_ * T * PW * 4);
    g_.alloc((size_t) T * f_ * 4); u_.alloc((size_t) T * f_ * 4); mrow_.alloc((size_t) E * 4);
    fq_.alloc((size_t) ING * ((ts_ ? TW / 2 : TW) / 32) * 36); fo_.alloc((size_t) ING * E * 4); fx_.alloc((size_t) ING * E * 4);
    fk_.alloc((size_t) NL * ING * nkv_ * HD * 4); fv_.alloc((size_t) NL * ING * nkv_ * HD * 4);
    logits_.alloc((size_t) P * v_loc_ * 4);
    cand_.alloc((size_t) P * NSEG * TOP * 4 * 2); cval_.alloc((size_t) P * NSEG * TOP * 4 * 2);
    if (rank_ == 0) {
        lat_.alloc((size_t) P * sizeof(LatticeRow)); gate_.alloc((size_t) T * RK * 4);
        if (ts_) {
            cand_peer_.alloc((size_t) P * TOP * 4); cval_peer_.alloc((size_t) P * TOP * 4);
            G9_CK(hipHostMalloc((void **) &peer_h_, (size_t) 2 * P * TOP * 4, hipHostMallocPortable));
        }
    } else {
        G9_CK(hipEventCreateWithFlags(&ev_r1_, hipEventDisableTiming));
    }
    {
        static_assert(ING % 16 == 0, "ING");
        constexpr int SL = ING / 16;
        std::vector<int> it((size_t) ING * SL * 2, 0);
        for (int nt = 1; nt <= ING; ++nt) pk_items(nt, it.data() + (size_t) (nt - 1) * SL * 2);
        items_.alloc(it.size() * 4);
        G9_CK(hipMemcpy(items_.p, it.data(), it.size() * 4, hipMemcpyHostToDevice));
        pk_ = false;
        w4_ = !(getenv("G9_DFL_W4") && atoi(getenv("G9_DFL_W4")) == 0);
        for (auto & kv : qm_) w4_ = w4_ && gl_w4_ok(kv.second);
        if (w4_) w4y_.alloc(gl_w4_rec_bytes(ts_ ? TW / 2 : TW, GLW4_NT));
    }
    {
        size_t pb = 256;
        for (auto & kv : sm_) {
            int nbk = 0;
            int ks = smv_ks(kv.second.N, (int) (kv.second.K / TQ1_QK), nbk);
            if (kv.second.type == GGML_TYPE_BF16 && kv.second.N % 64 == 0 && kv.second.K % 8 == 0)
                ks = std::max(ks, bf16_v4_ks(kv.second.N, kv.second.K, nbk));
            if (ks > 1) pb = std::max(pb, (size_t) ks * T * kv.second.N * 4);
        }
        smvp_.alloc(pb);
    }
    std::vector<float> m(E);
    tgt_.embed(spec_.mask_token, m.data());
    G9_CK(hipMemcpy(mrow_.p, m.data(), (size_t) E * 4, hipMemcpyHostToDevice));
}

DFlash2Drafter::DFlash2Drafter(const PeerInit & pi, DFlash2Target target, hipStream_t st, Opts o)
    : spec_(*pi.spec), tgt_(std::move(target)), opt_(o), st_(st), ts_(true), rank_(pi.rank), dev_(pi.dev),
      nh_(NH / 2), nkv_(NKV / 2), f_(F / 2), v_loc_(tgt_.peer.v_loc1), v_off_(tgt_.peer.v_off1) {
    lscale_ = std::isnan(opt_.logit_scale) ? spec_.logit_scale : opt_.logit_scale;
    const float cap = std::isnan(opt_.softcap) ? spec_.softcap : opt_.softcap;
    cap_pre_ = spec_.softcap_post ? 0.0f : cap;
    cap_post_ = spec_.softcap_post ? cap : 0.0f;
    opt_.n_max = std::max(1, std::min(opt_.n_max, P));
    init_rank(*pi.f, *pi.host);
}

DFlash2Drafter::DFlash2Drafter(const std::string & path, int64_t n_vocab, DFlash2Target target, hipStream_t st, Opts o)
    : tgt_(std::move(target)), opt_(o), st_(st) {
    if (!tgt_.embed || !tgt_.lm_head) throw std::runtime_error("dflash2: the target's embed and lm_head are both needed");
    GGUFFile f;
    f.open(path);
    spec_ = DFlash2Spec::read(f);
    if (spec_.n_vocab != n_vocab)
        throw std::runtime_error("dflash2: selector tables have " + std::to_string(spec_.n_vocab) + " rows, the target " + std::to_string(n_vocab) + " tokens");
    if (spec_.mask_token >= n_vocab) throw std::runtime_error("dflash2: mask token outside the vocabulary");
    DFlash2Host h = DFlash2Host::build(f, spec_);
    lscale_ = std::isnan(opt_.logit_scale) ? spec_.logit_scale : opt_.logit_scale;
    const float cap = std::isnan(opt_.softcap) ? spec_.softcap : opt_.softcap;
    cap_pre_ = spec_.softcap_post ? 0.0f : cap;
    cap_post_ = spec_.softcap_post ? cap : 0.0f;
    opt_.n_max = std::max(1, std::min(opt_.n_max, P));

    const bool want_ts = split_on();
    ts_ = want_ts && tgt_.peer.dev1 >= 0 && tgt_.peer.lm_split && tgt_.peer.ts_sum && tgt_.peer.ts_exec && tgt_.peer.lm_head_local;
    G9_CK(hipGetDevice(&dev_));
    if (want_ts && !ts_)   // g9-gen and g9-server only fill in the peer when the head is split
        fprintf(stderr, "dflash2: G9_DFL_TS=1 needs G9_TSPLIT and G9_GL_TS_LM=1: the drafter stays on card %d\n", dev_);
    if (ts_) {
        dev_ = tgt_.peer.dev0;
        nh_ = NH / 2; nkv_ = NKV / 2; f_ = F / 2;
        v_loc_ = tgt_.peer.v_loc0; v_off_ = 0;
    } else {
        v_loc_ = n_vocab; v_off_ = 0;
    }
    init_rank(f, h);
    if (ts_) {
        PeerInit pi{&f, &spec_, &h, 1, tgt_.peer.dev1};
        peer_.reset(new DFlash2Drafter(pi, tgt_, tgt_.peer.st1, opt_));
        G9_CK(hipSetDevice(dev_));
    }
    if (const char * e = getenv("G9_DFL_PROF"); e && atoi(e) > 0) {
        prof_ = std::make_unique<Prof>();
        prof_->every = atoi(e) > 1 ? atoi(e) : 16;
    }
    G9_CK(hipHostMalloc((void **) &erow_h_, (size_t) E * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &lat_h_, (size_t) P * sizeof(LatticeRow), hipHostMallocDefault));
    fprintf(stderr, "dflash2: %s: %.2f GiB on card %d%s (Q4_K %.2f, conv / selector_hidden %.3f, selector tables %.3f), taps at target layers %d %d %d %d %d, mask %d; "
                    "Q4_K products %s%s\n",
            path.c_str(), weight_bytes() / 1073741824.0, dev_,
            ts_ ? (" + " + std::to_string((int) (peer_->weight_bytes() / 1048576)) + " MiB on card " + std::to_string(peer_->dev_) + " [tensor-split]").c_str() : "",
            q4_.n / 1073741824.0, sm_arena_.n / 1073741824.0, sel_.n / 1073741824.0, spec_.taps[0],
            spec_.taps[1], spec_.taps[2], spec_.taps[3], spec_.taps[4], spec_.mask_token,
            w4_ ? "on k_gl_w4 (one weight pass a draft, q/k/v and gate/up fused)"
                : pk_ ? "on the packed 16-column kernel (G9_DFL_W4=0; one weight pass a draft)" : "on mv_q8 in 8-column chunks (G9_DFL_W4=0 G9_DFL_PK=0 or not gfx900)",
            prof_ ? "; G9_DFL_PROF on" : "");
}

DFlash2Drafter::~DFlash2Drafter() {
    if (peer_) { peer_.reset(); (void) hipSetDevice(dev_); }
    if (ev_r1_) { (void) hipSetDevice(dev_); (void) hipEventDestroy(ev_r1_); }
    if (erow_h_) (void) hipHostFree(erow_h_);
    if (lat_h_) (void) hipHostFree(lat_h_);
    if (peer_h_) (void) hipHostFree(peer_h_);
}

size_t DFlash2Drafter::weight_bytes() const { return w_->bytes() + q4_.n + sm_arena_.n + sel_.n + cbase_.n; }

size_t DFlash2Drafter::scratch_bytes(int64_t n_vocab) {
    size_t b = (size_t) T * E * 4 * 3 + (size_t) T * (E / 32) * 36 + (size_t) T * (F / 32) * 36 + (size_t) T * NPROJ * 4;
    b += (size_t) T * (NH + 2 * NKV) * HD * 4 + (size_t) NSPL * NH * T * PW * 4 + (size_t) T * F * 4 * 2 + (size_t) E * 4;
    b += (size_t) ING * (TW / 32) * 36 + (size_t) ING * E * 4 * 2 + (size_t) NL * ING * NKV * HD * 4 * 2;
    b += (size_t) P * n_vocab * 4 + (size_t) P * NSEG * TOP * 16 + (size_t) P * sizeof(LatticeRow) + (size_t) T * RK * 4;
    b += (size_t) (E / TQ1_QK) * T * NPROJ * 4 + (size_t) ING * (ING / 16) * 2 * 4;   // k_smv partials (at most a slice a block), mmqk_pk items
    b += gl_w4_rec_bytes(TW, GLW4_NT);   // k_gl_w4's packed activations
    return b;
}

DFlash2Drafter::Split DFlash2Drafter::split_bytes(int64_t n_vocab, bool bf16) {
    Split r;
    const auto up = [](size_t b) { return (b + 255) / 256 * 256 + 256; };   // load_q4k's
    size_t file = 0;
    for (const Dfl2Expect & e : dflash2_expected()) {
        const int64_t K = e.ne[0], N = e.ne[1] < 0 ? n_vocab : e.ne[1];
        const size_t whole = (!bf16 && e.type == GGML_TYPE_BF16 ? (size_t) (K / TQ1_QK) * TQ1_BYTES : ggml_row_size(e.type, K)) * (size_t) (N * e.ne[2]);
        file += whole;
        if (e.role == Dfl2Role::MatQ4K) {
            const int cut = dfl_q4k_cut(e.name);
            const size_t half = up(v4_layout(e.type, cut == 2 ? K / 2 : K, cut == 1 ? N / 2 : N, 1).bytes);
            r.off0 += whole - std::min(whole, half);
            r.card1 += half;
        } else if (e.role == Dfl2Role::Small) {
            if (e.name == "selector_hidden.weight") continue;   // with the selector tables, card 0's
            if (bf16) { r.off0 += whole / 2; r.card1 += whole / 2 + 768; }
            else r.card1 += tq1r_code_bytes(K, N) + tq1r_scale_bytes(K, N) + 768;
        } else if (e.role != Dfl2Role::SelRows) r.card1 += whole;   // norms and conv bases: on both
    }
    // of scratch_bytes: what goes by the heads, the FFN width, fc/w4y K and the vocabulary is halved, the rest is on both
    const size_t half = ((size_t) T * (NH + 2 * NKV) * HD * 4 + (size_t) NSPL * NH * T * PW * 4 + (size_t) T * F * 4 * 2 + (size_t) T * (F / 32) * 36 +
                         (size_t) ING * (TW / 32) * 36 + (size_t) NL * ING * NKV * HD * 4 * 2 + (size_t) P * n_vocab * 4) / 2;
    r.off0 += half;
    r.card1 += scratch_bytes(n_vocab) - half;
    r.whole = file + scratch_bytes(n_vocab) + DFlash2Ctx::bytes();
    return r;
}

const DevMat & DFlash2Drafter::M(const std::string & n) const {
    auto it = qm_.find(n);
    if (it == qm_.end()) throw std::runtime_error("dflash2: no matrix " + n);
    return it->second;
}
const float * DFlash2Drafter::V(const std::string & n) const { return w_->vec(n); }

// out[nt][N] = W . the nt q8_1 rows. mv_q8 at nt > 8 would run this Q4_K at one or two columns a launch (its fast Q4_K
// kernel takes 2 .. 8 columns a call, the generic one spills from 3 on; ROW: 4 a launch): a weight pass every 1 - 4
// columns, 4 - 16 a draft. The packed kernel reads each superblock once for 16 columns.
void DFlash2Drafter::mvq(const std::string & n, const void * q8, int K, float * out, int nt) {
    const DevMat & W = M(n);
    if (nt < 1) return;
    if (w4_) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        gl_w4_mv(&w1, 1, q8, &out, &os, nt, st_, w4y_);
        return;
    }
    (void) pk_;
    for (int t0 = 0; t0 < nt; t0 += 8)   // 2 .. 8 columns a call: mv_q4kn
        mv_q8(W, 0, (const uint8_t *) q8 + (size_t) t0 * (K / 32) * 36, K / 32, out + (size_t) t0 * W.L.N, W.L.N, std::min(8, nt - t0), st_);
}

void DFlash2Drafter::mvq_n(const std::string * names, int nw, const void * q8, int K, float * const * out, int nt) {
    if (nt < 1) return;
    if (!w4_) {
        for (int j = 0; j < nw; ++j) mvq(names[j], q8, K, out[j], nt);
        return;
    }
    if (nw < 1 || nw > GLW4_JOBS) throw std::runtime_error("dflash2: mvq_n of 1 .. 4 matrices");
    const DevMat * W[GLW4_JOBS];
    int64_t os[GLW4_JOBS];
    for (int j = 0; j < nw; ++j) {
        W[j] = &M(names[j]);
        if (W[j]->L.K != K) throw std::runtime_error("dflash2: mvq_n: " + names[j] + " is not K " + std::to_string(K));
        os[j] = W[j]->L.N;
    }
    gl_w4_mv(W, nw, q8, out, os, nt, st_, w4y_);
}

bool DFlash2Drafter::sm_ksplit(const std::string & n) const {
    auto it = sm_.find(n);
    return it != sm_.end() && it->second.ksplit;
}

void DFlash2Drafter::smv(const std::string & n, const float * x, float * out, int nt) {
    const SmallDev & W = sm_.at(n);
    if (nt < 1 || nt > T || W.N % 32) throw std::runtime_error("dflash2: smv shape");
    if (W.type == GGML_TYPE_BF16 && W.N % 64 == 0 && W.K % 8 == 0) {
        int nbk = 0;
        const int ks = bf16_v4_ks(W.N, W.K, nbk);
        float * o = ks > 1 ? smvp_.as<float>() : out;
        const int64_t ps = (int64_t) T * W.N;
        k_bf16_v4<8><<<dim3((unsigned) (W.N / 64), (unsigned) ks), 512, 0, st_>>>((const uint32_t *) W.bf, x, o, (int) W.N, (int) W.K,
                                                                                   W.k_off, W.ldx, nt, nbk, W.N, ps);
        if (ks > 1) k_smv_sum<<<dim3((unsigned) ((W.N + 255) / 256), (unsigned) nt), 256, 0, st_>>>(smvp_.as<float>(), ks, (int) W.N, out, W.N);
        return;
    }
    const int nb = (int) (W.K / TQ1_QK);
    int nbk = nb;
    const int ks = smv_ks(W.N, nb, nbk);
    float * o = ks > 1 ? smvp_.as<float>() : out;
    const dim3 g((unsigned) (W.N / 32), (unsigned) ks);
    const int64_t ps = (int64_t) T * W.N;
    if (W.type == GGML_TYPE_TQ1_0) k_smv<true><<<g, 256, 0, st_>>>(W.codes, W.d, W.bf, nb, nbk, x, W.K, nt, o, W.N, ps);
    else k_smv<false><<<g, 256, 0, st_>>>(W.codes, W.d, W.bf, nb, nbk, x, W.K, nt, o, W.N, ps);
    if (ks > 1) k_smv_sum<<<dim3((unsigned) ((W.N + 255) / 256), (unsigned) nt), 256, 0, st_>>>(smvp_.as<float>(), ks, (int) W.N, out, W.N);
}

void DFlash2Drafter::trim(DFlash2Ctx & c, int n_keep) {
    if (n_keep < c.hi) c.hi = std::max(0, n_keep);
    if (c.lo > c.hi) c.lo = c.hi;
    if (n_keep < c.hi1) c.hi1 = std::max(0, n_keep);
    if (c.lo1 > c.hi1) c.lo1 = c.hi1;
}

static int plan_bounds(int & lo, int & hi, int & n, int & pos0) {
    if (pos0 < hi) { hi = std::max(0, pos0); if (lo > hi) lo = hi; }
    if (pos0 > hi) lo = hi = pos0;   // a gap: the context before it is not contiguous with what follows
    if (hi == lo) lo = hi = pos0;
    const int skip = std::max(0, n - CAP);  // the ring keeps CAP positions: earlier rows of a long chunk would be overwritten
    n -= skip; pos0 += skip;
    hi = pos0 + n;
    lo = std::max(lo, hi - CAP);
    return skip;
}

void DFlash2Drafter::alloc_ctx(DFlash2Ctx & c) {
    auto one = [](DFlash2Drafter & dr, DevBuf & ring, int & lo, int & hi) {
        const size_t rbytes = (size_t) NL * dr.nkv_ * 2 * CAP * HD * 2;
        if (ring.n >= rbytes) return;
        G9_CK(hipSetDevice(dr.dev_));
        ring.alloc(rbytes); lo = hi = 0;
    };
    if (ts_) one(*peer_, c.ring1, c.lo1, c.hi1);
    one(*this, c.ring, c.lo, c.hi);
    G9_CK(hipSetDevice(dev_));
}

void DFlash2Drafter::copy_ctx(DFlash2Ctx & dst, const DFlash2Ctx & src, int n_keep) {
    alloc_ctx(dst);
    G9_CK(hipSetDevice(dev_));
    if (src.ring.p && dst.ring.n)
        G9_CK(hipMemcpyWithStream(dst.ring.p, src.ring.p, dst.ring.n, hipMemcpyDeviceToDevice, st_));
    if (ts_ && src.ring1.p && dst.ring1.n) {
        G9_CK(hipSetDevice(peer_->dev_));
        G9_CK(hipMemcpyWithStream(dst.ring1.p, src.ring1.p, dst.ring1.n, hipMemcpyDeviceToDevice, peer_->st_));
        G9_CK(hipSetDevice(dev_));
    }
    dst.set_bounds(src.bounds());
    trim(dst, n_keep);
}

void DFlash2Drafter::ingest_rows(DevBuf & ring, const float * taps, int n, int pos0) {
    // fc + enc.output_norm, then each layer's K (k_norm + rope at the position) and V, into the ring
    float * fo = fo_.as<float>(), * fx = fx_.as<float>(), * fk = fk_.as<float>(), * fv = fv_.as<float>();
    const size_t kr = (size_t) ING * nkv_ * HD;
    if (prof_) { ++prof_->ingests; prof_->ing_rows += n; }
    pmark(-1);
    const int fc_k = ts_ ? TW / 2 : TW;
    const int fc_off = (ts_ && rank_ == 1) ? TW / 2 : 0;
    if (gemm_ && n >= 16 && !pk_ && !w4_ && !ts_) {   // the GEMM dequantises each matrix to fp16 a call: only without the packed kernels
        gemm_->run(M("fc.weight"), taps, TW, fo, E, n);
        k_norm<<<n, 256, 0, st_>>>(fo, V("enc.output_norm.weight"), spec_.eps, fx, (block_q8_1 *) fq_.p);
        pmark(Prof::FC);
        for (int l = 0; l < NL; ++l) {
            gemm_->run(M(B(l, "attn_k.weight")), fx, E, fk + l * kr, nkv_ * HD, n);
            gemm_->run(M(B(l, "attn_v.weight")), fx, E, fv + l * kr, nkv_ * HD, n);
        }
    } else {
        if (ts_)
            k_taps_q8<<<dim3((unsigned) ((fc_k + 255) / 256), (unsigned) n), 256, 0, st_>>>(taps, fc_off, fc_k, TW, (block_q8_1 *) fq_.p);
        else
            quantize_q8_1(taps, fq_.p, TW, n, st_);
        mvq("fc.weight", fq_.p, fc_k, fo, n);
        if (ts_) tgt_.peer.ts_sum(rank_, fo, (size_t) n * E, st_);
        k_norm<<<n, 256, 0, st_>>>(fo, V("enc.output_norm.weight"), spec_.eps, nullptr, (block_q8_1 *) fq_.p);
        pmark(Prof::FC);
        // every layer's K and V read the same rows: two layers a launch on k_gl_w4 (k0 v0 k1 v1 | k2 v2 k3 v3 | k4 v4)
        for (int l = 0; l < NL; l += 2) {
            const int nl = std::min(2, NL - l);
            std::string nm[4];
            float * out[4];
            for (int i = 0; i < nl; ++i) {
                nm[2 * i] = B(l + i, "attn_k.weight"); out[2 * i] = fk + (l + i) * kr;
                nm[2 * i + 1] = B(l + i, "attn_v.weight"); out[2 * i + 1] = fv + (l + i) * kr;
            }
            mvq_n(nm, 2 * nl, fq_.p, E, out, n);
        }
    }
    pmark(Prof::KV);
    KNorms kn{};
    for (int l = 0; l < NL; ++l) kn.w[l] = V(B(l, "attn_k_norm.weight"));
    k_store<<<dim3(NL * nkv_, n), 64, 0, st_>>>(fk, fv, kn, ring.as<__half>(), pos0, spec_.eps, spec_.rope_base, nkv_);
    pmark(Prof::ST);
}

int DFlash2Drafter::ingest_plan(DFlash2Ctx & c, int & n, int & pos0) {
    return plan_bounds(c.lo, c.hi, n, pos0);
}

void DFlash2Drafter::ingest_rank(int rank, DFlash2Ctx & c, const float * taps, int n, int pos0) {
    if (n <= 0) return;
    if (pos0 < 0) throw std::runtime_error("dflash2: ingest at a negative position");
    if (rank == 1) {
        if (!peer_) return;
        peer_->ingest_rank(0, c, taps, n, pos0);
        return;
    }
    G9_CK(hipSetDevice(dev_));
    DevBuf & ring = rank_ == 0 ? c.ring : c.ring1;
    int & lo = rank_ == 0 ? c.lo : c.lo1;
    int & hi = rank_ == 0 ? c.hi : c.hi1;
    const size_t rbytes = (size_t) NL * nkv_ * 2 * CAP * HD * 2;
    if (ring.n < rbytes) { ring.alloc(rbytes); lo = hi = 0; }
    const int skip = plan_bounds(lo, hi, n, pos0);
    taps += (size_t) skip * TW;
    for (int i = 0; i < n; i += ING) ingest_rows(ring, taps + (size_t) i * TW, std::min(ING, n - i), pos0 + i);
}

void DFlash2Drafter::ingest(DFlash2Ctx & c, const float * taps, int n, int pos0) {
    if (n <= 0) return;
    if (pos0 < 0) throw std::runtime_error("dflash2: ingest at a negative position");
    if (!ts_) {
        ingest_rank(0, c, taps, n, pos0);
        return;
    }
    const float * taps1 = nullptr;
    const size_t cap_rows = (size_t) std::max(ING, tgt_.peer.tap_max_rows);
    const uintptr_t b0 = tgt_.peer.tap_buffer_rank ? (uintptr_t) tgt_.peer.tap_buffer_rank(0) : 0, at = (uintptr_t) taps - b0;
    if (b0 && (uintptr_t) taps >= b0 && at < cap_rows * TW * 4 && at % ((uintptr_t) TW * 4) == 0) {
        taps1 = tgt_.peer.tap_buffer_rank(1) + at / 4;
    } else {
        const size_t bytes = (size_t) n * TW * 4;
        std::vector<uint8_t> hop(bytes);   // through host memory, as the candidates in draft_queue
        G9_CK(hipMemcpyWithStream(hop.data(), taps, bytes, hipMemcpyDeviceToHost, st_));
        G9_CK(hipSetDevice(peer_->dev_));
        if (peer_->tap_copy_.n < bytes) peer_->tap_copy_.alloc(bytes);
        G9_CK(hipMemcpyWithStream(peer_->tap_copy_.p, hop.data(), bytes, hipMemcpyHostToDevice, peer_->st_));
        taps1 = peer_->tap_copy_.as<float>();
        G9_CK(hipSetDevice(dev_));
    }
    tgt_.peer.ts_exec(
        [&] { ingest_rank(0, c, taps, n, pos0); },
        [&] { peer_->ingest_rank(0, c, taps1, n, pos0); }
    );
}

void DFlash2Drafter::draft_queue(DFlash2Ctx & c, int32_t id_last, int pos, int n_draft) {
    if (pending_) G9_CK(hipStreamSynchronize(st_));   // the pinned anchor row / lattice of an unfinished draft
    alloc_ctx(c);
    if (pos < c.hi) trim(c, pos);   // rows at or past the anchor's position are stale
    if (prof_) prof_->tq = std::chrono::steady_clock::now();
    const int nr = std::max(1, std::min(n_draft > 0 ? n_draft : opt_.n_max, P));
    static const bool compact_body = !getenv("G9_DFL_COMPACT") || atoi(getenv("G9_DFL_COMPACT")) != 0;
    const int tb = (compact_body && nr < P) ? (nr + 1) : T;
    const int a_lo = std::max(c.lo, pos - (WIN - 1));
    const int a_n = std::max(0, c.hi - a_lo);
    const int lo_eff = a_n == 0 ? pos : a_lo;
    const int total = a_n + tb;
    const int cks = std::max(16, ((total + NSPL - 1) / NSPL + 15) / 16 * 16);
    const int nsp = (total + cks - 1) / cks;

    tgt_.embed(id_last, erow_h_);
    const float * erow_ptr = erow_h_;

    auto run_body = [&](DFlash2Drafter & dr, DevBuf & ring) {
        G9_CK(hipSetDevice(dr.dev_));
        AttnA a{};
        a.ring = ring.as<__half>();
        a.pos = pos;
        a.lo = lo_eff;
        a.n = a_n;
        a.cks = cks;
        a.tb = tb;
        a.nh = dr.nh_;
        a.nkv = dr.nkv_;

        float * x = dr.x_.as<float>(), * xo = dr.x2_.as<float>(), * xn = dr.xn_.as<float>(), * dyn = dr.dyn_.as<float>(), * o = dr.fo_.as<float>();
        block_q8_1 * qa = (block_q8_1 *) dr.qa_.p, * qb = (block_q8_1 *) dr.qb_.p;
        dr.pmark(-1);
        G9_CK(hipMemcpyAsync(x, erow_ptr, (size_t) E * 4, hipMemcpyHostToDevice, dr.st_));
        k_fill_mask<<<dim3(EJ, tb - 1), 256, 0, dr.st_>>>(dr.mrow_.as<float>(), x);
        k_norm<<<tb, 256, 0, dr.st_>>>(x, dr.V(B(0, "attn_norm.weight")), dr.spec_.eps, xn, qa);
        dr.pmark(Prof::MISC);
        for (int l = 0; l < NL; ++l) {
            const float * ca = dr.cbase_.as<float>() + (size_t) l * 2 * 2 * KC * E, * cf = ca + 2 * KC * E;
            const std::string ac = B(l, "attn_conv_proj.weight");
            dr.smv(ac, xn, dyn, tb);
            if (dr.sm_ksplit(ac)) dr.tgt_.peer.ts_sum(dr.rank_, dyn, (size_t) tb * NPROJ, dr.st_);
            dr.pmark(Prof::SMV);
            k_conv0<<<dim3(tb, conv_pieces(tb, 13)), 256, 0, dr.st_>>>(xn, dyn, ca, qb);
            dr.pmark(Prof::MISC);
            {
                const std::string nm[3] = {B(l, "attn_q.weight"), B(l, "attn_k.weight"), B(l, "attn_v.weight")};
                float * const out[3] = {dr.q_.as<float>(), dr.k_.as<float>(), dr.v_.as<float>()};
                dr.mvq_n(nm, 3, qb, E, out, tb);
            }
            dr.pmark(Prof::MM);
            k_qk<<<dim3(dr.nh_ + dr.nkv_, tb), 64, 0, dr.st_>>>(dr.q_.as<float>(), dr.V(B(l, "attn_q_norm.weight")), dr.k_.as<float>(),
                                                                dr.V(B(l, "attn_k_norm.weight")), dr.spec_.eps, dr.spec_.rope_base, pos, dr.nh_, dr.nkv_);
            if (tb <= 8) k_attn<8><<<dim3(NSPL, dr.nh_ / 4), 256, 0, dr.st_>>>(dr.q_.as<float>(), dr.k_.as<float>(), dr.v_.as<float>(), l, a, dr.part_.as<float>());
            else         k_attn<16><<<dim3(NSPL, dr.nh_ / 2), 256, 0, dr.st_>>>(dr.q_.as<float>(), dr.k_.as<float>(), dr.v_.as<float>(), l, a, dr.part_.as<float>());
            k_merge<<<dim3(dr.nh_, tb), 128, 0, dr.st_>>>(dr.part_.as<float>(), qb, nsp, dr.nh_);
            dr.pmark(Prof::ATTN);
            dr.mvq(B(l, "attn_output.weight"), qb, dr.nh_ * HD, o, tb);
            if (dr.ts_) dr.tgt_.peer.ts_sum(dr.rank_, o, (size_t) tb * E, dr.st_);
            dr.pmark(Prof::MM);
            k_conv1<<<dim3(tb, conv_pieces(tb, 7)), 256, 0, dr.st_>>>(o, dyn, ca, x, xo, dr.V(B(l, "ffn_norm.weight")), dr.spec_.eps, xn, qa);
            std::swap(x, xo);
            dr.pmark(Prof::MISC);
            const std::string fc = B(l, "ffn_conv_proj.weight");
            dr.smv(fc, xn, dyn, tb);
            if (dr.sm_ksplit(fc)) dr.tgt_.peer.ts_sum(dr.rank_, dyn, (size_t) tb * NPROJ, dr.st_);
            dr.pmark(Prof::SMV);
            k_conv0<<<dim3(tb, conv_pieces(tb, 13)), 256, 0, dr.st_>>>(xn, dyn, cf, qb);
            dr.pmark(Prof::MISC);
            {
                const std::string nm[2] = {B(l, "ffn_gate.weight"), B(l, "ffn_up.weight")};
                float * const out[2] = {dr.g_.as<float>(), dr.u_.as<float>()};
                dr.mvq_n(nm, 2, qb, E, out, tb);
            }
            dr.pmark(Prof::MM);
            k_glu<<<dim3(dr.f_ / 256, tb), 256, 0, dr.st_>>>(dr.g_.as<float>(), dr.u_.as<float>(), qb, dr.f_);
            dr.pmark(Prof::MISC);
            dr.mvq(B(l, "ffn_down.weight"), qb, dr.f_, o, tb);
            if (dr.ts_) dr.tgt_.peer.ts_sum(dr.rank_, o, (size_t) tb * E, dr.st_);
            dr.pmark(Prof::MM);
            k_conv1<<<dim3(tb, conv_pieces(tb, 7)), 256, 0, dr.st_>>>(o, dyn, cf, x, xo, dr.V(l + 1 < NL ? B(l + 1, "attn_norm.weight") : "output_norm.weight"),
                                            dr.spec_.eps, xn, qa);
            std::swap(x, xo);
            dr.pmark(Prof::MISC);
        }
        // head over rows 1 .. nr: compact head runs only the requested nr positions (bit-identical to P when tb == T)
        const int64_t nv = dr.v_loc_;
        if (dr.rank_ == 0) {
            dr.smv("selector_hidden.weight", xn + E, dr.gate_.as<float>(), nr);
            dr.pmark(Prof::SELH);
        }
        if (dr.ts_) dr.tgt_.peer.lm_head_local(dr.rank_, xn + E, qa + E / 32, nr, dr.logits_.as<float>(), nv, dr.st_);
        else        dr.tgt_.lm_head(xn + E, qa + E / 32, nr, dr.logits_.as<float>(), nv, dr.st_);
        dr.pmark(Prof::LMH);
        float * pv = dr.cval_.as<float>() + (size_t) P * TOP;   // pass-1 scratch after the final candidates
        int * pid = dr.cand_.as<int>() + (size_t) P * TOP;
        k_topk1<<<dim3(NSEG, nr), 256, 0, dr.st_>>>(dr.logits_.as<float>(), nv, (int) nv, (int) dr.v_off_, dr.lscale_, dr.cap_pre_, pv, pid);
        k_topk2<<<nr, NSEG * TOP, 0, dr.st_>>>(pv, pid, dr.cand_.as<int>(), dr.cval_.as<float>());
        if (dr.rank_ == 1) {
            // through host memory: a copy between the cards faults when only one of them reaches the other's (a 16 GB BAR)
            G9_CK(hipMemcpyAsync(peer_h_, dr.cand_.p, (size_t) nr * TOP * 4, hipMemcpyDeviceToHost, dr.st_));
            G9_CK(hipMemcpyAsync(peer_h_ + P * TOP, dr.cval_.p, (size_t) nr * TOP * 4, hipMemcpyDeviceToHost, dr.st_));
            G9_CK(hipEventRecord(dr.ev_r1_, dr.st_));
        }
        dr.pmark(Prof::TOPK);
    };

    if (ts_) {
        tgt_.peer.ts_exec([&] { run_body(*this, c.ring); }, [&] { run_body(*peer_, c.ring1); });
        G9_CK(hipSetDevice(dev_));
        G9_CK(hipStreamWaitEvent(st_, peer_->ev_r1_, 0));
        G9_CK(hipMemcpyAsync(cand_peer_.p, peer_h_, (size_t) nr * TOP * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipMemcpyAsync(cval_peer_.p, peer_h_ + P * TOP, (size_t) nr * TOP * 4, hipMemcpyHostToDevice, st_));
        k_topk_merge<<<nr, 2 * TOP, 0, st_>>>(cand_.as<int>(), cval_.as<float>(), cand_peer_.as<int>(), cval_peer_.as<float>());
    } else {
        run_body(*this, c.ring);
    }
    k_lattice<<<nr, 256, 0, st_>>>(cand_.as<int>(), cval_.as<float>(), gate_.as<float>(), sel_.as<uint8_t>(), sel_.as<uint8_t>() + sel_.n / 2, sel_tq1_,
                                   id_last, cap_post_, lat_.as<LatticeRow>());
    pmark(Prof::LAT);
    G9_CK(hipMemcpyAsync(lat_h_, lat_.p, (size_t) nr * sizeof(LatticeRow), hipMemcpyDeviceToHost, st_));
    pmark(Prof::COPY);
    if (prof_) prof_->host_q += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_->tq).count();
    last_anchor_ = id_last;
    last_nr_ = nr;
    pending_ = 1;
}

int DFlash2Drafter::draft_finish(int32_t * out, float * conf, int n_max, float p_min) {
    if (!pending_) return 0;
    G9_CK(hipStreamSynchronize(st_));   // the only wait of a draft: its lattice (nr x 1088 bytes) is then on the host
    pending_ = 0;
    if (prof_) {
        prof_->wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_->tq).count();
        ++prof_->drafts;
        prof_->resolve();
        if (prof_->drafts >= prof_->every) prof_->print();
    }
    const int n = std::max(0, std::min({n_max < 0 ? opt_.n_max : n_max, last_nr_, P}));
    return walk(lat_h_, n, p_min < 0 ? opt_.p_min : p_min, out, conf);
}

} // namespace g9
