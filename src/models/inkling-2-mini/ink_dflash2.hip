// DFlash2 for Inkling (ink_dflash2.h). The graph follows llama.cpp's llama_model_dflash::graph_dflash2 (MIT); the tiled window attention
// follows quartz's dff_attn_split (MIT, third_party/quartz/LICENSE), here for both kv heads on one card.
#include "ink_dflash2.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "mv.h"

namespace g9 {
namespace {

struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36, "q8_1");
constexpr int T = InkDFlash2::T, E = InkDFlash2::E, F = InkDFlash2::F, HD = InkDFlash2::HD, NH = InkDFlash2::NH, NKV = InkDFlash2::NKV, WIN = InkDFlash2::WIN,
              GRP = InkDFlash2::GRP, NSPL = InkDFlash2::NSPL, NL = InkDFlash2::NL;
constexpr int PW = 2 + HD;                                   // attention partial: max, sum, HD values
constexpr size_t RING_PLANE = (size_t) WIN * HD;             // halves of one [2048][128] plane

__global__ void __launch_bounds__(64) k_idf_fill(const float * __restrict__ a, const float * __restrict__ m, float * __restrict__ x) {   // grid (E / 64, rows)
    const int i = blockIdx.x * 64 + threadIdx.x;
    x[(size_t) blockIdx.y * E + i] = blockIdx.y ? m[i] : a[i];
}

// element i (i % 32 = the thread's place in its half wave) of a row -> its q8_1 block (quantize_q8_1's numbers)
__device__ __forceinline__ void q8_lane(float v, block_q8_1 * y, int i) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = y + i / 32;
    b->qs[i % 32] = q;
    if (i % 32 == 0) b->ds = make_half2(d, d * sum);
}
__device__ __forceinline__ float wsum(float s) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    return s;
}

__global__ void __launch_bounds__(64) k_idf_tap(const float * __restrict__ x, float * __restrict__ out) {   // grid (E / 64, nt)
    const int i = blockIdx.x * 64 + threadIdx.x;
    out[(size_t) blockIdx.y * InkDFlash2::TW + i] = x[(size_t) blockIdx.y * E + i];
}

// rows: xn = rms(x) w, and its q8_1: grid (E / 256, rows), each block redoes its row's sum of squares and writes 256 columns
__global__ void __launch_bounds__(256) k_idf_norm(const float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                                  block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const float * xr = x + (size_t) blockIdx.y * E;
    const int i = blockIdx.x * 256 + threadIdx.x;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < E / 256; ++j) { const float v = xr[j * 256 + threadIdx.x]; s += v * v; }
    s = wsum(s);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    const float y = rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / E + eps) * xr[i] * w[i];
    if (xn) xn[(size_t) blockIdx.y * E + i] = y;
    q8_lane(y, q + (size_t) blockIdx.y * (E / 32), i);
}

// the 2-tap dynamic convolution: side 0 before, side 1 after a block. dyn [row][side][tap][group], cb [side][tap][E]
__device__ __forceinline__ float conv2(const float * x, const float * dyn, const float * cb, int row, int side, int i) {
    const float * d = dyn + (size_t) row * 4 * GRP + side * 2 * GRP, * b = cb + side * 2 * E;
    // tap 0: the row itself, tap 1: the row before
    float y = (d[i / 16] + b[i]) * x[(size_t) row * E + i];
    if (row % T) y += (d[GRP + i / 16] + b[E + i]) * x[(size_t) (row - 1) * E + i];
    return y;
}
// grid (E / 64, rows)
__global__ void __launch_bounds__(64) k_idf_conv0(const float * __restrict__ xn, const float * __restrict__ dyn, const float * __restrict__ cb,
                                                  block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    q8_lane(conv2(xn, dyn, cb, blockIdx.y, 0, i), q + (size_t) blockIdx.y * (E / 32), i);
}
// x += conv side 1 of o
__global__ void __launch_bounds__(64) k_idf_conv1(const float * __restrict__ o, const float * __restrict__ dyn, const float * __restrict__ cb, float * __restrict__ x) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    x[(size_t) blockIdx.y * E + i] += conv2(o, dyn, cb, blockIdx.y, 1, i);
}
// tap row of the final norm: rms(x) w, a block a row
__global__ void __launch_bounds__(64) k_idf_tapn(const float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ out) {
    const float * xr = x + (size_t) blockIdx.x * E;
    float v[E / 64], s = 0.0f;
#pragma unroll
    for (int j = 0; j < E / 64; ++j) { v[j] = xr[j * 64 + threadIdx.x]; s += v[j] * v[j]; }
    const float sc = rsqrtf(wsum(s) / E + eps);
#pragma unroll
    for (int j = 0; j < E / 64; ++j) out[(size_t) blockIdx.x * InkDFlash2::TW + j * 64 + threadIdx.x] = v[j] * sc * w[j * 64 + threadIdx.x];
}
__global__ void __launch_bounds__(256) k_idf_glu(const float * __restrict__ g, const float * __restrict__ u, block_q8_1 * __restrict__ q) {   // grid (F / 768, rows)
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = blockIdx.x * 768 + j * 256 + threadIdx.x;
        const size_t a = (size_t) blockIdx.y * F + i;
        const float z = g[a];
        q8_lane(z / (1.0f + expf(-z)) * u[a], q + (size_t) blockIdx.y * (F / 32), i);
    }
}

// rms norm x w, then the rotation at position pos (pairs r, r + 64) of one 128-wide head; 64 threads
__device__ __forceinline__ float2 norm_rope(const float * h, const float * w, float eps, float base, int pos) {
    const int r = threadIdx.x;
    const float a = h[r], b = h[r + 64], s = rsqrtf(wsum(a * a + b * b) / HD + eps);
    const float an = s * a * w[r], bn = s * b * w[r + 64];
    float sn, cs;
    sincosf((float) pos * powf(base, -2.0f * r / HD), &sn, &cs);
    return make_float2(an * cs - bn * sn, bn * cs + an * sn);
}
struct PosZ { int pos[InkDFlash2::ZMAX]; };
__global__ void __launch_bounds__(64) k_idf_qk(float * __restrict__ q, const float * __restrict__ qw, float * __restrict__ k, const float * __restrict__ kw,
                                              float eps, float base, PosZ p) {   // grid (NH + NKV, rows)
    const int hb = blockIdx.x, row = blockIdx.y;
    float * h = hb < NH ? q + ((size_t) row * NH + hb) * HD : k + ((size_t) row * NKV + hb - NH) * HD;
    const float2 v = norm_rope(h, hb < NH ? qw : kw, eps, base, p.pos[row / T] + row % T);
    h[threadIdx.x] = v.x; h[threadIdx.x + 64] = v.y;
}

// ring rows of n <= 8 fed rows: grid (NL * NKV, n)
struct FeedA { const float * kw[NL]; __half * ring[8]; int pos[8]; };
__global__ void __launch_bounds__(64) k_idf_store(const float * __restrict__ fk, const float * __restrict__ fv, FeedA a, float eps, float base) {
    const int l = blockIdx.x / NKV, kv = blockIdx.x % NKV, r = blockIdx.y, t = threadIdx.x;
    const size_t src = (((size_t) l * 8 + r) * NKV + kv) * HD;
    const float2 k = norm_rope(fk + src, a.kw[l], eps, base, a.pos[r]);
    __half * K = a.ring[r] + ((size_t) l * NKV + kv) * 2 * RING_PLANE + (size_t) (a.pos[r] % WIN) * HD, * V = K + RING_PLANE;
    K[t] = __float2half_rn(k.x); K[t + 64] = __float2half_rn(k.y);
    V[t] = __float2half_rn(fv[src + t]); V[t + 64] = __float2half_rn(fv[src + t + 64]);
}

struct AttnZ { const __half * ring[InkDFlash2::ZMAX]; int pos[InkDFlash2::ZMAX], lo[InkDFlash2::ZMAX], n[InkDFlash2::ZMAX], cks[InkDFlash2::ZMAX], nr; };
// window attention: grid (NSPL key ranges, 4 groups of 4 heads, Z). 256 threads = 32 queries (4 heads x 8 rows) x 8 lanes of
// 16 dims; keys 16 at a time through LDS; keys: the ring rows [lo, pos), then all the block's own rows
__global__ void __launch_bounds__(256) k_idf_attn(const float * __restrict__ q, const float * __restrict__ kb, const float * __restrict__ vb, int l,
                                                 AttnZ a, float * __restrict__ part) {
    __shared__ float4 ks[16][HD / 4], vs[16][HD / 4];
    const int z = blockIdx.z, sp = blockIdx.x, hg = blockIdx.y, kv = hg / (NH / NKV / 4);
    const int lo = a.lo[z], ns = a.n[z], total = ns + a.nr, cks = a.cks[z];
    const int th = threadIdx.x, qi = th >> 3, g = th & 7, r = qi & 7, h = hg * 4 + (qi >> 3);
    const __half * K = a.ring[z] + ((size_t) l * NKV + kv) * 2 * RING_PLANE, * Vr = K + RING_PLANE;
    const float4 * qr4 = (const float4 *) (q + (((size_t) z * T + r) * NH + h) * HD);
    constexpr float SC = 1.4426950408889634f / 11.313708498984761f;   // log2(e) / sqrt(128)
    float4 qr[4], acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float4 v = qr4[8 * j + g]; qr[j] = make_float4(v.x * SC, v.y * SC, v.z * SC, v.w * SC); acc[j] = make_float4(0, 0, 0, 0); }
    float m = -3e30f, sum = 0.0f;
    const int p_lo = sp * cks, p_hi = min(total, p_lo + cks), lt = th >> 4, lc = th & 15;
    for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
        const int p = p0 + lt;
        float k8[8] = {}, v8i[8] = {};
        if (p < p_hi) {
            if (p >= ns) {
                const size_t o = (((size_t) z * T + p - ns) * NKV + kv) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = kb[o + j]; v8i[j] = vb[o + j]; }
            } else {
                const size_t o = (size_t) ((lo + p) % WIN) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = __half2float(K[o + j]); v8i[j] = __half2float(Vr[o + j]); }
            }
        }
        __syncthreads();
        ks[lt][2 * lc] = make_float4(k8[0], k8[1], k8[2], k8[3]); ks[lt][2 * lc + 1] = make_float4(k8[4], k8[5], k8[6], k8[7]);
        vs[lt][2 * lc] = make_float4(v8i[0], v8i[1], v8i[2], v8i[3]); vs[lt][2 * lc + 1] = make_float4(v8i[4], v8i[5], v8i[6], v8i[7]);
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
            const bool ok = pk < p_hi && (pk >= ns || a.pos[z] + r - (lo + pk) < WIN);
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
    float * o = part + ((((size_t) z * NSPL + sp) * NH + h) * T + r) * PW;
    if (g == 0) { o[0] = m; o[1] = sum; }
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int b = 2 + (8 * j + g) * 4; o[b] = acc[j].x; o[b + 1] = acc[j].y; o[b + 2] = acc[j].z; o[b + 3] = acc[j].w; }
}
__global__ void __launch_bounds__(128) k_idf_merge(const float * __restrict__ part, block_q8_1 * __restrict__ q, AttnZ a) {   // grid (NH, rows)
    const int h = blockIdx.x, row = blockIdx.y, z = row / T, r = row % T, d = threadIdx.x;
    const int ns = (a.n[z] + a.nr + a.cks[z] - 1) / a.cks[z];
    const float * B = part + (((size_t) z * NSPL * NH + h) * T + r) * PW;
    constexpr size_t ST = (size_t) NH * T * PW;
    float m = -3e30f, l = 0.0f, o = 0.0f;
    for (int s = 0; s < ns; ++s) m = fmaxf(m, B[s * ST]);
    for (int s = 0; s < ns; ++s) {
        const float * p = B + s * ST;
        if (p[0] <= -1e30f) continue;
        const float e = exp2f(p[0] - m);
        l += p[1] * e; o += p[2 + d] * e;
    }
    q8_lane(o / l, q + (size_t) row * (NH * HD / 32), h * HD + d);
}

} // namespace

static std::string B(int l, const char * s) { return "blk." + std::to_string(l) + "." + s; }

InkDFlash2::InkDFlash2(const std::string & path, int n_vocab, hipStream_t st, const InkDFlash2 * share) : st_(st), nv_(n_vocab) {
    if (share) {
        w_.share(share->w_); sel_ = share->sel_; mask_ = share->mask_; eps_ = share->eps_; base_ = share->base_;
        std::copy(share->tap_, share->tap_ + NTAP, tap_);
    } else {
        GGUFFile f;
        f.open(path);
        auto need = [&](bool ok, const char * what) { if (!ok) throw std::runtime_error("dflash2: " + path + ": " + what); };
        need(f.arch() == "dflash" && f.find("selector_hidden.weight") && f.find(B(0, "attn_conv_proj.weight")), "not a DFlash2 drafter");
        need(f.get_int(".block_count") == NL && f.get_int(".embedding_length") == E && f.get_int(".feed_forward_length") == F &&
             f.get_int(".attention.head_count") == NH && f.get_int(".attention.head_count_kv") == NKV && f.get_int(".attention.key_length") == HD &&
             f.get_int(".block_size") == T && f.get_int(".conv_kernel_size") == 2 && f.get_int(".conv_group_size") == 16 &&
             f.get_int(".selector_rank") == RK && f.get_int(".selector_top_k") == TOP && f.get_int(".attention.sliding_window") == WIN &&
             f.get_int(".attention.causal", 0) == 0, "shapes other than the Inkling 2 Mini drafter's");
        const auto tl = f.get_int_arr(".target_layers");
        need((int) tl.size() == NTAP, "target layers");
        for (int i = 0; i < NTAP; ++i) tap_[i] = (int) tl[i];
        mask_ = (int) f.get_int("tokenizer.ggml.mask_token_id");
        eps_ = (float) f.get_f(".attention.layer_norm_rms_epsilon");
        base_ = (float) f.get_f(".rope.freq_base");
        cap_ = (float) f.get_f(".final_logit_softcapping", 30.0);
        const TensorInfo & pr = f.at("selector_predecessor.weight"), & su = f.at("selector_successor.weight");
        need(pr.type == GGML_TYPE_Q8_0 && su.type == GGML_TYPE_Q8_0 && pr.ne[0] == RK && pr.ne[1] >= n_vocab && su.ne[1] >= n_vocab,
             "selector tables (Q8_0, the target's vocabulary)");
        const size_t vb = ggml_row_size(GGML_TYPE_Q8_0, RK) * n_vocab;
        sel_ = std::make_shared<std::vector<uint8_t>>(2 * vb);
        memcpy(sel_->data(), f.data(pr), vb);
        memcpy(sel_->data() + vb, f.data(su), vb);
        for (const TensorInfo & t : f.tensors())
            need(t.type == GGML_TYPE_Q8_0 || t.type == GGML_TYPE_F32, "only the Q8_0 file is supported");
        w_.load(f, [](const TensorInfo & t) { return t.type == GGML_TYPE_Q8_0; },
                [](const TensorInfo & t) { return t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight" ||
                                                   t.name.find("conv_base") != std::string::npos; }, false);
        cb_ = std::make_shared<DevBuf>((size_t) NL * 2 * 4 * E * 4);   // conv bases: 3-d, not a Weights array
        for (int l = 0; l < NL; ++l)
            for (int k = 0; k < 2; ++k) {
                const TensorInfo & t = f.at(B(l, k ? "ffn_conv_base" : "attn_conv_base"));
                need(t.type == GGML_TYPE_F32 && t.nbytes == (size_t) 4 * E * 4, "conv base");
                G9_CK(hipMemcpy(cb_->as<float>() + ((size_t) l * 2 + k) * 4 * E, f.data(t), t.nbytes, hipMemcpyHostToDevice));
            }
        fprintf(stderr, "dflash2: %s: %.2f GB on the card, taps at visits %d %d %d %d\n", path.c_str(), w_.bytes() / 1e9, tap_[0], tap_[1], tap_[2], tap_[3]);
    }
    if (share) cb_ = share->cb_;
    const size_t R = (size_t) ZMAX * T;
    x_.alloc(R * E * 4); xn_.alloc(R * E * 4); qa_.alloc(R * (E / 32) * 36); qb_.alloc(R * (F / 32) * 36); dyn_.alloc(R * 4 * GRP * 4);
    q_.alloc(R * NH * HD * 4); k_.alloc(R * NKV * HD * 4); v_.alloc(R * NKV * HD * 4); junk_.alloc(R * NKV * HD * 4);
    part_.alloc((size_t) ZMAX * NSPL * NH * T * PW * 4); o_.alloc(R * E * 4); g_.alloc(R * F * 4); u_.alloc(R * F * 4);
    fq_.alloc((size_t) 8 * (TW / 32) * 36); fx_.alloc((size_t) 8 * E * 4);
    fk_.alloc((size_t) NL * 8 * NKV * HD * 4); fv_.alloc((size_t) NL * 8 * NKV * HD * 4);
    gate_.alloc(R * RK * 4);
    G9_CK(hipHostMalloc((void **) &gate_h_, R * RK * 4, hipHostMallocDefault));
}

InkDFlash2::~InkDFlash2() { if (gate_h_) (void) hipHostFree(gate_h_); }

void InkDFlash2::mvn(const std::string & n, const void * q, int K, float * out, int nt) {
    const DevMat & W = M(n);
    mv_q8(W, 0, q, K / 32, out, W.L.N, nt, st_);
}

void InkDFlash2::tap(const float * x, int nt, int k, float * taps, const float * w) {
    if (k < NTAP - 1) k_idf_tap<<<dim3(E / 64, nt), 64, 0, st_>>>(x, taps + (size_t) k * E);
    else k_idf_tapn<<<nt, 64, 0, st_>>>(x, w, eps_, taps + (size_t) k * E);
}

void InkDFlash2::feed_rows(InkDflState * const * s, const int * pos, const float * taps, int n) {
    if (n < 1 || n > 8) throw std::runtime_error("dflash2: feed_rows 1..8");
    FeedA a{};
    for (int l = 0; l < NL; ++l) a.kw[l] = V(B(l, "attn_k_norm.weight"));
    for (int i = 0; i < n; ++i) {
        InkDflState & S = *s[i];
        if (!S.ring.p) S.ring.alloc(ring_bytes());
        if (pos[i] < S.hi) { S.lo = std::max(S.lo, S.hi - WIN); S.hi = pos[i]; }   // rows past a rollback are gone
        if (pos[i] > S.hi || S.lo > S.hi) S.lo = pos[i];
        S.hi = pos[i] + 1;
        a.ring[i] = S.ring.as<__half>(); a.pos[i] = pos[i];
    }
    quantize_q8_1(taps, fq_.p, TW, n, st_);
    mvn("fc.weight", fq_.p, TW, o_.as<float>(), n);
    k_idf_norm<<<dim3(E / 256, n), 256, 0, st_>>>(o_.as<float>(), V("enc.output_norm.weight"), eps_, nullptr, (block_q8_1 *) fq_.p);
    const size_t kr = (size_t) 8 * NKV * HD;
    for (int j = 0; j < 2 * NL; j += 4) {   // K and V of the 5 layers: 10 small matrices, 4 a launch
        const DevMat * W[4]; const void * y[4]; float * o[4];
        for (int i = 0; i < 4; ++i) {
            const int m = j + i < 2 * NL ? j + i : 2 * NL - 1;
            W[i] = &M(B(m / 2, m & 1 ? "attn_v.weight" : "attn_k.weight"));
            y[i] = fq_.p; o[i] = j + i < 2 * NL ? (m & 1 ? fv_ : fk_).as<float>() + (m / 2) * kr : junk_.as<float>();
        }
        if (!mv_q8_quad(W, y, o, st_, nullptr, n)) for (int i = 0; i < 4; ++i) mv_q8(*W[i], 0, y[i], E / 32, o[i], W[i]->L.N, n, st_);
    }
    k_idf_store<<<dim3(NL * NKV, n), 64, 0, st_>>>(fk_.as<float>(), fv_.as<float>(), a, eps_, base_);
}

void InkDFlash2::feed(InkDflState & s, const float * taps, int n, int pos) {
    const int skip = std::max(0, n - WIN);   // only the last window stays in the ring
    if (skip) { s.clear(); taps += (size_t) skip * TW; n -= skip; pos += skip; }
    for (int i = 0; i < n; i += 8) {
        const int c = std::min(8, n - i);
        InkDflState * sp[8]; int p[8];
        for (int k = 0; k < c; ++k) { sp[k] = &s; p[k] = pos + i + k; }
        feed_rows(sp, p, taps + (size_t) i * TW, c);
    }
}

void InkDFlash2::body(InkDflState & S, int pos, const float * anchor, const float * mask, int nr) {
    if (nr < 2 || nr > T) throw std::runtime_error("dflash2: rows");
    if (S.hi != pos || !S.ring.p) throw std::runtime_error("dflash2: the ring does not end at the last token");
    const int R = nr;
    PosZ pz{}; AttnZ az{};
    float * x = x_.as<float>();
    pz.pos[0] = az.pos[0] = pos;
    az.ring[0] = S.ring.as<__half>();
    az.lo[0] = std::max({S.lo, S.hi - WIN, pos - (WIN - 1)});
    az.n[0] = pos - az.lo[0];
    az.cks[0] = std::max(16, ((az.n[0] + nr + NSPL - 1) / NSPL + 15) / 16 * 16);
    az.nr = nr;
    k_idf_fill<<<dim3(E / 64, R), 64, 0, st_>>>(anchor, mask, x);
    float * xn = xn_.as<float>(), * dyn = dyn_.as<float>();
    block_q8_1 * qa = (block_q8_1 *) qa_.p, * qb = (block_q8_1 *) qb_.p;
    k_idf_norm<<<dim3(E / 256, R), 256, 0, st_>>>(x, V(B(0, "attn_norm.weight")), eps_, xn, qa);
    for (int l = 0; l < NL; ++l) {
        const float * ca = cb_->as<float>() + (size_t) l * 2 * 4 * E, * cf = ca + 4 * E;
        mvn(B(l, "attn_conv_proj.weight"), qa, E, dyn, R);
        k_idf_conv0<<<dim3(E / 64, R), 64, 0, st_>>>(xn, dyn, ca, qb);
        mvn(B(l, "attn_q.weight"), qb, E, q_.as<float>(), R);
        mvn(B(l, "attn_k.weight"), qb, E, k_.as<float>(), R);
        mvn(B(l, "attn_v.weight"), qb, E, v_.as<float>(), R);
        k_idf_qk<<<dim3(NH + NKV, R), 64, 0, st_>>>(q_.as<float>(), V(B(l, "attn_q_norm.weight")), k_.as<float>(), V(B(l, "attn_k_norm.weight")), eps_, base_, pz);
        k_idf_attn<<<dim3(NSPL, NH / 4, 1), 256, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), l, az, part_.as<float>());
        k_idf_merge<<<dim3(NH, R), 128, 0, st_>>>(part_.as<float>(), qb, az);
        mvn(B(l, "attn_output.weight"), qb, NH * HD, o_.as<float>(), R);
        k_idf_conv1<<<dim3(E / 64, R), 64, 0, st_>>>(o_.as<float>(), dyn, ca, x);
        k_idf_norm<<<dim3(E / 256, R), 256, 0, st_>>>(x, V(B(l, "ffn_norm.weight")), eps_, xn, qa);
        mvn(B(l, "ffn_conv_proj.weight"), qa, E, dyn, R);
        k_idf_conv0<<<dim3(E / 64, R), 64, 0, st_>>>(xn, dyn, cf, qb);
        mvn(B(l, "ffn_gate.weight"), qb, E, g_.as<float>(), R);
        mvn(B(l, "ffn_up.weight"), qb, E, u_.as<float>(), R);
        k_idf_glu<<<dim3(F / 768, R), 256, 0, st_>>>(g_.as<float>(), u_.as<float>(), qb);
        mvn(B(l, "ffn_down.weight"), qb, F, o_.as<float>(), R);
        k_idf_conv1<<<dim3(E / 64, R), 64, 0, st_>>>(o_.as<float>(), dyn, cf, x);
        k_idf_norm<<<dim3(E / 256, R), 256, 0, st_>>>(x, V(l + 1 < NL ? B(l + 1, "attn_norm.weight") : "output_norm.weight"), eps_, xn, qa);
    }
    mvn("selector_hidden.weight", qa, E, gate_.as<float>(), R);
    G9_CK(hipMemcpyAsync(gate_h_, gate_.p, (size_t) R * RK * 4, hipMemcpyDeviceToHost, st_));
}

void InkDFlash2::walk(int32_t last, int n, const int32_t * ids, const float * vals, int32_t * out, float * conf) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, RK);
    const uint8_t * pr = sel_->data(), * su = pr + rb * nv_;
    const auto deq = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    float p[RK], s[RK];
    for (int r = 0; r < n; ++r) {
        const float * g = gate_h_ + (size_t) (r + 1) * RK;
        deq(pr + rb * last, p, RK);
        for (int i = 0; i < RK; ++i) p[i] *= g[i];
        float sc[TOP], mx = -INFINITY, tot = 0.0f; int b = 0;
        for (int c = 0; c < TOP; ++c) {
            deq(su + rb * ids[r * TOP + c], s, RK);
            float v = 0.0f;
            for (int i = 0; i < RK; ++i) v += p[i] * s[i];
            sc[c] = cap_ * tanhf((vals[r * TOP + c] + v) / cap_);   // the soft cap after the correction
            if (sc[c] > mx) { mx = sc[c]; b = c; }
        }
        for (int c = 0; c < TOP; ++c) tot += expf(sc[c] - mx);
        out[r] = last = ids[r * TOP + b];
        conf[r] = 1.0f / tot;
    }
}

} // namespace g9
