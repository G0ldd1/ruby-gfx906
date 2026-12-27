// DFlash2 (dflash2.h). The graph follows llama.cpp's llama_model_dflash::graph_dflash2 (MIT); the tiled window attention
// follows quartz's dff_attn_split (MIT, third_party/quartz/LICENSE), here for both kv heads on one card.
#include "dflash2.h"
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
constexpr int T = DFlash2::T, E = DFlash2::E, F = DFlash2::F, HD = DFlash2::HD, NH = DFlash2::NH, NKV = DFlash2::NKV, WIN = DFlash2::WIN,
              GRP = DFlash2::GRP, NSPL = DFlash2::NSPL, NL = DFlash2::NL;
constexpr int PW = 2 + HD;                                   // attention partial: max, sum, HD values
constexpr size_t RING_PLANE = (size_t) WIN * HD;             // halves of one [2048][128] plane

__global__ void __launch_bounds__(256) k_df_fill(const float * __restrict__ m, float * __restrict__ x) {   // grid (E / 256, rows): the MASK rows
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.y % T) x[(size_t) blockIdx.y * E + i] = m[i];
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
__device__ __forceinline__ float bsum256(float s, float * sh) {
    s = wsum(s);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

__global__ void __launch_bounds__(256) k_df_tap(const float * __restrict__ R, int hc, float * __restrict__ out) {   // grid (E / 256, nt)
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float * r = R + (size_t) blockIdx.y * hc * E;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += r[c * E + i];
    out[(size_t) blockIdx.y * DFlash2::TW + i] = s / hc;
}

// rows: xn = rms(x) w, and its q8_1. A block a row
__global__ void __launch_bounds__(256) k_df_norm(const float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                                 block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const float * xr = x + (size_t) blockIdx.x * E;
    float v[E / 256], s = 0.0f;
#pragma unroll
    for (int j = 0; j < E / 256; ++j) { v[j] = xr[j * 256 + threadIdx.x]; s += v[j] * v[j]; }
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        if (xn) xn[(size_t) blockIdx.x * E + i] = y;
        q8_lane(y, q + (size_t) blockIdx.x * (E / 32), i);
    }
}

// the 2-tap dynamic convolution: side 0 before, side 1 after a block. dyn [row][side][tap][group], cb [side][tap][E]
__device__ __forceinline__ float conv2(const float * x, const float * dyn, const float * cb, int row, int side, int i) {
    const float * d = dyn + (size_t) row * 4 * GRP + side * 2 * GRP, * b = cb + side * 2 * E;
    float y = (d[i / 16] + b[i]) * x[(size_t) row * E + i];
    if (row % T) y += (d[GRP + i / 16] + b[E + i]) * x[(size_t) (row - 1) * E + i];
    return y;
}
__global__ void __launch_bounds__(256) k_df_conv0(const float * __restrict__ xn, const float * __restrict__ dyn, const float * __restrict__ cb,
                                                  block_q8_1 * __restrict__ q) {   // a block a row
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        q8_lane(conv2(xn, dyn, cb, blockIdx.x, 0, i), q + (size_t) blockIdx.x * (E / 32), i);
    }
}
// x += conv side 1 of o; xn = rms(x) w, and its q8_1
__global__ void __launch_bounds__(256) k_df_conv1(const float * __restrict__ o, const float * __restrict__ dyn, const float * __restrict__ cb,
                                                  float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                                  block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const int row = blockIdx.x;
    float v[E / 256], s = 0.0f;
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        v[j] = x[(size_t) row * E + i] + conv2(o, dyn, cb, row, 1, i);
        x[(size_t) row * E + i] = v[j];
        s += v[j] * v[j];
    }
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < E / 256; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        xn[(size_t) row * E + i] = y;
        q8_lane(y, q + (size_t) row * (E / 32), i);
    }
}
__global__ void __launch_bounds__(256) k_df_glu(const float * __restrict__ g, const float * __restrict__ u, block_q8_1 * __restrict__ q) {   // grid (F / 1024, rows)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = blockIdx.x * 1024 + j * 256 + threadIdx.x;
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
struct PosZ { int pos[DFlash2::ZMAX]; };
__global__ void __launch_bounds__(64) k_df_qk(float * __restrict__ q, const float * __restrict__ qw, float * __restrict__ k, const float * __restrict__ kw,
                                              float eps, float base, PosZ p) {   // grid (NH + NKV, rows)
    const int hb = blockIdx.x, row = blockIdx.y;
    float * h = hb < NH ? q + ((size_t) row * NH + hb) * HD : k + ((size_t) row * NKV + hb - NH) * HD;
    const float2 v = norm_rope(h, hb < NH ? qw : kw, eps, base, p.pos[row / T] + row % T);
    h[threadIdx.x] = v.x; h[threadIdx.x + 64] = v.y;
}

// ring rows of n <= 8 fed rows: grid (NL * NKV, n)
struct FeedA { const float * kw[NL]; __half * ring[8]; int pos[8]; };
__global__ void __launch_bounds__(64) k_df_store(const float * __restrict__ fk, const float * __restrict__ fv, FeedA a, float eps, float base) {
    const int l = blockIdx.x / NKV, kv = blockIdx.x % NKV, r = blockIdx.y, t = threadIdx.x;
    const size_t src = (((size_t) l * 8 + r) * NKV + kv) * HD;
    const float2 k = norm_rope(fk + src, a.kw[l], eps, base, a.pos[r]);
    __half * K = a.ring[r] + ((size_t) l * NKV + kv) * 2 * RING_PLANE + (size_t) (a.pos[r] % WIN) * HD, * V = K + RING_PLANE;
    K[t] = __float2half_rn(k.x); K[t + 64] = __float2half_rn(k.y);
    V[t] = __float2half_rn(fv[src + t]); V[t + 64] = __float2half_rn(fv[src + t + 64]);
}

struct AttnZ { const __half * ring[DFlash2::ZMAX]; int pos[DFlash2::ZMAX], lo[DFlash2::ZMAX], n[DFlash2::ZMAX], cks[DFlash2::ZMAX]; };
// window attention: grid (NSPL key ranges, 4 groups of 4 heads, Z). 256 threads = 32 queries (4 heads x 8 rows) x 8 lanes of
// 16 dims; keys 16 at a time through LDS; keys: the ring rows [lo, pos), then the block's own rows (causal)
__global__ void __launch_bounds__(256) k_df_attn(const float * __restrict__ q, const float * __restrict__ kb, const float * __restrict__ vb, int l,
                                                 AttnZ a, float * __restrict__ part) {
    __shared__ float4 ks[16][HD / 4], vs[16][HD / 4];
    const int z = blockIdx.z, sp = blockIdx.x, hg = blockIdx.y, kv = hg / 2;
    const int lo = a.lo[z], ns = a.n[z], total = ns + T, cks = a.cks[z];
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
            const bool ok = pk < p_hi && (pk >= ns ? pk - ns <= r : a.pos[z] + r - (lo + pk) < WIN);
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
__global__ void __launch_bounds__(128) k_df_merge(const float * __restrict__ part, block_q8_1 * __restrict__ q, AttnZ a) {   // grid (NH, rows)
    const int h = blockIdx.x, row = blockIdx.y, z = row / T, r = row % T, d = threadIdx.x;
    const int ns = (a.n[z] + T + a.cks[z] - 1) / a.cks[z];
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

// ---- the Muse attention component kernels (Review 167 DRAFT-6). Nothing here shares code or buffer with the
// Qwen kernels above - those keep their own geometry untouched. Determinism is a requirement, not a nicety: each
// warp walks its keys in one fixed ascending order (history rows, then block rows) and the online-softmax
// reduction is fixed-order, so a given input gives a bit-identical output run to run.
__global__ void __launch_bounds__(32) k_dm_feed(float * __restrict__ ring, const float * __restrict__ kv, int row) {
    // grid (NL*NKV*2): one position's K/V rows into ring row (pos % WIN); one warp per ring row
    const int g = blockIdx.x, lane = threadIdx.x;                                    // g = (layer*NKV + kv)*2 + (V?1:0)
    const size_t dst = (size_t) g * DflashMuse::WIN * DflashMuse::HD + (size_t) row * DflashMuse::HD;
    reinterpret_cast<float4 *>(ring + dst)[lane] =
        reinterpret_cast<const float4 *>(kv + (size_t) g * DflashMuse::HD)[lane];     // HD / 4 = 32 lanes of float4
}

template <bool CompactRows = false>
__global__ void __launch_bounds__(32) k_dm_attn(const float * __restrict__ q, const float * __restrict__ kb,
                                                const float * __restrict__ vb, const float * __restrict__ ring,
                                                float * __restrict__ out, int lo, int hi, int pos, int layer,
                                                int block_rows = DflashMuse::T) {
    // grid (T*NH): one warp per (block row r, query head h); the KV head is the GQA group's
    const int r = blockIdx.x / DflashMuse::NH, h = blockIdx.x % DflashMuse::NH, lane = threadIdx.x;
    const int kv = h / (DflashMuse::NH / DflashMuse::NKV), qp = pos + r;              // this row's ABSOLUTE position
    const float4 q4 = reinterpret_cast<const float4 *>(q + ((size_t) r * DflashMuse::NH + h) * DflashMuse::HD)[lane];
    const float * K = ring + ((size_t) layer * DflashMuse::NKV + kv) * 2 * DflashMuse::WIN * DflashMuse::HD;
    const float * Vr = K + DflashMuse::WIN * DflashMuse::HD;
    float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int nh = hi - lo;
    // The window's two edges, computed WIDE: they are the only arithmetic in this kernel that could reach the top of the
    // int range, so keeping them 64-bit means the strict test cannot wrap whatever the caller passes (Review 168
    // DRAFT-8.3). The entries also bound pos by DflashMuse::MAX_POS, so qp itself stays well inside an int.
    const long long lo_e = (long long) qp - DflashMuse::WIN, hi_e = (long long) qp + DflashMuse::WIN;
    for (int i = 0; i < nh + (CompactRows ? block_rows : DflashMuse::T); ++i) {                                    // history rows first, then the block
        const bool hist = i < nh;
        const int kp = hist ? lo + i : pos + (i - nh);                                // the key's absolute position
        if (!(lo_e < kp && kp < hi_e)) continue;                                       // STRICT per-query window
        const float4 k4 = hist ? reinterpret_cast<const float4 *>(K + (size_t) (kp % DflashMuse::WIN) * DflashMuse::HD)[lane]
                               : reinterpret_cast<const float4 *>(kb + ((size_t) (i - nh) * DflashMuse::NKV + kv) * DflashMuse::HD)[lane];
        float s = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;              // no scale factor: the full pass applies its own
        // The butterfly and the broadcast run in an EXPLICIT 32-lane subgroup (Review 168 DRAFT-8.2). On a wave64 part
        // (gfx900 / gfx906) warpSize is 64, so the DEFAULT width of these intrinsics would span this block's 32 lanes
        // plus the wave's 32 inactive ones - a CUDA-shaped assumption, not a HIP guarantee. Width 32 pins the subgroup
        // to lanes 0..31, which is exactly this kernel's 32-thread block, on wave32 and wave64 alike.
        for (int b2 = 16; b2; b2 >>= 1) s += __shfl_xor(s, b2, 32);   // fixed-order butterfly
        s = __shfl(s, 0, 32);                                         // the score is warp-uniform
        const float4 v4 = hist ? reinterpret_cast<const float4 *>(Vr + (size_t) (kp % DflashMuse::WIN) * DflashMuse::HD)[lane]
                               : reinterpret_cast<const float4 *>(vb + ((size_t) (i - nh) * DflashMuse::NKV + kv) * DflashMuse::HD)[lane];
        const float mn = fmaxf(m, s), a = expf(m - mn), w = expf(s - mn);             // online softmax over visible keys only
        l = l * a + w; o0 = o0 * a + w * v4.x; o1 = o1 * a + w * v4.y; o2 = o2 * a + w * v4.z; o3 = o3 * a + w * v4.w;
        m = mn;
    }                                                                                 // >= T keys always visible (|r - i| <= 15 < WIN): l >= 1
    reinterpret_cast<float4 *>(out + ((size_t) r * DflashMuse::NH + h) * DflashMuse::HD)[lane] =
        make_float4(o0 / l, o1 / l, o2 / l, o3 / l);
}

// ---- the Muse entries' validation, in ONE place, used by every entry before any byte moves (Review 168 DRAFT-8.3) ----
// NOTE on names: the aliases at the top of this file are DFlash2's - the Qwen drafter's geometry, T 8, NH 16, NKV 2.
// The Muse component is T 16, NH 32, NKV 8, so every size in the muse_* entries below and in the k_dm_* kernels above
// is spelled DflashMuse::. A bare alias there silently sizes a buffer or a grid to the Qwen drafter instead.
constexpr int MAX_POS = DflashMuse::MAX_POS;

[[noreturn]] static void refuse(const std::string & why) { throw std::runtime_error("dflash-muse: " + why); }

// pos is an absolute position from the caller. Checked here, once, rather than at each site that uses it: k_dm_attn
// computes pos + (T - 1) and that + WIN in a signed int, so one bound covers all three additions.
static void dm_check_pos(const char * act, int pos) {
    if (pos < 0) refuse(std::string(act) + " position " + std::to_string(pos) + " is negative");
    if (pos > MAX_POS)
        refuse(std::string(act) + " position " + std::to_string(pos) + " is above " + std::to_string(MAX_POS) +
               ", the largest anchor whose block row and window edges stay inside a signed int");
}

// The slot-level rules both entries share: the claim must be ordered, inside the high-water mark, and not the residue
// of a failed device write. Each refusal says WHICH rule it hit, so a caller can tell them apart by the message.
static void dm_check_slot(const char * act, const MuseState & s) {
    if (!s.ring.p) refuse(std::string(act) + " on a slot whose ring is not allocated (call muse_reset)");
    if (s.poisoned)
        refuse("the slot is poisoned: a device write failed part way through it, so its ring bytes cannot be trusted - muse_reset before feeding or drafting again");
    // D9.1 (Review R10 review 3, F1): ring_busy is checked HERE, on the slot, and not only through the engine's
    // staging_busy_. The two are not interchangeable. staging_busy_ belongs to ONE engine, so it says nothing about
    // a slot that arrives from somewhere else: hand a busy slot to a second DflashMuse and that engine's flag is
    // clear, its staging check would pass, and it would write a ring a first engine's kernel may still be reading or
    // writing. ring_busy travels WITH the slot, so every engine that is handed it reaches the same refusal. The only
    // way past this is a muse_reset whose drain SUCCEEDED, which is what proves the access complete.
    if (s.ring_busy)
        refuse(std::string(act) + " refused: a device access to this slot's ring was never proven complete, so a kernel may still be reading or writing it - muse_reset drains the device and clears this only after that drain succeeds");
    if (s.lo > s.hi || s.hi > s.cap)
        refuse("the slot's state lo " + std::to_string(s.lo) + " hi " + std::to_string(s.hi) + " cap " + std::to_string(s.cap) +
               " is not consistent: lo <= hi <= cap is required");
}

// D9.1: hipGetLastError() CLEARS whatever the calling thread had pending, so an entry that launches first and
// checks afterwards collects an error from EARLIER work and reports it as its own launch failure - a wrong cause,
// and it can mask this entry's real one. Draining at the door is what makes the attribution correct: an error
// found here belongs to whatever ran before this call. Nothing has been issued yet, so this is a PROVEN pre-issue
// rejection - no ring byte, no counter and no staging buffer has changed, and a retry is legitimate.
static void dm_refuse_prior_error(const char * act, DflashMuse::FaultHook hook) {
    const hipError_t prior = hipGetLastError();
    // The seam stands in for a pending error. A real one cannot be provoked deterministically from a test: the
    // call that would raise it and the guard that observes it are separated by other HIP calls, and
    // hipGetLastError() CLEARS the state, so an induction proves the induction rather than the guard.
    const bool injected = hook != nullptr && hook("prior.error") != 0;
    if (prior == hipSuccess && !injected) return;
    const std::string cause = prior != hipSuccess
        ? std::string(hipGetErrorString(prior))
        : std::string("an error the test seam reported as pending from earlier work");
    refuse(std::string(act) + " refused before issuing anything: a device error was already pending from earlier work (" +
           cause + "). This entry launched nothing and changed no state, so the cause is the earlier work");
}

} // namespace

static std::string B(int l, const char * s) { return "blk." + std::to_string(l) + "." + s; }

DFlash2::DFlash2(const std::string & path, int n_vocab, hipStream_t st, const DFlash2 * share) : st_(st), nv_(n_vocab) {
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
             f.get_int(".attention.causal", 0) == 1, "shapes other than the Qwen4-35B-A3B drafter's");
        const auto tl = f.get_int_arr(".target_layers");
        need((int) tl.size() == NTAP, "target layers");
        for (int i = 0; i < NTAP; ++i) tap_[i] = (int) tl[i];
        mask_ = (int) f.get_int("tokenizer.ggml.mask_token_id");
        eps_ = (float) f.get_f(".attention.layer_norm_rms_epsilon");
        base_ = (float) f.get_f(".rope.freq_base");
        const TensorInfo & pr = f.at("selector_predecessor.weight"), & su = f.at("selector_successor.weight");
        need(pr.type == GGML_TYPE_Q8_0 && su.type == GGML_TYPE_Q8_0 && pr.ne[0] == RK && pr.ne[1] == n_vocab && su.ne[1] == n_vocab,
             "selector tables (Q8_0, the target's vocabulary)");
        sel_ = std::make_shared<std::vector<uint8_t>>(pr.nbytes + su.nbytes);
        memcpy(sel_->data(), f.data(pr), pr.nbytes);
        memcpy(sel_->data() + pr.nbytes, f.data(su), su.nbytes);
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
        fprintf(stderr, "dflash2: %s: %.2f GB on the card, taps at layers %d %d %d %d %d\n", path.c_str(), w_.bytes() / 1e9, tap_[0], tap_[1], tap_[2],
                tap_[3], tap_[4]);
    }
    if (share) cb_ = share->cb_;
    const size_t R = (size_t) ZMAX * T;
    x_.alloc(R * E * 4); xn_.alloc(R * E * 4); qa_.alloc(R * (E / 32) * 36); qb_.alloc(R * (F / 32) * 36); dyn_.alloc(R * 4 * GRP * 4);
    q_.alloc(R * NH * HD * 4); k_.alloc(R * NKV * HD * 4); v_.alloc(R * NKV * HD * 4); junk_.alloc(R * NKV * HD * 4);
    part_.alloc((size_t) ZMAX * NSPL * NH * T * PW * 4); o_.alloc(R * E * 4); g_.alloc(R * F * 4); u_.alloc(R * F * 4);
    fq_.alloc((size_t) 8 * (TW / 32) * 36); fx_.alloc((size_t) 8 * E * 4);
    fk_.alloc((size_t) NL * 8 * NKV * HD * 4); fv_.alloc((size_t) NL * 8 * NKV * HD * 4);
    gate_.alloc(R * RK * 4); mrow_.alloc((size_t) E * 4);
    G9_CK(hipHostMalloc((void **) &gate_h_, R * RK * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &erow_h_, (size_t) 4 * ZMAX * E * 4, hipHostMallocDefault));
}

DFlash2::~DFlash2() { if (gate_h_) (void) hipHostFree(gate_h_); if (erow_h_) (void) hipHostFree(erow_h_); }

void DFlash2::mvn(const std::string & n, const void * q, int K, float * out, int nt) {
    const DevMat & W = M(n);
    mv_q8(W, 0, q, K / 32, out, W.L.N, nt, st_);
}

void DFlash2::tap(const float * R, int hc, int nt, int k, float * taps) {
    k_df_tap<<<dim3(E / 256, nt), 256, 0, st_>>>(R, hc, taps + (size_t) k * E);
}

void DFlash2::feed_rows(DflState * const * s, const int * pos, const float * taps, int n) {
    if (n < 1 || n > 8) throw std::runtime_error("dflash2: feed_rows 1..8");
    FeedA a{};
    for (int l = 0; l < NL; ++l) a.kw[l] = V(B(l, "attn_k_norm.weight"));
    for (int i = 0; i < n; ++i) {
        DflState & S = *s[i];
        if (!S.ring.p) S.ring.alloc(ring_bytes());
        if (pos[i] < S.hi) { S.lo = std::max(S.lo, S.hi - WIN); S.hi = pos[i]; }   // rows past a rollback are gone
        if (pos[i] > S.hi || S.lo > S.hi) S.lo = pos[i];
        S.hi = pos[i] + 1;
        a.ring[i] = S.ring.as<__half>(); a.pos[i] = pos[i];
    }
    quantize_q8_1(taps, fq_.p, TW, n, st_);
    mvn("fc.weight", fq_.p, TW, o_.as<float>(), n);
    k_df_norm<<<n, 256, 0, st_>>>(o_.as<float>(), V("enc.output_norm.weight"), eps_, nullptr, (block_q8_1 *) fq_.p);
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
    k_df_store<<<dim3(NL * NKV, n), 64, 0, st_>>>(fk_.as<float>(), fv_.as<float>(), a, eps_, base_);
}

void DFlash2::feed(DflState & s, const float * taps, int n, int pos) {
    const int skip = std::max(0, n - WIN);   // only the last window stays in the ring
    if (skip) { s.clear(); taps += (size_t) skip * TW; n -= skip; pos += skip; }
    for (int i = 0; i < n; i += 8) {
        const int c = std::min(8, n - i);
        DflState * sp[8]; int p[8];
        for (int k = 0; k < c; ++k) { sp[k] = &s; p[k] = pos + i + k; }
        feed_rows(sp, p, taps + (size_t) i * TW, c);
    }
}

void DFlash2::body(DflState * const * s, const int * pos, const float * const * erow, const float * mask_row, int Z) {
    if (Z < 1 || Z > ZMAX) throw std::runtime_error("dflash2: blocks");
    const int R = Z * T;
    if (!mask_up_) { G9_CK(hipMemcpy(mrow_.p, mask_row, (size_t) E * 4, hipMemcpyHostToDevice)); mask_up_ = true; }
    PosZ pz{}; AttnZ az{};
    float * x = x_.as<float>();
    float * eh = erow_h_ + (size_t) (eri_++ & 3) * ZMAX * E;   // 4 uploads before a reuse: each draft ends in a host sync
    for (int z = 0; z < Z; ++z) {
        DflState & S = *s[z];
        if (S.hi != pos[z] || !S.ring.p) throw std::runtime_error("dflash2: the ring does not end at the last token");
        pz.pos[z] = az.pos[z] = pos[z];
        az.ring[z] = S.ring.as<__half>();
        az.lo[z] = std::max({S.lo, S.hi - WIN, pos[z] - (WIN - 1)});
        az.n[z] = pos[z] - az.lo[z];
        az.cks[z] = std::max(16, ((az.n[z] + T + NSPL - 1) / NSPL + 15) / 16 * 16);
        memcpy(eh + (size_t) z * E, erow[z], (size_t) E * 4);
        G9_CK(hipMemcpyAsync(x + (size_t) z * T * E, eh + (size_t) z * E, (size_t) E * 4, hipMemcpyHostToDevice, st_));
    }
    k_df_fill<<<dim3(E / 256, R), 256, 0, st_>>>(mrow_.as<float>(), x);
    float * xn = xn_.as<float>(), * dyn = dyn_.as<float>();
    block_q8_1 * qa = (block_q8_1 *) qa_.p, * qb = (block_q8_1 *) qb_.p;
    k_df_norm<<<R, 256, 0, st_>>>(x, V(B(0, "attn_norm.weight")), eps_, xn, qa);
    for (int l = 0; l < NL; ++l) {
        const float * ca = cb_->as<float>() + (size_t) l * 2 * 4 * E, * cf = ca + 4 * E;
        mvn(B(l, "attn_conv_proj.weight"), qa, E, dyn, R);
        k_df_conv0<<<R, 256, 0, st_>>>(xn, dyn, ca, qb);
        mvn(B(l, "attn_q.weight"), qb, E, q_.as<float>(), R);
        mvn(B(l, "attn_k.weight"), qb, E, k_.as<float>(), R);
        mvn(B(l, "attn_v.weight"), qb, E, v_.as<float>(), R);
        k_df_qk<<<dim3(NH + NKV, R), 64, 0, st_>>>(q_.as<float>(), V(B(l, "attn_q_norm.weight")), k_.as<float>(), V(B(l, "attn_k_norm.weight")), eps_, base_, pz);
        k_df_attn<<<dim3(NSPL, 4, Z), 256, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), l, az, part_.as<float>());
        k_df_merge<<<dim3(NH, R), 128, 0, st_>>>(part_.as<float>(), qb, az);
        mvn(B(l, "attn_output.weight"), qb, NH * HD, o_.as<float>(), R);
        k_df_conv1<<<R, 256, 0, st_>>>(o_.as<float>(), dyn, ca, x, V(B(l, "ffn_norm.weight")), eps_, xn, qa);
        mvn(B(l, "ffn_conv_proj.weight"), qa, E, dyn, R);
        k_df_conv0<<<R, 256, 0, st_>>>(xn, dyn, cf, qb);
        mvn(B(l, "ffn_gate.weight"), qb, E, g_.as<float>(), R);
        mvn(B(l, "ffn_up.weight"), qb, E, u_.as<float>(), R);
        k_df_glu<<<dim3(F / 1024, R), 256, 0, st_>>>(g_.as<float>(), u_.as<float>(), qb);
        mvn(B(l, "ffn_down.weight"), qb, F, o_.as<float>(), R);
        k_df_conv1<<<R, 256, 0, st_>>>(o_.as<float>(), dyn, cf, x, V(l + 1 < NL ? B(l + 1, "attn_norm.weight") : "output_norm.weight"), eps_, xn, qa);
    }
    mvn("selector_hidden.weight", qa, E, gate_.as<float>(), R);
    G9_CK(hipMemcpyAsync(gate_h_, gate_.p, (size_t) R * RK * 4, hipMemcpyDeviceToHost, st_));
}

void DFlash2::walk(int z, int32_t last, const int32_t * ids, const float * vals, int32_t * out, float * conf) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, RK);
    const uint8_t * pr = sel_->data(), * su = pr + rb * nv_;
    const auto deq = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    float p[RK], s[RK];
    for (int r = 0; r < P; ++r) {
        const float * g = gate_h_ + ((size_t) z * T + r + 1) * RK;
        deq(pr + rb * last, p, RK);
        for (int i = 0; i < RK; ++i) p[i] *= g[i];
        float sc[TOP], mx = -INFINITY, tot = 0.0f; int b = 0;
        for (int c = 0; c < TOP; ++c) {
            deq(su + rb * ids[r * TOP + c], s, RK);
            float v = 0.0f;
            for (int i = 0; i < RK; ++i) v += p[i] * s[i];
            sc[c] = vals[r * TOP + c] + v;
            if (sc[c] > mx) { mx = sc[c]; b = c; }
        }
        for (int c = 0; c < TOP; ++c) tot += expf(sc[c] - mx);
        out[r] = last = ids[r * TOP + b];
        conf[r] = 1.0f / tot;
    }
}

// ----------------------------------------------------------------------------------------- Muse drafter (Review 165 SEL-1)
//
// Facts read from the approved file itself (1,883,980,192 bytes, gguf v3, 81 tensors; the tensor table dump lives in
// the working tree as muse-tensor-inventory.txt): 36 Q4_K matrices (fc.weight plus 7 per layer: q, k, v, output,
// gate, up, down), 13 BF16 (selector_hidden, the two selector tables, and attn / ffn conv projections 6656 x 1664 =
// 2 convs x kernel 2 x 416 groups each), 32 F32 (norms: attn, ffn, q, k per layer, plus enc.output_norm - the fc's
// hidden norm - and output_norm, the block's final norm; and 10 conv bases, 6656 x 2 x 2). Metadata: block_size 16,
// embedding 6656, FFN 19968, NH 32, NKV 8, key_length 128, sliding_window 2048, causal 0, conv kernel 2 / group 16,
// selector rank 256 / top-k 16, rope 500000, eps 1e-5, target_layers [2, 14, 26, 38, 50] (order kept), mask token
// 201818. Every check below compares the file against this - a file that is merely Muse-shaped refuses, and so does
// any tensor this branch did not classify by name, type, extents and row bytes.
DflashMuse::DflashMuse(const std::string & path, int n_vocab) : nv_(n_vocab) {
    GGUFFile f;
    f.open(path);
    auto need = [&](bool ok_, const char * what) { if (!ok_) throw std::runtime_error("dflash-muse: " + path + ": " + what); };
    need(n_vocab == NVOC, "the approved drafter's vocabulary is not 202048");
    need(f.arch() == "dflash" && f.find("selector_hidden.weight") && f.find(B(0, "attn_conv_proj.weight")), "not a DFlash2 drafter");
    need(f.get_int(".block_size") == T && f.get_int(".embedding_length") == E && f.get_int(".feed_forward_length") == F &&
         f.get_int(".attention.head_count") == NH && f.get_int(".attention.head_count_kv") == NKV && f.get_int(".block_count") == NL &&
         f.get_int(".attention.key_length") == HD && f.get_int(".attention.sliding_window") == WIN &&
         f.get_int(".selector_rank") == RK && f.get_int(".selector_top_k") == TOP && f.get_int(".conv_kernel_size") == 2 &&
         f.get_int(".conv_group_size") == GRP, "shapes other than the Muse Glimmer drafter's (T 16, E 6656, F 19968, NH 32, NKV 8, rank 256, top-16, window 2048)");
    need(f.get_int(".attention.causal", -1) == 0, "a Muse drafter's block rows see each other (.attention.causal is 0)");
    // Review 165 SEL-1.2: the metadata the loader commits to is verified against the approved file, not assumed -
    // the five taps IN ORDER, the mask id, eps, the rope base; the selector table dimensions are the two chk
    // lines below (rank x vocabulary, pinned by nv_ == NVOC at the door) and the 81-tensor count its own set test.
    const auto tl = f.get_int_arr(".target_layers");
    need(tl.size() == NTAP && (int) tl[0] == 2 && (int) tl[1] == 14 && (int) tl[2] == 26 && (int) tl[3] == 38 &&
         (int) tl[4] == 50, "the five target layers, in the approved order 2 14 26 38 50");
    for (int i = 0; i < NTAP; ++i) tap_[i] = (int) tl[i];   // the verified values themselves, so the run's own line reports what the file carries
    mask_ = (int) f.get_int("tokenizer.ggml.mask_token_id");
    need(mask_ == 201818, "the approved file's mask token id is not 201818");
    eps_ = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    base_ = (float) f.get_f(".rope.freq_base");
    need(eps_ == 1e-5f, "the approved file's RMS epsilon is not 1e-5");
    need(base_ == 500000.0f, "the approved file's rope frequency base is not 500000");
    // Every tensor classified exactly: name, type, both extents and the byte total against ggml_row_size of the
    // loaded type (so a Q4_K row count that is not a whole number of 256-row superblocks cannot slip past).
    std::vector<std::string> seen;
    auto chk = [&](const std::string & n, ggml_type ty, int64_t e0, int64_t rows) {
        const TensorInfo & t = f.at(n);
        if (!(t.type == ty && t.ne[0] == e0 && t.ne[1] == rows && t.nbytes == ggml_row_size(ty, e0) * (size_t) rows))
            throw std::runtime_error("dflash-muse: " + path + ": " + n + ": the file says type " + std::to_string((int) t.type) +
                                     " ne [" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + "] nbytes " + std::to_string(t.nbytes) +
                                     "; this branch requires type " + std::to_string((int) ty) +
                                     " ne [" + std::to_string(e0) + ", " + std::to_string(rows) + "] nbytes " + std::to_string(ggml_row_size(ty, e0) * (size_t) rows));
        seen.push_back(n);
    };
    auto chk3 = [&](const char * n, int64_t e0) {                    // a conv base: F32 e0 x 2 x 2 (both convolutions, kernel 2)
        const TensorInfo & t = f.at(n);
        need(t.type == GGML_TYPE_F32 && t.n_dims == 3 && t.ne[0] == e0 && t.ne[1] == 2 && t.ne[2] == 2 && t.nbytes == (size_t) e0 * 2 * 2 * 4, n);
        seen.push_back(n);
    };
    chk("fc.weight", GGML_TYPE_Q4_K, (int64_t) NTAP * E, E);     // stored transposed vs the attn/ffn matrices: the approved file's own table says 33280 x 6656
    chk("enc.output_norm.weight", GGML_TYPE_F32, E, 1);
    chk("output_norm.weight", GGML_TYPE_F32, E, 1);
    chk("selector_hidden.weight", GGML_TYPE_BF16, E, RK);
    chk("selector_predecessor.weight", GGML_TYPE_BF16, RK, nv_);     // BOTH selector tables: rank 256 rows over the pinned 202048-word vocabulary
    chk("selector_successor.weight", GGML_TYPE_BF16, RK, nv_);
    for (int l = 0; l < NL; ++l) {
        chk(B(l, "attn_q.weight"), GGML_TYPE_Q4_K, E, (int64_t) NH * HD);
        chk(B(l, "attn_k.weight"), GGML_TYPE_Q4_K, E, (int64_t) NKV * HD);
        chk(B(l, "attn_v.weight"), GGML_TYPE_Q4_K, E, (int64_t) NKV * HD);
        chk(B(l, "attn_output.weight"), GGML_TYPE_Q4_K, (int64_t) NH * HD, E);
        chk(B(l, "attn_norm.weight"), GGML_TYPE_F32, E, 1);
        chk(B(l, "attn_q_norm.weight"), GGML_TYPE_F32, HD, 1);
        chk(B(l, "attn_k_norm.weight"), GGML_TYPE_F32, HD, 1);
        chk(B(l, "attn_conv_proj.weight"), GGML_TYPE_BF16, E, 4 * E / GRP);
        chk3(B(l, "attn_conv_base").c_str(), E);
        chk(B(l, "ffn_conv_proj.weight"), GGML_TYPE_BF16, E, 4 * E / GRP);
        chk3(B(l, "ffn_conv_base").c_str(), E);
        chk(B(l, "ffn_norm.weight"), GGML_TYPE_F32, E, 1);
        chk(B(l, "ffn_gate.weight"), GGML_TYPE_Q4_K, E, F);
        chk(B(l, "ffn_up.weight"), GGML_TYPE_Q4_K, E, F);
        chk(B(l, "ffn_down.weight"), GGML_TYPE_Q4_K, F, E);     // stored as 19968 x 6656: the down matrix is transposed vs gate/up
    }
    for (const TensorInfo & t : f.tensors()) {
        bool known = false;
        for (const std::string & s : seen) if (s == t.name) { known = true; break; }
        need(known, "a tensor this branch does not classify");
    }
    need(seen.size() == f.tensors().size() && seen.size() == 81, "all 81 tensors classified exactly once");
    const TensorInfo & pr = f.at("selector_predecessor.weight"), & su = f.at("selector_successor.weight");
    sel_ = std::make_shared<std::vector<uint8_t>>(pr.nbytes + su.nbytes);
    memcpy(sel_->data(), f.data(pr), pr.nbytes);
    memcpy(sel_->data() + pr.nbytes, f.data(su), su.nbytes);
    // The pass over the card: the engine's own loader, the same v4 staging the target model's Q4_K / BF16 matrices
    // take. Norms go to fp32 vectors (n_dims <= 2, not matrices); conv bases are 3-d and ride cb_, as Qwen's do.
    w_.load(f, [](const TensorInfo & t) { return t.type == GGML_TYPE_Q4_K || t.type == GGML_TYPE_BF16; },
            [](const TensorInfo & t) { return t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight" ||
                                               t.name.find("conv_base") != std::string::npos; }, false);
    cb_ = std::make_shared<DevBuf>((size_t) NL * 2 * 4 * E * 4);
    for (int l = 0; l < NL; ++l)
        for (int k = 0; k < 2; ++k) {
            const TensorInfo & t = f.at(B(l, k ? "ffn_conv_base" : "attn_conv_base"));
            G9_CK(hipMemcpy(cb_->as<float>() + ((size_t) l * 2 + k) * 4 * E, f.data(t), t.nbytes, hipMemcpyHostToDevice));
        }
    fprintf(stderr, "dflash-muse: %s: %.2f GB on the card (Q4_K and BF16 matrices through the v4 loader), both selector tables (%.0f MB, BF16) staged host-side for the walk, mask token %d, taps at layers %d %d %d %d %d\n",
            path.c_str(), w_.bytes() / 1e9, (double) (pr.nbytes + su.nbytes) / 1e6, mask_, tap_[0], tap_[1], tap_[2], tap_[3], tap_[4]);
}

void DflashMuse::walk(int32_t last, const float * g, const int32_t * ids, const float * vals, int32_t * out, float * conf) const {
    // The same term structure as DFlash2::walk - predecessor row scaled by the gate row, dotted against each
    // successor candidate, softmax around the argmax - over BF16 rows through ggml's own trait conversion (no vendor
    // type; a bf16 is an f32's high half, and ggml's to_float says so). The reference's selector loop
    // (dflash2_ref.py draft()) computes sc = unary + B[cand] @ (A[pred] * hp) with the same A, B rows; the pinned
    // g9-dflash2-selparity case file carries both sides of that identity.
    //
    // Review 165 SEL-1.1: nothing indexes a table through an unvalidated id. The anchor, every candidate at every
    // step and the finite gate rows / unary logits are checked BEFORE the row is read (this entry is callable from
    // outside the tool, so the guards live here, not only in the case-file reader).
    const size_t rb = ggml_row_size(GGML_TYPE_BF16, RK);
    const uint8_t * pr = sel_->data(), * su = pr + rb * nv_;
    const auto deq = ggml_get_type_traits(GGML_TYPE_BF16)->to_float;
    float p[RK], s[RK];
    if (!(last >= 0 && last < nv_)) throw std::runtime_error("dflash-muse: walk: the anchor id is not a vocabulary id");
    for (int r = 0; r < P; ++r) {
        const float * gr = g + (size_t) r * RK;
        for (int i = 0; i < RK; ++i)
            if (!std::isfinite(gr[i])) throw std::runtime_error("dflash-muse: walk: a gate row is not finite");
        for (int c = 0; c < TOP; ++c) {
            const int32_t cid = ids[r * TOP + c];
            if (!(cid >= 0 && cid < nv_)) throw std::runtime_error("dflash-muse: walk: a candidate id is not a vocabulary id");
            if (!std::isfinite(vals[r * TOP + c])) throw std::runtime_error("dflash-muse: walk: a unary logit is not finite");
        }
        deq(pr + rb * last, p, RK);
        for (int i = 0; i < RK; ++i) p[i] *= gr[i];
        float sc[TOP], mx = -INFINITY, tot = 0.0f; int b = 0;
        for (int c = 0; c < TOP; ++c) {
            deq(su + rb * ids[r * TOP + c], s, RK);
            float v = 0.0f;
            for (int i = 0; i < RK; ++i) v += p[i] * s[i];
            sc[c] = vals[r * TOP + c] + v;
            if (sc[c] > mx) { mx = sc[c]; b = c; }
        }
        for (int c = 0; c < TOP; ++c) tot += expf(sc[c] - mx);
        out[r] = last = ids[r * TOP + b];
        conf[r] = 1.0f / tot;
    }
}

// ---- DflashMuse attention entries (Review 167 DRAFT-6, corrected under Review 168 DRAFT-8.3, then D9.1): validate
// FIRST, then stage, launch, complete, publish. The two halves of that sentence carry different promises, and D9.1
// exists because the code used to state them the same way.
//   BEFORE the issue point - argument checks, the slot and staging rules, the staging copies - a rejection throws
//   with nothing issued, so lo / hi / cap and every ring byte are exactly what the caller left and the output buffer
//   really is untouched. Those claims are PROVEN and a retry after one is legitimate.
//   AT OR AFTER the issue point - the launch, its status, the completion barrier and the read-back - an error cannot
//   say whether the work landed. The counters are a count of rows, not a per-row validity mask, so they cannot
//   express "half-written". Such a failure quarantines and never claims the state is untouched.
// A DEVICE failure that may have landed part way also poisons the slot, because there the ring itself is at risk;
// muse_reset is the only way back, and it must drain first. Sizes here are DflashMuse:: on purpose: the file-scope
// aliases are DFlash2's (Qwen) geometry and would size these buffers and grids to the wrong component.
// D9.1: the staging buffers are members of this object, so EVERY MuseState slot shares them. A launch whose
// completion was never proven leaves them held by work that may still be running, and a second slot staging into
// the same bytes would corrupt it. The FIRST reason is kept: a later refusal must not displace the cause that
// explains the quarantine.
void DflashMuse::dm_quarantine_staging(const char * why) const {
    // Ownership is recorded FIRST. This runs after a kernel has been issued, so nothing that can throw may run
    // before the flag is set: a bad_alloc escaping here would leave a launched kernel with no quarantine, which
    // is the exact state this mechanism exists to prevent. A bool store cannot throw, and the cause is a pointer
    // to a string literal, so neither line can allocate. The first cause wins.
    staging_busy_ = true;
    if (!staging_busy_why_) staging_busy_why_ = why;
}

void DflashMuse::dm_check_staging(const char * act) const {
    if (staging_busy_)
        refuse(std::string(act) + " refused: the shared staging buffers are still held by a launch whose completion was never proven (" +
               (staging_busy_why_ ? staging_busy_why_ : "an unrecorded cause") +
               "). muse_reset drains the device and clears this only after that drain succeeds");
}

DflashMuse::~DflashMuse() {
    // D9.1 fail-closed retention. If a launch's completion was never proven, a kernel may still be reading
    // mq_ / mkb_ / mvb_ / mkv_ or writing mout_. Freeing them would be a use-after-free, so each pointer is
    // DETACHED without hipFree: ~DevBuf then sees a null pointer and releases nothing, the device memory stays
    // allocated for the life of the process, and the condition is reported. This never throws and never leaves a
    // dangling pointer. Leaking is the safe direction; freeing bytes a live kernel touches is not.
    if (staging_busy_) {
        std::fprintf(stderr,
                     "dflash-muse: the engine was destroyed while a launch was unproven (%s); the shared staging "
                     "buffers are RETAINED, not freed\n",
                     staging_busy_why_ ? staging_busy_why_ : "an unrecorded cause");
        mq_.p = nullptr;   mq_.n = 0;
        mkb_.p = nullptr;  mkb_.n = 0;
        mvb_.p = nullptr;  mvb_.n = 0;
        mkv_.p = nullptr;  mkv_.n = 0;
        mout_.p = nullptr; mout_.n = 0;
    }
}

void DflashMuse::muse_reset(MuseState & s) const {
    // A reset is the only way out of a quarantine, so it must not open a claim over bytes a pending write may
    // still land in. The staging buffers are shared by every slot, so the question is not only "is this slot
    // poisoned" but "may ANY write still be in flight". A successful device synchronize is the proof; a failed one
    // proves nothing, so the slot stays unavailable and nothing is reused rather than guessing.
    if (s.poisoned || s.ring_busy || staging_busy_) {
        if (dm_fault("reset.drain") || hipDeviceSynchronize() != hipSuccess)
            // refuse() throws, so nothing below runs: the quarantine stays set, the slot stays poisoned, and no
            // buffer is freed or handed back. A failed drain proves nothing, so it may not clear anything.
            refuse(std::string("muse_reset cannot clear the quarantine: the device did not drain, so a write may still be in flight (") +
                   (staging_busy_why_ ? staging_busy_why_ : "an unrecorded cause") +
                   "). The slot stays unavailable and the shared staging buffers are not reused");
        staging_busy_ = false;                                       // only a drain that SUCCEEDED may clear it
        staging_busy_why_ = nullptr;
        s.ring_busy = false;                                         // the drain proved this slot's access complete
    }
    if (!s.ring.p) s.ring.alloc(ring_bytes());
    s.lo = s.hi = s.cap = 0;                                      // prior bytes become unreachable, not trusted: reads span [lo, hi) only
    s.poisoned = false;                                           // a reset is the only way out of a poisoned slot: it opens a claim over rows this slot writes again
}

void DflashMuse::muse_feed(MuseState & s, int pos, const float * kv) {
    if (!kv) refuse("muse_feed got no K/V rows");
    dm_refuse_prior_error("muse_feed", fault_hook_);
    dm_check_slot("muse_feed", s);
    dm_check_pos("muse_feed", pos);
    dm_check_staging("muse_feed");
    int lo;                                                       // the state's new lo, computed before ANYTHING moves
    if (pos == s.hi) {
        const int ncap = pos + 1;                                 // in range: dm_check_pos bounds pos by MAX_POS
        lo = std::max(s.lo, ncap > DflashMuse::WIN ? ncap - DflashMuse::WIN : 0);   // append: lo rides the band floor, never backwards
    } else if (pos < s.hi) {
        const int floor_ = s.cap > DflashMuse::WIN ? s.cap - DflashMuse::WIN : 0;
        const int oldest = pos > DflashMuse::WIN - 1 ? pos - (DflashMuse::WIN - 1) : 0;   // one row of conservatism below what an anchor at pos + 1 queries
        if (oldest < floor_)
            refuse("a rewind to position " + std::to_string(pos) + " would query ring rows below " + std::to_string(floor_) +
                   ", which the feed through position " + std::to_string(s.cap - 1) + " overwrote; a rewind cannot restore those bytes - re-feed the gap");
        lo = std::max({s.lo, floor_, s.hi - DflashMuse::WIN});    // rows past the rollback are gone; overwritten rows never count as keys
    } else
        refuse("muse_feed jumps from " + std::to_string(s.hi) + " to " + std::to_string(pos) + ", leaving position " + std::to_string(s.hi) +
               ".." + std::to_string(pos - 1) + " unfed (a Muse history must be contiguous) - re-feed from " + std::to_string(s.hi));
    if (!mkv_.p) mkv_.alloc((size_t) DflashMuse::NL * DflashMuse::NKV * 2 * DflashMuse::HD * 4);
    // Staging lands in this class's own buffer, so a failure here has NOT touched the ring: the slot stays usable.
    // The hook is consulted first and short-circuits the copy, so an injected failure leaves mkv_ unwritten exactly
    // as a real copy failure would. With a NULL hook this line is production, byte for byte.
    if (dm_fault("feed.staging") ||
        hipMemcpy(mkv_.p, kv, (size_t) DflashMuse::NL * DflashMuse::NKV * 2 * DflashMuse::HD * 4, hipMemcpyHostToDevice) != hipSuccess)
        refuse("muse_feed staging failed: the ring was not written and the slot's state is unchanged");
    // The claim is opened BEFORE the write is issued, not after. Nothing may run between the issue and the record,
    // so there is no window in which a kernel is in flight and nothing records it. Fail-closed by construction
    // rather than by care: dm_quarantine_staging stores a bool and a literal pointer, so it cannot throw.
    // ring_busy says the same thing at the SLOT level, which is what makes ~MuseState able to decide safely.
    s.ring_busy = true;
    dm_quarantine_staging("muse_feed has a ring write in flight whose completion is not yet proven");
    k_dm_feed<<<DflashMuse::NL * DflashMuse::NKV * 2, 32>>>((float *) s.ring.p, (const float *) mkv_.p, pos % DflashMuse::WIN);
    // The write is ISSUED from here, so every failure below is at or after the issue point: it cannot say whether
    // the row landed, and it must not claim the ring is untouched. mkv_ is held too - it is a member of this
    // object, shared by every slot, and the kernel may still be reading it.
    if (dm_fault("feed.launch") || hipGetLastError() != hipSuccess) {
        s.poisoned = true;
        refuse("muse_feed kernel launch reported an error AFTER the write was issued: the ring row may be partial and mkv_ may still be in use, so the slot is poisoned and the staging buffers are held (muse_reset to recover)");
    }
    // Publish only a COMPLETED write. muse_feed returns to a caller that may draft on its very next call, so lo / hi /
    // cap must never describe a row whose write is still in flight. From here the row could be half-written - which the
    // counters cannot express - so the slot is poisoned and muse_reset is the only way back.
    if (dm_fault("feed.sync") || hipDeviceSynchronize() != hipSuccess) {
        s.poisoned = true;
        refuse("muse_feed did not complete: the ring row may be partial, so the slot is poisoned and the staging buffers are held (muse_reset to start clean)");
    }
    staging_busy_ = false;                                        // proven complete: the row landed and mkv_ is free again
    staging_busy_why_ = nullptr;
    s.ring_busy = false;                                          // and this slot's ring is no longer being written
    s.lo = lo; s.hi = pos + 1;
    if (s.hi > s.cap) s.cap = s.hi;                               // the high-water mark never moves back
}

void DflashMuse::muse_attn(MuseState & s, int layer, int pos, const float * q, const float * kb, const float * vb, float * out) {
    if (!q || !kb || !vb || !out) refuse("muse_attn got a null buffer");
    if (layer < 0 || layer >= DflashMuse::NL) refuse("muse_attn layer must be 0.." + std::to_string(DflashMuse::NL - 1));
    dm_refuse_prior_error("muse_attn", fault_hook_);
    dm_check_slot("muse_attn", s);
    dm_check_pos("muse_attn", pos);
    dm_check_staging("muse_attn");
    if (s.cap < pos || s.hi != pos)                               // one refusal for one rule: the ring must END at the anchor
        refuse("the ring ends at " + std::to_string(s.hi) + " of a slot fed through position " + std::to_string(s.cap) + ", not at the block anchor " +
               std::to_string(pos) + " - feed up to the anchor or rewind to it first");
    const int floor_ = s.cap > DflashMuse::WIN ? s.cap - DflashMuse::WIN : 0;
    const int oldest = pos > DflashMuse::WIN - 1 ? pos - (DflashMuse::WIN - 1) : 0;   // the FIRST block row's oldest required key; later rows need more, not less
    if (s.lo < floor_ || s.lo > oldest)
        refuse("the ring interval [" + std::to_string(s.lo) + ", " + std::to_string(s.hi) + ") of a slot fed through position " + std::to_string(s.cap) +
               " cannot draft at position " + std::to_string(pos) + ": the block needs every key from " + std::to_string(oldest) +
               " and the ring retains from " + std::to_string(floor_) + " - " +
               (s.lo < floor_ ? std::string("lo reaches a row the wrap overwrote (stale)") : std::string("lo starts above the oldest needed key (a gap of missing keys")) +
               "); re-feed the history and draft again");
    const size_t qb = (size_t) DflashMuse::T * DflashMuse::NH * DflashMuse::HD * 4, kvb = (size_t) DflashMuse::T * DflashMuse::NKV * DflashMuse::HD * 4;
    // D9.1 defensive hardening ONLY, not a defect fix. DevBuf::alloc is fatal on every failure path - OOM exits
    // through out_of_vram and any other HIP error aborts through G9_CK - so a partially allocated set cannot
    // actually be observed and no recovery path through it is reachable. The condition is written per buffer
    // because one condition should describe four allocations, and because it costs nothing if the state never
    // arises. mkv_ is deliberately NOT folded in: it belongs to muse_feed's staging and is guarded there.
    if (!mq_.p || !mkb_.p || !mvb_.p || !mout_.p) { mq_.alloc(qb); mkb_.alloc(kvb); mvb_.alloc(kvb); mout_.alloc(qb); }
    // Staging lands in this class's own buffers, BEFORE anything is issued, so a failure here has NOT touched the
    // ring and the output buffer is genuinely untouched. This claim is proven; the ones below it are not.
    if (dm_fault("attn.staging") ||
        hipMemcpy(mq_.p, q, qb, hipMemcpyHostToDevice) != hipSuccess || hipMemcpy(mkb_.p, kb, kvb, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(mvb_.p, vb, kvb, hipMemcpyHostToDevice) != hipSuccess)
        refuse("muse_attn staging failed: the ring was not written and the output buffer is untouched");
    // The claim is opened BEFORE the kernel is issued, for the same reason as in muse_feed: nothing may run
    // between the issue and the record, so no window exists in which a kernel is in flight and unrecorded.
    // ring_busy is set even though this entry never WRITES the ring: k_dm_attn READS it, and a kernel reading
    // bytes that are freed underneath it is the same use-after-free as one writing them.
    s.ring_busy = true;
    dm_quarantine_staging("muse_attn has an attention kernel in flight whose completion is not yet proven");
    k_dm_attn<><<<DflashMuse::T * DflashMuse::NH, 32>>>((const float *) mq_.p, (const float *) mkb_.p, (const float *) mvb_.p,
                                                      (const float *) s.ring.p, (float *) mout_.p, s.lo, s.hi, pos, layer);
    // The kernel is ISSUED from here. This entry never writes the ring, so the slot and its counters stay untouched
    // and the slot is deliberately NOT poisoned - but the shared staging buffers ARE held, because a kernel may
    // still be reading mq_ / mkb_ / mvb_ and writing mout_, and every slot shares them. Quarantining at the
    // ownership level that is actually affected, not at the slot's.
    if (dm_fault("attn.launch") || hipGetLastError() != hipSuccess)
        refuse("muse_attn kernel launch reported an error AFTER the kernel was issued: the output buffer may be partial and the shared staging buffers may still be in use, so they are held until a drain proves completion. This entry never writes the ring, so the slot's ring and counters are untouched");
    // The blocking read-back is this entry's completion barrier. A failure here can leave the CALLER's out buffer
    // partial - a different promise from muse_feed's: this entry never writes the ring, so the slot and its counters
    // are untouched and it is deliberately NOT poisoned.
    if (dm_fault("attn.readback") || hipMemcpy(out, mout_.p, qb, hipMemcpyDeviceToHost) != hipSuccess)
        refuse("muse_attn read-back failed: the output buffer may be partial and must NOT be treated as a valid result - this entry never writes the ring, so the slot's ring and counters are untouched, but the shared staging buffers are held until a drain proves completion");
    staging_busy_ = false;                                        // proven complete: the read-back returned and the staging buffers are free
    staging_busy_why_ = nullptr;
    s.ring_busy = false;                                          // and this slot's ring is no longer being read
}

} // namespace g9
