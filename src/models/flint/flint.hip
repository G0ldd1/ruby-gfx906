// Flint forward (see flint.h), checked against the llama.cpp KLD reference (src/models/flint.cpp). One code path for
// decode (T = 1) and chunked prefill (T tokens): every kernel takes the token as a grid dimension. Decode runs the
// selected experts in grouped launches (ids on the device, no host sync); prefill reads the ids back once a layer,
// groups the (token, expert) pairs by expert and runs each expert's matrices once for all its rows (Inkling's scheme).
#include "flint.h"
#include "fit.h"
#include "device.h"
#include "upload.h"
#include "mv.h"
#include <rocblas/rocblas.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace g9 {

// G9_FLINT_FUSE=0: the decode fusions off (router + routing, the two swiglus, combine + next norm)
static bool flint_fuse() { static const bool f = !getenv("G9_FLINT_FUSE") || atoi(getenv("G9_FLINT_FUSE")) != 0; return f; }
// G9_FLINT_FRMS=1: also the combine + next norm fusion (k_moe_rms_q8; 8.8 us vs 3.9 + 4.1 for the two kernels: off by default)
// speculative verify (FlintOptions.spec_rows): forward(all) of 2 .. FLINT_VB tokens runs the decode kernels with a token
// dimension (bf16 router, grouped expert launches with the ids on the device, k_attn / k_attn_gq a token a row), not the
// prefill path (its MoE reads the ids back to the host every layer: 24 ms for 2 tokens vs 6.8 for one). G9_FLINT_VB=0: off
constexpr int FLINT_VB = 8;
// decode past G9_FLINT_DA_MIN keys (default 3000) a full-attention layer takes k_attn_gq, else k_attn
static int flint_da_min() { static const int d = getenv("G9_FLINT_DA_MIN") ? atoi(getenv("G9_FLINT_DA_MIN")) : 3000; return d; }
static bool flint_vb() { static const bool f = !getenv("G9_FLINT_VB") || atoi(getenv("G9_FLINT_VB")) != 0; return f; }
static bool flint_frms() { static const bool f = flint_fuse() && getenv("G9_FLINT_FRMS") && atoi(getenv("G9_FLINT_FRMS")) != 0; return f; }

namespace {

#include "flint_ink.inc"

__device__ __forceinline__ float sum128(float v, float * sh) {   // a 128-thread block's sum
    v = wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = v;
    __syncthreads();
    return sh[0] + sh[1];
}

// token blockIdx.y at position pos0 + t, a block a head (128 threads, one a dim). Blocks < H: q head, blocks
// H .. H + HK: k head, the rest v heads. q / k: RMS norm over the head (weights qn / kn, eps), then (rope) NEOX RoPE:
// pairs (i, i + 64), theta = pos theta_scale^i (ggml-cuda's rope_neox, theta_scale = base^(-2/128)). q in place, k and
// v stored f16 to the cache row of the position (ring: pos % ring), head-major [HK][R][128].
__global__ void __launch_bounds__(128) k_qkv(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, int H, int HK, float eps, int rope, float theta_scale,
        __half * __restrict__ kc, __half * __restrict__ vc, int pos0, int ring, int R, const int * __restrict__ dpos) {
    __shared__ float sh[2], xs[128];
    if (dpos) pos0 = *dpos;
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t, C = HK * 128;
    const int64_t crow = ring ? pos % ring : pos;
    if (b >= H + HK) {
        const int hk = b - H - HK;
        vc[((int64_t) hk * R + crow) * 128 + d] = __float2half(v[(int64_t) t * C + hk * 128 + d]);
        return;
    }
    const bool isq = b < H;
    const int hh = isq ? b : b - H;
    const float x = isq ? q[((int64_t) t * H + hh) * 128 + d] : k[(int64_t) t * C + hh * 128 + d];
    const float ss = sum128(x * x, sh);
    float y = x * rsqrtf(ss / 128 + eps) * (isq ? qn[d] : kn[d]);
    if (rope) {
        xs[d] = y;
        __syncthreads();
        const float th = (float) pos * powf(theta_scale, (float) (d & 63));
        float sn, cs;
        sincosf(th, &sn, &cs);
        y = d < 64 ? xs[d] * cs - xs[d + 64] * sn : xs[d - 64] * sn + xs[d] * cs;
    }
    if (isq) q[((int64_t) t * H + hh) * 128 + d] = y;
    else kc[((int64_t) hh * R + crow) * 128 + d] = __float2half(y);
}

// attention, a block a (q head, token at pos0 + blockIdx.y), 256 threads: 4 waves, a wave 16 keys at a time, 4 lanes a
// key (32 dims each); logits q.k scale over the keys kp0 .. pos (kp0 = pos - nswa + 1 on the sliding-window layers,
// llama.cpp's mask p1 - p0 >= n_swa; row kp % ring), plus the head's sink logit (value zero). Each 4-lane group keeps
// its own online softmax; groups, then waves merge at the end (Inkling's k_attn without the relative bias and gate).
// Split (decode, gridDim.z = nsp > 1, more than smin keys): block z takes a 64-aligned chunk of the keys, writes its
// (max, sum, acc) to pbuf, and the last block of the head (counter cnt[h], reset by it) merges them with the sink.
// o fp32 [T][H][128] and (oq) its q8_1, the attn_output input.
template <bool SP>
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int gqa, int pos0, int nswa, int ring, int R, const float * __restrict__ sink, float scale, float * __restrict__ o,
        Q8B * __restrict__ oq, const int * __restrict__ dpos, int smin, float * __restrict__ pbuf, unsigned * __restrict__ cnt) {
    constexpr int D = 128, DL = 32;
    __shared__ float sm[4], sl[4], sa[4][D];
    __shared__ int slast;
    if (dpos) pos0 = *dpos;
    const int h = blockIdx.x, H = gridDim.x, tok = blockIdx.y, hk = h / gqa, w = threadIdx.x >> 6, l = threadIdx.x & 63, g = l >> 2, part = l & 3;
    const int pos = pos0 + tok, kp0 = nswa ? max(0, pos - nswa + 1) : 0;
    q += (int64_t) tok * H * D; o += (int64_t) tok * H * D;
    const int nsp = SP ? gridDim.z : 1, zs = SP ? blockIdx.z : 0, nk = pos - kp0 + 1;
    if (SP && tok) { pbuf += (int64_t) tok * H * nsp * (D + 2); cnt += tok * H; }   // a verify batch's token: its own partials and counters
    const bool split = SP && nsp > 1 && nk > smin;
    if (!split && zs > 0) return;
    int ks = kp0, ke = pos;
    if (split) { const int ch = ((nk + nsp - 1) / nsp + 63) & ~63; ks = kp0 + zs * ch; ke = min(pos, ks + ch - 1); }
    float qr[DL], acc[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) { qr[i] = q[h * D + part * DL + i]; acc[i] = 0.0f; }
    float m = -INFINITY, z = 0.0f;
    for (int kp = ks + w * 16 + g; kp <= ke; kp += 64) {
        const int64_t row = ((int64_t) hk * R + (ring ? kp % ring : kp)) * D + part * DL;
        float s = 0.0f;
        const uint4 * kr = (const uint4 *) (kc + row);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 u = kr[c];
            const __half2 * hh = (const __half2 *) &u;
#pragma unroll
            for (int t = 0; t < 4; ++t) { const float2 f = __half22float2(hh[t]); s += qr[c * 8 + 2 * t] * f.x + qr[c * 8 + 2 * t + 1] * f.y; }
        }
        s += __shfl_xor(s, 1, 64);
        s += __shfl_xor(s, 2, 64);
        s *= scale;
        const float mn = fmaxf(m, s), cf = expf(m - mn), e = expf(s - mn);
        z = z * cf + e; m = mn;
        const uint4 * vr = (const uint4 *) (vc + row);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 u = vr[c];
            const __half2 * hh = (const __half2 *) &u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f = __half22float2(hh[t]);
                acc[c * 8 + 2 * t] = acc[c * 8 + 2 * t] * cf + e * f.x;
                acc[c * 8 + 2 * t + 1] = acc[c * 8 + 2 * t + 1] * cf + e * f.y;
            }
        }
    }
    float M = m;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) M = fmaxf(M, __shfl_xor(M, o2, 64));
    const float cf = m == -INFINITY ? 0.0f : expf(m - M);
    z *= cf;
#pragma unroll
    for (int i = 0; i < DL; ++i) acc[i] *= cf;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) {
        z += __shfl_xor(z, o2, 64);
#pragma unroll
        for (int i = 0; i < DL; ++i) acc[i] += __shfl_xor(acc[i], o2, 64);
    }
    if (l < 4) {
        if (l == 0) { sm[w] = M; sl[w] = z; }
#pragma unroll
        for (int i = 0; i < DL; ++i) sa[w][part * DL + i] = acc[i];
    }
    __syncthreads();
    if (split) {
        if (threadIdx.x < D) {
            const int d = threadIdx.x;
            float Mb = -INFINITY, Zb = 0.0f, bb = 0.0f;
            for (int i = 0; i < 4; ++i) Mb = fmaxf(Mb, sm[i]);
            for (int i = 0; i < 4; ++i) {
                if (sm[i] == -INFINITY) continue;
                const float c = expf(sm[i] - Mb);
                Zb += sl[i] * c; bb += sa[i][d] * c;
            }
            float * pp = pbuf + ((int64_t) h * nsp + zs) * (D + 2);
            pp[2 + d] = bb;
            if (d == 0) { pp[0] = Mb; pp[1] = Zb; }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) slast = atomicAdd(cnt + h, 1u) == (unsigned) (nsp - 1);
        __syncthreads();
        if (!slast) return;
        __threadfence();
        if (threadIdx.x < D) {
            const int d = threadIdx.x;
            const volatile float * vp = pbuf + (int64_t) h * nsp * (D + 2);
            float Mx = sink[h];
            for (int i = 0; i < nsp; ++i) Mx = fmaxf(Mx, vp[i * (D + 2)]);
            float Z = expf(sink[h] - Mx), b = 0.0f;
            for (int i = 0; i < nsp; ++i) {
                const float Mi = vp[i * (D + 2)];
                if (Mi == -INFINITY) continue;
                const float c = expf(Mi - Mx);
                Z += vp[i * (D + 2) + 1] * c; b += vp[i * (D + 2) + 2 + d] * c;
            }
            const float val = b / Z;
            o[h * D + d] = val;
            if (oq) q8_store(val, oq + (int64_t) tok * (H * D / 32), h * D + d);
        }
        if (threadIdx.x == 0) cnt[h] = 0;
        return;
    }
    if (threadIdx.x < D) {
        const int d = threadIdx.x;
        float Mx = sink[h];
        for (int i = 0; i < 4; ++i) Mx = fmaxf(Mx, sm[i]);
        float Z = expf(sink[h] - Mx), b = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (sm[i] == -INFINITY) continue;
            const float c = expf(sm[i] - Mx);
            Z += sl[i] * c; b += sa[i][d] * c;
        }
        const float val = b / Z;
        o[h * D + d] = val;
        if (oq) q8_store(val, oq + (int64_t) tok * (H * D / 32), h * D + d);
    }
}

// prefill attention, a block a (kv head blockIdx.x, TQ tokens from blockIdx.y TQ): its G q heads share the key tiles
// (KT keys of K and V, f16, through LDS); q.k by fdot2 (q rounded to f16), each (token, head) an online softmax over the
// tiles; LPT = 256 / TQ lanes a token (KT / LPT keys a lane for the scores, D / LPT dims a lane for the values). Keys
// kp0 .. pos as k_attn, the head's sink logit (Inkling's k_attn_pf with G a parameter, no relative bias, no gate).
typedef _Float16 h2t __attribute__((ext_vector_type(2)));
template <int TQ, int KT, int G>
__global__ void __launch_bounds__(256) k_attn_pf(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int H, int T, int pos0, int nswa, int ring, int R, const float * __restrict__ sink, float scale, float * __restrict__ o) {
    constexpr int D = 128, LPT = 256 / TQ, KPL = KT / LPT, DPL = D / LPT, QS = D / 2 + 1, PS = KT + 1;
    static_assert(KPL >= 1 && KT % LPT == 0 && DPL % 2 == 0 && LPT <= 64, "k_attn_pf shape");
    __shared__ h2t Qs[TQ * G][QS];
    __shared__ h2t Ks[KT][QS];
    __shared__ h2t Vs[KT][D / 2];
    __shared__ float Ps[TQ * G][PS];
    const int hk = blockIdx.x, t0 = blockIdx.y * TQ, tid = threadIdx.x, tq = tid / LPT, ln = tid % LPT;
    for (int i = tid; i < TQ * G * D / 2; i += 256) {
        const int r = i / (D / 2), d2 = i % (D / 2), tt = t0 + r / G, h = hk * G + r % G;
        float2 v = make_float2(0.0f, 0.0f);
        if (tt < T) v = *(const float2 *) (q + ((int64_t) tt * H + h) * D + 2 * d2);
        Qs[r][d2] = h2t{(_Float16) v.x, (_Float16) v.y};
    }
    const int t = t0 + tq;
    const bool act = t < T;
    const int pos = pos0 + t, kp0 = nswa ? max(0, pos - nswa + 1) : 0;
    const int kend = pos0 + min(T, t0 + TQ) - 1, kb0 = nswa ? max(0, pos0 + t0 - nswa + 1) : 0;
    float m[G], l[G], acc[G][DPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY; l[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[g][i] = 0.0f;
    }
    for (int kb = kb0; kb <= kend; kb += KT) {
        __syncthreads();
        for (int i = tid; i < KT * 16; i += 256) {   // a row: 16 uint4 (128 f16)
            const int r = i >> 4, c = i & 15, kp = kb + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp <= kend) {
                const int64_t row = ((int64_t) hk * R + (ring ? kp % ring : kp)) * D;
                kv = ((const uint4 *) (kc + row))[c]; vv = ((const uint4 *) (vc + row))[c];
            }
            const h2t * kh = (const h2t *) &kv;
#pragma unroll
            for (int e = 0; e < 4; ++e) Ks[r][c * 4 + e] = kh[e];
            *(uint4 *) &Vs[r][c * 4] = vv;
        }
        __syncthreads();
        float s[G][KPL];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int j = 0; j < KPL; ++j) s[g][j] = 0.0f;
#pragma unroll 8
        for (int d2 = 0; d2 < D / 2; ++d2) {
            h2t qv[G];
#pragma unroll
            for (int g = 0; g < G; ++g) qv[g] = Qs[tq * G + g][d2];
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                const h2t kv = Ks[ln + j * LPT][d2];
#pragma unroll
                for (int g = 0; g < G; ++g) s[g][j] = __builtin_amdgcn_fdot2(qv[g], kv, s[g][j], false);
            }
        }
        float mt[G];
#pragma unroll
        for (int g = 0; g < G; ++g) mt[g] = -INFINITY;
#pragma unroll
        for (int j = 0; j < KPL; ++j) {
            const int kp = kb + ln + j * LPT;
            const bool ok = act && kp >= kp0 && kp <= pos;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                s[g][j] = ok ? s[g][j] * scale : -INFINITY;
                mt[g] = fmaxf(mt[g], s[g][j]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int o2 = 1; o2 < LPT; o2 <<= 1) mt[g] = fmaxf(mt[g], __shfl_xor(mt[g], o2, 64));
            const float mn = fmaxf(m[g], mt[g]);
            const float cf = mn == -INFINITY ? 1.0f : expf(m[g] - mn);
            l[g] *= cf;
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc[g][i] *= cf;
            m[g] = mn;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                const float p = s[g][j] == -INFINITY ? 0.0f : expf(s[g][j] - mn);
                l[g] += p;
                Ps[tq * G + g][ln + j * LPT] = p;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < KT; ++k) {
            float vf[DPL];
#pragma unroll
            for (int i = 0; i < DPL / 2; ++i) { const h2t v2 = Vs[k][ln * (DPL / 2) + i]; vf[2 * i] = (float) v2.x; vf[2 * i + 1] = (float) v2.y; }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float p = Ps[tq * G + g][k];
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[g][i] = fmaf(p, vf[i], acc[g][i]);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int o2 = 1; o2 < LPT; o2 <<= 1) l[g] += __shfl_xor(l[g], o2, 64);
        const int h = hk * G + g;
        const float sk = sink[h], M = fmaxf(m[g], sk), cm = expf(m[g] - M);
        const float c = cm / (l[g] * cm + expf(sk - M));
        const int64_t b = ((int64_t) t * H + h) * D + ln * DPL;
#pragma unroll
        for (int i = 0; i < DPL; ++i) o[b + i] = acc[g][i] * c;
    }
}

#include "k_attn_gq.inc"
#include "k_attn_pf2.inc"   // Codex (gpt-6.3-astra xhigh): prefill attention, 16 tokens x 8 heads a block
#include "k_attn_vt.inc"    // Codex (gpt-6.3-astra xhigh): a verify batch, each K / V tile once for its T tokens and 8 heads (G9_FLINT_VT=1)

// row z = blockIdx.y: h = silu(g) u (ggml's swiglu), g and u rows of F floats gs apart, written as q8_1 rows of F;
// nrp: rows past the device-built row count return
__global__ void k_swiglu_q8(const float * __restrict__ g, const float * __restrict__ u, int64_t gs, int F, Q8B * __restrict__ hq,
                            const int * __restrict__ nrp) {
    const int i = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y;
    if (i >= F || (nrp && z >= *nrp)) return;   // F % 32 == 0: whole 32-groups exit together
    const float a = g[(int64_t) z * gs + i], b = u[(int64_t) z * gs + i];
    q8_store(a / (1.0f + expf(-a)) * b, hq + (int64_t) z * (F / 32), i);
}

// k_swiglu_q8 with a power-of-two row scale, a block a row z: rows whose |h| reaches 1024 are quantized as h / sc,
// sc = 2^ceil(log2(amax / 1024)), and rsc[z] = sc (else 1). Flint's expert activations reach values whose q8_1 d * sum
// overflows the f16 half of the block (NaN through the K-quant MMQ): llama.cpp rescales the same input by its amax
// (build_amax_src1_f16, TAG_MOE_AMAX_SCALE); a power of two keeps the products exact.
__global__ void __launch_bounds__(256) k_swiglu_q8s(const float * __restrict__ g, const float * __restrict__ u, int64_t gs, int F,
                                                    Q8B * __restrict__ hq, float * __restrict__ rsc, const int * __restrict__ nrp) {
    __shared__ float sh[4];
    const int z = blockIdx.x;
    if (nrp && z >= *nrp) return;
    g += (int64_t) z * gs; u += (int64_t) z * gs;
    float am = 0.0f;
    for (int i = threadIdx.x; i < F; i += 256) { const float a = g[i]; am = fmaxf(am, fabsf(a / (1.0f + expf(-a)) * u[i])); }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 64));
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = am;
    __syncthreads();
    am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float sc = am >= 1024.0f ? exp2f(ceilf(log2f(am / 1024.0f))) : 1.0f, inv = 1.0f / sc;
    for (int i = threadIdx.x; i < F; i += 256) { const float a = g[i]; q8_store(a / (1.0f + expf(-a)) * u[i] * inv, hq + (int64_t) z * (F / 32), i); }
    if (threadIdx.x == 0) rsc[z] = sc;
}

// token t = blockIdx.y: out[t] = res[t] + (sum over its K slots, in slot order, of w[t][k] dn[row] + sh[t]), row =
// srow[t][k] (null: t K + k); llama.cpp's order (experts weighted and summed, + shared expert, + the residual)
__global__ void k_moe_out(const float * __restrict__ dn, int K, int n, const float * __restrict__ w, const int * __restrict__ srow,
                          const float * __restrict__ rsc, const float * __restrict__ sh, const float * __restrict__ res, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float a = 0.0f;
    for (int z = 0; z < K; ++z) {
        const int64_t row = srow ? srow[t * K + z] : (int64_t) t * K + z;
        a += (w[t * K + z] * rsc[row]) * dn[row * n + i];   // rsc: k_swiglu_q8s's row scale
    }
    out[(int64_t) t * n + i] = res[(int64_t) t * n + i] + (a + sh[(int64_t) t * n + i]);
}

// x = a + b (b null: x = a; xo written only with b), y = x rsqrt(mean(x^2) + eps) w, and y's q8_1. Token row
// blockIdx.y, 256 columns a block: every block sums the whole row's squares (the same order, so the same scale) and
// writes its slice (one block a row was latency bound: 13.8 us a decode norm on the MI50)
__global__ void __launch_bounds__(256) k_add_rms_q8(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ xo,
        const float * __restrict__ w, float * __restrict__ y, Q8B * __restrict__ yq, int n, float eps) {
    __shared__ float sh[4];
    const int64_t r = blockIdx.y;
    a += r * n; y += r * n; yq += r * (n / 32);
    if (b) { b += r * n; xo += r * n; }
    float s = 0.0f;
    if (b) {
#pragma unroll 8
        for (int i = threadIdx.x; i < n; i += 256) { const float x = a[i] + b[i]; s += x * x; }
    } else {
#pragma unroll 8
        for (int i = threadIdx.x; i < n; i += 256) { const float x = a[i]; s += x * x; }
    }
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0: whole 32-groups exit together
    const float x = b ? a[i] + b[i] : a[i];
    if (b) xo[i] = x;
    const float v = x * sc * w[i];
    y[i] = v;
    q8_store(v, yq, i);
}

// k_route with one wave a token (n <= 256): lane l holds experts l, l + 64, l + 128, l + 192; K rounds of a wave
// argmax (key, ties to the lower id) give k_route's slots in its order, and the same weight sum (k_route: 12.2 us,
// VALU bound on its 256 x 256 rank compares)
__device__ __forceinline__ void route_wave(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale,
                                           int * __restrict__ ids, float * __restrict__ wts, const int l) {
    float sv[4], key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = l + 64 * j;
        sv[j] = e < n ? 1.0f / (1.0f + expf(-lg[e])) : 0.0f;
        key[j] = e < n ? sv[j] + (b ? b[e] : 0.0f) : -INFINITY;
    }
    float sum = 0.0f, mys = 0.0f;
    int myid = 0;
    for (int k = 0; k < K; ++k) {
        float bk = key[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 4; ++j) if (key[j] > bk) { bk = key[j]; bj = j; }
        int bi = l + 64 * bj;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ok = __shfl_xor(bk, o, 64);
            const int oi = __shfl_xor(bi, o, 64);
            if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
        }
        const int wl = bi & 63, wj = bi >> 6;
        const float mine = wj == 0 ? sv[0] : wj == 1 ? sv[1] : wj == 2 ? sv[2] : sv[3];
        const float ws = __shfl(mine, wl, 64);
        if (l == wl) {
#pragma unroll
            for (int j = 0; j < 4; ++j) if (j == wj) key[j] = -INFINITY;
        }
        sum += ws;
        if (l == k) { myid = bi; mys = ws; }
    }
    if (l < K) { ids[l] = myid; wts[l] = mys / (sum + 1e-20f) * scale; }
}

__global__ void __launch_bounds__(64) k_route_w(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale,
                                               int * __restrict__ ids, float * __restrict__ wts) {
    route_wave(lg + (int64_t) blockIdx.x * n, b, n, K, scale, ids + blockIdx.x * K, wts + blockIdx.x * K, threadIdx.x);
}

// y[r] = sum_k W[r][k] x[k] for one token, W bf16 [N][K] (K % 512 == 0), a wave a row: the decode router (the GGUF's
// BF16, exact; half the bytes of the fp32 copy)
__global__ void __launch_bounds__(256) k_mv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r >= N) return;
    x += (int64_t) blockIdx.y * K; y += (int64_t) blockIdx.y * N;   // token blockIdx.y (verify batch)
    const uint4 * w = (const uint4 *) (W + (int64_t) r * K);
    const float4 * x4 = (const float4 *) x;
    float a = 0.0f;
#pragma unroll 4
    for (int c = l; c < K / 8; c += 64) {
        const uint4 q = w[c];
        const float4 x0 = x4[2 * c], x1 = x4[2 * c + 1];
        a += __uint_as_float(q.x << 16) * x0.x + __uint_as_float(q.x & 0xffff0000u) * x0.y
           + __uint_as_float(q.y << 16) * x0.z + __uint_as_float(q.y & 0xffff0000u) * x0.w
           + __uint_as_float(q.z << 16) * x1.x + __uint_as_float(q.z & 0xffff0000u) * x1.y
           + __uint_as_float(q.w << 16) * x1.z + __uint_as_float(q.w & 0xffff0000u) * x1.w;
    }
    a = wave_sum(a);
    if (l == 0) y[r] = a;
}

// y row z = x row z / K (nw words a row): a verify batch's input row for each (token, slot) of the grouped expert launch
__global__ void k_rep_q8(const uint32_t * __restrict__ x, int nw, int K, uint32_t * __restrict__ y) {
    const uint32_t * s = x + (int64_t) (blockIdx.x / K) * nw;
    uint32_t * d = y + (int64_t) blockIdx.x * nw;
    for (int i = threadIdx.x; i < nw; i += 256) d[i] = s[i];
}

// the decode router in one launch: k_mv_bf16's rows (4 a block), then the last block to finish (counter *cnt, reset by
// it) routes the token as k_route_w with its first wave (saves k_route_w's launch: 8.5 us a layer on the MI50)
__global__ void __launch_bounds__(256) k_mv_bf16_route(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N,
        int KE, float scale, int * __restrict__ ids, float * __restrict__ wts, unsigned * __restrict__ cnt) {
    __shared__ int slast;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r < N) {
        const uint4 * w = (const uint4 *) (W + (int64_t) r * K);
        const float4 * x4 = (const float4 *) x;
        float a = 0.0f;
#pragma unroll 4
        for (int c = l; c < K / 8; c += 64) {
            const uint4 q = w[c];
            const float4 x0 = x4[2 * c], x1 = x4[2 * c + 1];
            a += __uint_as_float(q.x << 16) * x0.x + __uint_as_float(q.x & 0xffff0000u) * x0.y
               + __uint_as_float(q.y << 16) * x0.z + __uint_as_float(q.y & 0xffff0000u) * x0.w
               + __uint_as_float(q.z << 16) * x1.x + __uint_as_float(q.z & 0xffff0000u) * x1.y
               + __uint_as_float(q.w << 16) * x1.z + __uint_as_float(q.w & 0xffff0000u) * x1.w;
        }
        a = wave_sum(a);
        if (l == 0) y[r] = a;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) slast = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!slast) return;
    if (threadIdx.x == 0) *cnt = 0;   // the next call's count
    __threadfence();
    if (threadIdx.x < 64) route_wave(y, nullptr, N, KE, scale, ids, wts, l);
}

// decode: k_swiglu_q8s on the K routed rows (blocks 0 .. K - 1) and k_swiglu_q8 on the shared expert's row (the next
// blocks, 256 columns each) in one launch
__global__ void __launch_bounds__(256) k_swiglu2_q8(const float * __restrict__ g, const float * __restrict__ u, int64_t gs, int F,
        Q8B * __restrict__ hq, float * __restrict__ rsc, int K, const float * __restrict__ g2, const float * __restrict__ u2, int F2, Q8B * __restrict__ hq2) {
    __shared__ float sh[4];
    if ((int) blockIdx.x >= K) {
        const int i = (blockIdx.x - K) * 256 + threadIdx.x;
        if (i >= F2) return;
        const float a = g2[i], b = u2[i];
        q8_store(a / (1.0f + expf(-a)) * b, hq2, i);
        return;
    }
    const int z = blockIdx.x;
    g += (int64_t) z * gs; u += (int64_t) z * gs;
    float am = 0.0f;
    for (int i = threadIdx.x; i < F; i += 256) { const float a = g[i]; am = fmaxf(am, fabsf(a / (1.0f + expf(-a)) * u[i])); }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 64));
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = am;
    __syncthreads();
    am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float sc = am >= 1024.0f ? exp2f(ceilf(log2f(am / 1024.0f))) : 1.0f, inv = 1.0f / sc;
    for (int i = threadIdx.x; i < F; i += 256) { const float a = g[i]; q8_store(a / (1.0f + expf(-a)) * u[i] * inv, hq + (int64_t) z * (F / 32), i); }
    if (threadIdx.x == 0) rsc[z] = sc;
}

// decode: k_moe_out, then the next norm (k_add_rms_q8 with b null) in one launch, 1024 threads a block (256 threads:
// every block forming the whole row was latency bound, 15.7 us vs 8.0 for the two kernels). Every block forms the whole
// row x = res + (sum_k w_k rsc_k dn_k + sh) (k_moe_out's order) for the sum of squares, then writes its 1024-slice of x
// to out and of the norm (weight wn) to y / yq. K 0: x = res + sh (a dense layer). K <= 8, n <= 4096.
__global__ void __launch_bounds__(1024) k_moe_rms_q8(const float * __restrict__ dn, int K, int n, const float * __restrict__ w,
        const float * __restrict__ rsc, const float * __restrict__ sh, const float * __restrict__ res, float * __restrict__ out,
        const float * __restrict__ wn, float * __restrict__ y, Q8B * __restrict__ yq, float eps) {
    __shared__ float shs[16];
    float wk[8];
#pragma unroll
    for (int z = 0; z < 8; ++z) wk[z] = z < K ? w[z] * rsc[z] : 0.0f;
    float xv[4];
    float s = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = threadIdx.x + 1024 * u;
        float x = 0.0f;
        if (i < n) {
            float a = 0.0f;
#pragma unroll
            for (int z = 0; z < 8; ++z) if (z < K) a += wk[z] * dn[(int64_t) z * n + i];
            x = res[i] + (a + sh[i]);
        }
        xv[u] = x;
        s += x * x;
    }
    s = block_sum<1024>(s, shs);
    const float sc = rsqrtf(s / n + eps);
    const int i = blockIdx.x * 1024 + threadIdx.x;
    if (i >= n) return;
    const float x = xv[blockIdx.x];   // this thread's element of the slice: u = blockIdx.x
    out[i] = x;
    const float v = x * sc * wn[i];
    y[i] = v;
    q8_store(v, yq, i);
}

// the decode graph's input: src (mapped host memory) = the embedded row, then the position's int bits
__global__ void k_take_in(const float * __restrict__ src, float * __restrict__ h, int * __restrict__ pos, int E) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) h[i] = src[i];
    else if (i == E) *pos = __float_as_int(src[E]);
}

__global__ void k_f32_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = (uint16_t) (__float_as_uint(x[i]) >> 16);   // exact: the values came from BF16
}

} // namespace

bool flint_is_mat(const TensorInfo & t) {
    const std::string & n = t.name;
    if (n == "output.weight") return true;
    for (const char * s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".ffn_gate.weight", ".ffn_up.weight",
                           ".ffn_down.weight", "_shexp.weight", "_exps.weight"})
        if (n.find(s) != std::string::npos) return true;
    return false;   // norms, sinks and the router (BF16, 256 rows): fp32 arrays
}

Flint::Flint(const GGUFFile & f, const FlintConfig & c, const FlintOptions & o) : f_(f), c_(c), o_(o) {
    if (!c.weights_norm) throw std::runtime_error("flint: expert_weights_norm false is not supported");
    T_ = std::max(1, std::min(o.n_ubatch, o.n_ctx));
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    if (rocblas_create_handle((rocblas_handle *) &rb_) != rocblas_status_success || rocblas_set_stream((rocblas_handle) rb_, st_) != rocblas_status_success)
        throw std::runtime_error("flint: rocblas handle");
    mv_set_mmq_k(true);   // K-quant experts through the MMQ items in prefill (as the Qwen MoE models)
    // every matrix on the v4 layout (unless G9_LAYOUT says otherwise): pick_layout's ROW default (Qwen3.8 dense
    // shapes) left Flint's Q8_0 attention / shared-expert matrices without MMQ in prefill (a matvec launch per 8
    // tokens). Measured on the MI50, UD-Q4_K_XL: 3000-token prefill 1037 -> 1203 tok/s, decode 129.6 -> 130.1 tok/s.
    setenv("G9_LAYOUT", "v4", 0);
    w_.load(f, flint_is_mat, [&](const TensorInfo & t) { return t.name == "token_embd.weight"; });
    emb_ = &f.at("token_embd.weight");
    const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim, KU = c.n_expert_used, F = c.expert_ff, T = T_;
    kv_fold_ = false;
    if ((o.kv_fold || fold_kv_enabled(0)) && (D == 128 || D == 256)) {
        int n_fold_cand = 0;
        for (int i = 0; i < c.n_layer; ++i) if (!c.is_swa[i] && !c.has_rope[i]) ++n_fold_cand;
        fold_kv_resolve_fallback("flint", fold_kv_fallback_type(), 1 << FOLD_FALLBACK_F16, true);
        kv_fold_ = fold_kv_should_enable("flint", n_fold_cand, H, HK, D, o.n_ctx, false, FOLD_FALLBACK_F16, true);
    }
    L_.resize(c.n_layer);
    if (kv_fold_) fold_kv_.resize(c.n_layer);
    size_t kvb = 0, fold_bytes = 0;
    int n_folded = 0;
    for (int i = 0; i < c.n_layer; ++i) {
        Layer & l = L_[i];
        l.swa = c.is_swa[i]; l.rope = c.has_rope[i]; l.moe = i >= c.n_dense_lead;
        const bool fold_ly = kv_fold_ && !l.swa && !l.rope;
        l.rows = l.swa ? std::min(o.n_ctx, c.n_swa + T + std::max(0, o.swa_keep))
               : fold_ly ? std::min(o.n_ctx, FOLD_HOT_RING_CAP)
               : o.n_ctx;   // a chunk's keys must not overwrite ones it reads
        l.ring = l.swa ? l.rows : 0;
        const size_t b = (size_t) l.rows * HK * D * 2;
        l.k.alloc(b); l.v.alloc(b);
        kvb += 2 * b;
        if (fold_ly) {
            fold_kv_[i] = std::make_unique<FoldKvCache>();
            fold_kv_[i]->init(H, HK, D, o.n_ctx);
            fold_bytes += fold_kv_[i]->bytes();
            ++n_folded;
        }
        if (l.moe && E % 512 == 0) {   // the decode router in BF16 (k_mv_bf16)
            const int64_t n = (int64_t) E * c.n_expert;
            l.rb.alloc((size_t) n * 2);
            k_f32_to_bf16<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>(V("blk." + std::to_string(i) + ".ffn_gate_inp.weight"), (uint16_t *) l.rb.p, n);
        }
    }
    if (kv_fold_ && n_folded > 0) {
        const size_t pfb = (size_t) o.n_ctx * HK * D * 2;
        fold_pf_k_.alloc(pfb);
        fold_pf_v_.alloc(pfb);
        kvb += fold_bytes + 2 * pfb;
    }
    G9_CK(hipStreamSynchronize(st_));
    // rows padded to 8: the prefill MMQ writes rows nt .. up to the next multiple of 8 as scratch
    const int FF = std::max(c.n_ff, c.shexp_ff), T8 = (T + 7) & ~7;
    for (DevBuf * b : {&h_, &h2_, &xn_, &ao_, &sh_}) b->alloc((size_t) T8 * E * 4);
    xq_.alloc(q8_bytes((int64_t) T8 * E) + 64);
    q_.alloc((size_t) T8 * H * D * 4); at_.alloc((size_t) T8 * H * D * 4); oq_.alloc(q8_bytes((int64_t) T8 * H * D) + 64);
    k_.alloc((size_t) T8 * HK * D * 4); v_.alloc((size_t) T8 * HK * D * 4);
    fg_.alloc((size_t) T8 * 2 * FF * 4); fq_.alloc(q8_bytes((int64_t) T8 * FF) + 64);
    route_.alloc((size_t) T * c.n_expert * 4); sel_.alloc((size_t) T * 64 * 4);
    rows_max_ = T * KU + 7 * c.n_expert;   // prefill MoE rows: the (token, slot) pairs, each expert padded to 8
    gu_.alloc((size_t) rows_max_ * 2 * F * 4); rsc_.alloc((size_t) rows_max_ * 4); hq_.alloc(q8_bytes((int64_t) rows_max_ * F) + 64);
    dn_.alloc((size_t) rows_max_ * E * 4); yg_.alloc(q8_bytes((int64_t) rows_max_ * E) + 64);
    rows_.alloc((size_t) (8 * rows_max_ + T * KU + 16) * 4);
    gpb_.alloc((size_t) FLINT_VB * H * GQ_NSMAX * (D + 2) * 4);   // k_attn_gq's split partials and per-kv-head counters, a set a verify token
    gcnt_.alloc((size_t) (FLINT_VB * HK + 16) * 4);                // then k_mv_bf16_route's counter
    if (T >= 2) { vpb_.alloc((size_t) VT_PB_FLOATS * 4); vcnt_.alloc(64); G9_CK(hipMemset(vcnt_.p, 0, vcnt_.n)); }   // k_attn_vt (4 MB)
    G9_CK(hipMemset(gcnt_.p, 0, gcnt_.n));
    // zeroed once: kernels may read rows past the ones a chunk writes (MMQ tiles); garbage there must not be NaN
    for (DevBuf * b : {&gu_, &hq_, &dn_, &yg_, &fg_, &fq_, &xq_, &oq_}) G9_CK(hipMemset(b->p, 0, b->n));
    if (o.spec_rows > FLINT_VB || o.spec_rows > T) throw std::runtime_error("flint: spec_rows above " + std::to_string(std::min(FLINT_VB, T)));
    logit_.alloc((size_t) (o.all_logits ? T8 : std::max(1, o.spec_rows)) * c.n_vocab * 4);
    if (att_sp_ < 1) att_sp_ = 1;
    apart_.alloc((size_t) FLINT_VB * H * std::max(att_sp_, 16) * (D + 2) * 4); acnt_.alloc((size_t) FLINT_VB * H * 4);   // a set a verify token
    G9_CK(hipMemsetAsync(acnt_.p, 0, acnt_.n, st_));
    hrow_.resize((size_t) T * E + 16);
    G9_CK(hipHostMalloc((void **) &pin_, (size_t) (E + 16) * 4, hipHostMallocMapped | hipHostMallocCoherent));
    G9_CK(hipHostGetDevicePointer((void **) &pind_, pin_, 0));
    stg_.alloc((size_t) (E + 16) * 4);
    fprintf(stderr, "flint: weights %.2f GB, KV cache %.2f GB (%s, %d tokens, %d full + %d window layers)\n", w_.bytes() / 1e9, kvb / 1e9,
            kv_fold_ ? "fold-kv v4.1" : "f16", o.n_ctx, c.n_full(), c.n_layer - c.n_full());
}

void Flint::reset() {
    n_past_ = 0; hw_ = 0;
    slim_past_.assign(c_.n_layer, 0);
    if (kv_fold_) {
        for (auto & fk : fold_kv_) if (fk) fk->reset();
        G9_CK(hipStreamSynchronize(st_));
    }
}

Flint::~Flint() {
    if (tkh_) (void) hipHostFree(tkh_);
    if (pin_) (void) hipHostFree(pin_);
    if (rb_) (void) rocblas_destroy_handle((rocblas_handle) rb_);
    if (st_) (void) hipStreamDestroy(st_);
}

int Flint::rewind_min() const {
    int m = 0;
    const int hw = std::max(n_past_, hw_);   // rejected drafts wrote rows past n_past_ (and over the oldest rows)
    for (const Layer & l : L_)   // a ring keeps the last rows positions; going on at p reads p - (n_swa - 1) ..
        if (l.swa && l.rows < o_.n_ctx) m = std::max(m, hw - l.rows + c_.n_swa - 1);
    return m;
}

int Flint::verify_rows(int want) const {
    want = std::max(1, std::min(want, std::min(T_, FLINT_VB)));
    const int dm = flint_da_min();
    if (n_past_ + 1 <= dm && n_past_ + want > dm) want = std::max(1, dm - n_past_);
    return want;
}

std::vector<StateRegion> Flint::state_regions() {
    std::vector<StateRegion> r;
    for (Layer & l : L_) if (l.swa) { r.push_back({l.k.p, l.k.n}); r.push_back({l.v.p, l.v.n}); }
    return r;
}

bool Flint::mmq_dense(const DevMat & W, const void * xq, float * out, int64_t os) {
    static const bool on = !getenv("G9_FLINT_DMMQ") || atoi(getenv("G9_FLINT_DMMQ")) != 0;
    const int t8 = (nt_ + 7) & ~7;
    if (!on || vb_ || nt_ < 8 || t8 > ((T_ + 7) & ~7)) return false;   // a verify batch keeps the decode's matvecs (same text at 8 rows)
    const int nc = mv_mmq_cols(W);
    if (!nc) return false;
    if (nc != dit_nc_) {   // items (matrix 0 | rows << 16, first row) for each chunk size t, rows padded to 8
        dit_sl_ = (T_ + 7) / 8 + 1;
        dit_h_.assign((size_t) T_ * dit_sl_ * 2, 0);
        for (int tt = 1; tt <= T_; ++tt) {
            const int p8 = (tt + 7) & ~7;
            int * it = dit_h_.data() + (size_t) (tt - 1) * dit_sl_ * 2;
            for (int r0 = 0, i = 0; r0 < p8; r0 += nc, ++i) { it[2 * i] = std::min(nc, p8 - r0) << 16; it[2 * i + 1] = r0; }
        }
        dit_.alloc(dit_h_.size() * 4);
        G9_CK(hipMemcpyAsync(dit_.p, dit_h_.data(), dit_h_.size() * 4, hipMemcpyHostToDevice, st_));
        dit_nc_ = nc;
    }
    return mv_mmq_items(W, dit_.as<int>() + (size_t) (nt_ - 1) * dit_sl_ * 2, (t8 + nc - 1) / nc, xq, W.L.K / QK8, out, os, st_);
}

void Flint::mvq(const DevMat & W, const void * xq, float * out, int64_t os) {
    if (!W.quant()) throw std::runtime_error("flint: float matrices are not supported");
    if (os == W.L.N && mmq_dense(W, xq, out, os)) return;
    mv_q8(W, 0, xq, W.L.K / QK8, out, os, nt_, st_);
}

void Flint::mvd(const float * W, int K, int N, const float * x, float * out) {
    // prefill: rocBLAS SGEMM (the router: 664 us a 1024-token chunk on k_gemm_f32, 1.6 TFLOPS); G9_FLINT_RBLAS=0: k_gemm_f32
    static const bool rbl = !getenv("G9_FLINT_RBLAS") || atoi(getenv("G9_FLINT_RBLAS")) != 0;
    if (rbl && nt_ >= 32) {   // out [nt][N] = x [nt][K] . W^T, W [N][K] row-major: column-major C (N x nt) = W^T (N x K) X (K x nt)
        const float one = 1.0f, zero = 0.0f;
        if (rocblas_sgemm((rocblas_handle) rb_, rocblas_operation_transpose, rocblas_operation_none, N, nt_, K, &one, W, K, x, K, &zero, out, N) ==
            rocblas_status_success) return;
    }
    if (nt_ >= 32 && K >= 256 && N >= 256) { k_gemm_f32<<<dim3((N + 63) / 64, (nt_ + 63) / 64), 256, 0, st_>>>(W, x, out, K, N, nt_); return; }
    if (K >= 1024 && nt_ > 1) { k_mv_f32_blk8<4><<<dim3((N + 3) / 4, (nt_ + 7) / 8), 256, 0, st_>>>(W, x, out, K, N, nt_); return; }
    if (K >= 1024) k_mv_f32_blk<<<dim3(N, nt_), 256, 0, st_>>>(W, x, out, K, N);
    else k_mv_f32<<<dim3((N + 3) / 4, nt_), 256, 0, st_>>>(W, x, out, K, N);
}

// dense SwiGLU of xq_ (nt_ rows): out = down . (silu(gate . x) up . x)
void Flint::ffn(const std::string & p, const std::string & sfx, int F, float * out) {
    const DevMat & G = M(p + "ffn_gate" + sfx + ".weight"), & U = M(p + "ffn_up" + sfx + ".weight"), & Dn = M(p + "ffn_down" + sfx + ".weight");
    float * gu = fg_.as<float>();
    const size_t t8 = (size_t) ((nt_ + 7) & ~7);   // gate rows [t8][F] (MMQ scratch rows included), then up
    if (nt_ >= 8 && mmq_dense(G, xq_.p, gu, F) && mmq_dense(U, xq_.p, gu + t8 * F, F)) {
        k_swiglu_q8<<<dim3(nb(F), nt_), 256, 0, st_>>>(gu, gu + t8 * F, F, F, (Q8B *) fq_.p, nullptr);
    } else {
        if (nt_ > 1 || !mv_q8_pair(G, xq_.p, gu, U, xq_.p, gu + F, st_)) {
            mv_q8(G, 0, xq_.p, G.L.K / QK8, gu, 2 * F, nt_, st_);
            mv_q8(U, 0, xq_.p, U.L.K / QK8, gu + F, 2 * F, nt_, st_);
        }
        k_swiglu_q8<<<dim3(nb(F), nt_), 256, 0, st_>>>(gu, gu + F, 2 * F, F, (Q8B *) fq_.p, nullptr);
    }
    mvq(Dn, fq_.p, out, c_.n_embd);
}

// the routed experts of xq_ (router on xn_): dn_ rows, sel_ the ids and weights; moe_srow_ set when the rows are grouped
void Flint::moe(const std::string & p) {
    const FlintConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, T = nt_;
    static const bool fast_route = !getenv("G9_FLINT_FROUTE") || atoi(getenv("G9_FLINT_FROUTE")) != 0;
    int * ids = sel_.as<int>();
    float * wts = (float *) (ids + (size_t) T_ * 32);
    if (T == 1 && fast_route && L_[cur_il_].rb.p && flint_fuse())
        k_mv_bf16_route<<<(c.n_expert + 3) / 4, 256, 0, st_>>>((const uint16_t *) L_[cur_il_].rb.p, xn_.as<float>(), route_.as<float>(), E, c.n_expert, K,
                                                               c.weights_scale, ids, wts, gcnt_.as<unsigned>() + FLINT_VB * c.n_head_kv);
    else {
        if ((T == 1 || vb_) && fast_route && L_[cur_il_].rb.p) k_mv_bf16<<<dim3((c.n_expert + 3) / 4, T), 256, 0, st_>>>((const uint16_t *) L_[cur_il_].rb.p, xn_.as<float>(), route_.as<float>(), E, c.n_expert);
        else mvd(V(p + "ffn_gate_inp.weight"), E, c.n_expert, xn_.as<float>(), route_.as<float>());
        if (fast_route) k_route_w<<<T, 64, 0, st_>>>(route_.as<float>(), nullptr, c.n_expert, K, c.weights_scale, ids, wts);
        else k_route<<<T, 256, 0, st_>>>(route_.as<float>(), nullptr, c.n_expert, K, c.weights_scale, ids, wts);
    }
    const DevMat & Wg = M(p + "ffn_gate_exps.weight"), & Wu = M(p + "ffn_up_exps.weight"), & Wd = M(p + "ffn_down_exps.weight");
    float * gu = gu_.as<float>();
    moe_srow_ = false;
    if (vb_) {   // verify batch: the T K (token, slot) rows in the decode's grouped launches, ids on the device
        const int nz = T * K;
        k_rep_q8<<<nz, 256, 0, st_>>>((const uint32_t *) xq_.p, (int) (q8_bytes(E) / 4), K, (uint32_t *) yg_.p);
        if (!mv_q8_ids2(Wg, Wu, ids, nz, yg_.p, E / QK8, gu, gu + F, 2 * F, st_)) {
            if (!mv_q8_ids(Wg, ids, nz, yg_.p, E / QK8, gu, 2 * F, st_) || !mv_q8_ids(Wu, ids, nz, yg_.p, E / QK8, gu + F, 2 * F, st_))
                throw std::runtime_error("flint: no grouped kernel for " + p + "ffn_gate/up_exps");
        }
        k_swiglu_q8s<<<nz, 256, 0, st_>>>(gu, gu + F, 2 * F, F, (Q8B *) hq_.p, rsc_.as<float>(), nullptr);
        if (!mv_q8_ids(Wd, ids, nz, hq_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("flint: no grouped kernel for " + p + "ffn_down_exps");
        return;
    }
    if (T == 1) {   // decode: the K experts at once, their ids read on the device
        if (!mv_q8_ids2(Wg, Wu, ids, K, xq_.p, 0, gu, gu + F, 2 * F, st_)) {
            if (!mv_q8_ids(Wg, ids, K, xq_.p, 0, gu, 2 * F, st_) || !mv_q8_ids(Wu, ids, K, xq_.p, 0, gu + F, 2 * F, st_))
                throw std::runtime_error("flint: no grouped kernel for " + p + "ffn_gate/up_exps");
        }
        // the shared expert's gate / up now, one swiglu launch for the routed rows and the shared row, both downs
        const int Fs = c.shexp_ff;
        float * gs = fg_.as<float>();
        if (flint_fuse() && Fs > 0 && mv_q8_pair(M(p + "ffn_gate_shexp.weight"), xq_.p, gs, M(p + "ffn_up_shexp.weight"), xq_.p, gs + Fs, st_)) {
            k_swiglu2_q8<<<K + nb(Fs), 256, 0, st_>>>(gu, gu + F, 2 * F, F, (Q8B *) hq_.p, rsc_.as<float>(), K, gs, gs + Fs, Fs, (Q8B *) fq_.p);
            if (!mv_q8_ids(Wd, ids, K, hq_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("flint: no grouped kernel for " + p + "ffn_down_exps");
            mvq(M(p + "ffn_down_shexp.weight"), fq_.p, sh_.as<float>(), E);
            shexp_done_ = true;
            return;
        }
        k_swiglu_q8s<<<K, 256, 0, st_>>>(gu, gu + F, 2 * F, F, (Q8B *) hq_.p, rsc_.as<float>(), nullptr);
        if (!mv_q8_ids(Wd, ids, K, hq_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("flint: no grouped kernel for " + p + "ffn_down_exps");
        return;
    }
    // prefill: the ids to the host, the T K (token, slot) pairs grouped by expert into rows (each expert's rows padded
    // to 8); each matrix runs once on all the rows: MMQ items, the items kernel, or a launch an expert
    const int ns = T * K, PAD = 8;
    hids_.resize(ns);
    G9_CK(hipMemcpyAsync(hids_.data(), ids, (size_t) ns * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    std::vector<int> cnt(c.n_expert, 0), off(c.n_expert + 1, 0);
    for (int i = 0; i < ns; ++i) {
        if (hids_[i] < 0 || hids_[i] >= c.n_expert) throw std::runtime_error("flint: router gave expert id " + std::to_string(hids_[i]) + " in " + p);
        ++cnt[hids_[i]];
    }
    for (int e = 0; e < c.n_expert; ++e) off[e + 1] = off[e] + (cnt[e] + PAD - 1) / PAD * PAD;
    const int nr = off[c.n_expert];
    if (nr > rows_max_) throw std::runtime_error("flint: moe rows");
    // host layout: [row -> token][slot -> row][gate items][up items][down items] (items: int pairs)
    const DevMat * Ws[3] = {&Wg, &Wu, &Wd};
    int mode[3], ncol[3];   // 2 MMQ (ncol rows an item), 1 items kernel (ncol rows), 0 a launch an expert
    for (int j = 0; j < 3; ++j) {
        const int mc = mv_mmq_cols(*Ws[j]), it = mv_q8_items_nt(*Ws[j]);
        if (mc > 0) { mode[j] = 2; ncol[j] = mc; }
        else if (it > 0 && PAD % it == 0) { mode[j] = 1; ncol[j] = it; }
        else { mode[j] = 0; ncol[j] = 0; }
    }
    if (getenv("G9_FLINT_MODES")) {   // debug: which path each expert matrix takes in prefill
        static int shown = 0;
        if (shown++ < c.n_layer)
            fprintf(stderr, "flint moe %s: gate %s mode %d/%d, up %s mode %d/%d, down %s mode %d/%d (rem %d)\n", p.c_str(), ggml_type_name(Wg.L.type), mode[0], ncol[0],
                    ggml_type_name(Wu.L.type), mode[1], ncol[1], ggml_type_name(Wd.L.type), mode[2], ncol[2], (int) Wd.L.rem);
    }
    hrow_tok_.assign((size_t) rows_max_ + ns + 3 * 2 * rows_max_, 0);
    int * h_tok = hrow_tok_.data(), * h_srow = h_tok + rows_max_;
    std::vector<int> fill(off.begin(), off.end() - 1);
    for (int i = 0; i < ns; ++i) { const int r = fill[hids_[i]]++; h_tok[r] = i / K; h_srow[i] = r; }
    int nit[3] = {0, 0, 0}, ito[3];
    int * hp = h_srow + ns;
    for (int j = 0; j < 3; ++j) {
        ito[j] = (int) (hp - hrow_tok_.data());
        if (mode[j])
            for (int e = 0; e < c.n_expert; ++e)
                for (int r = off[e]; r < off[e + 1]; r += ncol[j]) {
                    hp[2 * nit[j]] = mode[j] == 2 ? e | std::min(ncol[j], off[e + 1] - r) << 16 : e; hp[2 * nit[j] + 1] = r; ++nit[j];
                }
        hp += 2 * nit[j];
    }
    const size_t nint = (size_t) (hp - hrow_tok_.data());
    int * d = rows_.as<int>();
    G9_CK(hipMemcpyAsync(d, hrow_tok_.data(), nint * 4, hipMemcpyHostToDevice, st_));
    const int nwe = (int) (q8_bytes(E) / 4), nwf = (int) (q8_bytes(F) / 4);
    k_gather<<<nr, 256, 0, st_>>>((const uint32_t *) xq_.p, d, nwe, (uint32_t *) yg_.p);
    auto run_mat = [&](int j, const void * y, int64_t ys, int yw, float * out, int64_t os) {
        const DevMat & W = *Ws[j];
        if (mode[j] == 2) mv_mmq_items(W, d + ito[j], nit[j], y, ys, out, os, st_);
        else if (mode[j] == 1) mv_q8_items(W, d + ito[j], nit[j], y, ys, out, os, st_);
        else
            for (int e = 0; e < c.n_expert; ++e)
                if (cnt[e]) mv_q8(W, e, (const char *) y + (size_t) off[e] * yw * 4, ys, out + (size_t) off[e] * os, os, cnt[e], st_);
    };
    run_mat(0, yg_.p, E / QK8, nwe, gu, 2 * F);
    run_mat(1, yg_.p, E / QK8, nwe, gu + F, 2 * F);
    k_swiglu_q8s<<<nr, 256, 0, st_>>>(gu, gu + F, 2 * F, F, (Q8B *) hq_.p, rsc_.as<float>(), nullptr);
    run_mat(2, hq_.p, F / QK8, nwf, dn_.as<float>(), E);
    moe_srow_ = true;
}

void Flint::layer(int il) {
    const FlintConfig & c = c_;
    const Layer & ly = L_[il];
    cur_il_ = il;
    const std::string p = "blk." + std::to_string(il) + ".";
    const int E = c.n_embd, H = c.n_head, HK = c.n_head_kv, D = c.head_dim, T = nt_;
    // attention: norm, q k v, per-head norms + RoPE + cache, attention with sinks, output projection
    if (!norm_ready_) k_add_rms_q8<<<dim3(nb(E), T), 256, 0, st_>>>(h_.as<float>(), nullptr, nullptr, V(p + "attn_norm.weight"), xn_.as<float>(), (Q8B *) xq_.p, E, c.eps);
    norm_ready_ = false;
    mvq(M(p + "attn_q.weight"), xq_.p, q_.as<float>(), H * D);
    if (T > 1 || !mv_q8_pair(M(p + "attn_k.weight"), xq_.p, k_.as<float>(), M(p + "attn_v.weight"), xq_.p, v_.as<float>(), st_)) {
        mvq(M(p + "attn_k.weight"), xq_.p, k_.as<float>(), HK * D);
        mvq(M(p + "attn_v.weight"), xq_.p, v_.as<float>(), HK * D);
    }
    const float ts = powf(c.rope_base, -2.0f / D);
    const bool use_fold = kv_fold_ && !ly.swa && !ly.rope && il < (int) fold_kv_.size() && fold_kv_[il];
    const FoldKvLayout hot_lay{(size_t) D, (size_t) ly.rows * (size_t) D};
    const FoldKvLayout pf_lay{(size_t) D, (size_t) o_.n_ctx * (size_t) D};
    const float scale = 1.0f / sqrtf((float) D);
    const float * sink = V(p + "attn_sinks.weight");

    if (use_fold && T == 1 && !dpos_) {
        FoldKvCache::wait_prefill_ingest(st_);
        const int slot = fold_hot_slot(n_past_, FOLD_HOT_SINK_CAP);
        k_qkv<<<dim3(H + 2 * HK, 1), 128, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(p + "attn_q_norm.weight"), V(p + "attn_k_norm.weight"),
                                                    H, HK, c.eps, 0, ts, (__half *) ly.k.p, (__half *) ly.v.p, slot, 0, ly.rows, nullptr);
        fold_kv_[il]->ingest((const __half *) ly.k.p, (const __half *) ly.v.p, n_past_, st_, true, hot_lay);
        if (fold_kv_[il]->decode_attn(q_.as<float>(), (const __half *) ly.k.p, (const __half *) ly.v.p,
                                      nullptr, at_.as<float>(), n_past_ + 1, scale, st_, true, hot_lay, sink)) {
            quantize_q8_1(at_.as<float>(), oq_.p, (int64_t) H * D, 1, st_);
        } else {
            k_attn<false><<<dim3(H, 1, 1), 256, 0, st_>>>(q_.as<float>(), (const __half *) ly.k.p, (const __half *) ly.v.p, H / HK, n_past_, 0,
                0, ly.rows, sink, scale, at_.as<float>(), (Q8B *) oq_.p, nullptr, att_smin_, nullptr, nullptr);
        }
    } else {
        __half * k_dst = use_fold ? (__half *) fold_pf_k_.p : (__half *) ly.k.p;
        __half * v_dst = use_fold ? (__half *) fold_pf_v_.p : (__half *) ly.v.p;
        const int kv_rows = use_fold ? o_.n_ctx : ly.rows;
        if (use_fold) FoldKvCache::wait_prefill_ingest(st_);
        k_qkv<<<dim3(H + 2 * HK, T), 128, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(p + "attn_q_norm.weight"), V(p + "attn_k_norm.weight"),
                                                    H, HK, c.eps, ly.rope ? 1 : 0, ts, k_dst, v_dst, n_past_, ly.ring, kv_rows, dpos_);
        const int nswa = ly.swa ? c.n_swa : 0;
        static const int pf_attn = getenv("G9_FLINT_PFA") ? atoi(getenv("G9_FLINT_PFA")) : 1;
        int pf_past = n_past_;
        if (use_fold && n_past_ > 0) {
            if (T > 1 && !vb_ && pf_attn) {
                pf_past = fold_kv_[il]->materialize_sparse_prefill(
                    q_.as<float>(), false, k_dst, v_dst, (const __half *) ly.k.p, (const __half *) ly.v.p,
                    n_past_, T, scale, st_, pf_lay, hot_lay, 0, 0, all_);
            } else {
                fold_kv_[il]->materialize_prefill(k_dst, v_dst, (const __half *) ly.k.p, (const __half *) ly.v.p,
                                                  n_past_, st_, pf_lay, hot_lay);
            }
        }
        if (use_fold) {
            fold_kv_[il]->ingest_prefill(k_dst, v_dst, (__half *) ly.k.p, (__half *) ly.v.p,
                                         n_past_, T, st_, pf_lay, hot_lay,
                                         (pf_past < n_past_) ? pf_past : -1);
        }
        // decode past G9_FLINT_DA_MIN keys (default 3000; MI50 UD-Q4 tg at depth 2048 / 8192: off 115.6 / 103.8, 3000 115.5 / 107.7 tok/s; depth 32768: 70.5 -> 91.5): k_attn_gq (each K / V row read once for the 8 q heads of its kv
        // head); its grid has the most splits the layer can use (the blocks past the position's split count return)
        const int da_min = flint_da_min();
        const int nk_now = ly.swa ? std::min(n_past_ + 1, c.n_swa) : n_past_ + 1;
        // a verify batch (2 .. 8 tokens). G9_FLINT_VBGQ: 2 (default) the decode's kernel for each layer (k_attn below
        // G9_FLINT_DA_MIN keys, k_attn_gq a token a grid z above: the same arithmetic as one token a step), 1 k_attn_gq for every
        // layer, 0 k_attn. G9_FLINT_VT: 2 k_attn_vt where the decode would take k_attn_gq, 1 for every layer, 0 off
        static const int vbgq = getenv("G9_FLINT_VBGQ") ? atoi(getenv("G9_FLINT_VBGQ")) : 2;
        static const int vbvt = getenv("G9_FLINT_VT") ? atoi(getenv("G9_FLINT_VT")) : 0;
        if (vb_ && vpb_.p && H == 32 && HK == 4 && D == 128 && (vbvt == 1 || (vbvt == 2 && nk_now > da_min))) {
            const int nkv = nswa && n_past_ >= nswa - T ? nswa : n_past_ + T;
            k_attn_vt<<<dim3(HK, vt_ns(nkv)), 256, 0, st_>>>(q_.as<float>(), k_dst, v_dst, T, n_past_, nswa, ly.ring, kv_rows,
                                                             scale, sink, at_.as<float>(), (Q8B *) oq_.p, vpb_.as<float>(), vcnt_.as<unsigned>());
        } else if (H == 8 * HK && (vb_ ? vbgq == 1 || (vbgq == 2 && nk_now > da_min) : T == 1 && nk_now > da_min)) {
            k_attn_gq<8><<<dim3(HK, gq_ns(ly.swa ? c.n_swa : o_.n_ctx), T), 256, 0, st_>>>(q_.as<float>(), k_dst, v_dst,
                n_past_, nswa, ly.ring, kv_rows, scale, sink, at_.as<float>(), (Q8B *) oq_.p, gpb_.as<float>(), gcnt_.as<unsigned>(), dpos_);
        } else if (T == 1 || vb_ || !pf_attn) {
            const bool sp = (T == 1 || vb_) && !ly.swa && att_sp_ > 1 && n_past_ + T > att_smin_;   // the kernel splits a token past att_smin_ keys
            if (sp)
                k_attn<true><<<dim3(H, T, att_sp_), 256, 0, st_>>>(q_.as<float>(), k_dst, v_dst, H / HK, n_past_, nswa,
                    ly.ring, kv_rows, sink, scale, at_.as<float>(), (Q8B *) oq_.p, dpos_, att_smin_, apart_.as<float>(), acnt_.as<unsigned>());
            else
                k_attn<false><<<dim3(H, T, 1), 256, 0, st_>>>(q_.as<float>(), k_dst, v_dst, H / HK, n_past_, nswa,
                    ly.ring, kv_rows, sink, scale, at_.as<float>(), (Q8B *) oq_.p, dpos_, att_smin_, nullptr, nullptr);
        } else {
            static const bool pf2 = !getenv("G9_FLINT_PF2") || atoi(getenv("G9_FLINT_PF2")) != 0;
            if (pf2) {
                k_attn_pf2<<<dim3(HK, (T + PF2_TQ - 1) / PF2_TQ), PF2_THREADS, 0, st_>>>(q_.as<float>(), k_dst, v_dst, H, T,
                    pf_past, nswa, ly.ring, kv_rows, sink, scale, at_.as<float>());
            } else {
                constexpr int TQ = 8, KT = 32;
                k_attn_pf<TQ, KT, 8><<<dim3(HK, (T + TQ - 1) / TQ), 256, 0, st_>>>(q_.as<float>(), k_dst, v_dst, H, T,
                    pf_past, nswa, ly.ring, kv_rows, sink, scale, at_.as<float>());
            }
            quantize_q8_1(at_.as<float>(), oq_.p, (int64_t) H * D, T, st_);
        }
    }
    static const bool nanchk = getenv("G9_FLINT_NAN") != nullptr;   // debug: the first non-finite value, by stage
    auto chk = [&](const char * what, const float * x, size_t n) {
        if (!nanchk) return;
        std::vector<float> hv(n);
        G9_CK(hipMemcpyAsync(hv.data(), x, n * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(hv[i])) { fprintf(stderr, "flint: non-finite %s layer %d token %zu index %zu (T %d)\n", what, il, i / (n / T), i % (n / T), T); exit(3); }
    };
    chk("q", q_.as<float>(), (size_t) T * H * D);
    chk("attention", at_.as<float>(), (size_t) T * H * D);
    mvq(M(p + "attn_output.weight"), oq_.p, ao_.as<float>(), E);
    chk("attn_output", ao_.as<float>(), (size_t) T * E);
    // ffn_inp = attention + input; its norm -> xn_ / xq_
    k_add_rms_q8<<<dim3(nb(E), T), 256, 0, st_>>>(ao_.as<float>(), h_.as<float>(), h2_.as<float>(), V(p + "ffn_norm.weight"), xn_.as<float>(), (Q8B *) xq_.p, E,
                                     c.eps);
    if (!ly.moe) {
        ffn(p, "", c.n_ff, sh_.as<float>());
        if (T == 1 && flint_frms()) { moe_rms(il, nullptr, 0, nullptr); return; }
        k_moe_out<<<dim3(nb(E), T), 256, 0, st_>>>(nullptr, 0, E, nullptr, nullptr, nullptr, sh_.as<float>(), h2_.as<float>(), h_.as<float>());
        return;
    }
    chk("ffn_norm", xn_.as<float>(), (size_t) T * E);
    moe(p);   // routed experts -> dn_ (router on xn_, ids / weights in sel_)
    if (nanchk && T > 1) {   // the rows the tokens use
        std::vector<int> sr((size_t) T * c.n_expert_used);
        if (moe_srow_) G9_CK(hipMemcpyAsync(sr.data(), rows_.as<int>() + rows_max_, sr.size() * 4, hipMemcpyDeviceToHost, st_));
        else for (size_t i = 0; i < sr.size(); ++i) sr[i] = (int) i;   // a verify batch: (token, slot) rows in order
        std::vector<float> dv((size_t) rows_max_ * E), gv((size_t) rows_max_ * 2 * c.expert_ff);
        G9_CK(hipMemcpyAsync(dv.data(), dn_.p, dv.size() * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipMemcpyAsync(gv.data(), gu_.p, gv.size() * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (size_t i = 0; i < sr.size(); ++i) {
            const int r = sr[i];
            for (int j = 0; j < 2 * c.expert_ff; ++j) if (!std::isfinite(gv[(size_t) r * 2 * c.expert_ff + j])) { fprintf(stderr, "flint: non-finite gate/up layer %d token %zu slot %zu row %d col %d (%s / %s)\n", il, i / c.n_expert_used, i % c.n_expert_used, r, j, ggml_type_name(M(p + "ffn_gate_exps.weight").L.type), ggml_type_name(M(p + "ffn_up_exps.weight").L.type)); exit(3); }
            for (int j = 0; j < E; ++j) if (!std::isfinite(dv[(size_t) r * E + j])) { fprintf(stderr, "flint: non-finite down layer %d token %zu row %d (%s)\n", il, i / c.n_expert_used, r, ggml_type_name(M(p + "ffn_down_exps.weight").L.type)); exit(3); }
        }
    }
    if (!shexp_done_) ffn(p, "_shexp", c.shexp_ff, sh_.as<float>());
    shexp_done_ = false;
    chk("shexp", sh_.as<float>(), (size_t) T * E);
    if (T == 1 && flint_frms()) { moe_rms(il, dn_.as<float>(), c.n_expert_used, (const float *) (sel_.as<int>() + (size_t) T_ * 32)); return; }
    const int * srow = moe_srow_ ? rows_.as<int>() + rows_max_ : nullptr;
    k_moe_out<<<dim3(nb(E), T), 256, 0, st_>>>(dn_.as<float>(), c.n_expert_used, E, (const float *) (sel_.as<int>() + (size_t) T_ * 32), srow,
                                               rsc_.as<float>(), sh_.as<float>(), h2_.as<float>(), h_.as<float>());
}

// decode: layer il's output h_ = h2_ + (experts + shared) and the next layer's attention norm (the output norm after
// the last layer) in one launch; the next norm is then skipped (norm_ready_)
void Flint::moe_rms(int il, const float * dn, int K, const float * w) {
    const FlintConfig & c = c_;
    const int E = c.n_embd;
    const float * wn = il + 1 < c.n_layer ? V("blk." + std::to_string(il + 1) + ".attn_norm.weight") : V("output_norm.weight");
    k_moe_rms_q8<<<(E + 1023) / 1024, 1024, 0, st_>>>(dn, K, E, w, rsc_.as<float>(), sh_.as<float>(), h2_.as<float>(), h_.as<float>(), wn, xn_.as<float>(),
                                         (Q8B *) xq_.p, c.eps);
    norm_ready_ = true;
}

void Flint::run(int nt, bool all) {
    const FlintConfig & c = c_;
    const int E = c.n_embd;
    nt_ = nt; all_ = all;
    vb_ = !kv_fold_ && nt > 1 && nt <= FLINT_VB && flint_vb();
    norm_ready_ = shexp_done_ = false;
    const bool slim_on = kv_fold_ && fold_kv_slim_enabled();
    if (slim_on && (int) slim_past_.size() != c.n_layer) slim_past_.assign(c.n_layer, n_past_);
    const bool do_slim = slim_on && !all && !vb_ && nt >= 256;
    const int slim_start = fold_kv_slim_start_layer(c.n_layer);
    int nt_cur = nt;
    const int saved_past = n_past_;
    for (int il = 0; il < c.n_layer; ++il) {
        if (do_slim && il == slim_start) {
            nt_cur = fold_kv_slim_compact(h_.as<float>(), h_.as<float>(), nt_cur, E, saved_past,
                                          fold_kv_slim_keep_ratio(), st_);
            nt_ = nt_cur;
            norm_ready_ = false;
        }
        n_past_ = slim_on ? slim_past_[il] : saved_past;
        layer(il);
        if (slim_on) slim_past_[il] += nt_cur;
    }
    n_past_ = saved_past;
    const float * x = all ? h_.as<float>() : h_.as<float>() + (size_t) (nt_cur - 1) * E;
    nt_ = all ? nt_cur : 1;
    if (norm_ready_) { norm_ready_ = false; mvq(M("output.weight"), xq_.p, logit_.as<float>(), c.n_vocab); return; }
    k_add_rms_q8<<<dim3(nb(E), nt_), 256, 0, st_>>>(x, nullptr, nullptr, V("output_norm.weight"), xn_.as<float>(), (Q8B *) xq_.p, E, c.eps);
    mvq(M("output.weight"), xq_.p, logit_.as<float>(), c.n_vocab);
}

const float * Flint::forward(const int * toks, int nt, bool all) {
    if (all && nt > 1 && !o_.all_logits && nt > o_.spec_rows) throw std::runtime_error("flint: forward(all) of several tokens needs FlintOptions.all_logits or spec_rows");
    if (nt < 1 || nt > T_) throw std::runtime_error("flint: forward of 1 .. n_ubatch tokens");
    if (n_past_ + nt > o_.n_ctx) throw std::runtime_error("flint: context full");
    hw_ = std::max(hw_, n_past_ + nt);
    const int E = c_.n_embd;
    // decode as one graph launch (dgraph.h), G9_FLINT_GRAPH=1, default off: Flint's decode is GPU bound on the MI50, the
    // graph measured no faster (512 tokens: 127.3 tok/s without, 126.7 with). The row and the position are written to
    // mapped pinned memory and read by the graph (k_take_in); the kernels read the position from the device.
    static const bool use_graph = DGraphs::enabled() && getenv("G9_FLINT_GRAPH") && atoi(getenv("G9_FLINT_GRAPH")) != 0 && !getenv("G9_FLINT_NAN");
    // G9_FLINT_GWARM (default 1): the first decode of a variant runs without the graph, the capture comes on the next
    static const bool gwarm = !getenv("G9_FLINT_GWARM") || atoi(getenv("G9_FLINT_GWARM")) != 0;
    const int gv = att_sp_ > 1 && n_past_ + 1 > att_smin_ ? 1 : 0;
    bool graph_ok = nt == 1 && !all && use_graph && !kv_fold_;
    if (graph_ok && gwarm && !dg_.has(DGraphs::key(1, gv)) && !(warmed_ & (1u << gv))) { warmed_ |= 1u << gv; graph_ok = false; }
    if (graph_ok) {
        embed_row(f_, *emb_, toks[0], pin_);
        std::memcpy(pin_ + E, &n_past_, sizeof(int));
        const bool sp = gv == 1;
        dpos_ = (const int *) (stg_.as<float>() + E);
        dg_.launch(DGraphs::key(1, sp ? 1 : 0), st_, [&] {
            // the graph's first kernel reads the row and the position from the mapped, coherent pinned buffer (a
            // hipMemcpyAsync from host memory is not ordered before a replayed graph on ROCm, even pinned: dgraph.h rule 3)
            k_take_in<<<nb(E + 1), 256, 0, st_>>>(pind_, h_.as<float>(), (int *) (stg_.as<float>() + E), E);
            run(1, false);
        });
        // a hipMemcpyAsync after a replayed graph is not ordered after its kernels either on ROCm 7.10 (logits_to_host
        // read a half-written row: KLD 0.43 instead of 0.018); the caller needs the logits now anyway
        G9_CK(hipStreamSynchronize(st_));
        dpos_ = nullptr;
        n_past_ += 1;
        nt_ = 1;   // run() did not run on a replay
        return logit_.as<float>();
    }
    for (int t = 0; t < nt; ++t) embed_row(f_, *emb_, toks[t], hrow_.data() + (size_t) t * E);
    const size_t bytes = (size_t) nt * E * 4;
    if (bytes > 64 * 1024) upload_pageable(h_.p, hrow_.data(), bytes, st_);
    else G9_CK(hipMemcpyAsync(h_.p, hrow_.data(), bytes, hipMemcpyHostToDevice, st_));
    run(nt, all);
    n_past_ += nt;
    return logit_.as<float>();
}

void Flint::logits_to_host(float * out) const {
    const size_t row = (size_t) (all_ ? nt_ - 1 : 0) * c_.n_vocab;
    G9_CK(hipMemcpyAsync(out, logit_.as<float>() + row, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Flint::logits_to_host(float * out, int t) const {
    G9_CK(hipMemcpyAsync(out, logit_.as<float>() + (size_t) t * c_.n_vocab, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Flint::topk_to_host(int K, int32_t * ids, float * vals) {
    std::vector<float> lg(c_.n_vocab);
    logits_to_host(lg.data());
    std::vector<int> ix(c_.n_vocab);
    std::iota(ix.begin(), ix.end(), 0);
    K = std::max(1, std::min(K, 64));
    std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; ++k) { ids[k] = ix[k]; vals[k] = lg[ix[k]]; }
}

} // namespace g9
