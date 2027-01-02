#include "place.h"
#include "ple.h"
#include "session.hpp"
#include "graph122.h"
#include <climits>
// Qwen3.8 plain decode graph. Small ops follow ggml-cuda's formulas (rms_norm rsqrtf, softplus log1pf with the
// 20 threshold, silu x / (1 + exp(-x)), rope powf(theta_scale, i)) so the KLD gate measures our kernels, not formula
// drift. Order of a layer, from llama.cpp src/models/qwen35.cpp:
//   x += mixer(rms(x) * attn_norm); x += mlp(rms(x) * post_attention_norm); logits = output(rms(x) * output_norm)
#include "qwen35.h"
#include "../clef/clef.h"
#include "gemm.h"
#include "../qwen4-35b-a3b/dflash2.h"
#include <cstdio>
#include <cstdlib>
#include "device.h"
#include "fast.h"
#include "fast_layout.h"
#include "fit.h"
#include "r19.h"
#include "r23_qgrid.h"
#include "r23_tail4.h"
#include "upload.h"
#include "wait_limit.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <linux/io_uring.h>
#include <cerrno>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"
#include "short330.h"
namespace g9 {
static thread_local const float* near330=nullptr;   // set by mtp_upload when the rows stay in host memory
 static thread_local short330::Seen seen330;
 thread_local bool full330 = false;   // the next pass computes every score, not only what its two best need
 thread_local int redo330 = 0; }      // rows of the last pass whose scores are all wanted after the short read
namespace g9 { static bool q4_opt(const char * name); }
#include "../qwen4-35b-a3b/qwen4_plain_dense.inc"

namespace g9 {
static void kvh_report();   // qwen4_qsa.inc

static bool q4_opt(const char * name) {
    const char * v = getenv(name);
    return v && !strcmp(v, "1");
}
// Read at first use, not at program start: G9_FAST (fast.h) fills these in when the model is known.
// G9_FAST_SPLIT (default 1): a layer split runs 2.2.2's fast kernels too, but for the fused commit (its two states are on two cards)
// and the copied draft head. None of them waits between blocks.
static bool fast_split() { static const bool on = !getenv("G9_FAST_SPLIT") || atoi(getenv("G9_FAST_SPLIT")) != 0; return on; }
static bool q4_r17_commit() { static const bool on = q4_opt("G9_R17_COMMIT"); return on; }
static bool q4_r17_attn() { static const bool on = q4_opt("G9_R17_ATTN"); return on; }
static bool q4_r17_kv() { static const bool on = q4_opt("G9_R17_KV"); return on; }
static bool q4_r13_attn() { static const bool on = q4_opt("G9_R13_ATTN"); return on; }
static bool r13_gdn() { static const bool on = q4_opt("G9_R13_GDN"); return on; }
static bool r19_ic() { static const bool on = q4_opt("G9_R19_IC"); return on; }
static bool r20_gdn() { static const bool on = q4_opt("G9_R20_GDN"); return on; }
static bool r20_attn() { static const bool on = q4_opt("G9_R20_ATTN"); return on; }

struct block_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml q8_1 (36 bytes)
static_assert(sizeof(block_q8_1) == 36, "q8_1");

// ---------------------------------------------------------------- kernels

template <int BS>
static __device__ __forceinline__ float block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// GDN output gate of the gated norm: silu(z) (qwen35 / qwen35moe) or sigmoid(z) (qwen4exp, build_norm_gated). Set once
// by the constructor (hipMemcpyToSymbol); k_gated_norm, k_gdn_head, k_gdn_head_n, k_gdn_pf_post read it.
__constant__ int g9_gdn_sig;
static __device__ __forceinline__ float gdn_gate(float z) { return g9_gdn_sig ? 1.0f / (1.0f + expf(-z)) : z / (1.0f + expf(-z)); }

// y = x * rsqrt(mean(x^2) + eps) * w; one block per row
template <int BS>
__global__ void k_rmsnorm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps,
                          int64_t xs, int64_t ys) {
    __shared__ float sh[BS / 64];
    const float * xr = x + blockIdx.x * xs;
    float * yr = y + blockIdx.x * ys;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += BS) s += xr[i] * xr[i];
    s = block_sum<BS>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += BS) yr[i] = w ? scale * xr[i] * w[i] : scale * xr[i];
}

// xo = t + xi (t may be null: xo unused); y = xo * rsqrt(mean(xo^2) + eps) * w, written fp32 and as q8_1 (ggml-cuda
// quantize_q8_1 math). Every block computes the full sum of squares in the same order (so all agree) and writes its
// own BS elements; xi and xo are different buffers, so no block reads what another wrote.
template <int BS, bool PF = true>
__global__ void __launch_bounds__(BS) k_add_norm_q8(const float * __restrict__ xi, const float * __restrict__ t, float * __restrict__ xo,
                                                    const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ yq, int n, float eps) {
    __shared__ float sh[BS / 64];
    {   // row blockIdx.y (forward_n: a token a row)
        const int64_t ro = (int64_t) blockIdx.y * n;
        xi += ro; if (t) t += ro; xo += ro; y += ro; yq += ro / 32;
    }
    float s = 0.0f;
    if (PF) {   // the loads of U strides issued before the adds: the same sums in the same order (kernel lab 5)
        constexpr int U = (8192 + BS - 1) / BS;
        float a[U], b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * BS; a[u] = i < n ? xi[i] : 0.0f; b[u] = i < n && t ? t[i] : 0.0f; }
#pragma unroll
        for (int u = 0; u < U; ++u) if (threadIdx.x + u * BS < n) { const float v = t ? b[u] + a[u] : a[u]; s += v * v; }
        for (int i = threadIdx.x + U * BS; i < n; i += BS) { const float v = t ? t[i] + xi[i] : xi[i]; s += v * v; }
    } else
        for (int i = threadIdx.x; i < n; i += BS) { const float v = t ? t[i] + xi[i] : xi[i]; s += v * v; }
    s = block_sum<BS>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    const int i = blockIdx.x * BS + threadIdx.x;   // n % 32 == 0: whole 32-groups are in or out
    if (i >= n) return;
    const float v = t ? t[i] + xi[i] : xi[i];
    if (t) xo[i] = v;
    const float yi = scale * v * w[i];
    y[i] = yi;
    float amax = fabsf(yi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

// ggml_ssm_conv + silu for one token: window = [state (kernel-1, oldest first), x]; state shifts by one
__global__ void k_conv_step(const float * __restrict__ x, float * __restrict__ state, const float * __restrict__ cw,
                            float * __restrict__ out, int C, int KC) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[8];
    for (int i = 0; i < KC - 1; ++i) win[i] = state[c * (KC - 1) + i];
    win[KC - 1] = x[c];
    float s = 0.0f;
    for (int i = 0; i < KC; ++i) s += win[i] * cw[c * KC + i];
    out[c] = s / (1.0f + expf(-s));
    for (int i = 0; i < KC - 1; ++i) state[c * (KC - 1) + i] = win[i + 1];
}

// build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrt(n)); one block (n threads) per head
__global__ void k_l2norm(float * __restrict__ x, int n, float eps) {
    __shared__ float sh[4];
    float * xr = x + (int64_t) blockIdx.x * n;
    const float v = threadIdx.x < n ? xr[threadIdx.x] : 0.0f;
    float s = v * v;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x + 63) / 64; ++i) s += sh[i];
    const float scale = rsqrtf(s / n + eps / n);
    if (threadIdx.x < n) xr[threadIdx.x] = (v * scale) * (1.0f / sqrtf((float) n));
}

// gate g = softplus(alpha + dt_bias) * ssm_a ; beta = sigmoid(beta). alpha/beta come as ka/kb split-K partials (H apart).
__global__ void k_gdn_gates(const float * __restrict__ alpha, const float * __restrict__ beta, const float * __restrict__ dt,
                            const float * __restrict__ a, float * __restrict__ g, float * __restrict__ b, int H, int ka, int kb) {
    const int h = threadIdx.x;
    if (h >= H) return;
    float al = 0.0f, be = 0.0f;
    for (int i = 0; i < ka; ++i) al += alpha[i * H + h];
    for (int i = 0; i < kb; ++i) be += beta[i * H + h];
    const float x = al + dt[h];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    g[h] = sp * a[h];
    b[h] = 1.0f / (1.0f + expf(-be));
}

// ggml_gated_delta_net, one token, ggml-cuda's decode layout and formula (gated_delta_net_cuda, !KDA):
// state M[h][col][i] (= S[i][col]); 16 lanes own one column, 8 values each; 4 columns per wave, 4 waves per block.
//   kv = M[col]·k; delta = (v[col] - exp(g) kv) beta; M[col] = exp(g) M[col] + k delta; out[col] = (M[col]·q) scale
template <int SV>
__global__ void __launch_bounds__(256) k_gdn_step(float * __restrict__ S, const float * __restrict__ qc, const float * __restrict__ kc,
                                                  const float * __restrict__ vc, const float * __restrict__ g, const float * __restrict__ beta,
                                                  float * __restrict__ out, int Hk, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC;
    const int h = blockIdx.x, hk = h % Hk;
    const int lane = threadIdx.x % 64, cw = lane / LPC, lc = lane % LPC;
    const int col = (blockIdx.y * 4 + threadIdx.x / 64) * 4 + cw;
    float * row = S + ((int64_t) h * SV + col) * SV;
    const float * q = qc + hk * SV, * k = kc + hk * SV;
    float m[RPL], kr[RPL], qr[RPL];
#pragma unroll
    for (int r = 0; r < RPL; ++r) { const int i = r * LPC + lc; m[r] = row[i]; kr[r] = k[i]; qr[r] = q[i]; }
    const float eg = expf(g[h]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; ++r) kv += m[r] * kr[r];
#pragma unroll
    for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
    const float delta = (vc[h * SV + col] - eg * kv) * beta[h];
    float at = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + kr[r] * delta; at += m[r] * qr[r]; }
#pragma unroll
    for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
    if (lc == 0) out[h * SV + col] = at * scale;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// o = rms_norm(x_head) * w * silu(z); one block of n threads per head
__global__ void k_gated_norm(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
                             float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const int64_t o = (int64_t) blockIdx.x * n + threadIdx.x;
    const float v = x[o];
    float s = v * v;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x + 63) / 64; ++i) s += sh[i];
    const float scale = rsqrtf(s / n + eps);
    const float zz = z[o];
    y[o] = (scale * v * w[threadIdx.x]) * gdn_gate(zz);
}


// The whole GDN mixer after the qkv / z matvecs, one block (512 threads) per v head h (replaces the alpha / beta
// matvecs, conv, l2norm, gates, step, gated norm and the q8 of ssm_out's input: 8 launches -> 1):
//  1. alpha_h, beta_h: q8_0 rows (ROW layout, 34-byte blocks) . q8_1 xn, vec_dot_q8_0_q8_1 math, fixed-order sums;
//     BF 1: bf16 rows (the GSQ files) . fp32 xn, as the f32 matvec of the unfused path; BF 2: fp32 rows (any other
//     type, dequantised at load: gdn_ab_raw), the same loop;
//     g = softplus(alpha + dt) * a, b = sigmoid(beta) (k_gdn_gates formulas)
//  2. conv + silu of the head's q / k (k head hk = h % Hk) and v channels; state ping-pong (read sin, write sout) so
//     blocks sharing hk never race; q / k state is written by the block with h < Hk
//  3. l2norm q, k (k_l2norm formula); 4. the step (k_gdn_step math and lane order); 5. rms norm * w * silu(z)
//     (k_gated_norm), written fp32 and q8_1 (ggml quantize math)
// (the body of k_gdn_head's block h, also k_gdn_head_b's)
template <int SV, int BF, bool PF>
static __device__ __forceinline__ void gdn_head_body(int h, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    // PF: the head's state rows that step 4 reads, loaded first (in flight during steps 1-3; nothing writes them
    // before step 4, which reads the same values)
    constexpr int PLPC = 16, PRPL = SV / PLPC, PNP = SV / (512 / PLPC);
    float mm[PF ? PNP : 1][PRPL];
    if constexpr (PF) {
#pragma unroll
        for (int pp = 0; pp < PNP; ++pp) {
            const float * row = S + ((int64_t) h * SV + pp * (512 / PLPC) + t / PLPC) * SV;
#pragma unroll
            for (int r = 0; r < PRPL; ++r) mm[pp][r] = row[r * PLPC + t % PLPC];
        }
    }
    // 1. alpha (threads 0..255), beta (threads 256..511)
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {   // fp32 rows (any other type, dequantised at load) . fp32 xn, the bf16 order
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const float2 u = *(const float2 *) (w + j); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * j);
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xq[i].qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[wv] = p;
        __syncthreads();
        if (t == 0 || t == 256) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
            else gb[1] = 1.0f / (1.0f + expf(-s));
        }
    }
    // 2. conv + silu
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
        float win[8];
        for (int i = 0; i < KC - 1; ++i) win[i] = sin[ch * (KC - 1) + i];
        win[KC - 1] = qkv[ch];
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
        if (part == 2 || h < Hk)
            for (int i = 0; i < KC - 1; ++i) sout[ch * (KC - 1) + i] = win[i + 1];
    }
    __syncthreads();
    // 3. l2norm q (waves 0-1), k (waves 2-3)
    {
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        float r = 0.0f;
        if (t < 2 * SV) {
            const int b0 = t < SV ? 0 : SV / 64;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            r = (v * sc) * (1.0f / sqrtf((float) SV));
        }
        __syncthreads();
        if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
    }
    __syncthreads();
    // 4. the step: 16 lanes a column, 32 columns a pass
    {
        constexpr int LPC = 16, RPL = SV / LPC;
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int c0 = 0; c0 < SV; c0 += 512 / LPC) {
            const int col = c0 + t / LPC;
            float * row = S + ((int64_t) h * SV + col) * SV;
            float m[RPL];
            float kv = 0.0f;
            if constexpr (PF) {
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] = mm[c0 / (512 / LPC)][r];
            } else {
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
            }
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[col] = at * scale;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
        }
    }
    __syncthreads();
    // 5. gated rms norm + q8_1
    {
        const float v = t < SV ? so[t] : 0.0f;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < SV) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float zz = z[h * SV + t];
            const float yi = (sc * v * nw[t]) * gdn_gate(zz);
            const int i = h * SV + t;
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
}

template <int SV, int BF, bool PF = true>
__global__ void __launch_bounds__(512) k_gdn_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale) {
    gdn_head_body<SV, BF, PF>(blockIdx.x, xq, xf, wa, wb, nbE, rowb, dt, sa, qkv, sin, sout, cw, KC, key_dim, S, z, nw, y, yq, Hk, eps, scale);
}

// k_gdn_head for B sequences at once (qwen4 decode_batch, ruby): grid (H, B); block (h, b) is k_gdn_head's block h on
// column b: its rows of xq / xf / qkv / z / y / yq, and its sequence's conv window (sin -> sout) and state S from the table
struct GdnBCol { const float * sin; float * sout; float * S; };
struct GdnBTab { GdnBCol c[8]; };
template <int SV, int BF, bool PF = true>
__global__ void __launch_bounds__(512) k_gdn_head_b(GdnBTab tab, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int64_t qs, const float * __restrict__ cw, int KC, int key_dim,
        const float * __restrict__ z, int64_t zs, const float * __restrict__ nw, float * __restrict__ y, int64_t ys, block_q8_1 * __restrict__ yq,
        int Hk, float eps, float scale) {
    const int b = blockIdx.y;
    gdn_head_body<SV, BF, PF>(blockIdx.x, xq + (int64_t) b * nbE, xf + (int64_t) b * 32 * nbE, wa, wb, nbE, rowb, dt, sa, qkv + b * qs,
        tab.c[b].sin, tab.c[b].sout, cw, KC, key_dim, tab.c[b].S, z + b * zs, nw, y + b * ys, yq + b * (ys / 32), Hk, eps, scale);
}

// Qwen4 alpha/beta at E=2048. Each active half-block has one wave
// of 64 Q8 blocks, then three all-+0 waves. Preserve the outer sum too.
static __device__ __forceinline__ float r20_ab(float p) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
    return (((0.0f + p) + 0.0f) + 0.0f) + 0.0f;
}

// k_gdn_head over nt (1..NMAX) tokens for forward_n (ruby): per token the same math in the same order; the state is
// held in registers across the tokens and NOT written (k_gdn_commit advances it by the accepted count), the conv
// window likewise. Saves each token's normalised k (blocks h < Hk), v and (g, beta) for the commit.
//   qkv [nt][conv_dim], z / y / yq [nt][H SV], ks [nt][Hk][SV], vs [nt][H][SV], gs [nt][H][2]
// PF (prefill, ruby): nothing is saved; at the end the state is written back to S and the conv window to sout.
template <int SV, int BF, bool PF = false, bool Fixed = false>
__global__ void __launch_bounds__(512) k_gdn_head_n(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, float * __restrict__ ks,
        float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps, float scale, float * __restrict__ sout = nullptr,
        int64_t qst = 0, int64_t zst = 0) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    if constexpr (Fixed) {
        static_assert(SV == 128 && BF == 0 && !PF);
        nt = 1; KC = 4; Hk = 16; H = 32; key_dim = 2048; nbE = 64; rowb = 2176;
    }
    if (qst == 0) qst = conv_dim;   // floats between the tokens' qkv rows (forward_n's merged qkv + z rows: C + inner)
    if (zst == 0) zst = (int64_t) H * SV;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, wv = t / 64, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    float st[8];
    if (t < 3 * SV) for (int i = 0; i < KC - 1; ++i) st[i] = sin[ch * (KC - 1) + i];
    const int HS = H * SV;
    for (int tk = 0; tk < nt; ++tk) {
        // 1. alpha / beta
        {
            const int i = t & 255;
            float p = 0.0f;
            if constexpr (BF == 2) {
                const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
            } else if constexpr (BF) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                    const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                    p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
                }
            } else if (i < nbE) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
                const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
                __half_raw hr; hr.x = *(const uint16_t *) w;
                const float d8_0 = __half2float(__half(hr));
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
                p = d8_0 * __low2float(xb.ds) * (float) sumi;
            }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
            if ((t & 63) == 0) red[wv] = p;
            __syncthreads();
            if (t == 0 || t == 256) {
                float s = 0.0f;
                for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
                if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
                else gb[1] = 1.0f / (1.0f + expf(-s));
            }
        }
        // 2. conv + silu (window in registers)
        if (t < 3 * SV) {
            float win[8];
            for (int i = 0; i < KC - 1; ++i) win[i] = st[i];
            win[KC - 1] = qkv[(int64_t) tk * qst + ch];
            float s = 0.0f;
            for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
            const float o = s / (1.0f + expf(-s));
            if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
            for (int i = 0; i < KC - 1; ++i) st[i] = win[i + 1];
        }
        __syncthreads();
        // 3. l2norm q, k
        {
            float v = 0.0f;
            if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            float r = 0.0f;
            if (t < 2 * SV) {
                const int b0 = t < SV ? 0 : SV / 64;
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
                const float sc = rsqrtf(ss / SV + eps / SV);
                r = (v * sc) * (1.0f / sqrtf((float) SV));
            }
            __syncthreads();
            if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
        }
        __syncthreads();
        if (!PF) {
            if (t < SV) {
                if (h < Hk) ks[((int64_t) tk * Hk + hk) * SV + t] = sk[t];
                vs[(int64_t) tk * HS + h * SV + t] = sv[t];
            }
            if (t == 0) { gs[((int64_t) tk * H + h) * 2] = gb[0]; gs[((int64_t) tk * H + h) * 2 + 1] = gb[1]; }
        }
        // 4. the step on the registers
        {
            const float eg = expf(gb[0]), be = gb[1];
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) {
                const int col = pp * CPP + t / LPC;
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) kv += m[pp][r] * sk[r * LPC + lc];
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
                const float delta = (sv[col] - eg * kv) * be;
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + sk[r * LPC + lc] * delta; at += m[pp][r] * sq[r * LPC + lc]; }
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
                if (lc == 0) so[col] = at * scale;
            }
        }
        __syncthreads();
        // 5. gated rms norm + q8_1
        {
            const float v = t < SV ? so[t] : 0.0f;
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            if (t < SV) {
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[i];
                const float sc = rsqrtf(ss / SV + eps);
                const int i = tk * HS + h * SV + t;
                const float zz = z[(int64_t) tk * zst + h * SV + t];
                const float yi = (sc * v * nw[t]) * (Fixed ? 1.0f / (1.0f + expf(-zz)) : gdn_gate(zz));
                y[i] = yi;
                float amax = fabsf(yi);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                const float d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
                int sum = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
                block_q8_1 * bq = yq + i / 32;
                bq->qs[i % 32] = q;
                if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
            }
        }
        __syncthreads();
    }
    if (PF) {
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
        }
        if (t < 3 * SV && (part == 2 || h < Hk)) for (int i = 0; i < KC - 1; ++i) sout[ch * (KC - 1) + i] = st[i];
    }
}

// k_gdn_head_n with the token-independent steps batched (ruby): steps 1-3 (alpha / beta, conv + silu, l2 norm) for
// all nt tokens at once, then step 4 (the recurrence on the registers) token after token with no barrier between
// tokens, then step 5 (gated rms norm + q8_1) for all tokens. Per token every value is computed by the same lanes in
// the same order as k_gdn_head_n (and so k_gdn_head): only the barriers between tokens are gone (about 7 a launch
// instead of 8 a token). Saves ks / vs / gs for k_gdn_commit like k_gdn_head_n; never writes S.
template <int SV, int BF, int NT>
__global__ void __launch_bounds__(512) k_gdn_head_nb(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, const float * __restrict__ S, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, float * __restrict__ ks,
        float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps, float scale, int64_t qst, int64_t zst) {
    __shared__ float sq[NT][SV], sk[NT][SV], sv[NT][SV], so[NT][SV], red[NT][16], gb[NT][2];
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, wv = t / 64, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    const int HS = H * SV;
    // 1. alpha / beta, every token
    for (int tk = 0; tk < nt; ++tk) {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[tk][wv] = p;
    }
    // 2. conv + silu, every token (the window in registers, token after token)
    if (t < 3 * SV) {
        float st[8];
        for (int i = 0; i < KC - 1; ++i) st[i] = sin[ch * (KC - 1) + i];
        for (int tk = 0; tk < nt; ++tk) {
            float win[8];
            for (int i = 0; i < KC - 1; ++i) win[i] = st[i];
            win[KC - 1] = qkv[(int64_t) tk * qst + ch];
            float s = 0.0f;
            for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
            const float o = s / (1.0f + expf(-s));
            if (part == 0) sq[tk][j] = o; else if (part == 1) sk[tk][j] = o; else sv[tk][j] = o;
            for (int i = 0; i < KC - 1; ++i) st[i] = win[i + 1];
        }
    }
    __syncthreads();
    if (t == 0 || t == 256)
        for (int tk = 0; tk < nt; ++tk) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[tk][w];
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[tk][0] = sp * sa[h]; }
            else gb[tk][1] = 1.0f / (1.0f + expf(-s));
        }
    __syncthreads();
    // 3. l2norm q, k, every token
    float vv[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (tk >= nt) break;
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[tk][t] : sk[tk][t - SV];
        vv[tk] = v;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[tk][wv] = s;
    }
    __syncthreads();
    if (t < 2 * SV) {
        const int b0 = t < SV ? 0 : SV / 64;
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (tk >= nt) break;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[tk][b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            const float r = (vv[tk] * sc) * (1.0f / sqrtf((float) SV));
            if (t < SV) sq[tk][t] = r; else sk[tk][t - SV] = r;
        }
    }
    __syncthreads();
    if (t < SV)
        for (int tk = 0; tk < nt; ++tk) {
            if (h < Hk) ks[((int64_t) tk * Hk + hk) * SV + t] = sk[tk][t];
            vs[(int64_t) tk * HS + h * SV + t] = sv[tk][t];
        }
    if (t == 0) for (int tk = 0; tk < nt; ++tk) { gs[((int64_t) tk * H + h) * 2] = gb[tk][0]; gs[((int64_t) tk * H + h) * 2 + 1] = gb[tk][1]; }
    // 4. the steps on the registers, token after token
    for (int tk = 0; tk < nt; ++tk) {
        const float eg = expf(gb[tk][0]), be = gb[tk][1];
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = pp * CPP + t / LPC;
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[pp][r] * sk[tk][r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[tk][col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + sk[tk][r * LPC + lc] * delta; at += m[pp][r] * sq[tk][r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[tk][col] = at * scale;
        }
    }
    __syncthreads();
    // 5. gated rms norm + q8_1, every token
    float v5[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (tk >= nt) break;
        const float v = t < SV ? so[tk][t] : 0.0f;
        v5[tk] = v;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[tk][wv] = s;
    }
    __syncthreads();
    if (t < SV) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (tk >= nt) break;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[tk][i];
            const float sc = rsqrtf(ss / SV + eps);
            const int i = tk * HS + h * SV + t;
            const float zz = z[(int64_t) tk * zst + h * SV + t];
            const float yi = (sc * v5[tk] * nw[t]) * gdn_gate(zz);
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
}

// ---- GDN prefill, split (ruby) ----
//   qs / ks [nt][Hk][SV] (normalised q, k), vs [nt][H][SV], gs [nt][H][2] (g, beta), so [nt][H][SV] (scaled output)
// pre: block (h, tk) runs steps 1-3 of k_gdn_head_n for token tk (the conv window comes from qkv rows tk - KC + 1 ..
// tk, or the stored window before row 0); block (h, nt - 1) also writes the new window to sout.
template <int SV, int BF, bool Verify4 = false, bool Fixed = false>
__global__ void __launch_bounds__(512) k_gdn_pf_pre(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs,
        float * __restrict__ gs, int Hk, int H, float eps, float * __restrict__ sout, int64_t qst = 0) {   // qst: floats between qkv rows (0: conv_dim); sout null: the window is not saved
    if constexpr (Verify4) {
        // Qwen4 Q8 verify only. No window commit or dynamic win[8].
        KC = 4; Hk = 16; H = 32; key_dim = 2048; nbE = 64; sout = nullptr;
    }
    if constexpr (Fixed) {
        static_assert(Verify4 && SV == 128 && BF == 0);
        rowb = 2176; qst = 12288;
    }
    if (qst == 0) qst = conv_dim;
    __shared__ float sq[SV], sk[SV], red[16];
    const int t = threadIdx.x, h = blockIdx.x, tk = blockIdx.y, hk = h % Hk, wv = t / 64;
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    // 1. alpha / beta
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
        if constexpr (Fixed) {
            if (i < 64) p = r20_ab(p);
        } else {
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
            if ((t & 63) == 0) red[wv] = p;
            __syncthreads();
        }
        if (t == 0 || t == 256) {
            float s = Fixed ? p : 0.0f;
            if constexpr (!Fixed) for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
            float * g = gs + ((int64_t) tk * H + h) * 2;
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
            else g[1] = 1.0f / (1.0f + expf(-s));
        }
        if constexpr (!Fixed) __syncthreads();
    }
    // 2. conv + silu
    const bool mine = t < 3 * SV && (part == 2 || h < Hk);   // q, k channels: the first Hk blocks
    float local = 0.0f;
    if (Fixed ? mine : t < 3 * SV) {
        float win[8];
        for (int i = 0; i < KC; ++i) {
            const int r = tk - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * qst + ch];
        }
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (Fixed && part < 2) local = o;
        else if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else vs[((int64_t) tk * H + h) * SV + j] = o;
        if (sout && tk == nt - 1 && mine)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * qst + ch];
            }
    }
    if constexpr (Fixed) {
        // Only h < Hk publishes Q/K. For those heads the conv owner is
        // also the norm lane, so the first LDS round trip is unnecessary.
        if (h >= Hk) return;
    } else __syncthreads();
    // 3. l2norm q, k
    {
        float v = local;
        if (!Fixed && t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < 2 * SV && h < Hk) {
            const int b0 = t < SV ? 0 : SV / 64;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            const float r = (v * sc) * (1.0f / sqrtf((float) SV));
            (t < SV ? qs : ks)[((int64_t) tk * Hk + hk) * SV + (t % SV)] = r;
        }
    }
}

// pre, a block a token (ruby): k_gdn_pf_pre's steps for every head of token blockIdx.x, Q8_0 alpha / beta (nbE <= 64)
// and SV 128 only. The same sums: one wave a dot (the 64-lane butterfly; the other waves' zero partials dropped) and a
// wave a q / k vector (its two 64-element halves summed as k_gdn_pf_pre's two waves). 32 x nt blocks of 512 threads,
// most of them idle in each step, were ~0.55 ms a layer at nt 512. Dynamic LDS: 2 key_dim floats.
template <int SV>
__global__ void __launch_bounds__(256) k_gdn_pf_pre2(int nt, const block_q8_1 * __restrict__ xq, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin, const float * __restrict__ cw, int KC, int key_dim,
        float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps,
        float * __restrict__ sout) {
    static_assert(SV == 128, "pre2: two 64-element halves a vector");
    extern __shared__ float sqk[];   // conv + silu of the q and k channels [2 key_dim]
    const int t = threadIdx.x, tk = blockIdx.x, wv = t / 64, ln = t % 64;
    // 1. alpha (d even) / beta (d odd) of head d / 2
    for (int d = wv; d < 2 * H; d += 4) {
        const int h = d / 2;
        float p = 0.0f;
        if (ln < nbE) {
            const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + ln];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if (ln == 0) {
            float * g = gs + ((int64_t) tk * H + h) * 2;
            if (!(d & 1)) { const float x = p + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
            else g[1] = 1.0f / (1.0f + expf(-p));
        }
    }
    // 2. conv + silu, every channel of the token (q, k to LDS, v out); the last token writes the new window
    for (int ch = t; ch < conv_dim; ch += 256) {
        float win[8];
        for (int i = 0; i < KC; ++i) {
            const int r = tk - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
        }
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (ch < 2 * key_dim) sqk[ch] = o;
        else vs[(int64_t) tk * H * SV + (ch - 2 * key_dim)] = o;
        if (tk == nt - 1)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
            }
    }
    __syncthreads();
    // 3. l2norm: vector u (u < Hk: q of head u, else k of head u - Hk)
    for (int u = wv; u < 2 * Hk; u += 4) {
        const int hk = u < Hk ? u : u - Hk;
        const float * src = sqk + (u < Hk ? 0 : key_dim) + hk * SV;
        const float a = src[ln], c = src[ln + 64];
        float s0 = a * a, s1 = c * c;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) { s0 += __shfl_xor(s0, o, 64); s1 += __shfl_xor(s1, o, 64); }
        float ss = 0.0f;
        ss += s0; ss += s1;
        const float sc = rsqrtf(ss / SV + eps / SV);
        float * dst = (u < Hk ? qs : ks) + ((int64_t) tk * Hk + hk) * SV;
        dst[ln] = (a * sc) * (1.0f / sqrtf((float) SV));
        dst[ln + 64] = (c * sc) * (1.0f / sqrtf((float) SV));
    }
}

// pre3 (ruby): k_gdn_pf_pre2 for TQ consecutive tokens a block (grid (ceil(nt / TQ), 4)), the conv window sliding in
// registers: a channel's KC - 1 + TQ rows are read once (pre2 read KC rows a token for every channel: 71 % memory-unit
// busy). blockIdx.y: 0 alpha / beta, 1 the q / k vectors (a wave a vector: lane ln has channels ln and ln + 64, so the
// l2norm sums are pre2's step 3 as they were), 2 / 3 the two halves of the v channels. Every output is pre2's sum in
// pre2's order (bit-identical). The block holding token nt - 1 writes the new window of its channels.
template <int SV, int TQ, bool AB = false>   // AB (G9_GDN_PRE3_AB): each alpha / beta weight row read once for the block's TQ tokens, same bits
__global__ void __launch_bounds__(256) k_gdn_pf_pre3(int nt, const block_q8_1 * __restrict__ xq, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin, const float * __restrict__ cw, int KC, int key_dim,
        float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps,
        float * __restrict__ sout) {
    static_assert(SV == 128, "pre3: two 64-element halves a vector");
    const int t = threadIdx.x, wv = t / 64, ln = t % 64, tk0 = blockIdx.x * TQ, part = blockIdx.y;
    const int ntq = min(TQ, nt - tk0);
    const bool last = tk0 + ntq == nt;
    // conv + silu of channel ch for the block's tokens: o[j] (token tk0 + j), pre2's sum order (win[i] * cw[i], i < KC)
    auto conv = [&](int ch, float (&o)[TQ]) {
        float win[TQ + 7];
#pragma unroll
        for (int i = 0; i < TQ + 7; ++i) {
            if (i >= KC - 1 + ntq) break;
            const int r = tk0 - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
        }
        float w8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i < KC) w8[i] = cw[ch * KC + i];
#pragma unroll
        for (int j = 0; j < TQ; ++j) {
            if (j >= ntq) break;
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i < KC) s += win[j + i] * w8[i];
            o[j] = s / (1.0f + expf(-s));
        }
        if (last)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
            }
    };
    if (part == 0) {   // 1. alpha (d even) / beta (d odd) of head d / 2, every token of the block
        if constexpr (AB) {
            __shared__ int xl[AB ? TQ * 64 * 9 : 1];   // the block's q8_1 rows (nbE <= 64 blocks of 9 ints)
            const int * src = (const int *) (xq + (int64_t) tk0 * nbE);
            for (int i = t; i < ntq * nbE * 9; i += 256) xl[i] = src[i];
            __syncthreads();
            for (int d = wv; d < 2 * H; d += 4) {
                const int h = d / 2;
                float p[TQ];
#pragma unroll
                for (int j = 0; j < TQ; ++j) p[j] = 0.0f;
                if (ln < nbE) {
                    const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
                    __half_raw hr; hr.x = *(const uint16_t *) w;
                    const float d8_0 = __half2float(__half(hr));
                    int wq[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wq[k] = *(const int *) (w + 2 + 4 * k);
#pragma unroll
                    for (int j = 0; j < TQ; ++j)
                        if (j < ntq) {
                            const block_q8_1 & xb = *(const block_q8_1 *) (xl + (j * nbE + ln) * 9);
                            int sumi = 0;
#pragma unroll
                            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(wq[k], *(const int *) (xb.qs + 4 * k), sumi, false);
                            p[j] = d8_0 * __low2float(xb.ds) * (float) sumi;
                        }
                }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1)
#pragma unroll
                    for (int j = 0; j < TQ; ++j) p[j] += __shfl_xor(p[j], o, 64);
                if (ln < TQ && ln < ntq) {   // lane j writes token j's value
                    float pj = p[0];
#pragma unroll
                    for (int j = 1; j < TQ; ++j) if (ln == j) pj = p[j];
                    float * g = gs + ((int64_t) (tk0 + ln) * H + h) * 2;
                    if (!(d & 1)) { const float x = pj + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
                    else g[1] = 1.0f / (1.0f + expf(-pj));
                }
            }
        } else
        for (int j = 0; j < ntq; ++j) {
            const int tk = tk0 + j;
            for (int d = wv; d < 2 * H; d += 4) {
                const int h = d / 2;
                float p = 0.0f;
                if (ln < nbE) {
                    const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
                    const block_q8_1 & xb = xq[(int64_t) tk * nbE + ln];
                    __half_raw hr; hr.x = *(const uint16_t *) w;
                    const float d8_0 = __half2float(__half(hr));
                    int sumi = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
                    p = d8_0 * __low2float(xb.ds) * (float) sumi;
                }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
                if (ln == 0) {
                    float * g = gs + ((int64_t) tk * H + h) * 2;
                    if (!(d & 1)) { const float x = p + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
                    else g[1] = 1.0f / (1.0f + expf(-p));
                }
            }
        }
    } else if (part == 1) {   // 2 + 3. q / k: conv + silu, then the l2norm (vector u < Hk: q of head u, else k of head u - Hk)
        for (int u = wv; u < 2 * Hk; u += 4) {
            const int hk = u < Hk ? u : u - Hk, c0 = (u < Hk ? 0 : key_dim) + hk * SV + ln;
            float oa[TQ], oc[TQ];
            conv(c0, oa);
            conv(c0 + 64, oc);
#pragma unroll
            for (int j = 0; j < TQ; ++j) {
                if (j >= ntq) break;
                const float a = oa[j], c = oc[j];
                float s0 = a * a, s1 = c * c;
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) { s0 += __shfl_xor(s0, o, 64); s1 += __shfl_xor(s1, o, 64); }
                float ss = 0.0f;
                ss += s0; ss += s1;
                const float sc = rsqrtf(ss / SV + eps / SV);
                float * dst = (u < Hk ? qs : ks) + ((int64_t) (tk0 + j) * Hk + hk) * SV;
                dst[ln] = (a * sc) * (1.0f / sqrtf((float) SV));
                dst[ln + 64] = (c * sc) * (1.0f / sqrtf((float) SV));
            }
        }
    } else {   // 2. v channels, half part - 2 of them
        const int nv = conv_dim - 2 * key_dim, v0 = (part - 2) * (nv / 2), v1 = part == 2 ? nv / 2 : nv;
        for (int cv = v0 + t; cv < v1; cv += 256) {
            float o[TQ];
            conv(2 * key_dim + cv, o);
#pragma unroll
            for (int j = 0; j < TQ; ++j) if (j < ntq) vs[(int64_t) (tk0 + j) * H * SV + cv] = o[j];
        }
    }
}

// the conv window after the first n of a chunk's tokens (k_gdn_pf_pre3's `last` block, at another token): capture_state
__global__ void k_gdn_pf_win(int n, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin, int KC, float * __restrict__ sout) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= conv_dim) return;
    for (int i = 0; i < KC - 1; ++i) {
        const int r = n - (KC - 1) + i;
        sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
    }
}

// scan: the recurrence of k_gdn_head_n step 4 (same lanes, same order), the state in registers; reads S, writes it back
template <int SV>
__global__ void __launch_bounds__(512) k_gdn_pf_scan(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    float k[RPL], q[RPL], v[NP], g0, g1;
    auto load = [&](int tk, float * kk, float * qq, float * vv, float & a0, float & a1) {
        const float * kr = ks + ((int64_t) tk * Hk + hk) * SV, * qr = qs + ((int64_t) tk * Hk + hk) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) { kk[r] = kr[r * LPC + lc]; qq[r] = qr[r * LPC + lc]; }
        const float * vr = vs + ((int64_t) tk * H + h) * SV;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) vv[pp] = vr[pp * CPP + t / LPC];
        a0 = gs[((int64_t) tk * H + h) * 2]; a1 = gs[((int64_t) tk * H + h) * 2 + 1];
    };
    load(0, k, q, v, g0, g1);
    for (int tk = 0; tk < nt; ++tk) {
        float k2[RPL], q2[RPL], v2[NP], n0 = 0.0f, n1 = 0.0f;
        if (tk + 1 < nt) load(tk + 1, k2, q2, v2, n0, n1);
        const float eg = expf(g0), be = g1;
        float * orow = so + ((int64_t) tk * H + h) * SV;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = pp * CPP + t / LPC;
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[pp][r] * k[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (v[pp] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + k[r] * delta; at += m[pp][r] * q[r]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) orow[col] = at * scale;
        }
        if (tk + 1 < nt) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) { k[r] = k2[r]; q[r] = q2[r]; }
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) v[pp] = v2[pp];
            g0 = n0; g1 = n1;
        }
    }
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
    }
}

// sum over a 16-lane DPP row with the xor 8, 4, 2, 1 butterfly's pairs and order (bit-identical to __shfl_xor, which
// is a ds_bpermute through LDS a step): row_ror 8 is xor 8; on 8-periodic values row_ror 4 is xor 4, and so on
static __device__ __forceinline__ float row16_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x122, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x121, 0xF, 0xF, false));
    return v;
}

// scan, split by value columns (ruby): a value column's recurrence only reads its own state row, so block (h, y) runs
// columns y * TB / 16 .. + TB / 16 of head h with k_gdn_pf_scan's lanes and sum order. k, q, v, g come in chunks of TC
// tokens through LDS, the next chunk loaded into registers while this one runs (the one-step register prefetch left
// a global load's latency in every step of the serial loop)
// Opt: a lane's RPL k / q values sit together in LDS (row stride KP = RPL + 4: two b128 reads, no bank conflicts) and
// expf(g) is taken once a token by its staging thread. The same values and the same sums, so the same bits.
template <int SV, int TB, int TC, bool DPP, bool Verify = false, int Columns = 0, bool Opt = false>   // Verify: one chunk, no state write
__global__ void __launch_bounds__(TB) k_gdn_pf_scan_c(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale, bool save = true) {   // save false: S stays (a draft check; k_gdn_commit advances it)
    // Specialize the staging footprint only. Keep the serial token loop
    // and both unrolled eight-term dot products in their original form.
    if constexpr (Columns) {
        static_assert(Verify && SV == 128 && TB == 256 && TC == ((Columns + 1) & ~1));
        Hk = 16; H = 32;
    }
    constexpr int rows = Columns ? Columns : TC;
    const int valid = Columns ? Columns : nt;
    using Idx = std::conditional_t<Verify, int, int64_t>;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = TB / LPC, NKQ = TC * SV / TB;
    static_assert(TC * SV % TB == 0 && TC * CPP <= TB && 2 * TC <= TB && LPC == 16, "scan_c staging");
    static_assert(!Opt || !Verify, "scan_c Opt: the prompt path only");
    constexpr int KP = Opt ? RPL + 4 : RPL, KW = Opt ? LPC * KP : SV;
    __shared__ __attribute__((aligned(16))) float lk[TC][KW], lq[TC][KW];
    __shared__ float lv[TC][CPP], lg[TC][2];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC, cb = blockIdx.y * CPP, col = cb + t / LPC;
    float m[RPL];
    {
        const float * row = S + (Idx(h) * SV + col) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    float rk[NKQ], rq[NKQ], rv = 0.0f, rg = 0.0f;
    auto fetch = [&](int c0) {
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, tk = c0 + i / SV;
            const Idx o = (Idx(tk) * Hk + hk) * SV + i % SV;
            rk[u] = tk < valid ? ks[o] : 0.0f;
            rq[u] = tk < valid ? qs[o] : 0.0f;
        }
        if (t < rows * CPP) { const int tk = c0 + t / CPP; rv = tk < valid ? vs[(Idx(tk) * H + h) * SV + cb + t % CPP] : 0.0f; }
        if (t < 2 * rows) { const int tk = c0 + t / 2; rg = tk < valid ? gs[(Idx(tk) * H + h) * 2 + t % 2] : 0.0f; }
    };
    fetch(0);
    for (int c0 = 0; c0 < (Verify ? TC : nt); c0 += TC) {
        if constexpr (!Verify) __syncthreads();   // the previous chunk's LDS reads are done
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, e = i % SV, pos = Opt ? (e % LPC) * KP + e / LPC : e;   // e = r LPC + lc
            lk[i / SV][pos] = rk[u]; lq[i / SV][pos] = rq[u];
        }
        if (t < rows * CPP) lv[t / CPP][t % CPP] = rv;
        if (t < 2 * rows) lg[t / 2][t % 2] = Opt && t % 2 == 0 ? expf(rg) : rg;
        __syncthreads();
        if (!Verify && c0 + TC < nt) fetch(c0 + TC);
        const int n = Verify ? nt : min(TC, nt - c0);
        for (int tt = 0; tt < n; ++tt) {
            float k[RPL], q[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) { k[r] = lk[tt][Opt ? lc * KP + r : r * LPC + lc]; q[r] = lq[tt][Opt ? lc * KP + r : r * LPC + lc]; }
            const float v = lv[tt][t / LPC], eg = Opt ? lg[tt][0] : expf(lg[tt][0]), be = lg[tt][1];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * k[r];
            kv = DPP ? row16_sum(kv) : kv;
            if (!DPP)
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + k[r] * delta; at += m[r] * q[r]; }
            at = DPP ? row16_sum(at) : at;
            if (!DPP)
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[(Idx(c0 + tt) * H + h) * SV + col] = at * scale;
        }
    }
    if (Verify || !save) return;
    float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// G9_GDN_SCAN2 (default 1): k_gdn_pf_scan_c<128, 256, 8, true> (prefill) with fewer instructions a token step. The same
// lanes, values, products and sums in the same order, so the same bits (isolated, 2048 tokens: 2.87 -> 2.33 ms):
//  - exp(g) once per token when the chunk is staged (lg[t][0] holds expf(g)), not by all 256 threads every step
//  - k and q staged lane-major (lane lc's 8 values side by side: 2 ds_read_b128 each where there were 4 ds_read2_b32)
//  - row16_sum's adds with the DPP read folded into the add (v_add_f32_dpp, no v_mov_b32_dpp before it)
//  - a whole chunk's 8 steps unrolled (the state no longer moves between registers after every step)
static __device__ __forceinline__ float row16_sum_f(float v) {
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x124, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x122, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x121, 0xF, 0xF, true));
    return v;
}
template <int SV, int TB, int TC>
__global__ void __launch_bounds__(TB) k_gdn_pf_scan_c2(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = TB / LPC, NKQ = TC * SV / TB;
    static_assert(TC * SV % TB == 0 && TC * CPP <= TB && 2 * TC <= TB && RPL == 8, "scan_c2 staging");
    __shared__ __attribute__((aligned(16))) float lk[TC][SV], lq[TC][SV];
    __shared__ float lv[TC][CPP], lg[TC][2];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC, cb = blockIdx.y * CPP, col = cb + t / LPC;
    float m[RPL];
    {
        const float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    float rk[NKQ], rq[NKQ], rv = 0.0f, rg = 0.0f;
    auto fetch = [&](int c0) {
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, tk = c0 + i / SV;
            const int64_t o = ((int64_t) tk * Hk + hk) * SV + i % SV;
            rk[u] = tk < nt ? ks[o] : 0.0f;
            rq[u] = tk < nt ? qs[o] : 0.0f;
        }
        if (t < TC * CPP) { const int tk = c0 + t / CPP; rv = tk < nt ? vs[((int64_t) tk * H + h) * SV + cb + t % CPP] : 0.0f; }
        if (t < 2 * TC) { const int tk = c0 + t / 2; rg = tk < nt ? gs[((int64_t) tk * H + h) * 2 + t % 2] : 0.0f; }
    };
    fetch(0);
    float * sop = so + (int64_t) h * SV + col;
    const int64_t sostep = (int64_t) H * SV;
    for (int c0 = 0; c0 < nt; c0 += TC) {
        __syncthreads();   // the previous chunk's LDS reads are done
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, e = i % SV, p = (e % LPC) * RPL + e / LPC;   // element r LPC + lc goes to lc RPL + r
            lk[i / SV][p] = rk[u]; lq[i / SV][p] = rq[u];
        }
        if (t < TC * CPP) lv[t / CPP][t % CPP] = rv;
        if (t < 2 * TC) lg[t / 2][t % 2] = t % 2 ? rg : expf(rg);
        __syncthreads();
        if (c0 + TC < nt) fetch(c0 + TC);
        auto step = [&](const int tt) {
            float k[RPL], q[RPL];
            const float4 k0 = *(const float4 *) &lk[tt][lc * RPL], k1 = *(const float4 *) &lk[tt][lc * RPL + 4];
            const float4 q0 = *(const float4 *) &lq[tt][lc * RPL], q1 = *(const float4 *) &lq[tt][lc * RPL + 4];
            k[0] = k0.x; k[1] = k0.y; k[2] = k0.z; k[3] = k0.w; k[4] = k1.x; k[5] = k1.y; k[6] = k1.z; k[7] = k1.w;
            q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w; q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
            const float v = lv[tt][t / LPC], eg = lg[tt][0], be = lg[tt][1];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * k[r];
            kv = row16_sum_f(kv);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + k[r] * delta; at += m[r] * q[r]; }
            at = row16_sum_f(at);
            if (lc == 0) sop[(int64_t) (c0 + tt) * sostep] = at * scale;
        };
        const int n = min(TC, nt - c0);
        if (n == TC) {
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) step(tt);
        } else
            for (int tt = 0; tt < n; ++tt) step(tt);
    }
    float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// G9_GDN_SCAN9 (default 1): k_gdn_pf_scan_c9 in place of k_gdn_pf_scan_c2 (prefill). The same lanes, values, products
// and sums in the same order (each step is c2's compiled step, instruction for instruction), so the same bits; the loop
// over full chunks is one inline-asm block (scan9_asm.inc, generated by scan9_asm.py). c2 lost a third of its time to:
//  - LDS bank conflicts: lane lc read its 8 k (q) values as two 16-byte loads 32 bytes apart, so lanes lc and lc + 4 hit
//    the same banks; the halves now lie 256 bytes apart and the lanes 16 bytes apart (SQ_LDS_BANK_CONFLICT 8.0e7 -> 4.2e6)
//  - a branch, scalar address math and a 64-bit store address every step for lane 0's output: lane lc keeps step lc's
//    output and lanes lc < 8 store once a chunk
//  - the staging: 64-bit address math and bounds branches for every load (~12 VALU a step); now SGPR bases advanced with
//    scalar adds and fixed lane offsets, and two LDS buffers (one barrier a chunk)
//  - waits: the next step's k (and v, g) are read as soon as this step's state update has freed the registers, its q
//    after the output sum
// VALU instructions a wave a token 57.6 -> 44.2; isolated, 2048 tokens: 2.42 -> 1.54 ms. The last partial chunk runs in
// HIP straight from global memory.
#include "scan9_asm.inc"
template <int SV, int TB, int TC>
__global__ void __launch_bounds__(TB) k_gdn_pf_scan_c9(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = TB / LPC;
    static_assert(SV == 128 && TB == 256 && TC == 8, "scan_c9");
    __shared__ __attribute__((aligned(16))) char lds[2 * G9_SCAN_C9_BUF];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC, cb = blockIdx.y * CPP, col = cb + t / LPC;
    float m[RPL];
    {
        const float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    int nfull = nt / TC;
    if (nfull > 0) {
        typedef __attribute__((address_space(3))) char lchar;
        const uint32_t l0 = (uint32_t) (uintptr_t) (lchar *) lds;
        const int e = t % SV, p = (e / LPC / 4) * (SV / 2) + (e % LPC) * 4 + (e / LPC) % 4;
        uint32_t vk = l0 + lc * 16, vv = l0 + (t / LPC) * 4, vg = l0, wk = l0 + ((t / SV) * SV + p) * 4, wvg = l0 + t * 4;
        const uint32_t okq = ((t / SV) * Hk * SV + t % SV) * 4, ov = (((t / CPP) % TC) * H * SV + t % CPP) * 4,
                       og = (((t % 16) / 2) * H * 2 + t % 2) * 4, oso = (lc * H * SV + t / LPC) * 4;
        const uint64_t ak = (uint64_t) (ks + (int64_t) hk * SV), aq = (uint64_t) (qs + (int64_t) hk * SV),
                       av = (uint64_t) (vs + (int64_t) h * SV + cb), ag = (uint64_t) (gs + (int64_t) h * 2), as = (uint64_t) (so + (int64_t) h * SV + cb);
        uint32_t bk0 = ak, bk1 = ak >> 32, bq0 = aq, bq1 = aq >> 32, bv0 = av, bv1 = av >> 32, bg0 = ag, bg1 = ag >> 32, bs0 = as, bs1 = as >> 32;
        int sd = -G9_SCAN_C9_BUF;
        const int w01 = __builtin_amdgcn_readfirstlane(t < 128 ? 1 : 0), w0 = __builtin_amdgcn_readfirstlane(t < 64 ? 1 : 0);
        const uint32_t us = 2 * Hk * SV * 4, dk = TC * Hk * SV * 4, dv = TC * H * SV * 4, dg = TC * H * 2 * 4;
        const uint64_t mb = 0x0001000100010001ull, mlo8 = 0x00FF00FF00FF00FFull, mev = 0x5555555555555555ull, m16 = 0xFFFFull;
        uint64_t msk, ex;
        asm volatile(G9_SCAN_C9_ASM
            : G9_SCAN_C9_PINNED, [msk] "=&s"(msk), [ex] "=&s"(ex), [vk] "+v"(vk), [vv] "+v"(vv), [vg] "+v"(vg), [wk] "+v"(wk), [wvg] "+v"(wvg)
            : [okq] "v"(okq), [ov] "v"(ov), [og] "v"(og), [oso] "v"(oso), [us] "s"(us), [dk] "s"(dk), [dv] "s"(dv), [dg] "s"(dg),
              [w01] "{s80}"(w01), [w0] "{s81}"(w0), [scale] "s"(scale), [mb] "s"(mb), [mlo8] "s"(mlo8), [mev] "s"(mev), [m16] "s"(m16)
            : G9_SCAN_C9_CLOBBERS);
    }
    const int64_t sostep = (int64_t) H * SV;
    for (int tk = (nt / TC) * TC; tk < nt; ++tk) {   // the partial chunk: k, q, v, g straight from global memory
        float k[RPL], q[RPL];
        const float * kr = ks + ((int64_t) tk * Hk + hk) * SV, * qr = qs + ((int64_t) tk * Hk + hk) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) { k[r] = kr[r * LPC + lc]; q[r] = qr[r * LPC + lc]; }
        const float v = vs[((int64_t) tk * H + h) * SV + col], eg = expf(gs[((int64_t) tk * H + h) * 2]), be = gs[((int64_t) tk * H + h) * 2 + 1];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; ++r) kv = __builtin_fmaf(m[r], k[r], kv);
        kv = row16_sum_f(kv);
        const float delta = __builtin_fmaf(-eg, kv, v) * be;
        float at = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; ++r) { m[r] = __builtin_fmaf(eg, m[r], k[r] * delta); at = __builtin_fmaf(m[r], q[r], at); }
        at = row16_sum_f(at);
        if (lc == 0) so[(int64_t) tk * sostep + (int64_t) h * SV + col] = at * scale;
    }
    float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// post: step 5 of k_gdn_head_n (gated rms norm + q8_1) for block (h, tk); SV threads
template <int SV, bool Fixed = false>
__global__ void __launch_bounds__(SV) k_gdn_pf_post(const float * __restrict__ so, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, int H, float eps, int64_t zst = 0) {   // zst: floats between z rows (0: H SV)
    if constexpr (Fixed) { H = 32; zst = 12288; }
    __shared__ float red[SV / 64];
    const int t = threadIdx.x, h = blockIdx.x, tk = blockIdx.y, HS = H * SV;
    const int i = tk * HS + h * SV + t;
    const float v = so[i];
    float s = v * v;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((t & 63) == 0) red[t / 64] = s;
    __syncthreads();
    float ss = 0.0f;
    for (int k = 0; k < SV / 64; ++k) ss += red[k];
    const float sc = rsqrtf(ss / SV + eps);
    const float zz = z[zst ? tk * zst + h * SV + t : i];
    const float yi = (sc * v * nw[t]) * (Fixed ? 1.0f / (1.0f + expf(-zz)) : gdn_gate(zz));
    y[i] = yi;
    float amax = fabsf(yi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

#include "../qwen4-35b-a3b/q4_resident_verify.inc"


extern thread_local int live40;
// First XOR 32 and 16 keep the reference additions. After each butterfly,
// the two equal halves make a row rotation equivalent to the exact next XOR.
static __device__ __forceinline__ float sum99(float x){
    x+=__shfl_xor(x,32,64);
    x+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),0x401f));
    return row16_sum(x);
}
template<int M> static __device__ __forceinline__ int d99(int x){
    return __builtin_amdgcn_update_dpp(0,x,M,0xf,0xf,false);
}
static __device__ __forceinline__ float max99(float v){
    v=fmaxf(v,__int_as_float(d99<0xb1>(__float_as_int(v))));
    v=fmaxf(v,__int_as_float(d99<0x4e>(__float_as_int(v))));
    v=fmaxf(v,__int_as_float(d99<0x124>(__float_as_int(v))));
    v=fmaxf(v,__int_as_float(d99<0x128>(__float_as_int(v))));
    return fmaxf(v,__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v),0x401f)));
}
static __device__ __forceinline__ int add99(int v){
    v+=d99<0xb1>(v);v+=d99<0x4e>(v);v+=d99<0x124>(v);v+=d99<0x128>(v);
    return v+__builtin_amdgcn_ds_swizzle(v,0x401f);
}
struct Beside { hipStream_t st=nullptr,main=nullptr; hipEvent_t a=nullptr,b=nullptr; bool busy=false; };
static Beside &beside(){static thread_local Beside *b=new Beside;return *b;}
static int beside_units(){static const int n=getenv("G9_BESIDE")?atoi(getenv("G9_BESIDE")):60;return n;}
static hipStream_t beside_open(hipStream_t st){   // the save's own queue, behind everything launched so far
    Beside &b=beside();
    if(!b.st){
        const uint64_t m=beside_units()>=60?(1ull<<60)-1:(1ull<<beside_units())-1;const uint32_t w[2]={(uint32_t)m,(uint32_t)(m>>32)};
        G9_CK(hipExtStreamCreateWithCUMask(&b.st,2,w));G9_CK(hipEventCreate(&b.a));G9_CK(hipEventCreate(&b.b));
    }
    b.main=st;G9_CK(hipEventRecord(b.a,st));G9_CK(hipStreamWaitEvent(b.st,b.a,0));return b.st;
}
static void beside_sent(){Beside &b=beside();G9_CK(hipEventRecord(b.b,b.st));b.busy=true;}
template<class T> static T &saved(T &v){Beside &b=beside();if(b.busy){b.busy=false;G9_CK(hipStreamWaitEvent(b.main,b.b,0));}return v;}
// One read of a float matrix for 3, 5, 6 or 8 columns (G9_MVF1=0: off); k_mv_f's own sums in its own order, eight waves a 64-row group.
namespace mvf1 {
typedef uint32_t w4 __attribute__((ext_vector_type(4)));
template<bool BF,int NT> __global__ void __launch_bounds__(512) k_mvf1(const uint8_t *__restrict__ W,const float *__restrict__ x,int64_t xs,float *__restrict__ out,int64_t os,int N,int nsb,size_t rg){
    constexpr int E=BF?64:32;__shared__ float red[NT*512];
    const int S=blockDim.x/64,wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64),lane=threadIdx.x%64;
    const uint8_t *base=W+(size_t)blockIdx.x*rg;float acc[NT];
#pragma unroll
    for(int t=0;t<NT;++t)acc[t]=0.f;
    for(int j=wave;j<nsb;j+=S){
        uint32_t w[32];
#pragma unroll
        for(int q=0;q<8;++q){const w4 v=__builtin_nontemporal_load((const w4*)(base+(size_t)j*8192+q*1024)+lane);w[4*q]=v.x;w[4*q+1]=v.y;w[4*q+2]=v.z;w[4*q+3]=v.w;}
#pragma unroll
        for(int t=0;t<NT;++t){
            const float *xt=x+t*xs+(int64_t)j*E;
#pragma unroll
            for(int i=0;i<E;++i){const float a=BF?__uint_as_float((i&1?w[i/2]>>16:w[i/2]&0xFFFFu)<<16):__uint_as_float(w[BF?0:i]);acc[t]=fmaf(a,xt[i],acc[t]);}
        }
    }
#pragma unroll
    for(int t=0;t<NT;++t)red[(t*S+wave)*64+lane]=acc[t];
    __syncthreads();
    if(wave==0){const int row=blockIdx.x*64+lane;for(int t=0;t<NT;++t){float s=0.f;for(int w=0;w<S;++w)s+=red[(t*S+w)*64+lane];if(row<N)out[t*os+row]=s;}}
}
typedef float f8c __attribute__((ext_vector_type(8)));
// BF16, 2048 columns: k_mvf1's eight part sums in their order, WV waves a group with 8/WV parts each, the next block's weights on their way while this
// one is summed, inputs through the scalar cache. Groups past the last row block take the next C columns (G9_MVF2=0: off, 4 or 8: waves, 1: compare)
template<int C,int WV> __global__ void __launch_bounds__(WV*64) k_mvf2(const uint8_t *__restrict__ W,const float *__restrict__ x0,float *__restrict__ out0,int64_t os,int nrg,size_t rg){
    __shared__ float red[C*512];typedef uint32_t Q4 __attribute__((ext_vector_type(4)));
    const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64),lane=threadIdx.x%64,b=blockIdx.x%nrg,c0=blockIdx.x/nrg*C;
    const uint8_t *base=W+(size_t)b*rg;const float *x=x0+(size_t)c0*2048;float acc[C];Q4 w[8],n[8];
    auto at=[&](int i){return wave+WV*(i/4)+8*(i%4);};
    auto get=[&](int j){const uint8_t *sb=base+(size_t)j*8192;
#pragma unroll
        for(int q=0;q<8;++q)n[q]=__builtin_nontemporal_load((const __attribute__((address_space(1))) Q4*)(sb+q*1024)+lane);};
    get(at(0));__builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
    for(int i=0;i<32/WV;++i){
        const int j=at(i);
        if(i%4==0){
#pragma unroll
            for(int t=0;t<C;++t)acc[t]=0.f;
        }
#pragma unroll
        for(int q=0;q<8;++q){w[q]=n[q];asm volatile("":"+v"(w[q].x),"+v"(w[q].y),"+v"(w[q].z),"+v"(w[q].w));}
        __builtin_amdgcn_sched_barrier(0);if(i+1<32/WV)get(at(i+1));__builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int h=0;h<8;++h){f8c v[C];
#pragma unroll
            for(int t=0;t<C;++t)v[t]=*(const __attribute__((address_space(4))) f8c*)(x+t*2048+j*64+h*8);
#pragma unroll
            for(int k=0;k<4;++k){const uint32_t u=w[h][k];const float lo=__uint_as_float(u<<16),hi=__uint_as_float(u&0xffff0000u);
#pragma unroll
                for(int t=0;t<C;++t){acc[t]=fmaf(lo,v[t][2*k],acc[t]);acc[t]=fmaf(hi,v[t][2*k+1],acc[t]);}}
        }
        if(i%4==3)
#pragma unroll
            for(int t=0;t<C;++t)red[(t*8+wave+WV*(i/4))*64+lane]=acc[t];
    }
    __syncthreads();
    if(wave<C)
#pragma unroll 1
        for(int t=wave;t<C;t+=WV){float a=0.f;
#pragma unroll
            for(int q=0;q<8;++q)a+=red[(t*8+q)*64+lane];
            out0[(c0+t)*os+b*64+lane]=a;}
}
static int mvf2_mode(){static const int m=getenv("G9_MVF2")?atoi(getenv("G9_MVF2")):0;return m;}
static bool run2(const DevMat &W,const float *x,int64_t K,float *out,int nt,hipStream_t st,int wv){
    const V4Layout &L=W.L;if(!live40||live40!=nt||!(nt>=2&&nt<=8&&nt!=7)||L.K!=2048||K!=2048||L.row||L.rem||L.cut!=1||L.n_rg<1||L.N!=64*(int64_t)L.n_rg||L.nsb_full!=32||L.type!=GGML_TYPE_BF16)return false;
    const int cut=L.n_rg>8?1:nt==2||nt==3||nt==5?1:nt/2;const unsigned g=(unsigned)L.n_rg*cut;
#define M2(CC) case CC: if(wv==4)k_mvf2<CC,4><<<g,256,0,st>>>(W.mat(0),x,out,L.N,(int)L.n_rg,L.rg_bytes);else k_mvf2<CC,8><<<g,512,0,st>>>(W.mat(0),x,out,L.N,(int)L.n_rg,L.rg_bytes);break;
    switch(nt/cut){M2(2)M2(3)M2(4)M2(5)M2(6)M2(8)}
#undef M2
    G9_CK(hipGetLastError());static unsigned seen=0;const unsigned k=1u<<(nt+(L.n_rg>64?16:L.n_rg>8?8:0));if(!(seen&k)){seen|=k;fprintf(stderr,"MVF2 W%d %d row blocks, %u groups of %d\n",nt,(int)L.n_rg,g,wv);}
    return true;
}
static bool run1(const DevMat &W,const float *x,int64_t K,float *out,int nt,hipStream_t st);
__global__ void k_mvf_cmp(const unsigned *a,const unsigned *b,unsigned *bad){const unsigned i=blockIdx.x*256+threadIdx.x;if(a[i]!=b[i])atomicAdd(bad,1u);if(!i)atomicAdd(bad+1,1u);}
struct MvfCheck{float *o=nullptr;unsigned *bad=nullptr;void say(){unsigned v[2]={};if(bad&&hipMemcpy(v,bad,8,hipMemcpyDeviceToHost)==hipSuccess)fprintf(stderr,"MVF2 CHECK %u launches, %u words differ\n",v[1],v[0]);}};
static MvfCheck &mvf_check(){static MvfCheck *c=new MvfCheck;return *c;}
static bool run(const DevMat &W,const float *x,int64_t K,float *out,int nt,hipStream_t st){
    const int m=mvf2_mode();if(!m)return run1(W,x,K,out,nt,st);
    if(m!=1)return run2(W,x,K,out,nt,st,m==4?4:8)||run1(W,x,K,out,nt,st);
    MvfCheck &c=mvf_check();if(!c.o){G9_CK(hipMalloc((void**)&c.o,8*8192*4));G9_CK(hipMalloc((void**)&c.bad,8));G9_CK(hipMemsetAsync(c.bad,0,8,st));}
    if(!run1(W,x,K,out,nt,st))return false;
    for(int wv:{4,8})if(run2(W,x,K,c.o,nt,st,wv)){k_mvf_cmp<<<(unsigned)((W.L.N*nt+255)/256),256,0,st>>>((const unsigned*)out,(const unsigned*)c.o,c.bad);G9_CK(hipGetLastError());}
    static int n=0;if(++n%200==0){G9_CK(hipStreamSynchronize(st));c.say();}
    return true;
}
static bool run1(const DevMat &W,const float *x,int64_t K,float *out,int nt,hipStream_t st){
    static const bool on=!getenv("G9_MVF1")||atoi(getenv("G9_MVF1"));const V4Layout &L=W.L;
    if(!on||!live40||live40!=nt||!(nt==3||nt==5||nt==6||nt==8)||L.K!=K||L.row||L.rem||L.cut!=1||L.n_rg<1||!(L.type==GGML_TYPE_BF16||L.type==GGML_TYPE_F32))return false;
    const int S=(int)std::min<int64_t>(std::min<int64_t>(8,(960+L.n_rg-1)/L.n_rg),L.nsb_full);
#define M1(CC) case CC: if(L.type==GGML_TYPE_BF16)k_mvf1<true,CC><<<(unsigned)L.n_rg,64*S,0,st>>>(W.mat(0),x,K,out,L.N,(int)L.N,(int)L.nsb_full,L.rg_bytes);else k_mvf1<false,CC><<<(unsigned)L.n_rg,64*S,0,st>>>(W.mat(0),x,K,out,L.N,(int)L.N,(int)L.nsb_full,L.rg_bytes);break;
    switch(nt){M1(3)M1(5)M1(6)M1(8)}
#undef M1
    G9_CK(hipGetLastError());static unsigned seen=0;if(!(seen&(1u<<nt))){seen|=1u<<nt;fprintf(stderr,"MVF1 W%d %d groups of %d\n",nt,(int)L.n_rg,S);}
    return true;
}
}
// G9_BANK=1: the checking pass also leaves the state after its last token in a second bank; a pass whose guesses were all right swaps
// banks instead of computing those sums again. 2: today's commit, then both banks compared word for word. G9_BANK_W: widths, a digit each.
struct Bank { std::vector<DevBuf> alt; DevBuf cl; int n=0,cnt=0; unsigned long long same=0,swaps=0; ~Bank(){if(same||swaps)fprintf(stderr,"BANK swaps %llu, words compared equal %llu\n",swaps,same);} };
static Bank &bank(int slot){static thread_local std::vector<std::unique_ptr<Bank>> *b=new std::vector<std::unique_ptr<Bank>>;if((size_t)slot>=b->size())b->resize(slot+1);auto &p=(*b)[slot];if(!p)p=std::make_unique<Bank>();return *p;}
static int bank_mode(){static const int m=getenv("G9_BANK")?atoi(getenv("G9_BANK")):1;return m;}
static bool bank_width(int n){static const char *w=getenv("G9_BANK_W")?getenv("G9_BANK_W"):"568";return strchr(w,'0'+n)!=nullptr;}
__global__ void k_bank_cmp(const unsigned *a,const unsigned *b,unsigned *bad){const unsigned i=blockIdx.x*256+threadIdx.x;if(a[i]!=b[i])atomicAdd(bad,1u);}
extern thread_local int join_width,join_calls;
template<int NT>
__global__ void __launch_bounds__(1024) k_lab_gdn16(
    const block_q8_1 * __restrict__ xq,const uint8_t * __restrict__ wa,const uint8_t * __restrict__ wb,
    const float * __restrict__ dt,const float * __restrict__ sa,const float * __restrict__ qkv,
    const float * __restrict__ past,const float * __restrict__ cw,
    const float *state,float *qs,float *ks,float *vs,float *gs,const float *z,const float *norm,float *out,block_q8_1 *quant,
    float eps,float scale,float *next) {
    constexpr int nt=NT, Max=NT, Heads=32, KeyHeads=16, SV=128, ZStride=12288;
    static_assert(nt>=2 && nt<=8);
    constexpr int Split = 16, Rows = SV / Split, Tile = 1024 / Split, Passes = SV / Tile;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % KeyHeads, lane = t % Split;
    if (nt < 2 || nt > Max) return;
    __shared__ float q[Max][SV], k[Max][SV], v[Max][SV], g[Max][2], scan[Max][SV], sums[Max][2];

    float m[Passes][Rows];
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const float *row = state + (h * SV + pass * Tile + t / Split) * SV;
#pragma unroll
        for (int r = 0; r < Rows; ++r) m[pass][r] = row[r * Split + lane];
    }

    __shared__ float red[NT][4];
    const int wave=t/64, j=t%128, l=t%64;
    float own[NT];
    if(wave<6){
        const int ch=wave<2 ? hk*128+j : wave<4 ? 2048+hk*128+j : 4096+h*128+j;
        float taps[4],win[3+NT];
#pragma unroll
        for(int r=0;r<4;r++)taps[r]=cw[4*ch+r];
#pragma unroll
        for(int r=0;r<3;r++)win[r]=past[3*ch+r];
#pragma unroll
        for(int i=0;i<NT;i++)win[3+i]=qkv[12288*i+ch];
#pragma unroll
        for(int i=0;i<NT;i++){
            float cv=0.f;
#pragma unroll
            for(int r=0;r<4;r++)cv+=win[i+r]*taps[r];
            const float val=cv/(1.f+expf(-cv));
            if(wave<4){
                own[i]=val;
                float sq=val*val;
                sq=sum99(sq);
                if(!l)red[i][wave]=sq;
            }else{
                v[i][j]=val;
                vs[(i*32+h)*128+j]=val;
            }
        }
    }else if(wave<6+2*NT){
        const int gate=(wave-6)&1;
        const uint8_t * w=(gate==0?wa:wb)+2176*h+34*l;
        __half_raw hr;hr.x=*(const uint16_t*)w;
        const float dw=__half2float(__half(hr));
        int a[8];
#pragma unroll
        for(int r=0;r<8;r++)a[r]=*(const int*)(w+2+4*r);
#pragma unroll
        for(int i=(wave-6)/2;i<NT;i+=5){
            const block_q8_1 &xb=xq[i*64+l];
            int acc=0;
#pragma unroll
            for(int r=0;r<8;r++)acc=__builtin_amdgcn_sdot4(a[r],*(const int*)(xb.qs+4*r),acc,false);
            const float factor=dw*__low2float(xb.ds);
            float rounded;
            asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(rounded) : "v"(factor),"v"((float)acc));
            float val=r20_ab(rounded);
            if(!l){
                if(gate==0){
                    const float xx=val+dt[h];
                    val=(xx>20.f ? xx:log1pf(expf(xx)))*sa[h];
                }else val=1.f/(1.f+expf(-val));
                g[i][gate]=val;
                gs[(i*32+h)*2+gate]=val;
            }
        }
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
    if(wave<4){
        const int b=wave&2;
#pragma unroll
        for(int i=0;i<NT;i++){
            const float ss=(0.f+red[i][b])+red[i][b+1];
            const float sc=rsqrtf(ss/SV+eps/SV);
            const float r=(own[i]*sc)*(1.f/sqrtf((float)SV));
            if(wave<2)q[i][j]=r;
            else k[i][j]=r;
            if(h<KeyHeads)(wave<2?qs:ks)[(i*KeyHeads+hk)*SV+j]=r;
        }
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
#pragma unroll 1
    for (int tok = 0; tok < nt; ++tok) {
        const float eg = expf(g[tok][0]), be = g[tok][1];
        float kr[Rows], qr[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            kr[r] = k[tok][r * Split + lane];
            qr[r] = q[tok][r * Split + lane];
        }
#pragma unroll
        for (int pass = 0; pass < Passes; ++pass) {
            const int col = pass * Tile + t / Split;
            float kv = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) kv = fmaf(m[pass][r], kr[r], kv);
            kv = row16_sum(kv);
            const float delta = be * fmaf(-eg, kv, v[tok][col]);
            float at = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                // Gfx906 R20 control: delta*k rounds before eg*m is fused.
                m[pass][r] = fmaf(eg, m[pass][r], delta * kr[r]);
                at = fmaf(m[pass][r], qr[r], at);
            }
            at = row16_sum(at);
            if (lane == 0) scan[tok][col] = at * scale;
        }
    }
    if(next){
#pragma unroll
        for(int pass=0;pass<Passes;++pass){
            float *row=next+(h*SV+pass*Tile+t/Split)*SV;
#pragma unroll
            for(int r=0;r<Rows;++r)row[r*Split+lane]=m[pass][r];
        }
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();

    for (int i = t; i < nt * SV; i += 1024) {
        const int tok = i / SV, col = i % SV;
        const float value = scan[tok][col];
        float s = value * value;
        s=sum99(s);
        if ((t & 63) == 0) sums[tok][col / 64] = s;
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();

    for (int i = t; i < nt * SV; i += 1024) {
        const int tok = i / SV, col = i % SV;
        const float ss = (0.f + sums[tok][0]) + sums[tok][1];
        const float sc = rsqrtf(ss / SV + eps);
        const float zz = z[tok * ZStride + h * SV + col];
        const float yi = (sc * scan[tok][col] * norm[col]) * (1.f / (1.f + expf(-zz)));
        const int dst = (tok * Heads + h) * SV + col;
        out[dst] = yi;
        float amax = fabsf(yi);
        amax=max99(amax);
        const float d = amax / 127.f;
        const int8_t qi = amax == 0.f ? 0 : roundf(yi / d);
        int sum = qi;
        sum=add99(sum);
        quant[dst / 32].qs[dst % 32] = qi;
        if (dst % 32 == 0) quant[dst / 32].ds = make_half2(d, d * sum);
    }
}


template<int NT>
__global__ void __launch_bounds__(1024) k_joint50(
    const block_q8_1 * __restrict__ xq,const uint8_t * __restrict__ wa,const uint8_t * __restrict__ wb,
    const float * __restrict__ dt,const float * __restrict__ sa,const float * __restrict__ qkv,
    const float * __restrict__ past,const float * __restrict__ cw,
    const float *state,float *qs,float *ks,float *vs,float *gs,const float *z,const float *norm,float *out,block_q8_1 *quant,
    float eps,float scale,float *next) {
    constexpr int nt=NT, Max=NT, Heads=32, KeyHeads=16, SV=128, ZStride=12288;
    static_assert(nt>=2 && nt<=8);
    constexpr int Split = 16, Rows = SV / Split, Tile = 1024 / Split, Passes = SV / Tile;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % KeyHeads, lane = t % Split;
    if (nt < 2 || nt > Max) return;
    __shared__ float q[Max][16][12], k[Max][16][12], v[Max][SV], g[Max][2], scan[Max][SV];

    float m[Passes][Rows];
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const float *row = state + (h * SV + pass * Tile + t / Split) * SV;
#pragma unroll
        for (int r = 0; r < Rows; ++r) m[pass][r] = row[r * Split + lane];
    }


    const int wave=t/64,l=t%64;
    // Each of the first two waves owns one complete Q or K vector.
    if(wave<4){
        const int ch0=wave<2 ? 2048*wave+hk*128+l : 4096+h*128+l+64*(wave-2);
        float pair[2][NT];
#pragma unroll
        for(int u=0;u<2;++u){
            if(wave>=2&&u)break;
            const int ch=ch0+64*u;
            float taps[4],win[3+NT];
#pragma unroll
            for(int r=0;r<4;r++)taps[r]=cw[4*ch+r];
#pragma unroll
            for(int r=0;r<3;r++)win[r]=past[3*ch+r];
#pragma unroll
            for(int r=0;r<NT;r++)win[r+3]=qkv[12288*r+ch];
#pragma unroll
            for(int r=0;r<NT;r++){
                float cv=0.f;
#pragma unroll
                for(int a=0;a<4;a++)cv+=win[r+a]*taps[a];
                const float val=cv/(1.f+expf(-cv));
                if(wave<2)pair[u][r]=val;
                else{
                    int p=l+64*(wave-2);
                    v[r][p]=val;
                    vs[(r*32+h)*128+p]=val;
                }
            }
        }
        if(wave<2){
#pragma unroll
            for(int i=0;i<NT;++i){
                float a=pair[0][i]*pair[0][i],b=pair[1][i]*pair[1][i];
                {
                    a=sum99(a);
                    b=sum99(b);
                }
                const float ss=(0.f+__shfl(a,0,64))+__shfl(b,0,64);
                const float sc=rsqrtf(ss/SV+eps/SV);
#pragma unroll
                for(int u=0;u<2;++u){
                    const int pos=l+64*u;
                    const float r=(pair[u][i]*sc)*(1.f/sqrtf((float)SV));
                    if(wave==0)q[i][pos%16][pos/16]=r;
                    else k[i][pos%16][pos/16]=r;
                    if(h<KeyHeads)(wave==0?qs:ks)[(i*KeyHeads+hk)*SV+pos]=r;
                }
            }
        }
    }else if(wave<4+2*NT){
        const int gate=(wave-4)&1;
        const uint8_t * w=(gate==0?wa:wb)+2176*h+34*l;
        __half_raw hr;hr.x=*(const uint16_t*)w;
        const float dw=__half2float(__half(hr));
        int a[8];
#pragma unroll
        for(int r=0;r<8;r++)a[r]=*(const int*)(w+2+4*r);
#pragma unroll
        for(int i=(wave-4)/2;i<NT;i+=6){
            const block_q8_1 &xb=xq[i*64+l];
            int acc=0;
#pragma unroll
            for(int r=0;r<8;r++)acc=__builtin_amdgcn_sdot4(a[r],*(const int*)(xb.qs+4*r),acc,false);
            const float factor=dw*__low2float(xb.ds);
            float rounded;
            asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(rounded) : "v"(factor),"v"((float)acc));
            float val=r20_ab(rounded);
            if(!l){
                if(gate==0){
                    const float xx=val+dt[h];
                    val=(xx>20.f ? xx:log1pf(expf(xx)))*sa[h];
                }else val=1.f/(1.f+expf(-val));
                g[i][gate]=gate==0?expf(val):val;
                gs[(i*32+h)*2+gate]=val;
            }
        }
    }

    float zz50[2],nw50[2];
    if(wave<nt){
#pragma unroll
        for(int u=0;u<2;++u){
            zz50[u]=z[wave*ZStride+h*SV+l+64*u];
            nw50[u]=norm[l+64*u];
        }
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
#pragma unroll 1
    for (int tok = 0; tok < nt; ++tok) {
        const float eg = g[tok][0], be = g[tok][1];
        float kr[Rows], qr[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            kr[r] = k[tok][lane][r];
            qr[r] = q[tok][lane][r];
        }
#pragma unroll
        for (int pass = 0; pass < Passes; ++pass) {
            const int col = pass * Tile + t / Split;
            float kv = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) kv = fmaf(m[pass][r], kr[r], kv);
            kv = row16_sum(kv);
            const float delta = be * fmaf(-eg, kv, v[tok][col]);
            float at = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                // Gfx906 R20 control: delta*k rounds before eg*m is fused.
                m[pass][r] = fmaf(eg, m[pass][r], delta * kr[r]);
                at = fmaf(m[pass][r], qr[r], at);
            }
            at = row16_sum(at);
            if (lane == 0) scan[tok][col] = at * scale;
        }
    }
    if(next){
#pragma unroll
        for(int pass=0;pass<Passes;++pass){
            float *row=next+(h*SV+pass*Tile+t/Split)*SV;
#pragma unroll
            for(int r=0;r<Rows;++r)row[r*Split+lane]=m[pass][r];
        }
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();


    if(wave<nt){
        const int tok=wave;
        float a=scan[tok][l],b=scan[tok][l+64];
        a*=a;b*=b;
        {
            a=sum99(a);b=sum99(b);
        }
        const float ss=(0.f+__shfl(a,0,64))+__shfl(b,0,64);
        const float sc=rsqrtf(ss / SV + eps);
#pragma unroll
        for(int u=0;u<2;++u){
            const int col=l+u*64;
            const float zz=zz50[u];
        const float yi = (sc * scan[tok][col] * nw50[u]) * (1.f / (1.f + expf(-zz)));
        const int dst = (tok * Heads + h) * SV + col;
        out[dst] = yi;
        float amax = fabsf(yi);
        amax=max99(amax);
        const float d = amax / 127.f;
        const int8_t qi = amax == 0.f ? 0 : roundf(yi / d);
        int sum = qi;
        sum=add99(sum);
        quant[dst / 32].qs[dst % 32] = qi;
        if (dst % 32 == 0) quant[dst / 32].ds = make_half2(d, d * sum);
        }
    }
}



struct alignas(256) Ref50 {unsigned data[8*13504];unsigned bad[6];};
static thread_local Ref50* ref50=nullptr;
static thread_local unsigned calls50[9]={};
static thread_local size_t compared50=0;
template<bool Check>
__global__ void compare50(Ref50* saved,const unsigned*qs,const unsigned*ks,const unsigned*vs,const unsigned*gs,const unsigned*fo,const unsigned*qo,int n){
    unsigned j=blockIdx.x*256+threadIdx.x;
    if(j>=n*13504)return;
    unsigned x,c;
    if(j<2048*n){x=qs[j];c=0;}
    else if(j<4096*n){x=ks[j-2048*n];c=1;}
    else if(j<8192*n){x=vs[j-4096*n];c=2;}
    else if(j<8256*n){x=gs[j-8192*n];c=3;}
    else if(j<12352*n){x=fo[j-8256*n];c=4;}
    else{x=qo[j-12352*n];c=5;}
    if constexpr(Check){if(x!=saved->data[j])atomicAdd(saved->bad+c,1u);}
    else saved->data[j]=x;
}
void report50(hipStream_t st){
    unsigned b[6]={};
    if(ref50){
        G9_CK(hipMemcpyAsync(b,ref50->bad,sizeof b,hipMemcpyDeviceToHost,st));
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipFree(ref50));ref50=nullptr;
    }
    fprintf(stderr,"CHECK99 %u\n",calls50[8]);
    fprintf(stderr,"CHECK50 %u %u %u %u %u %zu %u %u %u %u %u %u\n",calls50[2],calls50[3],calls50[4],calls50[5],calls50[6],compared50,b[0],b[1],b[2],b[3],b[4],b[5]);
    for(auto x:b)if(x)throw std::runtime_error("50 byte mismatch");
    for(auto& c:calls50)c=0;compared50=0;
}
// commit (ruby): advance every recurrent layer's state by the first a tokens of the last forward_n, recomputing the
// step from the saved k / v / gates with k_gdn_head's math and lane order (so the state equals what a tokens of
// decode() leave); conv state: shift in the saved qkv rows (read half pin, write half pout; one thread a channel).
struct GdnCommitL { float * S; float * conv; const float * qkv; const float * ks; const float * vs; const float * gs; };
template <int SV>
__global__ void __launch_bounds__(512) k_gdn_commit(const GdnCommitL * __restrict__ Ls, int a, int conv_dim, int KC, int key_dim,
                                                    int64_t half, int pin, int pout, int Hk, int H, int64_t qst) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const GdnCommitL Lr = Ls[blockIdx.y];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC;
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const int col = pp * CPP + t / LPC;
        float * row = Lr.S + ((int64_t) h * SV + col) * SV;
        float m[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
        for (int tk = 0; tk < a; ++tk) {
            const float * k = Lr.ks + ((int64_t) tk * Hk + hk) * SV;
            const float eg = expf(Lr.gs[((int64_t) tk * H + h) * 2]), be = Lr.gs[((int64_t) tk * H + h) * 2 + 1];
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kr[r] = k[r * LPC + lc];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * kr[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (Lr.vs[(int64_t) tk * H * SV + h * SV + col] - eg * kv) * be;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = eg * m[r] + kr[r] * delta;
        }
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
    }
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        if (part == 2 || h < Hk) {
            const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
            float st[8];
            for (int i = 0; i < KC - 1; ++i) st[i] = Lr.conv[pin * half + ch * (KC - 1) + i];
            for (int tk = 0; tk < a; ++tk) {
                for (int i = 0; i + 1 < KC - 1; ++i) st[i] = st[i + 1];
                st[KC - 2] = Lr.qkv[(int64_t) tk * qst + ch];
            }
            for (int i = 0; i < KC - 1; ++i) Lr.conv[pout * half + ch * (KC - 1) + i] = st[i];
        }
    }
}

// Four independent 32-column blocks per head. The other blocks commit the conv and
// PLE histories from disjoint buffers on this same stream. No cross-block handoff.
__global__ void __launch_bounds__(512) k_q4_r17_commit(const GdnCommitL * __restrict__ Ls, int a, int Hk, int H,
        int C, int64_t qst, int pin, const float * hist, const float * pn, float * ho, int HW, int HN) {
    constexpr int SV = 128, LPC = 16, RPL = SV / LPC, CPP = 512 / LPC;
    const int b = blockIdx.x, t = threadIdx.x;
    if (b == gridDim.x - 1) {   // one block per layer, striping k_ple_hist's channels across layers
        for (int c = blockIdx.y * 512 + t; c < HW; c += gridDim.y * 512)
            for (int j = 0; j < HN; ++j) {
                const int src = a + j;
                ho[(int64_t) j * HW + c] = src < HN ? hist[(int64_t) src * HW + c] : pn[(int64_t) (src - HN) * HW + c];
            }
        return;
    }
    const GdnCommitL Lr = Ls[blockIdx.y];
    if (b >= 4 * H) {   // KC = 4: keep the last three rows of [old window, accepted qkv]
        const int ch = (b - 4 * H) * 512 + t;
        if (ch >= C) return;
        const float * old = Lr.conv + ((int64_t) pin * C + ch) * 3;
        float * dst = Lr.conv + ((int64_t) (pin ^ (a & 1)) * C + ch) * 3;
        float tail[3];   // one thread owns ch, including even a when old == dst
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src = a + j;
            tail[j] = src < 3 ? old[src] : Lr.qkv[(int64_t) (src - 3) * qst + ch];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) dst[j] = tail[j];
        return;
    }
    // One chunk of up to 8 rows. Only the state blocks reach this barrier.
    const int h = b / 4, hk = h % Hk, lc = t % LPC, cb = (b % 4) * CPP, col = cb + t / LPC;
    __shared__ float lk[8][SV], lv[8][CPP], lg[8][2];
    float * row = Lr.S + ((int64_t) h * SV + col) * SV;
    float m[RPL];
#pragma unroll
    for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = t + 512 * u;
        if (i < a * SV) lk[i / SV][i % SV] = Lr.ks[((int64_t) (i / SV) * Hk + hk) * SV + i % SV];
    }
    if (t < a * CPP) lv[t / CPP][t % CPP] = Lr.vs[((int64_t) (t / CPP) * H + h) * SV + cb + t % CPP];
    if (t < 2 * a) lg[t / 2][t % 2] = Lr.gs[((int64_t) (t / 2) * H + h) * 2 + t % 2];
    __syncthreads();
    // Pin the contractions of all four passes of k_gdn_commit on gfx906.
    // In particular delta * k rounds first, then eg * m is fused into it.
    for (int tk = 0; tk < a; ++tk) {
        const float eg = expf(lg[tk][0]), be = lg[tk][1];
        float kr[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) kr[r] = lk[tk][r * LPC + lc];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; ++r) kv = fmaf(m[r], kr[r], kv);
#pragma unroll
        for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
        const float delta = be * fmaf(-eg, kv, lv[tk][t / LPC]);
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = fmaf(eg, m[r], delta * kr[r]);
    }
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// k_q4_r17_commit without its state blocks: the conv windows and the n-gram history.
__global__ void __launch_bounds__(512) k_bank_commit(const GdnCommitL * __restrict__ Ls, int a, int C, int64_t qst, int pin,
        const float * hist, const float * pn, float * ho, int HW, int HN) {
    const int b = blockIdx.x, t = threadIdx.x;
    if (b == gridDim.x - 1) {
        for (int c = blockIdx.y * 512 + t; c < HW; c += gridDim.y * 512)
            for (int j = 0; j < HN; ++j) {
                const int src = a + j;
                ho[(int64_t) j * HW + c] = src < HN ? hist[(int64_t) src * HW + c] : pn[(int64_t) (src - HN) * HW + c];
            }
        return;
    }
    const GdnCommitL Lr = Ls[blockIdx.y];
    const int ch = b * 512 + t;
    if (ch >= C) return;
    const float * old = Lr.conv + ((int64_t) pin * C + ch) * 3;
    float * dst = Lr.conv + ((int64_t) (pin ^ (a & 1)) * C + ch) * 3;
    float tail[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) { const int src = a + j; tail[j] = src < 3 ? old[src] : Lr.qkv[(int64_t) (src - 3) * qst + ch]; }
#pragma unroll
    for (int j = 0; j < 3; ++j) dst[j] = tail[j];
}

struct RopeP { float theta_scale; int n_dims; int sec[4]; };

// q: per-head rms norm, imrope; k: per-head rms norm, imrope, -> f16 cache; v -> f16 cache. One block (head_dim) per head.
static __device__ __forceinline__ void attn_prep_body(const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
                            const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
                            uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, int n_head, int n_head_kv, int hd, float eps,
                            RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * __restrict__ pp = nullptr) {
    const int64_t rb = q8 ? 16 + hd : 2 * hd;   // bytes a (position, kv head) cache row
    extern __shared__ float sh[];   // hd + 8
    const int b = blockIdx.x, t = threadIdx.x;
    {   // token blockIdx.y (forward_n): its rows, cache rows and positions
        const int tk = blockIdx.y;
        qg += (int64_t) tk * 2 * n_head * hd; kin += (int64_t) tk * n_head_kv * hd; vin += (int64_t) tk * n_head_kv * hd;
        qout += (int64_t) tk * n_head * hd; gate += (int64_t) tk * n_head * hd;
        kc += (int64_t) tk * n_head_kv * rb; vc += (int64_t) tk * n_head_kv * rb;
        if (pp) { p0 = pp[4 * tk]; p1 = pp[4 * tk + 1]; p2 = pp[4 * tk + 2]; p3 = pp[4 * tk + 3]; }   // image rows
        else { p0 += tk; p1 += tk; p2 += tk; p3 += tk; }
    }
    const bool isq = b < n_head;
    const int h = isq ? b : b - n_head;
    const float x = isq ? qg[(int64_t) h * 2 * hd + t] : kin[h * hd + t];
    float s = x * x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[hd + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < hd / 64; ++i) s += sh[hd + i];
    const float xn = rsqrtf(s / hd + eps) * x * (isq ? qn[t] : kn[t]);
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;             // pair index; iw / 2
        const int sect = rp.sec[0] + rp.sec[1] + rp.sec[2] + rp.sec[3];
        const int sector = i % sect;
        int p;
        if (sector % 3 == 1 && sector < 3 * rp.sec[1]) p = p1;
        else if (sector % 3 == 2 && sector < 3 * rp.sec[2]) p = p2;
        else if (sector % 3 == 0 && sector < 3 * rp.sec[0]) p = p0;
        else p = p3;
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (isq) {
        qout[h * hd + t] = r;
        gate[h * hd + t] = qg[(int64_t) h * 2 * hd + hd + t];
    } else if (!q8) {
        ((__half *) (kc + h * rb))[t] = __float2half(r);
        ((__half *) (vc + h * rb))[t] = __float2half(vin[h * hd + t]);
    } else {   // ggml q8_0 math per 32-dim block (lanes t .. t + 31 of a wave half)
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float x = w ? vin[h * hd + t] : r;
            uint8_t * row = (w ? vc : kc) + h * rb;
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            row[16 + t] = (uint8_t) (int8_t) (amax == 0.0f ? 0 : roundf(x / d));
            if ((t & 31) == 0) ((__half *) row)[t >> 5] = __float2half(d);
        }
    }
}

__global__ void k_attn_prep(const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
                            const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
                            uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, int n_head, int n_head_kv, int hd, float eps,
                            RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * __restrict__ pp = nullptr) {
    attn_prep_body(qg, kin, vin, qn, kn, qout, gate, kc, vc, n_head, n_head_kv, hd, eps, rp, p0, p1, p2, p3, q8, pp);
}

// plain decode attention: one block (hd threads) per q head; scores in global scratch [n_head][n_ctx]
__global__ void k_attn_decode(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
                              const float * __restrict__ gate, float * __restrict__ out, float * __restrict__ scores,
                              int n_kv, int n_head_kv, int hd, int gqa, float scale, int n_ctx) {
    __shared__ float qs[512];
    __shared__ float red[8];
    const int h = blockIdx.x, t = threadIdx.x, kvh = h / gqa, nw = blockDim.x / 64;
    qs[t] = q[h * hd + t];
    __syncthreads();
    float * sc = scores + (int64_t) h * n_ctx;
    float mx = -INFINITY;
    for (int p = t; p < n_kv; p += blockDim.x) {
        const __half * kr = K + ((int64_t) p * n_head_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qs[i] * __half2float(kr[i]);
        s *= scale;
        sc[p] = s;
        mx = fmaxf(mx, s);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
    if (t % 64 == 0) red[t / 64] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int p = t; p < n_kv; p += blockDim.x) { const float e = expf(sc[p] - mx); sc[p] = e; sum += e; }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if (t % 64 == 0) red[t / 64] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < nw; ++i) sum += red[i];
    __threadfence_block();
    __syncthreads();
    float acc = 0.0f;
    for (int p = 0; p < n_kv; ++p) acc += sc[p] * __half2float(V[((int64_t) p * n_head_kv + kvh) * hd + t]);
    const float gg = gate[h * hd + t];
    out[h * hd + t] = (acc / sum) * (1.0f / (1.0f + expf(-gg)));
}

// split-K attention decode (ruby): block (kv head, chunk of CH keys), 256 threads; the gqa (<= 8) q heads of the kv
// head share every K / V load. Steps of 32 keys: scores by 8 lanes a key (32 dims each, xor-shuffle sum), an online
// softmax per head (running max m, sum l), then thread d accumulates V[key][d] for every head. Writes acc / m / l per
// (chunk, q head); k_attn_combine merges the chunks and applies the sigmoid gate. hd == 256.
template <int G, bool UnrollQ = false, bool Single = false>   // G = gqa (q heads a kv head), a template parameter: runtime guards made the code a maze of branches
static __device__ __forceinline__ void attn_split_body(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head, int kvh, int ch, int nch) {
    constexpr int HD = 256;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    if constexpr (UnrollQ) {
        static_assert(G == 8 && HD == 256, "R13 dense Q staging");
#pragma unroll
        for (int h = 0; h < G; ++h) qs[h][t] = q[(kvh * G + h) * HD + t];
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    }
    if (!Single && t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    using Stride = std::conditional_t<Single, int, int64_t>;
    const Stride rs = Stride(n_head_kv) * HD;   // halves a cache row
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        // scores: 8 lanes a key; lane part8 takes the 16-byte chunks part8 + 8u (u = 0..3): a key's 8 lanes read 128
        // contiguous bytes a step, and their q reads fall 8 floats apart (2-way bank conflicts, not 8)
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + min(p, p1 - 1) * rs + kvh * HD);   // past the end: a valid row, masked
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {   // online softmax: half a wave a head (lane k = key k), shuffles inside the half
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = Single ? -INFINITY : ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) {
                if constexpr (Single) { ml[h][0] = mn; ml[h][1] = 0.0f + sum; }
                else {
                    const float c = mo == -INFINITY ? 0.0f : expf(mo - mn);
                    cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum;
                }
            }
        }
        __syncthreads();
        if constexpr (!Single) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        }
        __half vh[32];   // all 32 loads in flight before the math
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = V[min(pb + k, p1 - 1) * rs + kvh * HD + t];   // weight 0 past the end
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        if constexpr (Single) break;   // no next step can overwrite sc
        __syncthreads();
    }
    float * pa = part + (int64_t) ch * n_head * HD;                                  // acc [chunk][q head][d]
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;     // m, l [chunk][q head]
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}
template <int G, bool UnrollQ = false, bool Single = false>   // G = gqa (q heads a kv head), a template parameter: runtime guards made the code a maze of branches
static __device__ __forceinline__ void body59(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head, int kvh, int ch, int nch) {
    constexpr int HD = 256;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    if constexpr (UnrollQ) {
        static_assert(G == 8 && HD == 256, "R13 dense Q staging");
#pragma unroll
        for (int h = 0; h < G; ++h) qs[h][t ^ ((t >> 3) & 4)] = q[(kvh * G + h) * HD + t];
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    }
    if (!Single && t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    using Stride = std::conditional_t<Single, int, int64_t>;
    const Stride rs = Stride(n_head_kv) * HD;   // halves a cache row
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        // scores: 8 lanes a key; lane part8 takes the 16-byte chunks part8 + 8u (u = 0..3): a key's 8 lanes read 128
        // contiguous bytes a step, and their q reads fall 8 floats apart (2-way bank conflicts, not 8)
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + min(p, p1 - 1) * rs + kvh * HD);   // past the end: a valid row, masked
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = (8 * (part8 + 8 * u) + 2 * e) ^ (part8 & 4);
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {   // online softmax: half a wave a head (lane k = key k), shuffles inside the half
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = Single ? -INFINITY : ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) {
                if constexpr (Single) { ml[h][0] = mn; ml[h][1] = 0.0f + sum; }
                else {
                    const float c = mo == -INFINITY ? 0.0f : expf(mo - mn);
                    cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum;
                }
            }
        }
        __syncthreads();
        if constexpr (!Single) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        }
        __half vh[32];   // all 32 loads in flight before the math
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = V[min(pb + k, p1 - 1) * rs + kvh * HD + t];   // weight 0 past the end
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        if constexpr (Single) break;   // no next step can overwrite sc
        __syncthreads();
    }
    float * pa = part + (int64_t) ch * n_head * HD;                                  // acc [chunk][q head][d]
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;     // m, l [chunk][q head]
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}
__global__ void __launch_bounds__(256) k_split59(const float * q, const __half * K, const __half * V,
        float * part, int ps, int n0, float scale) {
    const int b = blockIdx.z, ch = blockIdx.y, n = n0 + b, nch = (n + 31) >> 5;
    if (ch >= nch) return;
    body59<8, true, true>(q + b * 4096, K, V, part + b * ps, n, 2, 32, scale, 16, blockIdx.x, ch, nch);
}


template <int G>
__global__ void __launch_bounds__(256) k_attn_split(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head) {
    attn_split_body<G>(q, K, V, part, n_kv, n_head_kv, CH, scale, n_head, blockIdx.x, blockIdx.y, gridDim.y);
}

// k_attn_split on the q8_0 KV cache (ruby): rows of 8 fp16 scales + 256 int8. Lane part8 of a key takes the 16-dim
// chunks part8 and part8 + 8 (one 16-byte load each); V: thread d reads its int8 and its block's scale.
template <int G>
static __device__ __forceinline__ void attn_split_q8_body(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head, int nch) {
    constexpr int HD = 256, RB = 16 + HD;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache position
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint8_t * kr = K + (int64_t) min(p, p1 - 1) * rs + kvh * RB;   // past the end: a valid row, masked
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) min(pb + k, p1 - 1) * rs + kvh * RB;   // weight 0 past the end
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        __syncthreads();
    }
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

template <int G>
__global__ void __launch_bounds__(256) k_attn_split_q8(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head) {
    attn_split_q8_body<G>(q, K, V, part, n_kv, n_head_kv, CH, scale, n_head, gridDim.y);
}

// k_attn_split / k_attn_split_q8 reworked for long contexts (ruby; the default, G9_ATTN2=0: the old kernels; gqa 6).
// The old kernels read V one dim a thread for all 32 keys of a step (32 2-byte loads a step for f16, 64 1- / 2-byte
// loads for q8_0): here lane dg of a wave takes dims 4 dg .. 4 dg + 3 (one 8-byte f16 load, or a 4-byte int8 load +
// its scale) and the 4 waves split a step's 32 keys (wave w: keys w, w + 4, ...); the V loads are issued before the
// scores, and the waves' partial sums meet once a chunk in LDS. KD = 1 also moves K . q off the LDS-read-per-FMA path:
// f16 KV with q in fp16 (v_dot2_f32_f16, f32 sums), q8_0 KV with q quantized to int8 a 32-dim block (v_dot4_i32_i8,
// llama.cpp's q8_0 attention does the same). NQ query tokens at once (forward_n: MTP verify, check-n, prefill groups):
// rows r = j G + h share every K / V load, token j sees keys < n_kv0 + j; per row the math is the NQ = 1 (decode)
// launch's and masked keys add exact zeros (an empty chunk: m = -inf, skipped by the combine), so each token's result
// equals its own decode launch bit for bit when the chunk size CH is the same (the caller checks). The output layout
// (part, m / l; [token][head] rows) is k_attn_split's / k_attn_splitq's: k_attn_combine is unchanged.
// G9_ATTN_NCH: the most key chunks a split-attention launch uses (default 256; the partials buffer is sized by it)
static int attn_nch() {
    static const int n = getenv("G9_ATTN_NCH") ? std::min(1024, std::max(1, atoi(getenv("G9_ATTN_NCH")))) : 256;   // <= ATTN_NCH_MAX
    return n;
}

typedef _Float16 g9h2 __attribute__((ext_vector_type(2)));
template <int G, bool Q8, int KD, int NQ>
__global__ void __launch_bounds__(256) k_attn_split2(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv0, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD, GR = G * NQ;   // bytes a head's row; query rows
    __shared__ float qs[KD ? 1 : GR][HD];
    __shared__ g9h2 qh[(KD && !Q8) ? GR : 1][HD / 2];
    __shared__ int qi[(KD && Q8) ? GR : 1][HD / 4];
    __shared__ float qd[(KD && Q8) ? GR : 1][HD / 32];
    __shared__ float sc[GR][32], cr[GR], ml[GR][2], red[GR][HD];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7, dg = t & 63, wv = t >> 6;
    auto qrow = [&](int r) { return q + ((int64_t) (r / G) * n_head + kvh * G + r % G) * HD; };
    if constexpr (!KD) {
        for (int i = t; i < GR * HD; i += 256) qs[i / HD][i % HD] = qrow(i / HD)[i % HD];
    } else if constexpr (!Q8) {
        for (int i = t; i < GR * HD / 2; i += 256) {
            const float * x = qrow(i / (HD / 2)) + 2 * (i % (HD / 2));
            g9h2 v; v.x = (_Float16) x[0]; v.y = (_Float16) x[1]; qh[i / (HD / 2)][i % (HD / 2)] = v;
        }
    } else {
        for (int b = t; b < GR * HD / 32; b += 256) {   // q8_0 a 32-dim block of a q row (round to nearest, as quantize_q8_1)
            const float * x = qrow(b / 8) + (b % 8) * 32;
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(x[i]));
            const float d = am / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            for (int j = 0; j < 8; ++j) {
                int v = 0;
                for (int e = 0; e < 4; ++e) v |= ((int) roundf(x[4 * j + e] * id) & 0xFF) << (8 * e);
                qi[b / 8][(b % 8) * 8 + j] = v;
            }
            qd[b / 8][b % 8] = d;
        }
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR][4];
#pragma unroll
    for (int r = 0; r < GR; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][e] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache position
    const uint8_t * Kh = K + (int64_t) kvh * RB, * Vh = V + (int64_t) kvh * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        // V first (it does not depend on the scores): wave wv, keys wv + 4 k; past the end a valid row, weight 0
        uint2 vf[Q8 ? 1 : 8];
        uint32_t vq[Q8 ? 8 : 1];
        __half vs[Q8 ? 8 : 1];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t * vr = Vh + (int64_t) min(pb + wv + 4 * k, p1 - 1) * rs;
            if constexpr (Q8) { vq[k] = *(const uint32_t *) (vr + 16 + 4 * dg); vs[k] = ((const __half *) vr)[dg >> 3]; }
            else vf[k] = *(const uint2 *) (vr + 8 * dg);
        }
        // scores: 8 lanes a key, as k_attn_split / _q8
        const int p = pb + key;
        const uint8_t * kr = Kh + (int64_t) min(p, p1 - 1) * rs;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        if constexpr (!Q8) {
            const uint4 * k4 = (const uint4 *) kr;
            uint4 kw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = part8 + 8 * u;   // dims 8 c .. 8 c + 7
                if constexpr (KD) {
                    const g9h2 * h2 = (const g9h2 *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
#pragma unroll
                        for (int r = 0; r < GR; ++r) s[r] = __builtin_amdgcn_fdot2(qh[r][4 * c + e], h2[e], s[r], false);
                } else {
                    const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
                        const int i = 8 * c + 2 * e;
#pragma unroll
                        for (int r = 0; r < GR; ++r) s[r] += qs[r][i] * f.x + qs[r][i + 1] * f.y;
                    }
                }
            }
        } else {
            const uint4 * kq = (const uint4 *) (kr + 16);
            uint4 kw[2];
            kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
            const __half * ks = (const __half *) kr;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = part8 + 8 * u;   // dims 16 c .. 16 c + 15, scale block c / 2
                const float dk = __half2float(ks[c >> 1]);
                if constexpr (KD) {
                    const int * kv = (const int *) &kw[u];
#pragma unroll
                    for (int r = 0; r < GR; ++r) {
                        int si = 0;
#pragma unroll
                        for (int e = 0; e < 4; ++e) si = __builtin_amdgcn_sdot4(qi[r][4 * c + e], kv[e], si, false);
                        s[r] += (float) si * (dk * qd[r][c >> 1]);
                    }
                } else {
                    const int8_t * qv = (const int8_t *) &kw[u];
                    float ps[GR];
#pragma unroll
                    for (int r = 0; r < GR; ++r) ps[r] = 0.0f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const float f = (float) qv[e];
                        const int i = 16 * c + e;
#pragma unroll
                        for (int r = 0; r < GR; ++r) ps[r] += qs[r][i] * f;
                    }
#pragma unroll
                    for (int r = 0; r < GR; ++r) s[r] += ps[r] * dk;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {   // online softmax, as k_attn_split: half a wave a row, 8 rows a pass
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[r][e] *= cr[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v[4];
            if constexpr (Q8) {
                const float d = __half2float(vs[k]);
#pragma unroll
                for (int e = 0; e < 4; ++e) v[e] = d * (float) (int8_t) (vq[k] >> (8 * e));
            } else {
                const __half2 * h2 = (const __half2 *) &vf[k];
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
            }
#pragma unroll
            for (int r = 0; r < GR; ++r) {
                const float pr = sc[r][wv + 4 * k];
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[r][e] += pr * v[e];
            }
        }
        __syncthreads();
    }
    // the 4 waves' partial sums meet in red (wave order), then thread t writes dim t
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (wv == w)
#pragma unroll
            for (int r = 0; r < GR; ++r)
#pragma unroll
                for (int e = 0; e < 4; ++e) red[r][4 * dg + e] = (w ? red[r][4 * dg + e] : 0.0f) + acc[r][e];
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = red[r][t];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// k_attn_split for NQ query tokens at once (forward_n): the NQ tokens' G q heads of a kv head (rows r = j G + h)
// share every K / V load; token j sees keys < n_kv0 + j. Per row the math is k_attn_split's and masked keys add
// exact zeros (empty chunks: m = -inf, skipped by the combine), so each token's result equals its own k_attn_split
// launch bit for bit when the chunk size CH is the same (the caller checks).
template <int G, int NQ>
__global__ void __launch_bounds__(256) k_attn_splitq(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv0, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, GR = G * NQ;
    __shared__ float qs[GR][HD], sc[GR][32], cr[GR], ml[GR][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < GR * HD; i += 256) {
        const int r = i / HD, j = r / G, h = r % G;
        qs[r][i % HD] = q[((int64_t) j * n_head + kvh * G + h) * HD + i % HD];
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR];
#pragma unroll
    for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * HD;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + min(p, p1 - 1) * rs + kvh * HD);
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int r = 0; r < GR; ++r) s[r] += qs[r][i] * f.x + qs[r][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {   // online softmax: half a wave a row, 8 rows a pass
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r) acc[r] *= cr[r];
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = V[min(pb + k, p1 - 1) * rs + kvh * HD + t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int r = 0; r < GR; ++r) acc[r] += sc[r][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = acc[r];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// k_attn_split_q8 for NQ query tokens at once (forward_n, q8_0 KV): rows r = j G + h share every K / V load; token j
// sees keys < n_kv0 + j. Per row the math is k_attn_split_q8's, so results equal per-token launches bit for bit when
// the chunk size CH is the same (the caller checks).
template <int G, int NQ>
__global__ void __launch_bounds__(256) k_attn_splitq_q8(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv0, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, RB = 16 + HD, GR = G * NQ;
    __shared__ float qs[GR][HD], sc[GR][32], cr[GR], ml[GR][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < GR * HD; i += 256) {
        const int r = i / HD, j = r / G, h = r % G;
        qs[r][i % HD] = q[((int64_t) j * n_head + kvh * G + h) * HD + i % HD];
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR];
#pragma unroll
    for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        const uint8_t * kr = K + (int64_t) min(p, p1 - 1) * rs + kvh * RB;
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[GR];
#pragma unroll
            for (int r = 0; r < GR; ++r) ps[r] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int r = 0; r < GR; ++r) ps[r] += qs[r][i] * f;
            }
#pragma unroll
            for (int r = 0; r < GR; ++r) s[r] += ps[r] * dd[u];
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r) acc[r] *= cr[r];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) min(pb + k, p1 - 1) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int r = 0; r < GR; ++r) acc[r] += sc[r][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = acc[r];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// The chunks' partials merged: block (row, 64-dim quarter). The chunks fall in ATTN_CG groups (g = c mod ATTN_CG),
// each group summed in chunk order for the block's 64 dims, then the groups in order; the max and the denominator by
// a pairwise tree over the next power of two >= nch (padding is -inf / +0: exact). The block shape (QB dim quarters x
// GW waves a quarter) only changes who does which group, not the arithmetic, so every launch shape gives the same bits. The old one-block-a-head
// serial loop ran ~27 GB/s at 256 chunks (3.66 ms a token at 258K f16). nch <= ATTN_NCH_MAX.
#define ATTN_NCH_MAX 1024
#define ATTN_CG 16
template <int QB, int GW>
static __device__ __forceinline__ float attn_combine_body(const float * __restrict__ part, const float * __restrict__ gate,
                               float * __restrict__ out, int nch, int n_head, int h, int by) {
    constexpr int HD = 256, BT = QB * GW * 64;
    __shared__ float wsh[ATTN_NCH_MAX], red[ATTN_NCH_MAX], accn[QB][ATTN_CG][64];
    __shared__ int skip[ATTN_NCH_MAX];
    const int t = threadIdx.x, lane = t & 63, wv = t >> 6, qb = wv / GW, gs = wv % GW;
    const int d = (by * QB + qb) * 64 + lane;
    const float * pm = part + (int64_t) nch * n_head * HD;
    int P = 1;
    while (P < nch) P <<= 1;
    for (int c = t; c < P; c += BT) red[c] = c < nch ? pm[(c * n_head + h) * 2] : -INFINITY;
    __syncthreads();
    for (int o = P >> 1; o > 0; o >>= 1) { for (int k = t; k < o; k += BT) red[k] = fmaxf(red[k], red[k + o]); __syncthreads(); }
    const float M = red[0];
    __syncthreads();
    for (int c = t; c < P; c += BT) {
        float v = 0.0f;
        if (c < nch) {
            const float mc = pm[(c * n_head + h) * 2];
            const bool sk = mc == -INFINITY;
            const float w = sk ? 0.0f : expf(mc - M);
            skip[c] = sk;
            wsh[c] = w;
            if (!sk) v = w * pm[(c * n_head + h) * 2 + 1];
        }
        red[c] = v;
    }
    __syncthreads();
    for (int o = P >> 1; o > 0; o >>= 1) { for (int k = t; k < o; k += BT) red[k] += red[k + o]; __syncthreads(); }
    const float den = red[0];
    const float * pp = part + (int64_t) h * HD + d;
    const int64_t cs = (int64_t) n_head * HD;
    float n = 0.0f;
    if constexpr (GW == 1) {   // one wave all the groups: 16 accumulators side by side, each still in chunk order
        float acc[ATTN_CG];
#pragma unroll
        for (int k = 0; k < ATTN_CG; ++k) acc[k] = 0.0f;
        for (int c0 = 0; c0 < nch; c0 += ATTN_CG) {
#pragma unroll
            for (int k = 0; k < ATTN_CG; ++k) {
                const int c = c0 + k;
                if (c < nch && !skip[c]) acc[k] += wsh[c] * pp[c * cs];
            }
        }
#pragma unroll
        for (int k = 0; k < ATTN_CG; ++k) n += acc[k];
    } else {
        for (int g = gs; g < ATTN_CG; g += GW) {
            float num = 0.0f;
#pragma unroll 8
            for (int c = g; c < nch; c += ATTN_CG) {
                const float x = pp[c * cs];
                if (skip[c]) continue;
                num += wsh[c] * x;
            }
            accn[qb][g][lane] = num;
        }
        __syncthreads();
        if (gs == 0) {
#pragma unroll
            for (int k = 0; k < ATTN_CG; ++k) n += accn[qb][k][lane];
        }
    }
    if (gs == 0) {
        const float gg = gate[h * HD + d];
        const float v = (n / den) * (1.0f / (1.0f + expf(-gg)));
        out[h * HD + d] = v;
        return v;   // R8 also packs this same lane's value into q8_1
    }
    return 0.0f;    // non-writers, unused
}

template <int QB, int GW>
__global__ void __launch_bounds__(QB * GW * 64) k_attn_combine(const float * __restrict__ part, const float * __restrict__ gate,
                               float * __restrict__ out, int nch, int n_head) {
    attn_combine_body<QB, GW>(part, gate, out, nch, n_head, blockIdx.x, blockIdx.y);
}

// rows = query tokens x heads. Few rows (decode, MTP 1 verify, a slot): a block a 64-dim quarter, 16 waves over the
// chunk groups. Many rows (prefill groups, longer verify): quarter blocks of 4 waves. q8_0 prefill of 6288 tokens,
// combine kernel time (rocprofv3): 4 waves 923 ms, a block a row 1045, 16 waves 1579; the old serial loop 967.
// G9_ATTN_CW (tuning): the many-row shape, 16 / 4 / 1 waves a quarter block, 0 a block a row.
static int g_ac_mul = 1;   // row split: 2 (half the rows a launch; the kernel choice, and so the order of the sums, is the one-card one)
static void attn_combine(hipStream_t st, const float * part, const float * gate, float * out, int nch, int rows) {
    static const int cw = getenv("G9_ATTN_CW") ? atoi(getenv("G9_ATTN_CW")) : 4;
    const int w = rows * g_ac_mul <= 48 ? 16 : cw;
    if (w >= 16) k_attn_combine<1, 16><<<dim3(rows, 4), 1024, 0, st>>>(part, gate, out, nch, rows);
    else if (w >= 4) k_attn_combine<1, 4><<<dim3(rows, 4), 256, 0, st>>>(part, gate, out, nch, rows);
    else if (w >= 1) k_attn_combine<1, 1><<<dim3(rows, 4), 64, 0, st>>>(part, gate, out, nch, rows);
    else k_attn_combine<4, 1><<<dim3(rows, 1), 256, 0, st>>>(part, gate, out, nch, rows);
}

__global__ void k_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))), for forward_n's separate gate / up
__global__ void k_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

__global__ void k_add(float * __restrict__ x, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a[i] + x[i];
}

// ---------------------------------------------------------------- qwen35moe FFN

template <int BS>
static __device__ __forceinline__ float block_max(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = sh[0];
        for (int i = 1; i < BS / 64; ++i) v = fmaxf(v, sh[i]);
    }
    return v;
}

// one element of a q8_1 row, called by 32 consecutive lanes holding one 32-block (k_add_norm_q8's math)
static __device__ __forceinline__ void q8_1_store(float v, block_q8_1 * __restrict__ row, int k) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);
}

// router, token blockIdx.x (llama.cpp build_moe_ffn with SOFTMAX gating, norm_w, w_scale): p = softmax(l) over the n
// experts (ggml soft_max: max, exp(l - max), x 1 / sum); the K largest p (ties: lower id), in that order; weights
// p / max(sum of the K, 6.103515625e-5) * scale. ws (the shared expert's gate row, null: none): sg[t] = sigmoid(ws . x[t]).
// A block of 256 (n <= 256, K <= 32).
__global__ void __launch_bounds__(256) k_moe_route(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    __shared__ float ks[256], pw[32], sh[4];
    __shared__ int pid[32];
    const int e = threadIdx.x, t = blockIdx.x;
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    const float l = e < n ? lg[e] : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < n ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    const float key = e < n ? p : -INFINITY;
    ks[e] = key;
    __syncthreads();
    if (e < n) {   // each expert counts the keys ranked above it (Inkling's k_route)
        int rank = 0;
        for (int j = 0; j < n; ++j) { const float kj = ks[j]; rank += kj > key || (kj == key && j < e); }
        if (rank < K) { pid[rank] = e; pw[rank] = p; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
    if (ws) {
        x += (int64_t) t * E;
        float d = 0.0f;
        for (int i = e; i < E; i += 256) d += ws[i] * x[i];
        d = block_sum<256>(d, sh);
        if (e == 0) sg[t] = 1.0f / (1.0f + expf(-d));
    }
}

// expert input rows: dst row r = src row tok[r] (tok null: r / K, the (token, slot) pairs of decode), q8_1 rows of nw words
__global__ void k_moe_rows(const uint32_t * __restrict__ src, const int * __restrict__ tok, int K, int nw, uint32_t * __restrict__ dst,
                           const int * __restrict__ cn = nullptr) {
    const int r = blockIdx.x;
    if (cn && r >= cn[0]) return;   // launched for the most rows a chunk can have (k_moe_group's count)
    const uint32_t * s = src + (int64_t) (tok ? tok[r] : r / K) * nw;
    uint32_t * d = dst + (int64_t) r * nw;
    for (int i = threadIdx.x; i < nw; i += 256) d[i] = s[i];
}

// expert row z = blockIdx.y: h = silu(g) * u (k_silu_mul's formula), written as q8_1 rows of F (the down projection's input).
// g / u rows are ls floats apart: F (separate gate / up buffers) or 2 F (merged gate_up rows: u = g + F)
__global__ void k_swiglu_q8(const float * __restrict__ g, const float * __restrict__ u, int F, int64_t ls, block_q8_1 * __restrict__ hq,
                            const int * __restrict__ cn = nullptr) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int64_t z = blockIdx.y;
    if (i >= F || (cn && z >= cn[0])) return;   // F % 32 == 0: whole 32-groups exit together
    const float gg = g[z * ls + i];
    q8_1_store((gg / (1.0f + expf(-gg))) * u[z * ls + i], hq + z * (F / 32), i);
}

// prefill MoE rows and items on the device (Inkling's k_moe_group, three matrices): the nz (token, slot) pairs (ids, K a
// token) grouped by expert, padded to 8 or 4 per expert (pad rows: token 0, outputs unused); for matrix j MMQ
// items of up to m[j] rows (e | rows << 16, r0) in expert order, then (0, 0) items (0 rows: the kernel returns) up to
// imax[j]. cnt = rows, items of each matrix. An expert's rows are in atomic order: a row's values do not depend on its place
// (the MMQ kernels compute each row on its own), so the results are the host build's.
struct MoeItems { int * it[3]; int m[3], imax[3], pad_mask; };
__global__ void __launch_bounds__(1024) k_moe_group(const int * __restrict__ ids, int nz, int K, int ne, MoeItems mi,
        int * __restrict__ rtok, int * __restrict__ srow, int * __restrict__ cnt) {
    __shared__ int c[512], off[513], oi[3][513];
    const int tid = threadIdx.x;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int r = 0, g[3] = {0, 0, 0};
        for (int e = 0; e < ne; ++e) {
            off[e] = r;
            const int p = (c[e] + mi.pad_mask) & ~mi.pad_mask;
            r += p;
            for (int j = 0; j < 3; ++j) { oi[j][e] = g[j]; if (mi.m[j]) g[j] += (p + mi.m[j] - 1) / mi.m[j]; }
        }
        off[ne] = r; cnt[0] = r;
        for (int j = 0; j < 3; ++j) { oi[j][ne] = g[j]; cnt[1 + j] = g[j]; }
    }
    __syncthreads();
    const int nr = off[ne];
    for (int r = tid; r < nr; r += 1024) rtok[r] = 0;
    for (int j = 0; j < 3; ++j) {
        if (!mi.m[j]) continue;
        int2 * it = (int2 *) mi.it[j];
        const int m = mi.m[j];
        for (int e = tid; e < ne; e += 1024)
            for (int r = off[e], k = oi[j][e]; r < off[e + 1]; r += m, ++k) it[k] = make_int2(e | min(m, off[e + 1] - r) << 16, r);
        for (int k = oi[j][ne] + tid; k < mi.imax[j]; k += 1024) it[k] = make_int2(0, 0);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];   // c: the next free row of each expert
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

// token t = blockIdx.y: out[t] = sum over its K slots, in slot order, of w[t][k] * dn[row] (row = srow[t K + k], null:
// t K + k), then + sh[t] * sg[t] (llama.cpp: moe_out = the experts' sum; ffn_out = moe_out + shexp * sigmoid gate)
__global__ void k_moe_out(const float * __restrict__ dn, int K, int n, const float * __restrict__ w, const int * __restrict__ srow,
                          const float * __restrict__ sh, const float * __restrict__ sg, float * __restrict__ out, int64_t os) {   // os: between rows of sh and of out
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int64_t row = srow ? srow[t * K + k] : (int64_t) t * K + k;
        a += w[t * K + k] * dn[row * n + i];
    }
    out[t * os + i] = a + sh[t * os + i] * sg[t];
}

// ---------------------------------------------------------------- prefill MoE glue in fewer serial steps, the same results
// G9_MOE_GLUE (default 1; 0: k_router_gemm / k_moe_group / k_moe_route2 / k_moe_out as before). A 1890-token chunk on the MI50 (harness,
// every output compared): k_moe_group 115 -> 27 us (its per-expert offsets were a 256-step loop on one thread: now a wave
// scan; the ids stay in registers between the count and the rows; 4 threads an expert fill the items), k_moe_route2
// 124 -> 46 us (a wave a token, no block barriers; the same sums in the same order), k_moe_out 226 -> 197 us (float4),
// the router GEMM 580 -> 466 us (below).
static bool moe_glue() { static const bool on = !getenv("G9_MOE_GLUE") || atoi(getenv("G9_MOE_GLUE")) != 0; return on; }
// k_moe_group's rows, items and counts (integers: the offsets the same; an expert's rows in atomic order as before).
// ne <= 512.
__global__ void __launch_bounds__(1024) k_moe_group_s7(const int * __restrict__ ids, int nz, int K, int ne, MoeItems mi,
        int * __restrict__ rtok, int * __restrict__ srow, int * __restrict__ cnt) {
    __shared__ int c[512], off[513], oi[3][513], ws[4][8];
    const int tid = threadIdx.x, ln = tid & 63, wv = tid >> 6;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    constexpr int NI = 16;   // ids kept in registers between the count and the rows (nz <= 16384; the rest reloads)
    int idr[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) { const int i = tid + 1024 * u; idr[u] = i < nz ? ids[i] : 0; }
#pragma unroll
    for (int u = 0; u < NI; ++u) if (tid + 1024 * u < nz) atomicAdd(&c[idr[u]], 1);
    for (int i = tid + 1024 * NI; i < nz; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    int v[4] = {0, 0, 0, 0}, s[4];
    if (tid < 512) {
        if (tid < ne) {
            const int p = (c[tid] + mi.pad_mask) & ~mi.pad_mask;
            v[0] = p;
#pragma unroll
            for (int j = 0; j < 3; ++j) v[1 + j] = mi.m[j] ? (p + mi.m[j] - 1) / mi.m[j] : 0;
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            int x = v[a];
#pragma unroll
            for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (ln >= o) x += y; }
            s[a] = x;
            if (ln == 63) ws[a][wv] = x;
        }
    }
    __syncthreads();
    if (tid < 512) {
#pragma unroll
        for (int a = 0; a < 4; ++a) { int pre = 0; for (int w = 0; w < wv; ++w) pre += ws[a][w]; s[a] += pre; }
        if (tid < ne) {
            off[tid] = s[0] - v[0];
#pragma unroll
            for (int j = 0; j < 3; ++j) oi[j][tid] = s[1 + j] - v[1 + j];
        }
        if (tid == ne - 1) {
            off[ne] = s[0]; cnt[0] = s[0];
#pragma unroll
            for (int j = 0; j < 3; ++j) { oi[j][ne] = s[1 + j]; cnt[1 + j] = s[1 + j]; }
        }
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) for (int r = off[e] + c[e]; r < off[e + 1]; ++r) rtok[r] = 0;   // pad rows only: the others get a token below
    for (int j = 0; j < 3; ++j) {
        if (!mi.m[j]) continue;
        int2 * it = (int2 *) mi.it[j];
        const int m = mi.m[j];
        for (int x = tid; x < 4 * ne; x += 1024) {   // 4 threads an expert, every 4th item each
            const int e = x >> 2, q = x & 3;
            for (int r = off[e] + q * m, k = oi[j][e] + q; r < off[e + 1]; r += 4 * m, k += 4) it[k] = make_int2(e | min(m, off[e + 1] - r) << 16, r);
        }
        for (int k = oi[j][ne] + tid; k < mi.imax[j]; k += 1024) it[k] = make_int2(0, 0);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NI; ++u) { const int i = tid + 1024 * u; if (i < nz) { const int r = atomicAdd(&c[idr[u]], 1); rtok[r] = i / K; srow[i] = r; } }
    for (int i = tid + 1024 * NI; i < nz; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

// k_moe_route2 with a wave a token (4 tokens a 256-thread block, no block barriers): lane l holds experts l + 64 j
// (j < 4), as thread l + 64 j of k_moe_route2's wave j. The same values in the same order: max (order-free), each
// wave j's butterfly sum of exp, then 0 + w0 + w1 + w2 + w3 (block_sum's order); the K picks are the same total order
// (larger p, then lower id); the weights as before; ws . x: each lane's four partial sums are threads l + 64 j's own
// (i = l + 64 j + 256 m, m ascending), each wave-summed by the same butterfly, then added in block_sum's order.
// n <= 256, K <= 64.
__global__ void __launch_bounds__(256) k_moe_route_s7(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int nt) {
    const int l = threadIdx.x & 63, t = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (t >= nt) return;   // whole waves
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    float lv[4], p[4], key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; lv[j] = e < n ? lg[e] : -INFINITY; }
    float mx = fmaxf(fmaxf(lv[0], lv[1]), fmaxf(lv[2], lv[3]));
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
    float ex[4], ws4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; ex[j] = e < n ? expf(lv[j] - mx) : 0.0f; ws4[j] = ex[j]; }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) ws4[j] += __shfl_xor(ws4[j], o, 64);
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) sum += ws4[j];
    const float rs = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; p[j] = ex[j] * rs; key[j] = e < n ? p[j] : -INFINITY; }
    float pw = 0.0f; int pid = 0;   // lane k < K keeps pick k
    float acc = 0.0f;   // the sum of the K picked weights, in pick order (every lane, the same)
    for (int k = 0; k < K; ++k) {
        float bv = key[0]; int bi = l < n ? l : 0x7fffffff;
#pragma unroll
        for (int j = 1; j < 4; ++j) { const int e = l + 64 * j; const int ei = e < n ? e : 0x7fffffff; if (key[j] > bv || (key[j] == bv && ei < bi)) { bv = key[j]; bi = ei; } }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        // the winner's p: its key is p (keys of picked experts are -inf, never the max while n >= K)
        if (l == k) { pid = bi; pw = bv; }
        acc += bv;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (l + 64 * j == bi) key[j] = -INFINITY;
    }
    if (l < K) { ids[l] = pid; wts[l] = pw / fmaxf(acc, 6.103515625e-5f) * scale; }
    if (ws) {
        x += (int64_t) t * E;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (E == 2048) {   // every load first, then the same sums in the same order
            float xv[4][8], wv[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int m = 0; m < 8; ++m) { xv[j][m] = x[l + 64 * j + 256 * m]; wv[j][m] = ws[l + 64 * j + 256 * m]; }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int m = 0; m < 8; ++m) d[j] += wv[j][m] * xv[j][m];
        } else
#pragma unroll
        for (int j = 0; j < 4; ++j)
            for (int i = l + 64 * j; i < E; i += 256) d[j] += ws[i] * x[i];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j] += __shfl_xor(d[j], o, 64);
        }
        float dd = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dd += d[j];
        if (l == 0) sg[t] = 1.0f / (1.0f + expf(-dd));
    }
}

// k_moe_out with 4 consecutive elements a thread (float4 loads and stores): each element's sum as before (slot order,
// a += w dn from 0, then + sh sg). n % 4 == 0, rows 16-byte aligned. K <= 8: the K rows' loads are issued first.
__global__ void __launch_bounds__(256) k_moe_out_s7(const float * __restrict__ dn, int K, int n, const float * __restrict__ w, const int * __restrict__ srow,
                          const float * __restrict__ sh, const float * __restrict__ sg, float * __restrict__ out, int64_t os) {
    const int i = 4 * (blockIdx.x * 256 + threadIdx.x), t = blockIdx.y;
    if (i >= n) return;
    float4 d[8]; float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < K) {
        const int64_t row = srow ? srow[t * K + k] : (int64_t) t * K + k;
        d[k] = *(const float4 *) (dn + row * n + i); wk[k] = w[t * K + k];
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < K) { a0 += wk[k] * d[k].x; a1 += wk[k] * d[k].y; a2 += wk[k] * d[k].z; a3 += wk[k] * d[k].w; }
    const float4 s = *(const float4 *) (sh + t * os + i); const float g = sg[t];
    *(float4 *) (out + t * os + i) = make_float4(a0 + s.x * g, a1 + s.y * g, a2 + s.z * g, a3 + s.w * g);
}

// k_router_gemm's sums (each logit: a 32-term fmaf chain from 0 a k tile, in k order, added to the running sum in tile
// order) on 64 x 64 tiles: 4 x 4 logits a thread, operands read from LDS as float4, two LDS buffers (one barrier a
// tile), the next tile's W and x rows loaded as float4 into registers while this one computes. E % 32 == 0, rows 16-byte
// aligned. 1890 tokens x 256 experts x 2048: 580 -> 466 us (333 tokens: 223 -> 197 us; 64: 170 -> 169 us).
__global__ void __launch_bounds__(256) k_router_gemm_s7(const float * __restrict__ W, const float * __restrict__ x, int E, int N, int nt,
        float * __restrict__ out) {
    constexpr int BN = 64, BT = 64, NTH = 256, TX = BN / 4, LW = BN * 32 / NTH / 4, LX = BT * 32 / NTH / 4, PN = BN + 4, PT = BT + 4;
    __shared__ __attribute__((aligned(16))) float ws[2][32][PN], xs[2][32][PT];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    float acc[4][4] = {};
    float4 rw[LW], rx[LX];   // element l = tid + NTH u: row l / 8, k 4 (l % 8) of the tile
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < LW; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            rw[u] = n0 + r < N ? *(const float4 *) &W[(int64_t) (n0 + r) * E + k0 + k] : make_float4(0, 0, 0, 0); }
#pragma unroll
        for (int u = 0; u < LX; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            rx[u] = t0 + r < nt ? *(const float4 *) &x[(int64_t) (t0 + r) * E + k0 + k] : make_float4(0, 0, 0, 0); }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int u = 0; u < LW; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            ws[b][k][r] = rw[u].x; ws[b][k + 1][r] = rw[u].y; ws[b][k + 2][r] = rw[u].z; ws[b][k + 3][r] = rw[u].w; }
#pragma unroll
        for (int u = 0; u < LX; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            xs[b][k][r] = rx[u].x; xs[b][k + 1][r] = rx[u].y; xs[b][k + 2][r] = rx[u].z; xs[b][k + 3][r] = rx[u].w; }
    };
    fetch(0);
    stash(0);
    __syncthreads();
    int b = 0;
    for (int k0 = 0; k0 < E; k0 += 32) {
        const bool more = k0 + 32 < E;
        if (more) fetch(k0 + 32);
        float tp[4][4] = {};
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = *(const float4 *) &ws[b][k][4 * tx], c = *(const float4 *) &xs[b][k][4 * ty];
            const float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tp[i][j] = fmaf(av[i], cv[j], tp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += tp[i][j];
        if (more) stash(b ^ 1);   // the other buffer: its readers passed the previous barrier
        __syncthreads();
        b ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + 4 * ty + j;
        if (t >= nt) continue;
        const int n = n0 + 4 * tx;
        if (n + 3 < N) *(float4 *) &out[(int64_t) t * N + n] = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        else for (int i = 0; i < 4; ++i) if (n + i < N) out[(int64_t) t * N + n + i] = acc[i][j];
    }
}

#include "qwen4_vision_rope.inc"
#include "qwen4.inc"

// ---------------------------------------------------------------- host

// The tensors uploaded as matrices. qwen4exp: ple_conv1d (F16 taps), the [n_embd, hc] norm gammas and the router (raw
// fp32 rows for k_router_f32) are arrays too.
bool qwen35_is_mat(const TensorInfo & t, bool qwen4) {
    if (qwen4 && t.name.find("ffn_gate_inp.weight") != std::string::npos) return false;
    return t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos && t.name.find("ple_conv1d") == std::string::npos &&
           t.name.find("norm") == std::string::npos;
}

// G9_LAYERS (test; scripts/kcheck.sh): the model runs a slice of its trunk, renumbered. s_lmap[i] is the GGUF block of
// trunk block i, and blocks past the slice (the MTP block) map to s_lorig + (i - slice size). Empty: every block as is.
// One sliced model a process (the constructor sets the map). Qwen3.8 on one card only: not with Qwen4, G9_SPLIT or
// G9_TSPLIT.
static std::vector<int> s_lmap;
static int s_lorig = 0;
static std::string L(int il, const char * n) {
    const int b = s_lmap.empty() ? il : il < (int) s_lmap.size() ? s_lmap[il] : il - (int) s_lmap.size() + s_lorig;
    return "blk." + std::to_string(b) + "." + n;
}
// A GGUF block's index in the slice (-1: not loaded); without G9_LAYERS the block itself.
static int slice_index(int b) {
    if (s_lmap.empty()) return b;
    if (b >= s_lorig) return b - s_lorig + (int) s_lmap.size();
    const auto it = std::find(s_lmap.begin(), s_lmap.end(), b);
    return it == s_lmap.end() ? -1 : (int) (it - s_lmap.begin());
}

// G9_LAYERS=auto: the fewest trunk layers that together hold every (tensor, type, shape) kind of the file (greedy
// cover), so every weight kind the model has runs through every path; or a list "0,5,9". Unset or empty: the whole model.
static QwenConfig qwen_slice(const GGUFFile & f, const QwenConfig & c) {
    s_lmap.clear(); s_lorig = 0;
    const char * e = getenv("G9_LAYERS");
    if (!e || !*e) return c;
    if (c.qwen4) throw std::runtime_error("G9_LAYERS: Qwen3.8 only (Qwen4 loads whole)");
    for (const char * v : {"G9_SPLIT", "G9_TSPLIT"})
        if (const char * x = getenv(v); x && *x) throw std::runtime_error(std::string("G9_LAYERS and ") + v + " exclude each other");
    std::vector<int> pick;
    if (!strcmp(e, "auto")) {
        std::vector<std::set<std::string>> kinds(c.n_layer);
        for (auto & t : f.tensors()) {
            if (t.name.rfind("blk.", 0) != 0 || t.n_dims < 2) continue;
            const size_t d = t.name.find('.', 4);
            const int b = std::stoi(t.name.substr(4, d - 4));
            if (b >= c.n_layer) continue;
            kinds[b].insert(t.name.substr(d + 1) + " " + ggml_type_name(t.type) + " " + std::to_string(t.ne[0]) + "x" +
                            std::to_string(t.ne[1]) + "x" + std::to_string(t.ne[2]));
        }
        std::set<std::string> got;
        for (;;) {
            int best = -1; size_t bn = 0;
            for (int b = 0; b < c.n_layer; ++b) {
                size_t n = 0;
                for (auto & k : kinds[b]) n += got.count(k) == 0;
                if (n > bn) { bn = n; best = b; }
            }
            if (best < 0) break;
            pick.push_back(best);
            got.insert(kinds[best].begin(), kinds[best].end());
        }
    } else {
        for (const char * p = e; *p;) {
            pick.push_back(atoi(p));
            while (*p && *p != ',') ++p;
            if (*p) ++p;
        }
    }
    std::sort(pick.begin(), pick.end());
    pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    if (pick.empty() || pick.front() < 0 || pick.back() >= c.n_layer) throw std::runtime_error(std::string("qwen35: bad G9_LAYERS ") + e);
    QwenConfig s = c;
    s.n_layer = (int) pick.size();
    s.n_layer_all = s.n_layer + (c.n_layer_all - c.n_layer);
    s.is_recr.clear();
    for (int b : pick) s.is_recr.push_back(c.is_recr[b]);
    for (int i = c.n_layer; i < c.n_layer_all; ++i) s.is_recr.push_back(c.is_recr[i]);
    s_lmap = pick; s_lorig = c.n_layer;
    fprintf(stderr, "G9_LAYERS: %d of %d trunk layers (", s.n_layer, c.n_layer);
    for (size_t i = 0; i < pick.size(); ++i) fprintf(stderr, "%s%d%s", i ? " " : "", pick[i], c.is_recr[pick[i]] ? "" : "a");
    fprintf(stderr, "; a = attention)\n");
    return s;
}

namespace {
struct DevScope {   // run allocations on card d (-1: the current card), then switch back
    int prev = -1;
    explicit DevScope(int d) { if (d >= 0) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(d)); } }
    ~DevScope() { if (prev >= 0) (void) hipSetDevice(prev); }
};
}

#include "tsplit.inc"
#include "../qwen4-35b-a3b/qwen4_rsplit.inc"
#include "../qwen4-35b-a3b/rs_mtp.inc"
#include "../qwen4-35b-a3b/rs_fold.inc"


extern thread_local int live40;
extern bool launch60(const DevMat&,const DevMat&,const DevMat&,const DevMat&,const float*,const void*,float*,float*,float*,float*,int,hipStream_t);
extern bool qgrid_pad(const DevMat&,const DevMat&,const DevMat&,const DevMat&,const float*,const void*,float*,float*,float*,float*,int,hipStream_t);
static thread_local float *ref60=nullptr;
static thread_local unsigned *bad60=nullptr;
static thread_local unsigned count60[9]={};
static thread_local size_t checked60=0;
__global__ void cmp60(const float*ref,const float*qo,const float*ko,const float*vo,const float*io,int n,unsigned *bad){
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i<8192*n && __float_as_uint(ref[i])!=__float_as_uint(qo[i]))atomicAdd(bad,1u);
    if(i<512*n && __float_as_uint(ref[8192*n+i])!=__float_as_uint(ko[i]))atomicAdd(bad+1,1u);
    if(i<512*n && __float_as_uint(ref[8704*n+i])!=__float_as_uint(vo[i]))atomicAdd(bad+2,1u);
    if(i<128*n && __float_as_uint(ref[9216*n+i])!=__float_as_uint(io[i]))atomicAdd(bad+3,1u);
}
bool line_guess();
bool lineq(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,const float*,const void*,float*,float*,float*,float*,int,hipStream_t);
static bool grid60(const DevMat&q,const DevMat&k,const DevMat&v,const DevMat&idx,const float*x,const void*y,float*qo,float*ko,float*vo,float*io,int n,hipStream_t st){
    if((live40?n==live40:line_guess())&&q.L.N==8192&&q.L.K==2048&&q.L.nsb_full==32&&k.L.N==512&&v.L.N==512&&idx.L.N==128&&lineq(q.d,k.d,v.d,idx.d,x,y,qo,ko,vo,io,n,st))return true;
    if(n==2){   // which form at two tokens
        static const int form=getenv("G9_QG2")?atoi(getenv("G9_QG2")):3;static unsigned turn=0;
        const int f=form==9?int(turn++%3):form;
        if(f==3)return r23_qgrid(q,k,v,idx,x,y,qo,ko,vo,io,3,st);   // a spare third column: every buffer here has room for eight
        if(f==1&&launch60(q,k,v,idx,x,y,qo,ko,vo,io,n,st))return true;
        if(f==2&&qgrid_pad(q,k,v,idx,x,y,qo,ko,vo,io,n,st))return true;
    }
    static const bool draft60=!getenv("G9_DROUTE") || atoi(getenv("G9_DROUTE"));
    if(draft60 && !live40 && n>=4 && n<=6 && launch60(q,k,v,idx,x,y,qo,ko,vo,io,n,st))return true;
    if(!live40 || n<4 || n>6)return r23_qgrid(q,k,v,idx,x,y,qo,ko,vo,io,n,st);
    if(n!=live40)throw std::runtime_error("60 width");
    static const bool guard=getenv("G9_LAB_COMPARE40")!=nullptr;
    if(guard){
        if(!ref60){
            G9_CK(hipMalloc((void**)&ref60,6*9344*4));
            G9_CK(hipMalloc((void**)&bad60,16));
            G9_CK(hipMemsetAsync(bad60,0,16,st));
        }
        if(!r23_qgrid(q,k,v,idx,x,y,ref60,ref60+8192*n,ref60+8704*n,ref60+9216*n,n,st))throw std::runtime_error("60 ref");
        G9_CK(hipGetLastError());
    }
    if(!launch60(q,k,v,idx,x,y,qo,ko,vo,io,n,st))throw std::runtime_error("60 layout");
    G9_CK(hipGetLastError());++count60[n];
    if(guard){
        cmp60<<<32*n,256,0,st>>>(ref60,qo,ko,vo,io,n,bad60);
        G9_CK(hipGetLastError());checked60+=9344*4*n;
    }
    return true;
}
bool lab_grid8(const DevMat&,const DevMat&,const DevMat&,const DevMat&,const float*,const void*,float*,float*,float*,float*,int,hipStream_t);
// eight tokens: the line copy first (G9_LINEQ_W), else the kernel it had
static bool grid8_line(const DevMat&q,const DevMat&k,const DevMat&v,const DevMat&idx,const float*x,const void*y,float*qo,float*ko,float*vo,float*io,int n,hipStream_t st){
    if(n==8&&q.L.N==8192&&q.L.K==2048&&q.L.nsb_full==32&&k.L.N==512&&v.L.N==512&&idx.L.N==128&&lineq(q.d,k.d,v.d,idx.d,x,y,qo,ko,vo,io,n,st))return true;
    return lab_grid8(q,k,v,idx,x,y,qo,ko,vo,io,n,st);
}
bool Qwen35::ts_fan() const { return ts_ && !ts_->inside; }

template <class F> auto Qwen35::ts_run(F f) {
    TsGroup & g = *ts_;
    G9_CK(hipSetDevice(ts_dev_));   // the caller may be a new thread
    struct Join {
        TsGroup & g;
        const uint64_t prev = g.job;   // a call fanned out inside another one's pf_yield: that one's ticket, back after
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e = g.worker->wait(g.job);
            g.job = prev;
            g.inside = false;
            if (e && std::uncaught_exceptions() == uncaught) {   // only rank 1 failed: the ranks differ now
                try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: tensor split: card 2: %s\n", x.what()); }
                abort();
            }
            g.comm.check();
        }
    } join{g};
    g.inside = true;
    Qwen35 * p = g.peer.get();
    g.job = g.worker->post([f, p] { f(*p); });
    return f(*this);
}

void Qwen35::ts_sum(float * x, size_t n) {
    if (!comm_ || rs_) return;   // row split: x is whole already
    comm_->sum(ts_rank_, x, n, st_);
    q8_src_ = nullptr;
}

const float * Qwen35::ts_h(const float * h, size_t n) {
    if (!comm_) return h;
    float * d = ts_hin_.as<float>();
    if (ts_rank_ == 0) G9_CK(hipMemcpyAsync(d, h, n * 4, hipMemcpyDeviceToDevice, st_));
    else G9_CK(hipMemsetAsync(d, 0, n * 4, st_));   // never reads the caller's pointer (rank 0's card)
    comm_->sum(ts_rank_, d, n, st_);
    return d;
}

void Qwen35::set_pos_off(int o) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.set_pos_off(o); }); return; }
    pos_off_ = o;
}

void Qwen35::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.set_n_past(n); }); return; }
    n_past_ = n; last_n_ = 0;
    if (kvh_) kvh_rewind(n);
}

// Only the standard MMQ items prefill has an R11 reader. Match launch_mmqk's tune precedence.
static bool q4_r11_mmq_ok(const V4Layout & v) {
    static const int kq = getenv("G9_MMQ_KQ") ? atoi(getenv("G9_MMQ_KQ")) : 0;
    const int tk = tune_get(TUNE_MMQ_K, v.type, v.N, v.K);
    return (tk >= 0 ? tk : kq) != 1;
}

// Opt in a whole layer at a time, before the one and only upload. Never repack shared or draft weights.
// G9_Q4_DOWN4: 4-bit down matrices packed too (Agnes), run by qwen4_q4x.inc in layer_moe's rounding. 0: left as they are
static bool down4(const QwenConfig & c) { static const bool on = !getenv("G9_Q4_DOWN4") || atoi(getenv("G9_Q4_DOWN4")); return on && c.n_layer == 48; }
static std::set<std::string> q4_r11_names(const GGUFFile & f, const QwenConfig & c, int from = 0, int to = -1) {
    std::set<std::string> names;
    const char * flag = getenv("G9_R11_PACK");
    static const bool q6x = getenv("G9_Q6_EXACT") && atoi(getenv("G9_Q6_EXACT")) == 1;
    const int E = c.n_embd, F = c.expert_ff, ne = c.n_expert;
    if (!flag || strcmp(flag, "1") || !c.qwen4 || !c.moe || c.gate_up_merged || c.n_expert_used != 8 ||
        E != Q4_E || F != 512 || c.shexp_ff != F || ne < 8 || getenv("G9_MOE_LOOP") ||
        (getenv("G9_MOE_FUSE") && !atoi(getenv("G9_MOE_FUSE"))) || (getenv("G9_MOE_MMQ") && !atoi(getenv("G9_MOE_MMQ")))) return names;
    auto fits = [](const TensorInfo & t, int k, int n, int m) {
        if (t.ne[0] != k || t.ne[1] != n || t.ne[2] != m || t.ne[3] != 1) return false;
        const V4Layout v = weight_layout(t);
        if (v.row || v.rem || v.n_rg != n / 64) return false;
        if (m == 1) return t.type == GGML_TYPE_Q8_0;
        return mv_mmq_cols(DevMat{v, nullptr}) > 0 && q4_r11_mmq_ok(v);
    };
    for (int i = from; i < (to < 0 ? c.n_layer : to); ++i) {
        const auto & g = f.at(L(i, "ffn_gate_exps.weight")), & u = f.at(L(i, "ffn_up_exps.weight")), & d = f.at(L(i, "ffn_down_exps.weight"));
        const bool exact = q6x && g.type == GGML_TYPE_Q6_K && d.type == GGML_TYPE_Q6_K;
        if (g.type != u.type || !(g.type == GGML_TYPE_Q4_K || g.type == GGML_TYPE_Q5_K || exact) ||
            !(d.type == GGML_TYPE_Q5_K || d.type == GGML_TYPE_Q6_K || (d.type == GGML_TYPE_Q4_K && g.type == GGML_TYPE_Q4_K && down4(c)))) continue;
        if (!fits(g, E, F, ne) || !fits(u, E, F, ne) || !fits(d, F, E, ne) ||
            !fits(f.at(L(i, "ffn_gate_shexp.weight")), E, F, 1) || !fits(f.at(L(i, "ffn_up_shexp.weight")), E, F, 1) ||
            !fits(f.at(L(i, "ffn_down_shexp.weight")), F, E, 1)) continue;
        // Q6x replays these stock reductions. Leave other wave tunings on layer_moe.
        const bool four = g.type == GGML_TYPE_Q4_K && d.type == GGML_TYPE_Q4_K;   // qwen4_q4x.inc: the same, 2 waves for down
        if (four && mv_q8_waves(weight_layout(d), true) != 2) continue;
        if ((exact || four) && (mv_q8_waves(weight_layout(g), true) != 3 ||
                      mv_q8_waves(weight_layout(f.at(L(i, "ffn_gate_shexp.weight"))), false) != 8 ||
                      mv_q8_waves(weight_layout(f.at(L(i, "ffn_down_shexp.weight"))), false) != 8)) continue;
        names.insert({g.name, u.name, d.name});
    }
    return names;
}

// G9_HEAD330_BYTES: a guesser with Q4_K gates and a Q5_K or Q6_K down matrix for its experts, the rest as in the 1207 file; its exact size and sha256
static bool small_head(const GGUFFile & h) {
    const char * n = getenv("G9_HEAD330_BYTES"), * s = getenv("G9_HEAD330_SHA");
    if (!getenv("G9_HEAD330") || !n || !s || strlen(s) != 64 || h.file_size() != (size_t) atoll(n) || h.arch() != "qwen4exp" || h.tensors().size() != 30 ||
        h.get_str("general.name") != "Qwen4-35B-A3B MTP head (2026-12-07 update)") return false;
    const auto is = [&](const char * name, ggml_type a, ggml_type b) { const auto * t = h.find(name); return t && (t->type == a || t->type == b); };
    if (!is("blk.40.ffn_gate_exps.weight", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K) || !is("blk.40.ffn_up_exps.weight", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K) ||
        !is("blk.40.ffn_down_exps.weight", GGML_TYPE_Q5_K, GGML_TYPE_Q6_K) || !is("blk.40.ffn_gate_shexp.weight", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0) ||
        !is("blk.40.nextn.eh_proj.weight", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)) return false;
    const auto * data = h.single_file_data();
    return data && hash_sha256_hex(data, h.file_size()) == s;
}
static size_t trunk_extra = 0;   // what the packed experts of the forty layers add
// the guesser's bytes on the card: the 8-bit file's, or with its three expert matrices in the smaller formats
static size_t head_bytes(const GGUFFile & h) {
    const auto * g = h.find("blk.40.ffn_gate_exps.weight"), * d = h.find("blk.40.ffn_down_exps.weight");
    if (!g || !d || g->type != GGML_TYPE_Q4_K) return 916220416ull;
    return 916220416ull - 3 * 285212672ull + 2 * 150994944ull + (d->type == GGML_TYPE_Q5_K ? 184549376ull : 220200960ull) + expert_extra();
}

// G9_FAST (fast.h, on by default): before the weights, because G9_R11_PACK decides how they are stored
static void q4_fast(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o, std::unique_ptr<GGUFFile> & mapped) {
    if (!c.qwen4 || !c.moe || c.gate_up_merged || !fast_on() || !(fast_single(o.replicas) || (fast_split() && fast_layer_split(o.replicas))) ||
        o.share || o.reader || !o.dflash_path.empty() || !o.ple_path.empty() ||
        getenv("G9_PLE") || c.n_layer != 40 || c.n_nextn != 1 || c.n_embd != 2048 ||
        c.expert_ff != 512 || c.shexp_ff != 512 || c.n_expert_used != 8 ||
        c.n_head != 16 || c.n_head_kv != 2 || c.head_dim != 256) return;
    try {
        if (!fast_identity(f.arch(), f.get_str("general.name"), c.n_expert)) return;
        const auto ft = f.get_int("general.file_type", -1);
        const bool q5 = ft == 17;         // the two XL files by the complete tensor table, the other five by the digest of their types
        if (!((ft == 15 || q5) && fast_matches(f, q5)) && !fast_file(f, int(ft))) return;
        const bool head = o.load_mtp && !o.mtp_path.empty();
        const auto off = [](const char * why) { fprintf(stderr, "g9: faster Qwen4 kernels off: %s\n", why); };
        if (head) {
            auto file = std::make_unique<GGUFFile>();
            file->open(o.mtp_path);
            mapped = std::move(file);
        }
        int dev = -1;
        hipDeviceProp_t prop{};
        size_t available = 0, total = 0;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
            hipMemGetInfo(&available, &total) != hipSuccess) { (void) hipGetLastError(); return; }
        if (fast_layer_split(o.replicas)) {   // the memory check below is one card's; nothing here takes more than the plain kernels
            if (!fast_device(prop.gcnArchName, 1, 1, false)) return;
            if (head && !fast_head(*mapped) && !small_head(*mapped) && !(getenv("G9_HEAD330") && fast_head_matches(*mapped, 915170816, getenv("G9_HEAD330_SHA") ? getenv("G9_HEAD330_SHA") : "c42e77ea46be88890feac76cc2f98296c83ec28687ccfa2916173a9cd0f0f8d1"))) { off("the MTP head is not one of the files in docs/mtp-head.md"); return; }
            fast_apply(true);
            return;
        }
        const auto fit = fit_qwen_est(f, c, o.load_mtp, o.kv_q8, o.fit_checkpoints, head ? o.mtp_path : std::string(), 0, c.n_layer, true, mapped.get());
        if (!fast_device(prop.gcnArchName, available, fit.need(o.n_ctx, o.n_slots), fast_cache(q5, o.load_mtp, o.fit_draft_vocab))) { off("not a gfx906 card, or not enough free memory"); return; }
        if (head && !fast_head(*mapped) && !small_head(*mapped) && !(getenv("G9_HEAD330") && fast_head_matches(*mapped, 915170816, getenv("G9_HEAD330_SHA") ? getenv("G9_HEAD330_SHA") : "c42e77ea46be88890feac76cc2f98296c83ec28687ccfa2916173a9cd0f0f8d1"))) { off("the MTP head is not one of the files in docs/mtp-head.md"); return; }
    } catch (const std::runtime_error &) {
        return; // optional metadata or estimate unavailable: leave normal loader validation in charge
    }
    fast_apply();
}

// Host-only, one model and one inference thread. Included inside namespace g9.
// No change to Qwen35, DevMat, RGraph or any device kernel signatures.
namespace q906bind {
static inline void need(bool ok,const char *msg){
    if(!ok)throw std::runtime_error(msg);
}
static int setting(){
    static const int cached=[](){
        const char *v=std::getenv("G9_Q906_BIND");
        if(!v || !*v || !std::strcmp(v,"0"))return 0;
        if(!std::strcmp(v,"1"))return 1;
        if(!std::strcmp(v,"check"))return 2;
        throw std::runtime_error("G9_Q906_BIND expects 0, 1 or check");
    }();
    return cached;
}
struct Item{
    std::string prefix;
    const DevMat *down=nullptr,*up=nullptr;
    const uint8_t *d0=nullptr,*u0=nullptr;
    const float *norm=nullptr;
    bool inject=false;
};
struct Table{
    const void *model=nullptr;
    const void *stream=nullptr;
    Item slots[97];
    int n=81;   // two a layer and the last: 81, or 97 with 48 layers
};
static thread_local Table *table=nullptr;
static thread_local const Item *active=nullptr;
static thread_local unsigned loads=0, checks=0, uses=0, skipped=0;
static void invalidate(const void *owner) noexcept {
    if(table && table->model==owner){ delete table;table=nullptr; }
}
static void report(){
    if(setting())std::fprintf(stderr,"BIND906 %d %u %u %u %u\n",setting(),loads,uses,checks,skipped);
    loads=checks=uses=skipped=0;
}
static bool layout(const DevMat &m,int k,int n){
    const auto &l=m.L;
    return m.d && !(reinterpret_cast<uintptr_t>(m.d)&15u) &&
        l.type==GGML_TYPE_Q8_0 && l.K==k && l.N==n && l.n_mat==1 && l.cut==1 &&
        !l.row && !l.r11 && !l.rem && l.bs==34 && l.W==17 && l.nsb_full==k/64 &&
        l.n_rg==(n+63)/64 && l.rg_bytes==size_t(k/64)*4352 &&
        l.mat_bytes==size_t(l.n_rg)*l.rg_bytes && l.bytes==l.mat_bytes;
}
// Disjoint immutable spans. Reject stale addresses, unaligned scales and overlap.
struct Span { uintptr_t p; size_t n; };
static void add(Span *sp,int &count,const void *data,size_t bytes){
    uintptr_t p=reinterpret_cast<uintptr_t>(data);
    need(p && !(p&3u) && bytes && p<=UINTPTR_MAX-bytes && count<291,"906 mixer span");
    for(int j=0;j<count;++j)
        need(p+bytes<=sp[j].p || sp[j].p+sp[j].n<=p,"906 mixer overlap");
    sp[count++]={p,bytes};
}
template<class Prefix,class Matrix,class Vector>
static void resolve(Table &t,bool proof,Prefix prefix,Matrix matrix,Vector vector){
    Span spans[291];int count=0;
    for(int i=0;i<t.n;++i){
        const bool inject=i<t.n-1;
        std::string p=prefix(i);
        const DevMat &d=matrix(p+(inject?"down_inject.weight":"down.weight"));
        const DevMat &u=matrix(p+"up.weight");
        const float *n=vector(p+"norm.weight");
        need(layout(d,8192,inject?260:256) && layout(u,256,8192),"906 mixer layout");
        auto &b=t.slots[i];
        if(proof){
            need(b.prefix==p && b.inject==inject && b.down==&d && b.up==&u &&
                 b.d0==d.d && b.u0==u.d && b.norm==n,"906 descriptor changed");
            ++checks;
        }else{
            add(spans,count,d.d,d.L.bytes);
            add(spans,count,u.d,u.L.bytes);
            add(spans,count,n,8192*4);
            b={p,&d,&u,d.d,u.d,n,inject};
        }
    }
    need(proof || count==3*t.n,"906 mixer count");
}
template<class Prefix,class Matrix,class Vector>
static Table *prepare(const void *model,const void *stream,bool proof,int n,
                      Prefix prefix,Matrix matrix,Vector vector){
    need(model && stream && !active && (n==81 || n==97),"906 mixer scope");
    if(table && (table->model!=model || table->stream!=stream))invalidate(table->model);
    if(!table){
        Table *fresh=new Table;
        fresh->model=model;fresh->stream=stream;fresh->n=n;
        try {resolve(*fresh,false,prefix,matrix,vector);}
        catch(...){delete fresh;throw;}
        table=fresh;
        ++loads;
    }
    if(proof){
        try {resolve(*table,true,prefix,matrix,vector);}
        catch(...){invalidate(model);throw;}
    }
    return table;
}
struct Call{
    explicit Call(const Item &b){
        need(!active,"906 nested mixer");
        active=&b;
    }
    ~Call(){active=nullptr;}
    Call(const Call&)=delete;
};
template<class Work>
static inline void dispatch(Table *t,int i,Work work){
    need(t && t==table && i>=0 && i<t->n,"906 mixer slot");
    const auto &b=t->slots[i];
    Call scope(b);
    work(b.prefix);
    ++uses;
}
static inline const Item *take(const void *model,const std::string &p,bool inject){
    const auto *b=active;
    if(b)need(table && table->model==model && &p==&b->prefix && b->inject==inject,"906 mixer mismatch");
    return b;
}
} // namespace q906bind

Qwen35::Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o) : Qwen35(f, c, o, nullptr) {}

Qwen35::Qwen35(const GGUFFile & f, const QwenConfig & c0, const QwenOptions & o, const TsRankArg * peer_of) : f_(f), c_(qwen_slice(f, c0)), o_(o) {
    q906bind::invalidate(this);
    if (!peer_of) q4_fast(f, c0, o, mf_);
    const char * tse = getenv("G9_TSPLIT"), * rse = getenv("G9_RSPLIT");
    if (rse && *rse) {
        if (tse && *tse) throw std::runtime_error("G9_RSPLIT and G9_TSPLIT exclude each other");
        if (!c0.qwen4 && (c0.moe || !getenv("G9_RSPLIT_DENSE"))) throw std::runtime_error("row split (G9_RSPLIT): Qwen4 only");   // G9_RSPLIT_DENSE: Qwen3.8-27B, unfinished (long prompts and speed untested)
        rs_ = true; tse = rse;
    }
    if (peer_of) {
        comm_ = peer_of->comm; ts_rank_ = peer_of->rank; ts_dev_ = peer_of->dev; rs_ = peer_of->rs;
        G9_CK(hipSetDevice(ts_dev_));
    } else if (tse && *tse) {
        int a = -1, b = -1, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(tse, "%d,%d", &a, &b) != 2 || (rs_ && a == b) || a < 0 || b < 0 || a >= nd || b >= nd)
            throw std::runtime_error("G9_TSPLIT=a,b (two visible cards; a,a: both halves on one card, for testing)");
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (!rs_ && !o.mtp_path.empty()) throw std::runtime_error("tensor split: a separate drafter file is not supported yet");
        if (!rs_ && o.n_slots > 4)   // 2.0: tested to 4 slots (8 did not start)
            throw std::runtime_error("tensor split (G9_TSPLIT): at most 4 slots (SLOTS / --slots); for more, use the layer split G9_SPLIT=1,0");
        if (c0.qwen4 && !rs_)   // 2.0: with 2+ slots the batched path gives replies that differ from solo ones (8 slots: errors); with one
                        // slot it is slower than one card. Fix planned for 2.0.1 (plans/tsplit-2.0.1.md).
            throw std::runtime_error("tensor split (G9_TSPLIT) is not supported on Qwen4 in this version; for two cards, "
                                     "including two 16 GB cards, use the layer split: G9_SPLIT=1,0 (docs/multi-gpu.md)");
        ts_ = std::make_unique<TsGroup>(a, b);
        comm_ = &ts_->comm; ts_rank_ = 0; ts_dev_ = a;
        if (rs_) fprintf(stderr, "g9: row split: half of the heads and of every %s rows on card %d, half on card %d, the rest on both\n", c0.moe ? "expert's" : "feed-forward matrix's", a, b);
        else fprintf(stderr, "g9: tensor split: half of every layer on card %d and half on card %d\n", a, b);
    }
    if (comm_) c_ = rs_ ? rs_config(c0) : ts_config(c0);
    g_ac_mul = rs_ ? 2 : 1;
    const QwenConfig & c = c_;
    if (const char * sp = getenv("G9_SPLIT"); sp && *sp && !comm_) {
        int a = -1, b = -1, k = 0, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(sp, "%d,%d:%d", &a, &b, &k) != 3 || a == b || a < 0 || b < 0 || a >= nd || b >= nd || k < 1 || k >= c.n_layer)
            throw std::runtime_error("G9_SPLIT=far,home:K (two cards, the first layer on home: 1 .. n_layer - 1)");
        if (c.qwen4 && c.ple_layer >= k) throw std::runtime_error("split: K must be past the PLE layer " + std::to_string(c.ple_layer));
        split_ = k; dev_far_ = a; dev_home_ = b;
        G9_CK(hipSetDevice(b));
        fprintf(stderr, "g9: layer split: layers 0-%d on card %d, %d-%d and the head on card %d\n", k - 1, a, k, c.n_layer - 1, b);
    }
    if (o.reader) st_ = stream_own_queue(0);
    else G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    wait_arm();   // a deadline for the kernels whose blocks wait for each other (wait_limit.h)
    if (split_) { DevScope ds(dev_far_); wait_arm(); }
    fuse_ = getenv("G9_NO_FUSE") == nullptr;
    emb_ = &f.at("token_embd.weight");
    const bool tied = f.find("output.weight") == nullptr;
    const int n_trunk = c.n_layer;
    // --mtp-file: the MTP block from another GGUF; it replaces a built-in one (the trunk's blk.<n_layer> is then not loaded)
    const bool ext_head = o.load_mtp && c.has_mtp && !o.mtp_path.empty();
    const bool drafter = o.load_mtp && !o.mtp_path.empty();
    // MTP verify runs on the default layout (multi-column v4 kernels, ROW with auto rows a block): faster than the
    // all-ROW layout the fork used for MTP (UD d1 49.0 vs 45.2 tok/s), and plain decode keeps its best layout.
    // G9_MULTI=1 restores the all-ROW layout.
    mv_set_multi(((o.load_mtp && c.has_mtp) || drafter) && getenv("G9_MULTI") && atoi(getenv("G9_MULTI")));
    mv_set_mmq_k(c.moe);   // K-quant experts: MMQ items in prefill (G9_MMQ_K=0: the items matvec)
    {   // per-model kernel choices (g9-lab sweep): G9_TUNE=file, else <exe dir>/../tune or ../../tune /<model stem>.tune; G9_TUNE= skips
        std::string tp;
        const char * e = getenv("G9_TUNE");
        if (e) tp = e;
        else {
            std::string stem = f.path().substr(f.path().rfind('/') + 1);
            const size_t of = stem.rfind("-of-");
            if (of != std::string::npos && of >= 6) stem.erase(of - 6);
            else if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) stem.erase(stem.size() - 5);
            char exe[4096];
            const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
            if (n > 0) {
                std::string d(exe, (size_t) n);
                d.erase(d.rfind('/'));
                for (const char * up : {"/../tune/", "/../../tune/"}) {   // build/bin -> <repo>/tune
                    tp = d + up + stem + ".tune";
                    if (access(tp.c_str(), R_OK) == 0) break;
                }
            }
        }
        if (!tp.empty()) {
            const int n = tune_load(tp);
            if (n >= 0) fprintf(stderr, "g9: tune %s: %d entries\n", tp.c_str(), n);
            else fprintf(stderr, "g9: no tune table loaded (built-in kernel choices)\n");
        }
    }
    const auto q4_file = c.qwen4 ? f.get_int("general.file_type", -1) : -1;
    const bool plain_q4 = o.plain_q4_opt && c.qwen4 && c.n_embd == 2048 && c.n_expert == 256 &&
                          c.n_expert_used == 8 && (q4_file == 14 || q4_file == 15) &&
                          !split_ && !comm_ && !o.share && !o.reader && !o.load_mtp &&
                          o.n_slots == 1 && o.replicas == 1 && f.low_rank.empty();
    static const bool tile32 = getenv("G9_Q4_R27_TILE32") && !strcmp(getenv("G9_Q4_R27_TILE32"), "1");
    static const bool packed_router = getenv("G9_Q4_ROUTER_PACKED") && !strcmp(getenv("G9_Q4_ROUTER_PACKED"), "1");
    std::set<std::string> packed_router_names;
    if (plain_q4 && (tile32 || packed_router)) {
        hipDeviceProp_t props{};
        int device = 0;
        if (hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&props, device) == hipSuccess &&
            !strncmp(props.gcnArchName, "gfx906", 6)) {
            q4_r27_tile32_ = tile32;
            if (packed_router) packed_router_names = q4_load_packed_routers();
        }
    }
    // Called inside the original loader. The full precision names stay resident.
    // Separate use of packed_router_names is forbidden. Retain the owner's normal allocation lifetime.
    if(getenv("G9_ROUTE212")){
        if(!getenv("G9_Q906_LONG_MEMORY") || strcmp(getenv("G9_Q906_LONG_MEMORY"),"1") ||
           !o.load_mtp || (o.mtp_path.empty() && c.n_layer==40) || o.plain_q4_opt || packed_router ||
           !packed_router_names.empty() || !q4_router_slot_.empty() || q4_packed_routers_.p ||
           !c.qwen4 || (c.n_layer!=40 && c.n_layer!=48) || c.n_embd!=2048 || c.n_expert!=256 || c.n_expert_used!=8 ||
           split_ || comm_ || o.share || o.reader || o.replicas!=1 || !f.low_rank.empty())
            throw std::runtime_error("212 unsupported profile");
        hipDeviceProp_t prop212{};int device212=-1;
        G9_CK(hipGetDevice(&device212));G9_CK(hipGetDeviceProperties(&prop212,device212));
        if(device212!=0 || prop212.warpSize!=64 || prop212.multiProcessorCount!=60 ||
           prop212.totalGlobalMem<30ull*1024*1024*1024 || strncmp(prop212.gcnArchName,"gfx906",6) ||
           (prop212.gcnArchName[6] && prop212.gcnArchName[6]!=':'))
            throw std::runtime_error("212 device");
        auto exact212=q4_load_packed_routers();
        bool complete212=int(exact212.size())==c.n_layer && int(q4_router_slot_.size())==c.n_layer &&
            q4_packed_routers_.p && q4_packed_routers_.n>=size_t(c.n_layer)*1048576;
        for(int j=0;j<c.n_layer && complete212;++j)complete212=q4_router_slot_[j]==j;
        q4_router_slot_.clear();
        if(!complete212)throw std::runtime_error("212 inexact or incomplete router set");
        fprintf(stderr,"PACK212 %d %d\n",c.n_layer,c.n_layer*1048576);
    }
    auto is_mat = [&](const TensorInfo & t) { return qwen35_is_mat(t, c.qwen4); };
    auto far_layer = [&](const TensorInfo & t) { return split_ && t.name.rfind("blk.", 0) == 0 && std::stoi(t.name.substr(4)) < split_; };
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (comm_) cut = [&](const TensorInfo & t) { return rs_ ? rs_slice(c0, t) : ts_slice(c0, t); };
    // G9_LOAD_CHECK: a matrix of a type with no decode or prefill kernel is an error now, not at the first prompt
    auto kernel_check = [&](const GGUFFile & g, const std::function<bool(const TensorInfo &)> & used) {
        if (!load_checks() || o.share) return;
        for (auto & t : g.tensors()) {
            if (!is_mat(t) || !used(t)) continue;
            const std::string why = matrix_kernel_gap(t);
            if (!why.empty()) throw std::runtime_error("qwen35: " + t.name + " (" + ggml_type_name(t.type) + ", " + g.path() + "): " + why +
                                                       " in this version (G9_LOAD_CHECK=0 loads it anyway)");
        }
    };
    // The dedicated decision head owns these tensors, never the Qwen trunk.
    auto clef_head = [&](const TensorInfo & t) {
        return f.arch() == "clef2" && (t.name.rfind("decision.",0)==0 ||
            t.name.rfind("dec.blk.",0)==0 || t.name=="token_types.weight");
    };
    kernel_check(f, [&](const TensorInfo & t) {
        if (clef_head(t)) return false;
        if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") return false;
        const int b = t.name.rfind("blk.", 0) == 0 ? slice_index(blk_index(t.name)) : -1;
        return !(t.name.rfind("blk.", 0) == 0 && (b < 0 || ((!o.load_mtp || ext_head) && b >= n_trunk)));
    });
    if (o.share) w_.share(o.share->w_);
    else w_.load(f, is_mat,
        [&](const TensorInfo & t) {
            if (packed_router_names.count(t.name)) return true;
            if (ts_rank_ == 1 && !rs_ && (t.name == "output.weight" || t.name == "token_embd.weight")) return true;   // the head: rank 0
            if (t.name == "token_embd.weight") return !tied;
            if (clef_head(t)) return true;
            if (t.name == "per_layer_token_embd.weight") return true;   // qwen4exp n-gram table: host mmap (a split model's file 2)
            if (t.name.rfind("blk.", 0) == 0) {   // G9_LAYERS: a block outside the slice is not loaded
                const int b = slice_index(std::stoi(t.name.substr(4)));
                if (b < 0 || ((!o.load_mtp || ext_head) && b >= n_trunk)) return true;   // ext_head: --mtp-file replaces the built-in head
            }
            return far_layer(t);
        }, true, cut, ts_rank_, (split_ && !fast_split()) || comm_ ? std::set<std::string>{} : q4_r11_names(f, c, 0, c.n_layer + (c.n_layer == 48 && c.qwen4 && c.has_mtp && o.load_mtp && !ext_head)));
    trunk_extra = expert_extra();
    if (split_) {
        DevScope d(dev_far_);
        wf_.load(f, is_mat, [&](const TensorInfo & t) { return !far_layer(t); }, true, {}, 0, fast_split() ? q4_r11_names(f, c) : std::set<std::string>{});
    }
    lora_load(cut, far_layer);
    for (int d : {dev_far_, -1}) {
        if (d >= 0 && !split_) continue;
        DevScope ds(d);
        const int sig = c.qwen4 ? 1 : 0;
        G9_CK(hipMemcpyToSymbol(HIP_SYMBOL(g9_gdn_sig), &sig, sizeof(int)));
    }
    if (c.qwen4) {
        for (int il = 0; il < c.n_layer; ++il) {   // merged GDN tensors -> the names layer_gdn* read (row views, no copy)
            if (!c.is_recr[il]) continue;
            Weights & W = split_ && il < split_ ? wf_ : w_;
            W.add_row_view(L(il, "attn_qkv_gate.weight"), L(il, "attn_qkv.weight"), 0, c.conv_dim());
            W.add_row_view(L(il, "attn_qkv_gate.weight"), L(il, "attn_gate.weight"), c.conv_dim(), c.ssm_inner);
            W.add_row_view(L(il, "ssm_beta_alpha.weight"), L(il, "ssm_beta.weight"), 0, c.ssm_v_heads);
            W.add_row_view(L(il, "ssm_beta_alpha.weight"), L(il, "ssm_alpha.weight"), c.ssm_v_heads, c.ssm_v_heads);
        }
        if (c.ple_layer >= 0 && !(pemb_t_ = f.find("per_layer_token_embd.weight"))) {   // the n-gram table: its own file
            std::vector<std::string> cand;
            if (!o.ple_path.empty()) cand.push_back(o.ple_path);
            else if (getenv("G9_PLE")) cand.push_back(getenv("G9_PLE"));
            else {   // split siblings <stem>-0000k-of-0000n.gguf
                const std::string & p = f.path();
                const size_t at = p.rfind("-of-");
                if (at != std::string::npos && at >= 5)
                    for (int k = 1; k <= 9; ++k) {
                        std::string q = p;
                        q.replace(at - 5, 5, std::to_string(100000 + k).substr(1));
                        if (q != p) cand.push_back(q);
                    }
            }
            for (auto & q : cand) {
                FILE * fp = fopen(q.c_str(), "rb");
                if (!fp) continue;
                fclose(fp);
                pf_ = std::make_unique<GGUFFile>();
                pf_->open(q);
                if ((pemb_t_ = pf_->find("per_layer_token_embd.weight"))) break;
                pf_.reset();
            }
            if (!pemb_t_) {
                std::string tried;
                for (auto & q : cand) tried += (tried.empty() ? "" : ", ") + q;
                throw std::runtime_error("qwen4: no per_layer_token_embd (QwenOptions::ple_path, G9_PLE): the model's n-gram table "
                                         "was not found (looked in: " + (tried.empty() ? std::string("nothing") : tried) +
                                         "). Put it next to the model as its <stem>-0000k-of-0000N.gguf file, or pass "
                                         "G9_PLE=/path/to/table.gguf");
            }
        }
        if (pemb_t_ && (pemb_t_->ne[0] != c.ple_dim || !ggml_get_type_traits(pemb_t_->type)->to_float))
            throw std::runtime_error("qwen4: per_layer_token_embd row width / type");
        if (pemb_t_) check_ple_table(c, *pemb_t_, pf_ ? pf_->path() : f.path());   // every row the heads read is in it
        if (pemb_t_) fprintf(stderr, "qwen4: n-gram table %s, %.2f GB (host mmap)\n", pf_ ? pf_->path().c_str() : f.path().c_str(), pemb_t_->nbytes / 1e9);
        if (pemb_t_ && (!getenv("G9_PLE_LOCK") || atoi(getenv("G9_PLE_LOCK")) != 0)) {   // keep it in RAM (G9_PLE_LOCK=0: off): no pass waits for the disk
            const auto t0 = std::chrono::steady_clock::now();
            const uintptr_t a = (uintptr_t) (pf_ ? *pf_ : f).data(*pemb_t_), a0 = a & ~(uintptr_t) 4095;
            {   // off a cold drive mlock fetches it in small pieces (75 MB/s): asked for in large ones first, by four threads
                const uintptr_t end = a + pemb_t_->nbytes, piece = (uintptr_t) 32 << 20;
                std::atomic<uintptr_t> at{a0};
                auto ask = [&] { for (uintptr_t x; (x = at.fetch_add(piece)) < end;) madvise((void *) x, std::min(piece, end - x), MADV_WILLNEED); };
                std::thread t[3];
                for (auto & x : t) x = std::thread(ask);
                ask();
                for (auto & x : t) x.join();
            }
            const bool ok = mlock((const void *) a0, a + pemb_t_->nbytes - a0) == 0;
            fprintf(stderr, ok ? "qwen4: n-gram table locked in RAM (%.1f s)\n" : "qwen4: the n-gram table could not be locked in RAM (G9_PLE_LOCK): start the container with --ulimit memlock=-1, and leave it %.0f GB of RAM\n",
                    ok ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : pemb_t_->nbytes / 1e9);
        }
    }
    const int hd = c.head_dim;
    kvq8_ = o.kv_q8 || (getenv("G9_KV") && !strcmp(getenv("G9_KV"), "q8_0"));
    if (kvq8_ && (c.head_dim != 256 || c.n_head / c.n_head_kv > 8)) throw std::runtime_error("qwen35: q8_0 KV needs head_dim 256, gqa <= 8");
    kv_rb_ = kvq8_ ? 16 + c.head_dim : 2 * c.head_dim;
    const int nl = std::max(c.n_layer_all, c.n_layer + (drafter ? 1 : 0));
    if (o.reader && (!o.share || split_ || comm_)) throw std::runtime_error("qwen35: a reader shares another instance's weights on one card");
    const size_t kvr = o.reader ? 1 : qsa_kv_rows(c, o);   // a reader works on lent slots
    kv_k_.resize(nl); kv_v_.resize(nl); saved(ssm_).resize(nl); saved(conv_).resize(nl);
    if (drafter) {   // only blk.<n_layer> (the nextn block); embedding and LM head come from the trunk
        if (!mf_) { // FAST may already have mapped and verified this exact file
            mf_ = std::make_unique<GGUFFile>();
            mf_->open(o.mtp_path);
        }
        const std::string pre = L(c.n_layer, "");
        if (!mf_->find(pre + "nextn.eh_proj.weight")) throw std::runtime_error("qwen35: " + o.mtp_path + " has no " + pre + "nextn block");
        kernel_check(*mf_, [&](const TensorInfo & t) { return t.name.rfind(pre, 0) == 0; });
        if (o.share) mw_.share(o.share->mw_);
        else mw_.load(*mf_, is_mat,   // the trunk rule (qwen4: the router and the hc norm gammas are arrays)
                 [&](const TensorInfo & t) { return t.name.rfind(pre, 0) != 0; }, true,
                 rs_ ? cut : std::function<TensorSlice(const TensorInfo &)>(), ts_rank_,
                 split_ || comm_ || rs_ ? std::set<std::string>{} : q4_r11_names(*mf_, c, c.n_layer, c.n_layer + 1));   // smaller experts: the packed layout too
        kv_k_[c.n_layer].alloc(kvr * c.n_head_kv * kv_rb_);
        kv_v_[c.n_layer].alloc(kvr * c.n_head_kv * kv_rb_);
    }
    for (int il = 0; il < c.n_layer_all; ++il) {
        DevScope ds(owner(il));
        if (!c.is_recr[il]) {
            if (il >= c.n_layer && (!o.load_mtp || drafter)) continue;   // drafter: its KV is allocated with mw_
            kv_k_[il].alloc(kvr * c.n_head_kv * kv_rb_);
            kv_v_[il].alloc(kvr * c.n_head_kv * kv_rb_);
        } else {
            saved(ssm_)[il].alloc((size_t) c.ssm_v_heads * c.ssm_state * c.ssm_state * 4);
            saved(conv_)[il].alloc((size_t) c.conv_dim() * (c.ssm_conv - 1) * 4 * 2);   // ping-pong halves (k_gdn_head; the old path uses half 0)
        }
    }
    const size_t E = c.n_embd, F = c.n_ff, NM = std::max((int) NMAX, (int) VMAX);
    size_t free0 = 0, tot0 = 0;
    G9_CK(hipMemGetInfo(&free0, &tot0));
    pm_ = getenv("G9_PCHUNK") ? atoi(getenv("G9_PCHUNK")) : o.prefill_chunk;
    if (getenv("G9_PF_MIN")) pf_min_ = atoi(getenv("G9_PF_MIN"));
    if (pm_ > 0 && pm_ <= (int) NMAX) pm_ = 0;
    if (pm_ > 0 && !o.reader && !getenv("G9_PCHUNK")) {   // (a reader keeps the main instance's chunk: the server checked the room) shrink the chunk until its buffers fit next to the KV cache (+ 1.5 GB spare)
        const size_t hdz = c.head_dim, row = 4 * (6 * E + c.conv_dim() + 2 * c.ssm_inner + 5 * c.n_head * hdz + 2 * c.n_head_kv * hdz + 3 * F +
                           2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state) + 2 * q8_bytes(std::max<int64_t>(F, 2 * E)) + 2 * (F + 2 * F);
        // MoE: K expert rows a token, up to 7 padding rows an expert; the widest GEMM is then an input projection
        const size_t mrow = (size_t) c.n_expert_used * c.moe_row_bytes() + c.moe_token_bytes();
        const size_t FW = c.moe ? std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * c.n_head * hdz}) : F;
        const size_t fixed = 2 * (2 * FW * E * 2) + (512u << 20) + (size_t) 7 * c.n_expert * c.moe_row_bytes();   // two fp16 weight slots (gate + up) + attention scores
        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        // fit.cpp allows 512 MiB spare + 384 MiB miscellaneous. After the sole
        // slot's KV allocation keep 1 GiB beyond estimated prefill buffers.
        const char * fit_chunk = getenv("G9_Q4_FIT_CHUNK");
        const bool single = c.qwen4 && !split_ && !comm_ && !rs_ && !kvh_ &&
                            o.n_slots == 1 && o.dflash_path.empty() && !o.load_mtp;
        const size_t reserve_mb = single && (!fit_chunk || atoi(fit_chunk)) ? 1024 : 1536;
        while (pm_ > 2 * (int) NMAX && (size_t) pm_ * (row + mrow) + fixed + (reserve_mb << 20) > fr) pm_ /= 2;
        if (pm_ != o.prefill_chunk || single)
            fprintf(stderr, "prefill: chunk %d -> %d tokens (free %zu MiB, fixed %zu MiB, %zu bytes/token, reserve %zu MiB)\n",
                    o.prefill_chunk, pm_, fr >> 20, fixed >> 20, row + mrow, reserve_mb);
    }
    if (pm_ > 0) gemm_ = std::make_unique<Gemm>(st_, o.reader);
    const size_t NB = std::max<size_t>(std::max<size_t>(NM, BMAX), pm_);   // rows of the token-row buffers
    xres_[0].alloc(NB * E * 4); xres_[1].alloc(NB * E * 4); xn_.alloc(NB * E * 4); t_.alloc(NB * E * 4);
    const int64_t QK = std::max<int64_t>({(int64_t) F, 2 * (int64_t) E, c.qwen4 ? (int64_t) c.hcw() : 0});   // qwen4: the mixers' K = hc E
    q8_.alloc(NB * q8_bytes(QK) + 64);
    q8b_.alloc(NB * q8_bytes(QK) + 64);
    qkv_.alloc(NB * c.conv_dim() * 4); co_.alloc(c.conv_dim() * 4);
    z_.alloc(NB * c.ssm_inner * 4); go_.alloc(c.ssm_inner * 4); gn_.alloc(NB * std::max(c.ssm_inner, c.n_head * hd) * 4);
    if (rs_) rsj_.alloc(NB * 2 * std::max(c.ssm_inner, c.n_head * hd) * 4);
    beta_.alloc(16 * c.ssm_v_heads * 4); alpha_.alloc(16 * c.ssm_v_heads * 4);   // up to 16 split-K partials
    g_.alloc(c.ssm_v_heads * 4); b_.alloc(c.ssm_v_heads * 4);
    qg_.alloc(NB * 2 * c.n_head * hd * 4); kk_.alloc(NB * c.n_head_kv * hd * 4); vv_.alloc(NB * c.n_head_kv * hd * 4);
    q_.alloc(NB * c.n_head * hd * 4); gate_.alloc(NB * c.n_head * hd * 4); ao_.alloc(NB * c.n_head * hd * 4);
    fg_.alloc(NB * F * 4); fu_.alloc(NB * F * 4); fh_.alloc(NB * F * 4);
    if (c.moe) {
        const size_t K = c.n_expert_used, FX = c.expert_ff;
        mnb_ = (int) NB;
        mrows_max_ = (int) (NB * K + (size_t) 7 * c.n_expert);   // a prefill chunk: each expert's rows padded to 8
        mlog_.alloc(NB * c.n_expert * 4);
        msel_.alloc((2 * NB * K + NB) * 4 + 64);
        myq_.alloc(q8_bytes((int64_t) mrows_max_ * E) + 64);
        if (c.gate_up_merged) mg_.alloc((size_t) mrows_max_ * 2 * FX * 4);   // gate_up rows of 2 F
        else { mg_.alloc((size_t) mrows_max_ * FX * 4); mu_.alloc((size_t) mrows_max_ * FX * 4); }
        mhq_.alloc(q8_bytes((int64_t) mrows_max_ * FX) + 64);
        mdn_.alloc((size_t) mrows_max_ * E * 4);
        msh_.alloc(NB * E * 4);
        mrow_.alloc(((size_t) 7 * mrows_max_ + NB * K + 4) * 4);   // + 4 counts (k_moe_group)   // row -> token, slot -> row, 3 item lists (<= 2 mrows_max_ ints each)
        moe_check_ = getenv("G9_MOE_CHECK") != nullptr;
    }
    logits_.alloc(std::max<size_t>(NM, BMAX) * c.n_vocab * 4);
    const size_t HW = c.qwen4 ? c.hcw() : E;   // an MTP h row
    hbuf_.alloc(NB * HW * 4);
    if (pm_ > 0) gpf_.alloc((size_t) pm_ * (2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state + 2 * c.ssm_v_heads) * 4);   // GDN prefill q k v g out
    {   // forward_n / commit scratch: per recurrent layer k / v / gates and the qkv rows of NMAX tokens
        const size_t SV = c.ssm_state, H = c.ssm_v_heads, Hk = c.ssm_k_heads;
        gsv_per_ = NM * (Hk * SV + H * SV + 2 * H); qkvs_per_ = NM * (c.conv_dim() + (c.qwen4 ? c.ssm_inner : 0));
        for (int il = 0; il < c.n_layer; ++il) n_recr_ += c.is_recr[il] ? 1 : 0;
        saved(gsv_).alloc(gsv_per_ * n_recr_ * 4); saved(qkvs_).alloc(qkvs_per_ * n_recr_ * 4);
        nr_home_ = build_commit_table(saved(ssm_), saved(conv_), saved(cl_), split_, c.n_layer);
    }
    mtp_on_ = (o.load_mtp && c.has_mtp) || drafter;
    if (mtp_on_) fprintf(stderr, "qwen35: MTP head: %s%s\n", drafter ? o.mtp_path.c_str() : "built-in",
                         ext_head ? " (a separate file; the built-in head is not loaded)" : "");
    if (mtp_on_) { mtpe_.alloc(NB * E * 4); cat_.alloc(NB * (c.qwen4 ? c.hc : 1) * 2 * E * 4); mtph_.alloc(HW * 4); mtplog_.alloc((size_t) c.n_vocab * 4); }
    if (mtp_on_ && f.has("tokenizer.ggml.token_type")) spg_ = special_groups(f.get_int_arr("tokenizer.ggml.token_type"));
    hpend_.alloc(HW * 4); hcat_.alloc(NB * HW * 4);
    tkv_.alloc(((size_t) ((c.n_vocab + 4095) / 4096) + 1) * 512 * 4); tki_.alloc(((size_t) ((c.n_vocab + 4095) / 4096) + 1) * 512 * 4);
    const bool direct_tk = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
    G9_CK(hipHostMalloc((void **) &tk_host_, 1024 * 4, direct_tk ? (hipHostMallocMapped | hipHostMallocCoherent) : hipHostMallocDefault));
    if (direct_tk) G9_CK(hipHostGetDevicePointer((void **) &tk_mapped_, tk_host_, 0));
    scores_.alloc((size_t) c.n_head * o.n_ctx * 4);
    attn_part_.alloc((size_t) attn_nch() * std::max<size_t>(NM, BMAX) * c.n_head * (c.head_dim + 2) * 4);   // k_attn_split(q): <= attn_nch() chunks, NMAX tokens or BMAX batched columns
    attn_old_ = !kvq8_ && (getenv("G9_ATTN_OLD") != nullptr || c.head_dim != 256 || c.n_head / c.n_head_kv > 8);
    hrow_.resize(NB * E);
    if (c.qwen4) {
        const size_t HC = c.hc, NL = (size_t) (c.hc_rank + c.hc + 63) / 64 * 64;   // down_inject rows (v4: padded to 64)
        hres_.alloc(NB * HW * 4); hxn_.alloc(NB * HW * 4); hli_.alloc(std::max<size_t>(NB, 16 * std::max<size_t>(NM, BMAX)) * NL * 4); hlo2_.alloc(NB * c.hc_rank * 4);   // hli_: <= 16 split-K partials of NMAX tokens
        hgate_.alloc(NB * HW * 4); hinj_.alloc(2 * NB * HC * 4);   // 2 halves (q4_inj)
        if (c.ple_layer >= 0) {
            DevScope ds(owner(c.ple_layer));   // PLE buffers and its conv history: the PLE layer's card (not swapped)
            const size_t HN = (size_t) (c.ple_conv - 1) * c.ple_ngram;
            pemb_.alloc(NB * E * 4); pkey_.alloc(NB * HW * 4); pval_.alloc(NB * E * 4); pg_.alloc(NB * HW * 4); saved(pn_).alloc(NB * HW * 4);
            saved(pconv_).alloc(2 * HN * HW * 4);
            prow_.resize(NB * E);
        }
        qsa_dense_ = getenv("G9_QSA_DENSE") && atoi(getenv("G9_QSA_DENSE"));
        if (c.idx_pool > 0) {
            idx_on_ = getenv("G9_QSA_IDX") && atoi(getenv("G9_QSA_IDX"));
            ik_.resize(nl); ip_.resize(nl);
            kidx_.alloc(NB * c.idx_dim * 4);
            qsa_init(o, NB);   // qwen4_qsa.inc: indexer cache, selection buffers, host KV
        }
    }
    if (split_) {
        reg_ = {&xres_[0], &xres_[1], &xn_, &q8_, &t_, &qkv_, &z_, &beta_, &alpha_, &co_, &g_, &b_, &go_, &gn_, &qg_, &kk_, &vv_, &q_,
                &gate_, &ao_, &rsj_, &fg_, &fu_, &fh_, &scores_, &q8b_, &attn_part_, &gpf_, &saved(gsv_), &saved(qkvs_), &posb_,
                &mlog_, &msel_, &myq_, &mg_, &mu_, &mhq_, &mdn_, &msh_, &mrow_,
                &hres_, &hxn_, &hli_, &hlo2_, &hgate_, &hinj_, &kidx_, &qir_, &qiq_, &qsc_, &qsel_, &qpart_, &kneed_, &kst_, &kmiss_};
        {
            DevScope ds(dev_far_);
            alt_.resize(reg_.size());
            for (size_t i = 0; i < reg_.size(); ++i) if (reg_[i]->n) alt_[i].alloc(reg_[i]->n);
            G9_CK(hipStreamCreateWithFlags(&alt_st_, hipStreamNonBlocking));
            if (pm_ > 0) alt_gemm_ = std::make_unique<Gemm>(alt_st_);
            G9_CK(hipEventCreateWithFlags(&ev_far_, hipEventDisableTiming));
        }
        G9_CK(hipEventCreateWithFlags(&ev_home_, hipEventDisableTiming));
        G9_CK(hipHostMalloc((void **) &xfer_, NB * HW * 4, hipHostMallocDefault));
        go_far();
        nr_far_ = build_commit_table(saved(ssm_), saved(conv_), alt_cl_, 0, split_);   // the far card's saved(gsv_) / saved(qkvs_) are swapped in
        go_home();
        size_t fa = 0, fb = 0, t = 0;
        { DevScope ds(dev_far_); G9_CK(hipMemGetInfo(&fa, &t)); }
        G9_CK(hipMemGetInfo(&fb, &t));
        fprintf(stderr, "g9: split: weights %.2f GB on card %d, %.2f GB on card %d; free %.2f / %.2f GB\n",
                wf_.bytes() / 1e9, dev_far_, w_.bytes() / 1e9, dev_home_, fa / 1e9, fb / 1e9);
    }
    { size_t fr = 0; G9_CK(hipMemGetInfo(&fr, &tot0)); scratch_b_ = free0 > fr ? free0 - fr : 0; }
    park_.resize(std::max(1, o.n_slots));
    for (size_t s = 1; s < park_.size(); ++s) {   // the other slots: the same state buffers, zeroed
        SlotState & S = park_[s];
        auto same = [&](const std::vector<DevBuf> & a, std::vector<DevBuf> & b) {   // per layer: on the layer's card
            b.resize(a.size());
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i].n) { DevScope ds(split_ ? owner((int) i) : -1); b[i].alloc(a[i].n); G9_CK(hipMemset(b[i].p, 0, b[i].n)); }
        };
        same(kv_k_, S.kv_k); same(kv_v_, S.kv_v); same(saved(ssm_), S.ssm); same(saved(conv_), S.conv);
        S.hpend.alloc(hpend_.n); G9_CK(hipMemset(S.hpend.p, 0, S.hpend.n));
        if (c.qwen4) {   // per-sequence PLE history and indexer cache (images: pool_pos is allocated on the slot's first image)
            if (saved(pconv_).n) { DevScope ds(split_ ? owner(c.ple_layer) : -1); S.pconv.alloc(saved(pconv_).n); G9_CK(hipMemset(S.pconv.p, 0, S.pconv.n)); }
            S.pcp = 0;
            S.ptok.assign(std::max(0, c.ple_ngram - 1), -1);
            same(ik_, S.ik); same(ip_, S.ip);
        }
        if (kvh_) { kvh_swap(S); (void) kvh_alloc(o.n_ctx); kvh_swap(S); }   // host KV: each slot its own rows and cache tables
        if (split_) {   // each card's layers in its own table, with that card's scratch
            build_commit_table(S.ssm, S.conv, S.cl, split_, c.n_layer);
            go_far(); build_commit_table(S.ssm, S.conv, S.alt_cl, 0, split_); go_home();
        } else build_commit_table(S.ssm, S.conv, S.cl);
    }
    if (kvh_ && !o.reader) kvh_report();
    if (!o.dflash_path.empty()) dfl_init(o.share ? o.share->dfl_.get() : nullptr);
    if (comm_) ts_hin_.alloc((size_t) std::max<int>(NMAX, pm_) * h_width() * 4);
    if (ts_) {
        const TsRankArg arg{comm_, 1, ts_->comm.dev[1], rs_};
        ts_->peer.reset(new Qwen35(f, c0, o, &arg));
        Qwen35 & p = *ts_->peer;
        pm_ = p.pm_ = std::min(pm_, p.pm_);   // both ranks must cut a prompt into the same chunks
        // the merged GDN matvec decides once and writes a tune entry: do it before two threads read the table
        for (int il = 0; il < c.n_layer; ++il)
            if (c.is_recr[il]) { G9_CK(hipSetDevice(ts_dev_)); (void) q4_qkvz_mat(il); G9_CK(hipSetDevice(p.ts_dev_)); (void) p.q4_qkvz_mat(il); break; }
        G9_CK(hipSetDevice(ts_dev_));
        static const bool bal = rs_ && (getenv("G9_RS_BAL") && atoi(getenv("G9_RS_BAL")) != 0);   // tsplit.inc: TsWorker
        ts_->worker = std::make_unique<TsWorker>(p.ts_dev_, bal);
        p.ts_home_ = ts_.get();
    }
    ds_init();
if(o_.n_ctx==147456 && c.n_layer==40 && !kvq8_){
        const char *flag=std::getenv("G9_Q906_LONG_MEMORY");
        if(!flag || std::strcmp(flag,"1") || pm_!=1024 || !mtp_on_ || !mf_ ||
           kvh_ || kvq8_ || !qsa_on_ || !idx_on_ || qsa_dense_ || qsa_W_!=147456 ||
           qsa_ldsc_!=36928 || qsa_ldsel_!=516 || kv_rb_!=512 ||
           w_.bytes()!=23870226432ull+trunk_extra || mw_.bytes()!=head_bytes(*mf_) ||
           kv_k_.size()!=41 || kv_v_.size()!=41 || ik_.size()!=41 || ip_.size()!=41)
            throw std::runtime_error("MEM906 fixed profile");
        auto expect906=[](const auto &v,size_t bytes){
            if(v.n!=bytes || bool(v.p)!=bool(bytes))throw std::runtime_error("MEM906 allocation span");
        };
        int count906=0;
        for(int i=0;i<=40;++i){
            const bool a=i==40 || !c.is_recr[i];
            expect906(kv_k_[i],a?150994944ull:0);
            expect906(kv_v_[i],a?150994944ull:0);
            expect906(ik_[i],a?37748736ull:0);
            expect906(ip_[i],a?9437440ull:0);
            count906+=a;
        }
        if(count906!=11)throw std::runtime_error("MEM906 KV layers");
        expect906(qsc_,9453568);expect906(scores_,9437184);expect906(qsel_,1056768);
        expect906(qpart_,75694080);expect906(qir_,2097152);expect906(qiq_,2097152);
        expect906(ds_.tab,64563200);expect906(ds_.planes,1088);expect906(ds_.ids,8784);
        expect906(pemb_,8388608);expect906(pkey_,33554432);expect906(pval_,8388608);
        expect906(pg_,33554432);expect906(saved(pn_),33554432);expect906(saved(pconv_),589824);
    }

    reset();   // tensor split: after the peer and its worker exist (reset fans out to both halves)
}

int Qwen35::build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl, int lo, int hi) {
    const QwenConfig & c = c_;
    const size_t SV = c.ssm_state, H = c.ssm_v_heads, Hk = c.ssm_k_heads, NM = std::max((int) NMAX, (int) VMAX);
    std::vector<GdnCommitL> tab;
    int r = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        if (!c.is_recr[il]) continue;
        float * g = saved(gsv_).as<float>() + gsv_per_ * r;   // forward_n scratch: shared by the slots
        if (il >= lo && il < hi)
            tab.push_back({ssm[il].as<float>(), conv[il].as<float>(), saved(qkvs_).as<float>() + qkvs_per_ * r, g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV)});
        ++r;
    }
    if (const size_t n = tab.size() * sizeof(GdnCommitL) + 16; cl.n != n) cl.alloc(n);
    if (!tab.empty()) G9_CK(hipMemcpy(cl.p, tab.data(), tab.size() * sizeof(GdnCommitL), hipMemcpyHostToDevice));
    return (int) tab.size();
}

void Qwen35::swap_side() {
    far_ = !far_;
    G9_CK(hipSetDevice(far_ ? dev_far_ : dev_home_));
    std::swap(st_, alt_st_);
    std::swap(gemm_, alt_gemm_);
    std::swap(q4_pool_pos_, q4_pool_pos_alt_);
    for (size_t i = 0; i < reg_.size(); ++i) std::swap(*reg_[i], alt_[i]);
    q8_src_ = nullptr;
    if (img_pos_) img_pos_ = (const int *) posb_.p;   // an image chunk: this card's copy of its positions
}

// an image chunk's per-row positions (4 ints a row) into posb_; on a layer split into both cards' posb_ (swap_side
// re-points img_pos_ at the active card's copy)
void Qwen35::set_img_pos(const void * host, size_t bytes) {
    for (int side = 0; side < (split_ ? 2 : 1); ++side) {
        if (side) swap_side();
        if (!posb_.p) posb_.alloc((size_t) 16 * std::max(NMAX, pm_));
        G9_CK(hipMemcpyAsync(posb_.p, host, bytes, hipMemcpyHostToDevice, st_));
        if (side) swap_side();
    }
    img_pos_ = (const int *) posb_.p;
}

void Qwen35::hop_out(DevBuf & b, size_t bytes) {
    G9_CK(hipStreamWaitEvent(st_, ev_home_, 0));   // the last hop's upload has read xfer_
    G9_CK(hipMemcpyAsync(xfer_, b.p, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipEventRecord(ev_far_, st_));
}

void Qwen35::hop_in(DevBuf & b, size_t bytes) {
    G9_CK(hipStreamWaitEvent(st_, ev_far_, 0));
    G9_CK(hipMemcpyAsync(b.p, xfer_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(ev_home_, st_));
}

void Qwen35::hop(DevBuf & b, size_t bytes) { hop_out(b, bytes); swap_side(); hop_in(b, bytes); }

void Qwen35::hop_x(const float * pend, int nt) {
    if (pend) norm_q8(pend, Vv(L(split_ - 1, "post_attention_norm.weight")), nt);   // only its add is kept (x += pend)
    hop(xres_[cur_], (size_t) nt * c_.n_embd * 4);
}

void Qwen35::zero_state(std::vector<DevBuf> & v) {
    if (!split_) { for (auto & b : v) if (b.p) G9_CK(hipMemsetAsync(b.p, 0, b.n, st_)); return; }
    // G9_SPLIT_ZSYNC (audit2-split finding 5, default 1): hipMemset runs on the null stream, which does not wait for the
    // non-blocking streams: drain both cards first (reset() already did; bench_depth did not)
    static const bool zsync = !getenv("G9_SPLIT_ZSYNC") || atoi(getenv("G9_SPLIT_ZSYNC")) != 0;
    if (zsync) sync_both();
    for (size_t il = 0; il < v.size(); ++il)
        if (v[il].p) { DevScope ds(owner((int) il)); G9_CK(hipMemset(v[il].p, 0, v[il].n)); }
}

void Qwen35::use_slot(int s) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.use_slot(s); }); return; }
    if (s < 0 || s >= (int) park_.size()) throw std::runtime_error("qwen35: no slot " + std::to_string(s));
    if (s == slot_) return;
    if (last_n_) throw std::runtime_error("qwen35: use_slot between forward_n and commit");
    if (far_) std::swap(q4_pool_pos_, q4_pool_pos_alt_);   // park and fetch in the home card's order
    swap_state(park_[slot_]);   // park the current slot
    swap_state(park_[s]);       // bring s in
    if (far_) std::swap(q4_pool_pos_, q4_pool_pos_alt_);
    slot_ = s;
}

void Qwen35::swap_state(SlotState & S) {
        std::swap(kv_k_, S.kv_k); std::swap(kv_v_, S.kv_v); std::swap(saved(ssm_), S.ssm); std::swap(saved(conv_), S.conv);
        std::swap(hpend_, S.hpend); std::swap(saved(cl_), S.cl); std::swap(n_past_, S.n_past); std::swap(pos_off_, S.pos_off);
        std::swap(alt_cl_, S.alt_cl);
        std::swap(saved(pconv_), S.pconv); std::swap(pcp_, S.pcp); std::swap(ptok_, S.ptok); std::swap(ik_, S.ik); std::swap(ip_, S.ip);
        std::swap(q4_pool_pos_, S.pool_pos); std::swap(q4_pool_pos_alt_, S.pool_pos_alt);
        if (kvh_) kvh_swap(S);
        std::swap(dst_, S.dst);
}

void Qwen35::lend(int s, Qwen35 & r) {
    if (s == slot_ || s < 0 || s >= (int) park_.size() || last_n_ || split_ || ts_ || comm_ || !r.o_.reader) throw std::runtime_error("qwen35: lend");
    SlotState & S = park_[s];
    std::swap(S.cl, r.cl_);     // the commit table names an instance's forward_n buffers: r keeps its own
    r.swap_state(S);
    r.build_commit_table(r.ssm_, r.conv_, r.cl_);
    r.kstep_ = kstep_; r.last_n_ = 0; r.q8_src_ = nullptr;
}

void Qwen35::take_back(int s, Qwen35 & r) {
    SlotState & S = park_[s];
    std::swap(S.cl, r.cl_);
    r.swap_state(S);
    kstep_ = std::max(kstep_, r.kstep_);   // the lent slot's block stamps stay in the past
}

void Qwen35::set_cus(int n) {
    if (n == cus_) return;
    if (cu_st_.empty()) cu_st_.push_back({0, st_});
    hipStream_t s = nullptr;
    for (auto & c : cu_st_) if (c.first == n) s = c.second;
    if (!s) {
        s = stream_own_queue(n);
        cu_st_.push_back({n, s});
    }
    G9_CK(hipStreamSynchronize(st_));
    st_ = s; cus_ = n;
    if (dfl_) dfl_->set_stream(s);
    if (gemm_) gemm_->set_stream(s);
}

const DevMat & Qwen35::M(const std::string & n) const {
    if (const DevMat * p = w_.find_mat(n)) return *p;
    if (split_) if (const DevMat * p = wf_.find_mat(n)) return *p;
    if (mf_) if (const DevMat * p = mw_.find_mat(n)) return *p;
    return w_.mat(n);
}
const float * Qwen35::Vv(const std::string & n) const {
    if (const float * p = w_.find_vec(n)) return p;
    if (split_) if (const float * p = wf_.find_vec(n)) return p;
    if (mf_) if (const float * p = mw_.find_vec(n)) return p;
    return w_.vec(n);
}

Qwen35::~Qwen35() {
    q906bind::invalidate(this);
    if (ts_) {
        ts_->worker.reset();
        G9_CK(hipSetDevice(ts_->comm.dev[1]));
        if (ts_->peer) (void) hipStreamSynchronize(ts_->peer->st_);
        G9_CK(hipSetDevice(ts_dev_));
        if (st_) (void) hipStreamSynchronize(st_);
        G9_CK(hipSetDevice(ts_->comm.dev[1]));
        ts_->peer.reset();
        G9_CK(hipSetDevice(ts_dev_));
    } else if (comm_) G9_CK(hipSetDevice(ts_dev_));
    if (split_) {
        go_home();
        if (alt_st_) { (void) hipStreamSynchronize(alt_st_); }
        { DevScope ds(dev_far_); alt_gemm_.reset(); if (alt_st_) (void) hipStreamDestroy(alt_st_); if (ev_far_) (void) hipEventDestroy(ev_far_); }
        if (ev_home_) (void) hipEventDestroy(ev_home_);
        if (xfer_) (void) hipHostFree(xfer_);
    }
    if (tk_host_) (void) hipHostFree(tk_host_);
    if (ga_host_) (void) hipHostFree(ga_host_);
    for (int g = 0; g < 2; ++g) {
        if (mpin_[g]) (void) hipHostFree(mpin_[g]);
        if (mpev_[g]) (void) hipEventDestroy(mpev_[g]);
        if (gtk_[g]) (void) hipHostFree(gtk_[g]);
        if (gin_[g]) (void) hipHostFree(gin_[g]);
        if (gev_[g]) (void) hipEventDestroy(gev_[g]);
    }
    if (pin_) (void) hipHostFree(pin_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    qsa_free();
    for (auto & c : cu_st_) if (c.second != st_) (void) hipStreamDestroy(c.second);
    if (st_) (void) hipStreamDestroy(st_);
}

void Qwen35::reset() {
    if (ts_fan()) { ts_run([](Qwen35 & r) { r.reset(); }); return; }
    if (split_) { G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(alt_st_)); }
    zero_state(saved(ssm_));
    zero_state(saved(conv_));
    if (hpend_.p) G9_CK(hipMemsetAsync(hpend_.p, 0, hpend_.n, st_));
    if (saved(pconv_).p) {   // qwen4 PLE conv history: zeros (upstream's empty recurrent row)
        if (split_) { DevScope ds(owner(c_.ple_layer)); G9_CK(hipMemset(saved(pconv_).p, 0, saved(pconv_).n)); }
        else G9_CK(hipMemsetAsync(saved(pconv_).p, 0, saved(pconv_).n, st_));
    }
    pcp_ = 0;
    ptok_.assign(std::max(0, c_.ple_ngram - 1), -1);
    n_past_ = 0; pos_off_ = 0;
    if (dst_) dst_->clear();
    kvh_reset();
    G9_CK(hipStreamSynchronize(st_));
}

void Qwen35::norm_q8(const float * add, const float * w, int nt) {
    const int E = c_.n_embd;
    float * xi = xres_[cur_].as<float>(), * xo = xres_[cur_ ^ 1].as<float>();
    static const int nbs = getenv("G9_NORM_BS") ? atoi(getenv("G9_NORM_BS")) : 1024;
    static const bool npf = !getenv("G9_NORM_PF") || atoi(getenv("G9_NORM_PF")) != 0;   // 0: the plain sum loop (A/B)
    if (nbs == 256) k_add_norm_q8<256><<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else if (nbs == 512) k_add_norm_q8<512><<<dim3((E + 511) / 512, nt), 512, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else if (npf) k_add_norm_q8<1024><<<dim3((E + 1023) / 1024, nt), 1024, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else k_add_norm_q8<1024, false><<<dim3((E + 1023) / 1024, nt), 1024, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    if (add) cur_ ^= 1;
    q8_src_ = xn_.as<float>();
}

void Qwen35::mvq(const DevMat & W, float * out) {
    mv_q8(W, 0, q8_.p, W.L.K / QK8, out, W.L.N, 1, st_);
}

void Qwen35::lora_load(const std::function<TensorSlice(const TensorInfo &)> & cut, const std::function<bool(const TensorInfo &)> & far) {
    if (o_.share) lora_ = o_.share->lora_;
    int rmax = 0;
    for (auto & [name, l] : f_.low_rank) {
        rmax = std::max(rmax, (int) (l.r + 3) / 4 * 4);
        if (o_.share) continue;
        if (rs_) throw std::runtime_error("adapter: not with the row split (G9_RSPLIT) on this model; use one card, --cards or G9_TSPLIT");
        const TensorInfo & t = f_.at(name);
        const TensorSlice c = cut ? cut(t) : TensorSlice{};
        // rows [r][n] with this card's half of every c.chunk elements
        auto half = [&](const std::vector<uint16_t> & v, int64_t n, bool on) {
            if (!on) return v;
            std::vector<uint16_t> o;
            o.reserve(v.size() / 2);
            for (int64_t i = 0; i < (int64_t) v.size(); i += n)
                for (int64_t k = 0; k < n; k += c.chunk) {
                    const auto b = v.begin() + i + k + ts_rank_ * (c.chunk / 2);
                    o.insert(o.end(), b, b + c.chunk / 2);
                }
            return o;
        };
        std::vector<uint16_t> A = half(l.A, l.K, c.dim == 0); const std::vector<uint16_t> B = half(l.B, l.N, c.dim == 1);
        auto m = std::make_shared<LoraMat>();
        // gemm.h's layout: r rounded up to a multiple of 4 with zero rows, B in groups of four rows
        const int64_t r4 = (l.r + 3) / 4 * 4, K = (int64_t) A.size() / l.r, N = (int64_t) B.size() / l.r;
        if (K % 4) throw std::runtime_error("adapter: row length not a multiple of 4 in " + name);
        A.resize((size_t) (r4 * K), 0);
        std::vector<uint16_t> B4((size_t) (r4 * N), 0);
        for (int64_t i = 0; i < l.r; ++i)
            for (int64_t n = 0; n < N; ++n) B4[(size_t) ((i / 4 * N + n) * 4 + i % 4)] = B[(size_t) (i * N + n)];
        m->K = (int) K; m->N = (int) N; m->r = (int) r4; m->s = l.s;
        DevScope d(far(t) ? dev_far_ : -1);
        m->A.alloc(A.size() * 2); m->B.alloc(B4.size() * 2);
        G9_CK(hipMemcpy(m->A.p, A.data(), A.size() * 2, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(m->B.p, B4.data(), B4.size() * 2, hipMemcpyHostToDevice));
        lora_[name] = std::move(m);
    }
    if (!rmax) return;
    lora_ax_[0].alloc((size_t) NMAX * 4 * rmax * 4);
    if (split_) { DevScope d(dev_far_); lora_ax_[1].alloc((size_t) NMAX * 4 * rmax * 4); }
}

bool Qwen35::lora_mul(std::initializer_list<std::pair<std::string, float *>> mo, int64_t K, LowRankMul & m) const {
    m = {};
    if (lora_.empty()) return false;
    m.K = (int) K;
    for (auto & p : mo) {
        const auto it = lora_.find(p.first);
        if (it == lora_.end()) continue;
        const LoraMat & l = *it->second;
        if (l.K != K || m.n == 4) throw std::runtime_error("adapter: " + p.first + ": wrong input");
        const int j = m.n++;
        m.A[j] = l.A.p; m.B[j] = l.B.p; m.y[j] = p.second; m.s[j] = l.s; m.N[j] = l.N;
        m.r0[j + 1] = m.r0[j] + l.r;
        m.g0[j + 1] = m.g0[j] + (l.N + 255) / 256;
    }
    return m.n > 0;
}

void Qwen35::lora_add(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt) {
    LowRankMul m;
    if (!lora_mul(mo, K, m)) return;
    if (nt > mv_cols_ && gemm_) { gemm_->low_rank(m, x, nt); return; }
    for (int t = 0; t < nt; t += NMAX) {
        LowRankMul c = m;
        for (int j = 0; j < m.n; ++j) c.y[j] += (size_t) t * m.N[j];
        low_rank_mv(c, x + (size_t) t * K, lora_ax_[far_].as<float>(), std::min(NMAX, nt - t), st_);
    }
}

void Qwen35::mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt) {
    static const bool nofuse = getenv("G9_GEMM_NOFUSE") != nullptr;
    const DevMat * W[4]; float * out[4]; int n = 0;
    bool ok = !nofuse && nt > mv_cols_ && gemm_ && mo.size() <= 4 && !getenv("G9_GEMM_OUT");
    for (auto & p : mo) {
        if (n == 4) break;
        W[n] = &M(p.first); out[n] = p.second;
        if (W[n]->L.K != K) throw std::runtime_error("qwen35: " + p.first + " K mismatch");
        ok = ok && dq_supported(W[n]->L.type) && K % 32 == 0;
        ++n;
    }
    if (ok) gemm_->run_multi(W, n, x, K, out, nt);
    else for (auto & p : mo) mv0(p.first, x, K, p.second, nt);
    lora_add(mo, x, K, nt);
}

void Qwen35::mv(const std::string & name, const float * x, int64_t K, float * out, int nt) {
    mv0(name, x, K, out, nt);
    lora_add({{name, out}}, x, K, nt);
}

void Qwen35::mv0(const std::string & name, const float * x, int64_t K, float * out, int nt) {
    if (rs_ && (name == "output.weight" || name == "token_embd.weight")) { rs_lm(x, out, nt); return; }
    if (ts_rank_ == 1 && (name == "output.weight" || name == "token_embd.weight")) return;
    const DevMat & W = M(name);
    if (W.L.K != K) throw std::runtime_error("qwen35: " + name + " K mismatch");
    if (nt > mv_cols_ && (!gemm_ || !dq_supported(W.L.type) || W.L.K % 32)) {   // no dequant for this type: matvecs, NMAX columns a launch
        for (int r = 0; r < nt; r += NMAX) mv0(name, x + (size_t) r * K, K, out + (size_t) r * W.L.N, std::min(NMAX, nt - r));
        return;
    }
    if (nt > mv_cols_) {   // prefill chunk: fp16 dequant + rocBLAS
        gemm_->run(W, x, K, out, W.L.N, nt);
        return;
    }
    if (!W.quant()) { mv_f32(W, 0, x, K, out, W.L.N, nt, st_); return; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, nt, st_); q8_src_ = x; }
    if (nt == 1) mvq(W, out);
    else mv_q8(W, 0, q8_.p, K / QK8, out, W.L.N, nt, st_);
}

int Qwen35::mv_split(const std::string & name, const float * x, int64_t K, float * out) {
    const DevMat & W = M(name);
    if (W.L.K != K) throw std::runtime_error("qwen35: " + name + " K mismatch");
    if (!W.quant()) { mv_f32(W, 0, x, K, out, W.L.N, 1, st_); return 1; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, 1, st_); q8_src_ = x; }
    const int ks = mv_splits(W);
    mv_q8(W, 0, q8_.p, K / QK8, out, W.L.N, 1, st_, ks, W.L.N);
    return ks;
}

// G9_PARTS=1: an event after each part of q4_body; the time since the event before goes to that part. Printed at exit, by card and
// columns, the cost of an event itself taken off (PNIL: two in a row)
enum { PMIX, PGDN, PATT, PFFN, PJOIN, POTHER, PNIL, PN };
struct PartProf {
    std::vector<hipEvent_t> ev; std::vector<int> kind; size_t n = 0; int rank, nt = 0;
    struct Sum { double us[PN] = {}; long cnt[PN] = {}, passes = 0; };
    std::map<int, Sum> by;
    explicit PartProf(int r) : rank(r) {}
    ~PartProf() {
        static const char * nm[] = {"mixers", "gdn", "attention", "ffn", "exchange", "other"};
        for (auto & b : by) {
            const Sum & s = b.second; const double nil = s.cnt[PNIL] ? s.us[PNIL] / s.cnt[PNIL] : 0; double all = 0;
            std::string l;
            for (int k = 0; k < PNIL; ++k) { const double ms = (s.us[k] - nil * s.cnt[k]) / 1e3 / s.passes; all += ms; char c[96]; snprintf(c, 96, "  %s %.3f (%.0f)", nm[k], ms, (double) s.cnt[k] / s.passes); l += c; }
            fprintf(stderr, "parts: card %d, %d columns, %ld passes, ms a pass %.3f:%s  [event %.1f us]\n", rank, b.first, s.passes, all, l.c_str(), nil);
        }
    }
};
void Qwen35::part(int kind, bool end) {
    static const bool on = getenv("G9_PARTS") && atoi(getenv("G9_PARTS")) != 0;
    if (!on) return;
    if (!parts_) parts_ = std::make_shared<PartProf>(ts_rank_);
    PartProf & P = *parts_;
    auto rec = [&](int k) {
        if (P.n == P.ev.size()) { hipEvent_t e; G9_CK(hipEventCreate(&e)); P.ev.push_back(e); P.kind.push_back(0); }
        P.kind[P.n] = k; G9_CK(hipEventRecord(P.ev[P.n++], st_));
    };
    if (kind < 0) { P.n = 0; P.nt = -kind; rec(PNIL); rec(PNIL); return; }   // a pass of -kind columns starts
    if (!P.n) return;
    rec(kind);
    if (!end) return;
    G9_CK(hipStreamSynchronize(st_));
    auto & s = P.by[P.nt]; ++s.passes;
    for (size_t i = 1; i < P.n; ++i) { float ms = 0; G9_CK(hipEventElapsedTime(&ms, P.ev[i - 1], P.ev[i])); s.us[P.kind[i]] += ms * 1e3; ++s.cnt[P.kind[i]]; }
    P.n = 0;
}

// the heads' outputs are cut by heads, kd / 2 (GDN: in each of the kd-wide chunks) or half the attention heads at a time;
// the output matrices are whole, so their inputs are joined first
void Qwen35::out_gdn(int il, int nt) {
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    const void * y = q8b_.p;
    if (rs_) {
        if (rs_out(il, nt, true)) return;
        const int KD = c_.key_dim(), w = KD / 32 * 9;
        part(PGDN);
        if (rs_fold_gdn(*comm_, ts_rank_, Wo, y, w, nt * (c_.ssm_inner / KD), rsj_.p, t_.as<float>(), nt, st_)) return;   // G9_RS_FOLD
        comm_->join(ts_rank_, y, w, rsj_.p, 2 * w, w, nt * (c_.ssm_inner / KD), st_);
        part(PJOIN);
        y = rsj_.p;
    }
    mv_q8(Wo, 0, y, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, nt, st_);
}

void Qwen35::out_gdn_f(int il, int nt) {
    if (!rs_) { mv(L(il, "ssm_out.weight"), gn_.as<float>(), c_.ssm_inner, t_.as<float>(), nt); return; }
    const int KD = c_.key_dim();
    if (rs_out_i8(L(il, "ssm_out.weight"), gn_.as<float>(), KD, nt)) return;
    comm_->join(ts_rank_, gn_.p, KD, rsj_.p, 2 * KD, KD, nt * (c_.ssm_inner / KD), st_);
    q8_src_ = nullptr;
    mv(L(il, "ssm_out.weight"), rsj_.as<float>(), 2 * (int64_t) c_.ssm_inner, t_.as<float>(), nt);
    q8_src_ = nullptr;
}

// a prompt chunk: each card quantises its half of the inputs, and the int8 halves are exchanged (0.28 of the floats)
bool Qwen35::rs_out_i8(const std::string & name, const float * x, int kd, int nt, float * out) {
    static const bool on = !getenv("G9_RS_I8") || atoi(getenv("G9_RS_I8")) != 0;
    const DevMat & W = M(name);
    if (!on || nt <= mv_cols_ || !gemm_ || kd % 64 || !Gemm::int8_path(W)) return false;
    gemm_->xj_kd = kd;
    gemm_->xjoin = [this](const void * s, void * d, int w, int n) { part(POTHER); comm_->join(ts_rank_, s, w, d, 2 * w, w, n, st_); part(PJOIN); };
    gemm_->run(W, x, W.L.K / 2, out ? out : t_.as<float>(), W.L.N, nt);
    gemm_->xjoin = nullptr;
    return true;
}

void Qwen35::out_attn(int il, int nt) {
    const int K = c_.n_head * c_.head_dim;
    if (!rs_) { mv(L(il, "attn_output.weight"), ao_.as<float>(), K, t_.as<float>(), nt); return; }
    if (rs_out(il, nt, false)) return;
    if (rs_out_i8(L(il, "attn_output.weight"), ao_.as<float>(), K, nt)) return;
    part(PATT);
    if (rs_fold_attn(*comm_, ts_rank_, M(L(il, "attn_output.weight")), ao_.as<float>(), K, q8_.p, t_.as<float>(), nt, st_)) { q8_src_ = nullptr; return; }   // G9_RS_FOLD
    comm_->join(ts_rank_, ao_.p, K, rsj_.p, 2 * K, K, nt, st_);
    part(PJOIN);
    q8_src_ = nullptr;
    mv(L(il, "attn_output.weight"), rsj_.as<float>(), 2 * (int64_t) K, t_.as<float>(), nt);
    q8_src_ = nullptr;
}

#include "../qwen4-35b-a3b/rs_gdn.inc"   // G9_RS_GDN: column-split GDN head + fused row-split exchange

void Qwen35::layer_gdn(int il) {
    static const bool plain_dense = q4_opt("G9_Q4_PLAIN_DENSE");
    if (plain_dense && o_.plain_q4_opt && q4_plain_step_ && c_.qwen4 && rs_gdn(il, nullptr)) return;
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    float * zp = q4_qkvz(il);   // qwen4: one launch for both views
    if (!zp) {
        mv(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkv_.as<float>());
        mv(L(il, "attn_gate.weight"), xn_.as<float>(), E, z_.as<float>());
        zp = z_.as<float>();
    }
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8) {
        if (rs_gdn(il, zp)) return;   // rs_gdn.inc (G9_RS_GDN=0: off)
        const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
        float * cs = saved(conv_)[il].as<float>();
        const int p = n_past_ & 1;
        static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;   // 0: state loaded in step 4 (A/B)
        auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                          : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), cs + p * half, cs + (p ^ 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), saved(ssm_)[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV));
        out_gdn(il, 1);
        return;
    }
    const int kb = mv_split(L(il, "ssm_beta.weight"), xn_.as<float>(), E, beta_.as<float>());     // tiny N: split K over blocks
    const int ka = mv_split(L(il, "ssm_alpha.weight"), xn_.as<float>(), E, alpha_.as<float>());
    const int C = c.conv_dim();
    k_conv_step<<<(C + 255) / 256, 256, 0, st_>>>(qkv_.as<float>(), saved(conv_)[il].as<float>(), Vv(L(il, "ssm_conv1d.weight")), co_.as<float>(), C, c.ssm_conv);
    k_l2norm<<<2 * Hk, SV, 0, st_>>>(co_.as<float>(), SV, c.eps);   // q heads then k heads, contiguous
    k_gdn_gates<<<1, 64 * ((H + 63) / 64), 0, st_>>>(alpha_.as<float>(), beta_.as<float>(), Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")),
                                                    g_.as<float>(), b_.as<float>(), H, ka, kb);
    if (SV != 128) throw std::runtime_error("qwen35: gdn kernel built for state 128");
    const float* cq = co_.as<float>();
    k_gdn_step<128><<<dim3(H, 128 / 16), 256, 0, st_>>>(saved(ssm_)[il].as<float>(), cq, cq + c.key_dim(), cq + 2 * c.key_dim(), g_.as<float>(), b_.as<float>(),
                                        go_.as<float>(), Hk, 1.0f / sqrtf((float) SV));
    k_gated_norm<<<H, c.head_v_dim(), 0, st_>>>(go_.as<float>(), Vv(L(il, "ssm_norm.weight")), z_.as<float>(), gn_.as<float>(), c.head_v_dim(), c.eps);
    out_gdn_f(il, 1);
}

// G9_ATTN2: k_attn_split2 for gqa-6 attention (default 2; 0: the old k_attn_split / splitq kernels, an escape hatch)
static bool attn2_on() {
    static const bool on = !getenv("G9_ATTN2") || atoi(getenv("G9_ATTN2")) != 0;
    return on;
}

void Qwen35::layer_attn(int il, const int pos4[4], int nt, int pbase) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim;

    extern thread_local int lab_wide,lab_count;
    extern bool lab_grid8(const DevMat &, const DevMat &, const DevMat &, const DevMat &,
         const float *, const void *, float *,float *,float *,float *,int,hipStream_t);
    const bool lab=lab_wide!=0;
    if(lab&&(lab_wide!=nt || (nt!=6&&nt!=8) || !idx_on_ || !qsa_on_ || img_pos_ || mtp_fill_ ||
       pbase<0 || pbase+nt>o_.n_ctx))throw std::runtime_error("wide eligibility");
    const bool r8 = c.qwen4 && q4_r8_on() && nt >= 1 && (nt <= 5 || lab) && nt <= mv_cols_ && !attn_old_ &&
        !o_.reader && (!split_ || fast_split()) && !comm_ && !rs_ && !g_q4_slots && !kvh_ && E == Q4_E && hd == 256 &&
        c.n_head == 16 && c.n_head_kv == 2 && (!idx_on_ || (c.idx_dim == 128 && c.idx_pool == 4)) &&
        M(L(il, "attn_output.weight")).quant();
    if (r8) {
        static const int logged = fprintf(stderr, "qwen4: G9_R8_FUSE=1 active (attention, 1..5 columns)\n");
        (void) logged;
    }
    // Only the deferred R8 index path has no intermediate cache consumer.
    // A false return enqueued nothing, so all original launches still run.
    static const bool qgrid = q4_opt("G9_R23_QGRID");
    if (!(qgrid && r8 && idx_on_ && (nt <= 6 || lab) && q8_src_ == xn_.as<float>() &&
          ((lab && nt==8)?grid8_line:grid60)(M(L(il, "attn_q.weight")), M(L(il, "attn_k.weight")), M(L(il, "attn_v.weight")),
                    M(L(il, "indexer.k_proj.weight")), xn_.as<float>(), q8_.p, qg_.as<float>(),
                    kk_.as<float>(), vv_.as<float>(), kidx_.as<float>(), nt, st_))) {
        if(lab)throw std::runtime_error("wide grid layout");
        if (c.qwen4 && idx_on_) qsa_index(il, nt, pbase, r8);
        if ((r8 && nt == 1 && q8_src_ == xn_.as<float>() &&
             q4_r8_kv(M(L(il, "attn_k.weight")), M(L(il, "attn_v.weight")), q8_.p, kk_.as<float>(), vv_.as<float>(), st_)) ||
            (q4_r17_kv() && c.qwen4 && nt >= 2 && nt <= 8 && nt <= mv_cols_ && !o_.reader && (!split_ || fast_split()) && !comm_ && !rs_ &&
             !g_q4_slots && !kvh_ && !attn_old_ && E == Q4_E && hd == 256 && c.n_head_kv == 2 && q8_src_ == xn_.as<float>() &&
             q4_r17_kv_cols(M(L(il, "attn_k.weight")), M(L(il, "attn_v.weight")), q8_.p, kk_.as<float>(), vv_.as<float>(), nt, st_)))
            mv(L(il, "attn_q.weight"), xn_.as<float>(), E, qg_.as<float>(), nt);
        else
            mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
                xn_.as<float>(), E, nt);
    }
    if (pbase + nt > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    if (c.qwen4 && !r8 && q4_attn(il, pos4, nt, pbase, false)) return;   // QSA past the dense-exact range (qwen4_qsa.inc)
    uint8_t * kc = (uint8_t *) kv_k_[il].p + (size_t) pbase * c.n_head_kv * kv_rb_;
    uint8_t * vc = (uint8_t *) kv_v_[il].p + (size_t) pbase * c.n_head_kv * kv_rb_;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    if(lab)++lab_count;
    if (r8 && idx_on_) {
        const Q4R8Index ix{kidx_.as<float>(), ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
                           ip_[il].as<__half>(), q4_pool_pos_.as<int>(), pbase, pos_off_};
        const bool text = !img_pos_ && !ix.pool_pos && pos4[0] == pos4[1] && pos4[0] == pos4[2] && pos4[0] == pos4[3];
        auto * prep = r19_ic() && text && !kvq8_ && rp.n_dims <= 128 ? k_q4_r19_prep : k_q4_r8_prep;
        const size_t sm = r19_lds(nt == 2 ? 24 : nt == 5 ? 16 : 0, hd, 0, (hd + 8) * 4);
        prep<<<dim3(c.n_head + c.n_head_kv + 1, nt), hd, sm, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), kc, vc,
            c.n_head, c.n_head_kv, hd, c.eps, rp, pos4[0], pos4[1], pos4[2], pos4[3], kvq8_ ? 1 : 0, img_pos_, ix);
        if (mtp_fill_) return;   // the K / V and index rows are written
        if (q4_attn(il, pos4, nt, pbase, true)) return;   // selected attention sees the new pools and KV rows
    } else {
        k_attn_prep<<<dim3(c.n_head + c.n_head_kv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), kc, vc,
            c.n_head, c.n_head_kv, hd, c.eps, rp, pos4[0], pos4[1], pos4[2], pos4[3], kvq8_ ? 1 : 0, img_pos_);
    }
    if (mtp_fill_) return;
    auto chf = [](int n) { return 32 * (((n + 31) / 32 + attn_nch() - 1) / attn_nch()); };   // decode()'s chunk size for n keys
    const bool a2 = attn2_on() && c.n_head / c.n_head_kv == 6;   // k_attn_split2 (decode, multi-query, prefill groups)
    const uint8_t * Kp = (const uint8_t *) kv_k_[il].p, * Vp = (const uint8_t *) kv_v_[il].p;
    static const bool pertok = getenv("G9_ATTN_PERTOK") != nullptr;
    constexpr int AQN = 5;   // query tokens a launch of the kernels below (their local memory: 8 do not fit)
    static const bool aq8 = getenv("G9_ATTNQ_Q8") != nullptr;   // q8_0 multi-query: compute-bound, +3 % at 32K, -4 % at 258K: opt-in
    if (nt > 1 && nt <= AQN && !attn_old_ && !pertok && (!kvq8_ || aq8) && c.n_head / c.n_head_kv == 6 && chf(pbase + 1) == chf(pbase + nt)) {
        const int n0 = pbase + 1, CH = chf(pbase + nt), nch = (pbase + nt + CH - 1) / CH;
        const dim3 gr(c.n_head_kv, nch);
#define G9_AQ(NQ) if (a2) { if (kvq8_) k_attn_split2<6, true, 1, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                          else k_attn_split2<6, false, 1, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); } \
                  else if (kvq8_) k_attn_splitq_q8<6, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                  else k_attn_splitq<6, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head)
        switch (nt) { case 2: G9_AQ(2); break; case 3: G9_AQ(3); break; case 4: G9_AQ(4); break; default: G9_AQ(5); break; }
#undef G9_AQ
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), nch, nt * c.n_head);
        out_attn(il, nt);
        return;
    }
    static const bool apf_old = getenv("G9_ATTN_PF_OLD") != nullptr;
    if (nt > NMAX && gemm_ && !kvq8_ && !attn_old_ && !apf_old) {   // prefill chunk: attention as GEMMs over the f16 cache
        gemm_->attn(q_.as<float>(), kv_k_[il].p, kv_v_[il].p, gate_.as<float>(), ao_.as<float>(), nt, pbase, c.n_head, c.n_head_kv, hd,
                    c.attn_scale);
        out_attn(il, nt);
        return;
    }
    const bool wide = nt > AQN && nt <= NMAX && !pertok && (!kvq8_ || aq8) && chf(pbase + 1) == chf(pbase + nt);   // a check of 6 to 8 tokens: two groups
    if ((nt > NMAX || wide) && !attn_old_ && c.n_head / c.n_head_kv == 6) {   // prefill chunk: groups of AQN query tokens
        for (int g0 = 0, st = wide ? (nt + 1) / 2 : AQN; g0 < nt; g0 += st) {
            const int nq = std::min(st, nt - g0), nk = pbase + g0 + nq;
            const int n0 = pbase + g0 + 1, CH = chf(nk), nch = (nk + CH - 1) / CH;
            const dim3 gr(c.n_head_kv, nch);
            const float * qp = q_.as<float>() + (size_t) g0 * c.n_head * hd;
#define G9_AP(NQ) if (a2) { if (kvq8_) k_attn_split2<6, true, 1, NQ><<<gr, 256, 0, st_>>>(qp, Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                          else k_attn_split2<6, false, 1, NQ><<<gr, 256, 0, st_>>>(qp, Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); } \
                  else if (kvq8_) k_attn_splitq_q8<6, NQ><<<gr, 256, 0, st_>>>(qp, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                  else k_attn_splitq<6, NQ><<<gr, 256, 0, st_>>>(qp, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head)
            switch (nq) { case 1: G9_AP(1); break; case 2: G9_AP(2); break; case 3: G9_AP(3); break; case 4: G9_AP(4); break; default: G9_AP(5); break; }
#undef G9_AP
            const size_t qo = (size_t) g0 * c.n_head * hd;
            attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nq * c.n_head);
        }
        out_attn(il, nt);
        return;
    }
    if (c.qwen4 && q4_attn_cols(il, nt, pbase, r8)) { out_attn(il, nt); return; }
    for (int tk = 0; tk < nt; ++tk) {   // token tk sees keys 0 .. pbase + tk (its own launch: decode()'s chunking)
    const int n_kv = pbase + tk + 1;
    const size_t qo = (size_t) tk * c.n_head * hd;
    if (attn_old_) {
        k_attn_decode<<<c.n_head, hd, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), gate_.as<float>() + qo,
            ao_.as<float>() + qo, scores_.as<float>(), n_kv, c.n_head_kv, hd, c.n_head / c.n_head_kv, c.attn_scale, o_.n_ctx);
    } else {   // chunks of a multiple of 32 keys, at most 256 of them
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(c.n_head_kv, nch);
        // k_attn_split<8>: qs[8][256], sc[8][32], cr[8], ml[8][2].
        const int cap = c.n_head_kv == 2 && c.n_head == 16 ? (nch == 8 ? 8 : nch == 3 ? 4 : 0) : 0;
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                 else k_attn_split<G><<<gr, 256, r19_lds(cap, 256, 9312), st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head)
        if (a2) {
            if (kvq8_) k_attn_split2<6, true, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head);
            else k_attn_split2<6, false, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head);
        } else
        switch (c.n_head / c.n_head_kv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        if (r8 && nt == 1) {
            q4_r8_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, c.n_head, Q4R8Chunks{{nch}});
            q8_src_ = ao_.as<float>();
        } else attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, c.n_head);
    }
    }
    out_attn(il, nt);
}

void Qwen35::layer_ffn(int il, int nt) {
    if (c_.moe) { layer_moe(il, nt); return; }
    ffn_dense(il, nt, "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", t_.as<float>());
}

// Forward verification: keep activations in registers through the
// SwiGLU and Q8 conversion. Each group of four lanes owns one Q8 block.
template<bool Glu>
__global__ void k_ffn_pack8(const float4 *g, const float4 *u, block_q8_1 *dst, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const float4 ga = g[2*i], gb = g[2*i+1], ua = u[2*i], ub = u[2*i+1];
    float v[8] = {ga.x,ga.y,ga.z,ga.w,gb.x,gb.y,gb.z,gb.w};
    const float a[8] = {ua.x,ua.y,ua.z,ua.w,ub.x,ub.y,ub.z,ub.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = v[j];
        if constexpr (Glu) v[j] = a[j] * (x / (1.0f + __expf(-x)));
        else v[j] = (x / (1.0f + expf(-x))) * a[j];
    }
    q8_1_store8(v, dst, i);
}

void Qwen35::ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out) {
    if (rs_ && !c_.moe) { ffn_dense_rs(il, nt, gate, up, down, out); return; }
    const int E = c_.n_embd;
    const std::string gn = L(il, gate), un = L(il, up), dn = L(il, down);
    const DevMat & Wg = M(gn), & Wu = M(un);
    const int F = (int) Wu.L.N;
    if (!lora_.empty() && (lora_.count(gn) || lora_.count(un) || lora_.count(dn))) {   // a LoRA beside them: the plain steps, one formula for any nt
        LowRankMul m;
        if (nt <= mv_cols_ && nt <= NMAX && F % 32 == 0 && M(dn).quant() && Wg.L.N == F && lora_mul({{gn, fg_.as<float>()}, {un, fu_.as<float>()}}, E, m) && m.n == 2) {
            mv0(gn, xn_.as<float>(), E, fg_.as<float>(), nt);
            mv0(un, xn_.as<float>(), E, fu_.as<float>(), nt);
            low_rank_glu(m, xn_.as<float>(), lora_ax_[far_].as<float>(), fh_.as<float>(), q8_.p, nt, st_);
            q8_src_ = fh_.as<float>();
            mv(dn, fh_.as<float>(), F, out, nt);
            return;
        }
        mvm({{gn, fg_.as<float>()}, {un, fu_.as<float>()}}, xn_.as<float>(), E, nt);
        k_silu_mul<<<(nt * F + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), nt * F);
        mv(dn, fh_.as<float>(), F, out, nt);
        return;
    }
    if (nt == 1 && q8_src_ == xn_.as<float>() && mv_q8_glu(Wu, Wg, q8_.p, fh_.as<float>(), st_)) {   // gate + up + SWIGLU in one kernel
        mv(dn, fh_.as<float>(), F, out);
        return;
    }
    mvm({{gn, fg_.as<float>()}, {un, fu_.as<float>()}}, xn_.as<float>(), E, nt);
    const int n = nt * F;
    static const int pack = getenv("G9_DENSE_PACK") ? atoi(getenv("G9_DENSE_PACK")) : 1;   // 2: one token too
    if (pack && !c_.moe && nt > (pack == 2 ? 0 : 1) && nt <= mv_cols_ && F % 32 == 0) {
        const DevMat & Wd = M(dn);
        if (Wd.quant() && Wd.L.K == F) {
            const float4 *g = fg_.as<float4>(), *u = fu_.as<float4>();
            const int groups = n / 8, blocks = (groups + 127) / 128;
            if (nt > 1 && mv_q8_glu_ok(Wu, Wg))   // one token: k_silu_mul's formula, as below
                k_ffn_pack8<true><<<blocks,128,0,st_>>>(g,u,(block_q8_1 *)q8_.p,groups);
            else k_ffn_pack8<false><<<blocks,128,0,st_>>>(g,u,(block_q8_1 *)q8_.p,groups);
            q8_src_ = nullptr;
            mv_q8(Wd, 0, q8_.p, F / QK8, out, Wd.L.N, nt, st_);
            return;
        }
    }
    if (nt > 1 && mv_q8_glu_ok(Wu, Wg))   // decode() fuses this pair: its epilogue formula
        k_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), n);
    else k_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), n);
    mv(dn, fh_.as<float>(), F, out, nt);
}

// qwen35moe FFN (llama.cpp src/models/qwen35moe.cpp build_layer_ffn) on xn_ (and its q8_1 in q8_), nt rows, into t_:
//   router: softmax(ffn_gate_inp . x), top K, weights renormalised (k_moe_route, fp32 throughout)
//   experts: down_e(silu(gate_e . x) * up_e . x) for the K chosen e; shared expert: the same with *_shexp, scaled by
//   sigmoid(ffn_gate_inp_shexp . x); t_ = the weighted expert sum + the scaled shared expert
// nt <= mv_cols_ (decode, forward_n, decode_batch, short MTP runs): the (token, slot) pairs as nt K rows, ids read on
// the device (mv_q8_ids, no host sync). A prefill chunk: the ids to the host, rows grouped by expert (Inkling::moe).
void Qwen35::layer_moe(int il, int nt, bool w2_verify) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, NE = c.n_expert, nz = nt * K;
    const bool rs = rs_ && (il < c.n_layer || rs_mtp_moe(il));   // row split: this card's half of the routed experts' rows (rs_mtp.inc: the MTP block's too)
    if (rs && nt <= mv_cols_) {
        if (!q4_moe_rs(il, nt)) throw std::runtime_error("row split: these expert types are not supported");
        return;
    }
    if (c.qwen4 && q4_moe(il, nt, w2_verify)) return;
    const int Fr = rs ? F / 2 : F, Er = rs ? E / 2 : E;   // rows of gate / up and of down held here
    // row split: SwiGLU writes this card's half rows to myq_ (free by then), both halves meet in mhq_
    block_q8_1 * hql = (block_q8_1 *) (rs ? myq_.p : mhq_.p);
    auto hjoin = [&](int n) { if (rs) { part(PFFN); comm_->join(ts_rank_, myq_.p, Fr / 32 * 9, mhq_.p, F / 32 * 9, Fr / 32 * 9, n, st_); part(PJOIN); } };
    const auto * packed_router = q4_packed_router(il);
    const void * Wr32 = packed_router ? static_cast<const void *>(packed_router) :
                       c.qwen4 ? Vv(L(il, "ffn_gate_inp.weight")) : nullptr;
    const DevMat * Wrp = Wr32 ? nullptr : &M(L(il, "ffn_gate_inp.weight"));
    if (Wrp && Wrp->quant()) throw std::runtime_error("qwen35: a quantized router (ffn_gate_inp) is not supported");
    // gate / up: separate (Wg, Wu) or merged (Wg = ffn_gate_up_exps, 2 F rows an expert, gate first; Wu unused): one
    // launch writes both, g / u rows 2 F apart in mg_
    const bool mrg = c.gate_up_merged;
    const DevMat & Wg = M(L(il, mrg ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Wu = mrg ? Wg : M(L(il, "ffn_up_exps.weight"));
    const bool packed = Wg.L.r11 || Wu.L.r11 || Wd.L.r11;
    if (packed && (nt <= mv_cols_ || !Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11))
        throw std::runtime_error("qwen4: R11 weights reached an incompatible MoE path");
    if (!Wg.quant() || !Wu.quant() || !Wd.quant()) throw std::runtime_error("qwen35: float expert matrices are not supported");
    const int64_t GS = mrg ? 2 * (int64_t) F : F;   // floats between rows of mg_ (and mu_)
    float * gp = mg_.as<float>(), * up = mrg ? gp + F : mu_.as<float>();
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    // 1. router logits in fp32 (the file's fp32 / bf16 weights; an fp16 GEMM could reorder near ties), softmax top K
    static const bool rgemm = !getenv("G9_ROUTER_GEMM") || atoi(getenv("G9_ROUTER_GEMM")) != 0;   // prefill: tiled GEMM router (0: the matvec, A/B)
    if (Wr32 && rgemm && nt > mv_cols_ && E % 32 == 0)
    {   // G9_ROUTER_T=64: 64 x 64 tiles; default 32 x 32 (same sums, 4x the blocks: 256 experts x 512 tokens was 32 blocks)
        static const int rt = getenv("G9_ROUTER_T") ? atoi(getenv("G9_ROUTER_T")) : 32;   // G9_ROUTER_PF=0: no tile prefetch
        static const bool rpf = !getenv("G9_ROUTER_PF") || atoi(getenv("G9_ROUTER_PF")) != 0;
        const dim3 g64((NE + 63) / 64, (nt + 63) / 64), g32((NE + 31) / 32, (nt + 31) / 32);
        float * lg = mlog_.as<float>();
        auto gemm_router = rt == 64
            ? (rpf ? (packed_router ? k_router_gemm<64, 64, true, true> : k_router_gemm<64, 64, true>)
                   : (packed_router ? k_router_gemm<64, 64, false, true> : k_router_gemm<64, 64, false>))
            : (rpf ? (packed_router ? k_router_gemm<32, 32, true, true> : k_router_gemm<32, 32, true>)
                   : (packed_router ? k_router_gemm<32, 32, false, true> : k_router_gemm<32, 32, false>));
        if (!packed_router && moe_glue() && NE % 4 == 0 && !(((uintptr_t) Wr32 | (uintptr_t) x | (uintptr_t) lg) & 15))
            k_router_gemm_s7<<<g64, 256, 0, st_>>>((const float *) Wr32, x, E, NE, nt, lg);
        else gemm_router<<<rt == 64 ? g64 : g32, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg);
    } else if (Wr32) {
        auto route = packed_router ? k_router_f32<true> : k_router_f32<false>;
        route<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Wr32, x, E, NE, mlog_.as<float>());
    }
    else mv_f32(*Wrp, 0, x, E, mlog_.as<float>(), NE, nt, st_);
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * K), * sg = wts + (size_t) mnb_ * K;
    if (c.qwen4 && moe_glue() && NE <= 256 && K <= 64)
        k_moe_route_s7<<<(nt + 3) / 4, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg, nt);
    else if (c.qwen4) k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    else k_moe_route<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    const int nwe = (int) (q8_bytes(E) / 4);
    const int * srow = nullptr;
    auto nogk = [&](const DevMat & W) {
        return std::runtime_error(std::string("qwen35: no grouped matvec for the ") + ggml_type_name(W.L.type) + (W.L.row ? " ROW" : "") + " experts");
    };
    if (nt <= mv_cols_) {
        // 2a. row z = t K + k: x's q8_1 row of token t (one token: q8_ itself), expert ids[z]
        const void * y = q8_.p;
        int64_t yz = 0;
        if (nt > 1) { k_moe_rows<<<nz, 256, 0, st_>>>((const uint32_t *) q8_.p, nullptr, K, nwe, (uint32_t *) myq_.p); y = myq_.p; yz = E / QK8; }
        static const bool static_pair = [] {
            const char * flag = getenv("G9_Q6_STATIC_PAIR"), * tune = getenv("G9_TUNE");
            return flag && std::string(flag) == "1" && tune && !*tune;
        }();
        const bool launched = static_pair && c.qwen4 && !mrg && !packed && !rs_ && !split_ && !ts_ && !comm_ &&
            !o_.share && !o_.reader && o_.n_slots == 1 && o_.dflash_path.empty() && il >= 32 && il < 40 && il < c.n_layer &&
            E == 2048 && F == 512 && NE == 256 && K == 8 && nt >= 1 && nt <= 8 &&
            mv_q6_static_pair(Wg, Wu, ids, nz, y, yz, gp, up, GS, st_);
        if (mrg || (!launched && !mv_q8_ids2(Wg, Wu, ids, nz, y, yz, gp, up, GS, st_))) {   // gate + up: one launch when they match
            if (!mv_q8_ids(Wg, ids, nz, y, yz, gp, GS, st_)) throw nogk(Wg);
            if (!mrg && !mv_q8_ids(Wu, ids, nz, y, yz, up, GS, st_)) throw nogk(Wu);
        }
        k_swiglu_q8<<<dim3((F + 255) / 256, nz), 256, 0, st_>>>(gp, up, F, GS, (block_q8_1 *) mhq_.p);
        if (!mv_q8_ids(Wd, ids, nz, mhq_.p, F / QK8, mdn_.as<float>(), E, st_)) throw nogk(Wd);
        // debug: each slot against one mv_q8 of its expert, same inputs; the first one-token step of each layer (a prompt
        // runs through prefill / forward_n, so n_past_ is never 0 here in practice)
        if (moe_check_ && nt == 1 && moe_checked_.insert(il).second) {
            std::vector<int> hid(K);
            G9_CK(hipMemcpyAsync(hid.data(), ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            auto chk = [&](const DevMat & W, const char * name, const void * y0, int64_t ys, const float * got, int64_t os) {
                const int64_t N = W.L.N;
                DevBuf ref((size_t) N * 4);
                std::vector<float> a((size_t) N), b((size_t) N);
                for (int z = 0; z < K; ++z) {
                    mv_q8(W, hid[z], (const block_q8_1 *) y0 + z * ys, W.L.K / QK8, ref.as<float>(), N, 1, st_);
                    G9_CK(hipMemcpyAsync(b.data(), ref.p, (size_t) N * 4, hipMemcpyDeviceToHost, st_));
                    G9_CK(hipMemcpyAsync(a.data(), got + (size_t) z * os, (size_t) N * 4, hipMemcpyDeviceToHost, st_));
                    G9_CK(hipStreamSynchronize(st_));
                    float md = 0, mr = 0;
                    for (int64_t i = 0; i < N; ++i) { md = fmaxf(md, fabsf(a[i] - b[i])); mr = fmaxf(mr, fabsf(b[i])); }
                    fprintf(stderr, "moe check blk %d %s slot %d expert %d (%s): max diff %g (max %g)\n", il, name, z, hid[z], ggml_type_name(W.L.type), md, mr);
                }
            };
            chk(Wg, mrg ? "gate_up" : "gate", q8_.p, 0, gp, GS);
            if (!mrg) chk(Wu, "up", q8_.p, 0, up, GS);
            chk(Wd, "down", mhq_.p, F / QK8, mdn_.as<float>(), E);
        }
    } else {
        // 2b. prefill chunk: rows grouped by expert and padded per reader (pad rows: token 0, outputs unused), one
        // launch a matrix over (expert, row tile) items; MMQ items (NVFP4 / Q8_0 experts) as Inkling; per-expert mv_q8
        // launches when a type has no item kernel (or G9_MOE_LOOP=1)
        const DevMat * Wm[3] = {&Wg, &Wu, &Wd};
        static const bool loop = getenv("G9_MOE_LOOP") != nullptr;
        static const bool mmq = !getenv("G9_MOE_MMQ") || atoi(getenv("G9_MOE_MMQ")) != 0;
        int step[3];
        bool items = !loop, mm[3];
        for (int j = 0; j < 3; ++j) {
            const int nc = mmq ? mv_mmq_cols(*Wm[j]) : 0;
            mm[j] = nc > 0;
            step[j] = nc > 0 ? nc : mv_q8_items_nt(*Wm[j]);
            items = items && step[j] > 0;
        }
        // A live tune change must never send packed bytes to a v4-only reader.
        if (packed && (!items || !mm[0] || !mm[1] || !mm[2] ||
                       !q4_r11_mmq_ok(Wg.L) || !q4_r11_mmq_ok(Wu.L) || !q4_r11_mmq_ok(Wd.L)))
            throw std::runtime_error("qwen4: R11 prefill requires standard MMQ items");
        // G9_MOE_DEV (default: on with the layer split, off on one card): with MMQ for every expert matrix the rows and items
        // are built on the device (k_moe_group) and the kernels launched for the most rows / items a chunk can have: no ids
        // readback and stream sync a layer, so the host keeps queueing (a layer split's two cards run different chunks at once)
        static const int mdev_env = getenv("G9_MOE_DEV") ? (atoi(getenv("G9_MOE_DEV")) != 0) : -1;
        const bool mdev = !rs && (mdev_env >= 0 ? mdev_env != 0 : split_ != 0);   // row split: both cards need the same row order, k_moe_group's is its own
        if (mdev && items && mm[0] && (mrg || mm[1]) && mm[2] && NE <= 512) {
            const int ne = std::min(NE, nz), nrmax = std::min(mrows_max_, nz + 7 * ne);
            int * d = mrow_.as<int>();
            int * rtok = d, * srw = d + mrows_max_, * it0 = srw + nz, * cn = d + 7 * (size_t) mrows_max_ + (size_t) mnb_ * K;
            // A compact item must never reach an eight-row reader. Resolve the whole layer first.
            R23Tail4Reader readers[3];
            const bool tail4 = packed && !mrg && r23_tail4_plan(Wm, step, E, F, NE, readers);
            MoeItems mi{};
            mi.pad_mask = tail4 ? 3 : 7;
            const int row_limit = tail4 ? std::min(nrmax, nz + 3 * ne) : nrmax;
            // Keep the old imax bound. Padding to 4 or 8 gives the same ceil(count / 16).
            for (int j = 0; j < 3; ++j) {
                mi.it[j] = it0 + (size_t) j * 2 * mrows_max_;
                mi.m[j] = (j == 1 && mrg) ? 0 : step[j];
                mi.imax[j] = mi.m[j] ? std::min(nrmax / 8, (nrmax + step[j] - 1) / step[j] + ne) : 0;
            }
            if (moe_glue() && NE <= 512) k_moe_group_s7<<<1, 1024, 0, st_>>>(ids, nz, K, NE, mi, rtok, srw, cn);
            else k_moe_group<<<1, 1024, 0, st_>>>(ids, nz, K, NE, mi, rtok, srw, cn);
            k_moe_rows<<<row_limit, 256, 0, st_>>>((const uint32_t *) q8_.p, rtok, K, nwe, (uint32_t *) myq_.p, cn);
            auto run = [&](int j, const void * y, int64_t ys, float * out, int64_t os) {
                if (tail4) readers[j](Wm[j]->d, mi.it[j], mi.imax[j], y, out, st_);
                else mv_mmq_items(*Wm[j], mi.it[j], mi.imax[j], y, ys, out, os, st_);
            };
            run(0, myq_.p, E / QK8, gp, GS);
            if (!mrg) run(1, myq_.p, E / QK8, up, GS);
            k_swiglu_q8<<<dim3((Fr + 255) / 256, row_limit), 256, 0, st_>>>(gp, up, Fr, GS, hql, cn);
            hjoin(row_limit);
            run(2, mhq_.p, F / QK8, mdn_.as<float>(), Er);
            srow = srw;
        } else {
        mids_h_.resize(nz);
        G9_CK(hipMemcpyAsync(mids_h_.data(), ids, (size_t) nz * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        const int PAD = items ? 8 : 1;
        std::vector<int> cnt(NE, 0), off(NE + 1, 0);
        for (int i = 0; i < nz; ++i) {
            if (mids_h_[i] < 0 || mids_h_[i] >= NE) throw std::runtime_error("qwen35: moe: expert id out of range");
            ++cnt[mids_h_[i]];
        }
        for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + (cnt[e] + PAD - 1) / PAD * PAD;
        const int nr = off[NE];
        if (nr > mrows_max_) throw std::runtime_error("qwen35: moe rows");
        // host layout: [row -> token (mrows_max_)][slot -> row (nz)][gate, up, down items (2 mrows_max_ ints each)]
        mrow_h_.assign((size_t) mrows_max_ + nz + 6 * (size_t) mrows_max_, 0);
        int * h_tok = mrow_h_.data(), * h_srow = h_tok + mrows_max_, * h_it = h_srow + nz;
        std::vector<int> fill(off.begin(), off.end() - 1);
        for (int i = 0; i < nz; ++i) { const int r = fill[mids_h_[i]]++; h_tok[r] = i / K; h_srow[i] = r; }
        int n_it[3] = {0, 0, 0};
        if (items)
            for (int j = 0; j < 3; ++j) {
                int * hl = h_it + (size_t) j * 2 * mrows_max_;
                for (int e = 0; e < NE; ++e)
                    for (int r = off[e]; r < off[e + 1]; r += step[j]) {   // MMQ items carry their row count (e | rows << 16)
                        hl[2 * n_it[j]] = mm[j] ? e | std::min(step[j], off[e + 1] - r) << 16 : e;
                        hl[2 * n_it[j] + 1] = r;
                        ++n_it[j];
                    }
            }
        int * d = mrow_.as<int>();
        G9_CK(hipMemcpyAsync(d, mrow_h_.data(), mrow_h_.size() * 4, hipMemcpyHostToDevice, st_));
        const int * rtok = d, * srw = d + mrows_max_, * dit = srw + nz;
        k_moe_rows<<<nr, 256, 0, st_>>>((const uint32_t *) q8_.p, rtok, K, nwe, (uint32_t *) myq_.p);
        auto run = [&](int j, const void * y, int64_t ys, float * out, int64_t os) {
            const DevMat & W = *Wm[j];
            const int * it = dit + (size_t) j * 2 * mrows_max_;
            if (items && mm[j]) mv_mmq_items(W, it, n_it[j], y, ys, out, os, st_);
            else if (items) mv_q8_items(W, it, n_it[j], y, ys, out, os, st_);
            else
                for (int e = 0; e < NE; ++e)
                    if (cnt[e]) mv_q8(W, e, (const char *) y + (size_t) off[e] * ys * Q8_BYTES, ys, out + (size_t) off[e] * os, os, cnt[e], st_);
        };
        run(0, myq_.p, E / QK8, gp, GS);
        if (!mrg) run(1, myq_.p, E / QK8, up, GS);
        k_swiglu_q8<<<dim3((Fr + 255) / 256, nr), 256, 0, st_>>>(gp, up, Fr, GS, hql);
        hjoin(nr);
        run(2, mhq_.p, F / QK8, mdn_.as<float>(), Er);
        srow = srw;
        }
    }
    // 3. the shared expert (q8_ still holds x: the routed part wrote only its own buffers), then the sum into t_
    bool shx = false;
    static const bool shslow = getenv("G9_SHEXP_SLOW") != nullptr;   // A/B: ffn_dense
    if (c.qwen4 && !shslow && nt <= mv_cols_ && q8_src_ == x) {
        // qwen4 decode / forward_n: gate + up (one launch for one token), SwiGLU straight to q8_1, down; the same
        // per-column arithmetic for any nt (check-n)
        const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
        const int FS = (int) Su.L.N;
        if (Sg.quant() && Su.quant() && Sd.quant() && FS <= c.n_ff && FS % 256 == 0 && Sg.L.N == FS && Sd.L.K == FS) {
            if (nt > 1 || !mv_q8_pair(Sg, q8_.p, fg_.as<float>(), Su, q8_.p, fu_.as<float>(), st_)) {
                mv_q8(Sg, 0, q8_.p, E / QK8, fg_.as<float>(), FS, nt, st_);
                mv_q8(Su, 0, q8_.p, E / QK8, fu_.as<float>(), FS, nt, st_);
            }
            k_swiglu_q8<<<dim3(FS / 256, nt), 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), FS, FS, (block_q8_1 *) q8b_.p);
            mv_q8(Sd, 0, q8b_.p, FS / QK8, msh_.as<float>(), E, nt, st_);
            shx = true;
        }
    }
    if (!shx) ffn_dense(il, nt, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", msh_.as<float>());
    const int eo = rs ? ts_rank_ * Er : 0;
    if (moe_glue() && Er % 4 == 0 && E % 4 == 0 && K <= 8)
        k_moe_out_s7<<<dim3((Er + 1023) / 1024, nt), 256, 0, st_>>>(mdn_.as<float>(), K, Er, wts, srow, msh_.as<float>() + eo, sg, t_.as<float>() + eo, E);
    else k_moe_out<<<dim3((Er + 255) / 256, nt), 256, 0, st_>>>(mdn_.as<float>(), K, Er, wts, srow, msh_.as<float>() + eo, sg, t_.as<float>() + eo, E);
    if (rs) { part(PFFN); comm_->join(ts_rank_, t_.as<float>() + eo, E, t_.p, E, Er, nt, st_); part(PJOIN); }
}

void Qwen35::layer_gdn_n(int il, int nt, const int * slots, int C, const float *projected) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    int r = 0;
    for (int i = 0; i < il; ++i) r += c.is_recr[i] ? 1 : 0;
    float * qkvs = saved(qkvs_).as<float>() + qkvs_per_ * r, * g = saved(gsv_).as<float>() + gsv_per_ * r;
    // G9_GDN_NB=1: k_gdn_head_nb (the token-independent steps batched): measured slower than k_gdn_head_n on qwen4, opt-in
    static const bool nb = getenv("G9_GDN_NB") && atoi(getenv("G9_GDN_NB")) != 0;
    // qwen4: qkv and z as one matvec over the merged attn_qkv_gate rows (decode's q4_qkvz shape and S), saved rows
    // C + inner apart, z after each row's qkv. G9_QKVZ_N=0: two matvecs into qkvs (conv_dim apart) and z_
    static const bool qzn = !getenv("G9_QKVZ_N") || atoi(getenv("G9_QKVZ_N")) != 0;
    const DevMat * Wm = c.qwen4 && qzn ? q4_qkvz_mat(il) : nullptr;
    if (Wm && qkvs_per_ < (size_t) std::max((int) NMAX, (int) VMAX) * Wm->L.N) Wm = nullptr;
    int64_t qst = c.conv_dim(), zst = (int64_t) H * SV;
    float * zp = z_.as<float>();
    if (projected) {
        if (!Wm || slots) throw std::logic_error("invalid preprojected GDN input");
        qst = zst = Wm->L.N;
        G9_CK(hipMemcpyAsync(qkvs, projected, (size_t)nt * qst * sizeof(float), hipMemcpyDeviceToDevice, st_));
        zp = qkvs + c.conv_dim();
    } else if (Wm) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
        mv_q8(*Wm, 0, q8_.p, E / QK8, qkvs, Wm->L.N, nt, st_);
        qst = zst = Wm->L.N; zp = qkvs + c.conv_dim();
    } else {
        mv(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkvs, nt);
        mv(L(il, "attn_gate.weight"), xn_.as<float>(), E, z_.as<float>(), nt);
    }
    // k_gdn_commit reads every layer's saved rows at one stride (qst_): the merged path must hold for all GDN layers or none
    if (r > 0 && qst != qst_) throw std::runtime_error("qwen35: forward_n qkv row stride differs between GDN layers (G9_QKVZ_N=0)");
    qst_ = qst;
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: forward_n needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    const int NM = std::max((int) NMAX, (int) VMAX);
    const bool fixed = r20_gdn() && !slots && !rs_ && c.qwen4 && fq8 && nt >= 1 && nt <= 8 && E == 2048 &&
        Hk == 16 && H == 32 && c.ssm_conv == 4 && Wa.L.row_bytes == 2176 && Wb.L.row_bytes == 2176 &&
        qst == 12288 && zst == 12288;
    if (nb && !slots) {
        auto * kb = (ff32 ? k_gdn_head_nb<128, 2, NMAX> : fbf ? k_gdn_head_nb<128, 1, NMAX> : k_gdn_head_nb<128, 0, NMAX>);
        kb<<<H, 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), saved(conv_)[il].as<float>() + (n_past_ & 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), saved(ssm_)[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV),
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), qst, zst);
    } else if (static const int gc = getenv("G9_GDN_COLS") ? atoi(getenv("G9_GDN_COLS")) : 2; !slots && (c.qwen4 || !c.moe) && gc > 0 && nt >= gc && pm_ > 0) {
        // k_gdn_head_n's steps spread over more blocks, as a prompt chunk's: 1-3 a block a (head, token), the recurrence 8 blocks a
        // head, the norm a block a (head, token). Same sums; the state and the conv window stay for k_gdn_commit
        float * ks = g, * vs = g + NM * Hk * SV, * gs = g + NM * (Hk * SV + H * SV), * qs = gpf_.as<float>(), * so = qs + (size_t) nt * c.key_dim();
        if (rs_gdn_ver2(il, nt, qkvs, qst, ks, vs, gs, zp, zst)) return;   // rs_gdn.inc (G9_RS_GDN=1)
        if((join_width==nt && nt>=2 && nt<=6) || (nt==8 && live40==8 && q4_opt("G9_LAB_JOIN"))){
        // S has H*128*128 elements. Even the padded staging indices fit in 8*H*128.
        const bool one = r13_gdn() && nt >= 1 && nt <= 8 && Hk > 0 && Hk <= H && H <= INT_MAX / (128 * 128);
        static const bool resident_verify = q4_opt("G9_Q4_RESIDENT_VERIFY");
        static const bool other_commit = [] {
            const char *v = getenv("G9_RS_GDN_C");
            return v && atoi(v) != 0;
        }();
        if (resident_verify && one && fixed && nt >= 2 && nt <= 8 && mtp_on_ && !dfl_ &&
            !split_ && !comm_ && !o_.reader && !kvh_ && !g_q4_slots && lora_.empty() && !f_.replaced() &&
            !other_commit && q4_r17_commit() && c.ple_layer >= 0 && c.ple_conv > 1 && c.ple_ngram > 0 &&
            saved(pconv_).p && saved(pn_).p && c.conv_dim() == 8192 && c.ssm_inner == 4096) {
            static thread_local int checked_device = -1;
            static thread_local bool gfx906 = false;
            int device = -1;
            const bool have_device = hipGetDevice(&device) == hipSuccess;
            if (have_device && checked_device != device) {
                hipDeviceProp_t properties{};
                gfx906 = hipGetDeviceProperties(&properties, device) == hipSuccess &&
                    (!strcmp(properties.gcnArchName, "gfx906") || !strncmp(properties.gcnArchName, "gfx906:", 7));
                checked_device = device;
            }
            const auto type = f_.get_int("general.file_type", -1);
            if (have_device && gfx906 && (type == LLAMA_FTYPE_MOSTLY_Q4_K_S || type == LLAMA_FTYPE_MOSTLY_Q4_K_M)) {

                static const bool proof=q4_opt("G9_LAB_JOIN_PROOF");
                if(nt>6&&nt!=8)throw std::runtime_error("50 width");
                auto kernel=nt==2?k_lab_gdn16<2>:nt==3?k_lab_gdn16<3>:nt==4?k_lab_gdn16<4>:nt==5?k_lab_gdn16<5>:nt==6?k_joint50<6>:k_joint50<8>;
                if(proof){
                    if(!ref50){
                        G9_CK(hipMalloc((void**)&ref50,sizeof(Ref50)));
                        G9_CK(hipMemsetAsync(ref50,0,sizeof(Ref50),st_));
                    }
        auto * pre = (ff32 ? k_gdn_pf_pre<128, 2> : fbf ? k_gdn_pf_pre<128, 1> : k_gdn_pf_pre<128, 0>);
        if (r19_ic() && c.qwen4 && fq8 && E == 2048 && Hk == 16 && H == 32 && c.ssm_conv == 4)
            pre = k_gdn_pf_pre<128, 0, true>;
        if (fixed) pre = k_gdn_pf_pre<128, 0, true, true>;
        pre<<<dim3(H, nt), 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), saved(conv_)[il].as<float>() + (n_past_ & 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), qs, ks, vs, gs, Hk, H, c.eps, nullptr, qst);
                if(nt<=5){
                k_q4_resident_verify<<<H, 512, 0, st_>>>(nt, saved(ssm_)[il].as<float>(), qs, ks, vs, gs, zp,
                    Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, c.eps, 1.0f / sqrtf((float) SV));

                }else{
        auto * scan = one ? k_gdn_pf_scan_c<128, 256, 8, true, true> : k_gdn_pf_scan_c<128, 256, 8, true>;
        if (one && fixed) {
#define R20_SCAN(N) case N: scan = k_gdn_pf_scan_c<128, 256, ((N + 1) & ~1), true, true, N>; break
            switch (nt) {
                R20_SCAN(1); R20_SCAN(2); R20_SCAN(3); R20_SCAN(4);
                R20_SCAN(5); R20_SCAN(6); R20_SCAN(7); R20_SCAN(8);
            }
#undef R20_SCAN
        }
        scan<<<dim3(H, 8), 256, 0, st_>>>(nt, saved(ssm_)[il].as<float>(), qs, ks, vs, gs, so, Hk, H, 1.0f / sqrtf((float) SV), false);
        auto * post = fixed ? k_gdn_pf_post<128, true> : k_gdn_pf_post<128>;
        post<<<dim3(H, nt), 128, 0, st_>>>(so, zp, Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, H, c.eps, zst);

                }

                    G9_CK(hipGetLastError());
                    compare50<false><<<(nt*13504+255)/256,256,0,st_>>>(ref50,(unsigned*)qs,(unsigned*)ks,(unsigned*)vs,(unsigned*)gs,(unsigned*)gn_.p,(unsigned*)q8b_.p,nt);
                }
                float *next=nullptr;
                if(bank_mode() && live40==nt && !proof && !split_ && bank_width(nt)){
                    Bank &b=bank(slot_);
                    if(b.alt.empty()){
                        b.alt.resize(saved(ssm_).size());
                        for(size_t i=0;i<saved(ssm_).size();++i)if(saved(ssm_)[i].n)b.alt[i].alloc(saved(ssm_)[i].n);
                        std::swap(saved(ssm_),b.alt);build_commit_table(saved(ssm_),saved(conv_),b.cl,split_,c.n_layer);std::swap(saved(ssm_),b.alt);
                    }
                    if(b.n!=nt){b.n=nt;b.cnt=0;}
                    ++b.cnt;next=b.alt[il].as<float>();
                }
                kernel<<<H,1024,0,st_>>>((const block_q8_1*)q8_.p,Wa.mat(0),Wb.mat(0),Vv(L(il,"ssm_dt.bias")),
                    Vv(L(il,"ssm_a")),qkvs,saved(conv_)[il].as<float>()+(n_past_&1)*half,Vv(L(il,"ssm_conv1d.weight")),
                    saved(ssm_)[il].as<float>(),qs,ks,vs,gs,zp,Vv(L(il,"ssm_norm.weight")),gn_.as<float>(),
                    (block_q8_1*)q8b_.p,c.eps,1.0f/sqrtf((float)SV),next);
                G9_CK(hipGetLastError());
                if(proof){
                    compare50<true><<<(nt*13504+255)/256,256,0,st_>>>(ref50,(unsigned*)qs,(unsigned*)ks,(unsigned*)vs,(unsigned*)gs,(unsigned*)gn_.p,(unsigned*)q8b_.p,nt);
                    G9_CK(hipGetLastError());
                    compared50+=(size_t)nt*13504*4;
                }
                ++calls50[nt];
                static thread_local unsigned seen=0;
                if(!(seen&(1u<<nt))){
                    fprintf(stderr,"JOIN W%d proof=%d\n",nt,int(proof));seen|=(1u<<nt);
                }
                if(nt!=8)++join_calls;
                if(!projected)out_gdn(il,nt);
                return;
            }
        }
        }
        auto * pre = (ff32 ? k_gdn_pf_pre<128, 2> : fbf ? k_gdn_pf_pre<128, 1> : k_gdn_pf_pre<128, 0>);
        if (r19_ic() && c.qwen4 && fq8 && E == 2048 && Hk == 16 && H == 32 && c.ssm_conv == 4)
            pre = k_gdn_pf_pre<128, 0, true>;
        if (fixed) pre = k_gdn_pf_pre<128, 0, true, true>;
        pre<<<dim3(H, nt), 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), saved(conv_)[il].as<float>() + (n_past_ & 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), qs, ks, vs, gs, Hk, H, c.eps, nullptr, qst);
        if (rs_gdn_ver(il, nt, qs, ks, vs, gs, zp, zst)) return;   // rs_gdn.inc (G9_RS_GDN=1)
        // S has H*128*128 elements. Even the padded staging indices fit in 8*H*128.
        const bool one = r13_gdn() && nt >= 1 && nt <= 8 && Hk > 0 && Hk <= H && H <= INT_MAX / (128 * 128);
        static const bool resident_verify = q4_opt("G9_Q4_RESIDENT_VERIFY");
        static const bool other_commit = [] {
            const char *v = getenv("G9_RS_GDN_C");
            return v && atoi(v) != 0;
        }();
        if (resident_verify && one && fixed && nt >= 2 && nt <= 5 && mtp_on_ && !dfl_ &&
            !split_ && !comm_ && !o_.reader && !kvh_ && !g_q4_slots && lora_.empty() && !f_.replaced() &&
            !other_commit && q4_r17_commit() && c.ple_layer >= 0 && c.ple_conv > 1 && c.ple_ngram > 0 &&
            saved(pconv_).p && saved(pn_).p && c.conv_dim() == 8192 && c.ssm_inner == 4096) {
            static thread_local int checked_device = -1;
            static thread_local bool gfx906 = false;
            int device = -1;
            const bool have_device = hipGetDevice(&device) == hipSuccess;
            if (have_device && checked_device != device) {
                hipDeviceProp_t properties{};
                gfx906 = hipGetDeviceProperties(&properties, device) == hipSuccess &&
                    (!strcmp(properties.gcnArchName, "gfx906") || !strncmp(properties.gcnArchName, "gfx906:", 7));
                checked_device = device;
            }
            const auto type = f_.get_int("general.file_type", -1);
            if (have_device && gfx906 && (type == LLAMA_FTYPE_MOSTLY_Q4_K_S || type == LLAMA_FTYPE_MOSTLY_Q4_K_M)) {
                k_q4_resident_verify<<<H, 512, 0, st_>>>(nt, saved(ssm_)[il].as<float>(), qs, ks, vs, gs, zp,
                    Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, c.eps, 1.0f / sqrtf((float) SV));
                G9_CK(hipGetLastError());
                static const int logged = fprintf(stderr,
                    "qwen4: G9_Q4_RESIDENT_VERIFY=1 dispatched scan+post (first nt=%d, layer=%d)\n", nt, il);
                (void) logged;
                if (!projected) out_gdn(il, nt);
                return;
            }
        }
        auto * scan = one ? k_gdn_pf_scan_c<128, 256, 8, true, true> : k_gdn_pf_scan_c<128, 256, 8, true>;
        if (one && fixed) {
#define R20_SCAN(N) case N: scan = k_gdn_pf_scan_c<128, 256, ((N + 1) & ~1), true, true, N>; break
            switch (nt) {
                R20_SCAN(1); R20_SCAN(2); R20_SCAN(3); R20_SCAN(4);
                R20_SCAN(5); R20_SCAN(6); R20_SCAN(7); R20_SCAN(8);
            }
#undef R20_SCAN
        }
        scan<<<dim3(H, 8), 256, 0, st_>>>(nt, saved(ssm_)[il].as<float>(), qs, ks, vs, gs, so, Hk, H, 1.0f / sqrtf((float) SV), false);
        auto * post = fixed ? k_gdn_pf_post<128, true> : k_gdn_pf_post<128>;
        post<<<dim3(H, nt), 128, 0, st_>>>(so, zp, Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, H, c.eps, zst);
    } else {
    auto * kern = (ff32 ? k_gdn_head_n<128, 2> : fbf ? k_gdn_head_n<128, 1> : k_gdn_head_n<128, 0>);
    if (fixed && nt == 1) kern = k_gdn_head_n<128, 0, false, true>;
    for (int o = 0; o < nt; o += slots ? C : nt) {   // verify_batch: a launch a slot on its own state and columns
        const int s = slots ? slots[o / C] : slot_;
        const size_t SI = (size_t) H * SV;
        kern<<<H, 512, 0, st_>>>(slots ? C : nt, (const block_q8_1 *) q8_.p + (size_t) o * (E / 32), xn_.as<float>() + (size_t) o * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs + o * qst, c.conv_dim(),
            st_conv(s)[il].as<float>() + (st_np(s) & 1) * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), st_ssm(s)[il].as<float>(),
            zp + o * zst, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + o * SI, (block_q8_1 *) q8b_.p + o * (SI / 32),
            g + (size_t) o * Hk * SV, g + NM * Hk * SV + o * SI, g + NM * (Hk * SV + H * SV) + (size_t) o * 2 * H,
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), nullptr, qst, zst);
    }
    }
    if (!projected) out_gdn(il, nt);  // otherwise project all lanes together
}

void Qwen35::layer_gdn_pf(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    mvm({{L(il, "attn_qkv.weight"), qkv_.as<float>()}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, nt);
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: prefill needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    const int pin = n_past_ & 1, pout = (n_past_ + nt) & 1;
    float * cs = saved(conv_)[il].as<float>();
    // the window is read from half pin and written to the other half (blocks sharing a k head never race)
    static const bool old = getenv("G9_GDN_PF_OLD") != nullptr;
    if (!old) {
        const int HS = H * SV, KD = c.key_dim();
        float * qs = gpf_.as<float>(), * ks = qs + (size_t) nt * KD, * vs = ks + (size_t) nt * KD, * gs = vs + (size_t) nt * HS,
              * so = gs + (size_t) nt * H * 2;
        static const bool pre2 = !getenv("G9_GDN_PRE") || atoi(getenv("G9_GDN_PRE")) != 0;   // 0: a block a (head, token)
        // G9_GDN_PRE3=0: pre2 (pre3: the conv window slides over 8 tokens a block; same sums)
        static const bool pre3 = !getenv("G9_GDN_PRE3") || atoi(getenv("G9_GDN_PRE3")) != 0;
        if (pre2 && pre3 && fq8 && E / 32 <= 64 && c.ssm_conv <= 8)
        {
            static const bool pre3ab = !getenv("G9_GDN_PRE3_AB") || atoi(getenv("G9_GDN_PRE3_AB")) != 0;
            auto * k3 = pre3ab ? k_gdn_pf_pre3<128, 8, true> : k_gdn_pf_pre3<128, 8>;
            k3<<<dim3((nt + 7) / 8, 4), 256, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, Wa.mat(0), Wb.mat(0),
                E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(),
                cs + pin * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half);
        }
        else if (pre2 && fq8 && E / 32 <= 64)
            k_gdn_pf_pre2<128><<<nt, 256, (size_t) 2 * KD * sizeof(float), st_>>>(nt, (const block_q8_1 *) q8_.p, Wa.mat(0), Wb.mat(0),
                E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(),
                cs + pin * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half);
        else {
        auto * pre = (ff32 ? k_gdn_pf_pre<128, 2> : fbf ? k_gdn_pf_pre<128, 1> : k_gdn_pf_pre<128, 0>);
        pre<<<dim3(H, nt), 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32,
            (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(), cs + pin * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half, 0);
        }
        static const int stb = getenv("G9_GDN_SCAN") ? atoi(getenv("G9_GDN_SCAN")) : 256;   // 0: one block a head
        const float isq = 1.0f / sqrtf((float) SV);
        static const bool dpp = !getenv("G9_GDN_DPP") || atoi(getenv("G9_GDN_DPP")) != 0;   // 0: __shfl_xor sums
        static const bool sopt = !getenv("G9_GDN_SOPT") || atoi(getenv("G9_GDN_SOPT")) != 0;   // 0: scan_c with k / q in token order in LDS
        static const bool scan2 = !getenv("G9_GDN_SCAN2") || atoi(getenv("G9_GDN_SCAN2")) != 0;   // k_gdn_pf_scan_c2: same bits, fewer instructions
        static const bool scan9 = !getenv("G9_GDN_SCAN9") || atoi(getenv("G9_GDN_SCAN9")) != 0;   // k_gdn_pf_scan_c9: same bits, the chunk loop in asm
        float * S0 = saved(ssm_)[il].as<float>();
        // capture_state inside this chunk: the scan in two launches, the state copied out in between (the scan reads and writes S
        // as floats and takes the tokens one by one, so the split changes no bit)
        const int full = nt, cut = cap_dst_ && cap_pos_ > n_past_ && cap_pos_ < n_past_ + full ? cap_pos_ - n_past_ : 0;
        for (int part = cut ? 0 : 1; part < 2; ++part) {
        const int nt = !cut ? full : part ? full - cut : cut;
        if (part && cut) {
            cap_gdn(il, cut, cs + pin * half);
            qs += (size_t) cut * KD; ks += (size_t) cut * KD; vs += (size_t) cut * HS; gs += (size_t) cut * H * 2; so += (size_t) cut * HS;
        }
        if (stb == 512) k_gdn_pf_scan_c<128, 512, 16, true><<<dim3(H, 4), 512, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp && scan2 && scan9) k_gdn_pf_scan_c9<128, 256, 8><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp && scan2) k_gdn_pf_scan_c2<128, 256, 8><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp && sopt) k_gdn_pf_scan_c<128, 256, 8, true, false, 0, true><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp) k_gdn_pf_scan_c<128, 256, 8, true><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256) k_gdn_pf_scan_c<128, 256, 8, false><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else k_gdn_pf_scan<128><<<H, 512, 0, st_>>>(nt, saved(ssm_)[il].as<float>(), qs, ks, vs, gs, so, Hk, H, isq);
        }
        so -= (size_t) cut * HS;
        k_gdn_pf_post<128><<<dim3(H, nt), 128, 0, st_>>>(so, z_.as<float>(), Vv(L(il, "ssm_norm.weight")), gn_.as<float>(),
            (block_q8_1 *) q8b_.p, H, c.eps);
    } else {
    auto * kern = (ff32 ? k_gdn_head_n<128, 2, true> : fbf ? k_gdn_head_n<128, 1, true> : k_gdn_head_n<128, 0, true>);
    kern<<<H, 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(), cs + pin * half,
        Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), saved(ssm_)[il].as<float>(), z_.as<float>(),
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, nullptr, nullptr, nullptr,
        Hk, H, c.eps, 1.0f / sqrtf((float) SV), cs + (pin ^ 1) * half, 0, 0);
    }
    if (pout == pin) G9_CK(hipMemcpyAsync(cs + pin * half, cs + (pin ^ 1) * half, half * 4, hipMemcpyDeviceToDevice, st_));
    out_gdn_f(il, nt);
}

// ---- capture_state: the recurrent state after pos tokens, taken while a longer range is read. The range is read in the same chunks
// as without it, so no logit changes (a checkpoint made by ending a chunk at pos moves the last bits of what follows).
bool Qwen35::can_capture() const { return !c_.qwen4 && !split_ && !ts_ && !comm_ && pm_ > 0 && !getenv("G9_GDN_PF_OLD"); }

size_t Qwen35::cap_off(int il) const {   // layer il's bytes in state_regions()' order (il n_layer: hpend_)
    size_t o = 0;
    for (int i = 0; i < il; ++i) if (c_.is_recr[i]) o += saved(ssm_)[i].n + saved(conv_)[i].n;
    return o;
}

void Qwen35::cap_copy(size_t off, const void * src, size_t bytes) {
    G9_CK(hipMemcpyAsync(cap_dst_ + off, src, bytes, cap_host_ ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice, st_));
}

// layer il after n of the chunk's tokens: S as the first part of the scan left it, and the conv window in the half those tokens select
void Qwen35::cap_gdn(int il, int n, const float * sin) {
    const size_t half = (size_t) c_.conv_dim() * (c_.ssm_conv - 1), off = cap_off(il);
    cap_copy(off, saved(ssm_)[il].p, saved(ssm_)[il].n);
    if (cap_win_.n < half * 4) cap_win_.alloc(half * 4);
    k_gdn_pf_win<<<(c_.conv_dim() + 255) / 256, 256, 0, st_>>>(n, qkv_.as<float>(), c_.conv_dim(), sin, c_.ssm_conv, cap_win_.as<float>());
    cap_copy(off + saved(ssm_)[il].n + (size_t) (cap_pos_ & 1) * half * 4, cap_win_.p, half * 4);
}

// prefill(): let g9-server run other slots' steps here. Between layers the chunk's live values are the residual, the FFN
// output not yet added (t_) and, qwen4, the latest inject half, the PLE conv input (ple_commit reads it after the chunk)
// and the n-gram window still to be gathered; every other scratch buffer is written before it is read in each layer. The
// live buffers are exchanged for small ones (rows of a decode step), so nothing is copied.
// Layer split (at_hop, hop_yield): only at the hand-off, on the home card, once the hop is queued. Both cards then hold
// queued work (the far one this chunk's first layers, the home one the last chunk's last layers), so the caller's sync
// drains them together; between chunks only the home card would be busy. The PLE conv input stays on its own card (it is
// not one of the swapped buffers), and so does its stand-in.
// Row split (rs_, both ranks): between chunks only, when the fanned prefill() set pf_hand_ (rank 0 has a yield_fn). Rank 1
// waits at the boundary (TsWorker::serve) and runs the calls rank 0's yield_fn fans out; rank 0 runs it once rank 1 is
// there, as a top-level caller (inside off). Between chunks nothing of the chunk is live on either card: the next chunk
// starts from the residual it embeds, the committed KV / GDN / conv state of the slot (use_slot swaps it on both ranks),
// n_past and the MTP hpend_ (both a slot's); pla_need_ is 0. Both ranks run the same calls in the same order, so their
// exchanges (TsComm seq, the grid barriers' rounds) stay paired. Within a chunk (in_chunk) it does not yield: both ranks'
// live rows would have to be set aside at a per-layer meeting of the two host threads.
// Tensor split (comm_ without rs_): the same meeting between chunks (G9_TSPLIT_CANCEL). Until 2.2.2 yield_fn was never called
// there, so a prompt whose client had left was read to its end.
void Qwen35::pf_yield(bool in_chunk, bool at_hop) {
    if (comm_) {
        if (in_chunk || !pf_hand_) return;
        if (ts_rank_) {
            if (!ts_home_->worker->serve()) throw std::runtime_error("two cards: the prompt's read stopped on card 1");
            return;
        }
        TsGroup & g = *ts_;
        if (!g.worker->arrive(g.job)) return;   // rank 1's read ended (it threw): no yield, as before
        struct Back { TsGroup & g; bool ok = false; ~Back() { g.inside = true; g.worker->release(!ok); } } back{g};
        g.inside = false;
        if (yield_fn) yield_fn(false);
        back.ok = true;
        return;
    }
    if (!yield_fn) return;
    if (!in_chunk) { yield_fn(false); return; }
    if (split_ && (!at_hop || !hop_yield || far_ || dfl_)) return;
    if (img_pos_ || !yield_want || !yield_want()) return;
    const size_t R = std::max<int>(NMAX, BMAX), E = c_.n_embd, HW = h_width();
    DevBuf * live[5] = {&t_, c_.qwen4 ? &hres_ : &xres_[0], c_.qwen4 ? &hinj_ : &xres_[1], c_.qwen4 && saved(pn_).n ? &saved(pn_) : nullptr, dfl_ ? &dtap_ : nullptr};
    const size_t need[5] = {R * E * 4, R * HW * 4, c_.qwen4 ? 2 * R * c_.hc * 4 : R * E * 4, R * HW * 4, dfl_ ? R * DFlash2::TW * 4 : 0};
    for (int i = 0; i < 5; ++i) if (live[i] && !yb_[i].n) { DevScope ds(split_ && i == 3 ? owner(c_.ple_layer) : -1); yb_[i].alloc(need[i]); }
    std::vector<int64_t> ple = ple_all_;
    struct Aside {
        Qwen35 & m; DevBuf ** live; std::vector<int64_t> & ple;
        const int cur = m.cur_, inj = m.hinj_p_, pn = m.ple_n_, pb = m.ple_B_, pw = m.pla_need_;
        const float * pre = m.ple_pre_;
        void swap() { for (int i = 0; i < 5; ++i) if (live[i]) std::swap(*live[i], m.yb_[i]); }
        Aside(Qwen35 & m_, DevBuf ** l, std::vector<int64_t> & p) : m(m_), live(l), ple(p) { swap(); m.cur_ = 0; m.hinj_p_ = 0; m.ple_n_ = m.ple_B_ = m.pla_need_ = 0; m.ple_pre_ = nullptr; m.q8_src_ = nullptr; }
        ~Aside() { swap(); m.cur_ = cur; m.hinj_p_ = inj; m.ple_n_ = pn; m.ple_B_ = pb; m.pla_need_ = pw; m.ple_pre_ = pre; m.ple_all_ = ple; m.q8_src_ = nullptr; }
    } aside(*this, live, ple);
    yield_fn(true);
    if (split_ && far_) swap_side();   // the set-aside rows go back on the home card
}

const float * Qwen35::prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    if (ts_fan()) {   // both ranks meet between chunks for rank 0's yield_fn (pf_yield)
        const bool hand = (rs_ || ts_cancel()) && yield_fn != nullptr;
        return ts_run([=](Qwen35 & r) {
            struct Hand { bool & v; const bool old; Hand(bool & v_, bool h) : v(v_), old(v_) { v = h; } ~Hand() { v = old; } } hs(r.pf_hand_, hand);
            return r.prefill(toks, n, mtp_pairs, all_logits);
        });
    }
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab;
    if (c.qwen4) return q4_prefill(toks, n, mtp_pairs, all_logits);
    if (pm_ <= 0) throw std::runtime_error("qwen35: prefill chunk 0 (GEMM prefill off)");
    if (n < 1) throw std::runtime_error("qwen35: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const bool tied = f_.find("output.weight") == nullptr;
    if (!all_logits && n < pf_min_) {   // short prompt: forward_n chunks (no weight conversion; bit-identical to decode)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            forward_n(toks + s, k);
            commit(k);
            if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, x_j), as the GEMM path below
                G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, h_n(0), (size_t) (k - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(hpend_.p, h_n(k - 1), (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                mtp_fill(hcat_.as<float>(), toks + s, k, p0);
            }
            if (s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    const std::string lm = tied ? "token_embd.weight" : "output.weight";
    int P = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    const int nch = (n + pm_ - 1) / pm_;   // equal chunks (each pays a dequant of every matrix)
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        if (ci) pf_yield(false);
        P = (n - s + nch - ci - 1) / (nch - ci);
        if (cap_dst_ && cap_pos_ == n_past_) {   // capture_state on a chunk's edge: the state as it is
            size_t o = 0;
            for (const StateRegion & r : state_regions()) { cap_copy(o, r.dev, r.bytes); o += r.bytes; }
            cap_done_ = true;
        }
        go_far();
        gemm_->begin();   // weights of the next matmul dequantise while this one runs
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        G9_CK(hipMemcpyAsync(xres_[cur_].p, hrow_.data(), (size_t) P * E * 4, hipMemcpyHostToDevice, st_));
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        const float * pend = nullptr;
        for (int il = 0; il < c.n_layer; ++il) {
            if (il) pf_yield(true);
            if (split_ && il == split_) { hop_x(pend, P); pend = nullptr; gemm_->begin(); }
            norm_q8(pend, Vv(L(il, "attn_norm.weight")), P);
            if (c.is_recr[il]) layer_gdn_pf(il, P); else layer_attn(il, pos4, P, n_past_);
            ts_sum(t_.as<float>(), (size_t) P * E);
            norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), P);
            layer_ffn(il, P);
            ts_sum(t_.as<float>(), (size_t) P * E);
            pend = t_.as<float>();
        }
        norm_q8(pend, Vv("output_norm.weight"), P);
        G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) P * E * 4, hipMemcpyDeviceToDevice, st_));
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(lm, hbuf_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, x_j) at MTP positions n_past .. n_past + P - 1
            G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            if (P > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, hbuf_.p, (size_t) (P - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(hpend_.p, hbuf_.as<float>() + (size_t) (P - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            mtp_fill(hcat_.as<float>(), toks + s, P, n_past_);
        }
        if (cap_dst_ && cap_pos_ > n_past_ && cap_pos_ < n_past_ + P) {   // the layers took theirs; the hidden row the MTP head pairs next
            cap_copy(cap_off(c.n_layer), hbuf_.as<float>() + (size_t) (cap_pos_ - n_past_ - 1) * E, (size_t) E * 4);
            cap_done_ = true;
        }
        n_past_ += P;
        if (chunk_done) chunk_done();
    }
    mv(lm, hbuf_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);
    last_n_ = 0;
    if (getenv("G9_GEMM_PROF")) {
        G9_CK(hipStreamSynchronize(st_));
        fprintf(stderr, "prefill: %d tokens, %.1f ms total, gemm dequant %.1f ms, gemm %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count(), gemm_->dq_ms, gemm_->mm_ms);
        gemm_->dq_ms = gemm_->mm_ms = 0;
    }
    return logits_.as<float>();
}

const float * Qwen35::prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs) {
    if (ts_fan()) return ts_run([=](Qwen35 & r) { return r.prefill_embd(embd, nx, ny, mtp_pairs); });
    const QwenConfig & c = c_;
    const int E = c.n_embd, n = nx * ny;
    if (c.qwen4) return q4_prefill_image(embd, nx, ny, mtp_pairs);
    if (n < 1) throw std::runtime_error("qwen35: image of no rows");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const int p = n_past_ + pos_off_;
    std::vector<int> pos((size_t) 4 * n);
    for (int i = 0; i < n; ++i) { pos[4 * i] = p; pos[4 * i + 1] = p + i / nx; pos[4 * i + 2] = p + i % nx; pos[4 * i + 3] = 0; }
    if (pm_ <= 0) {   // no GEMM prefill: one row at a time (decode()'s path with the row's positions)
        for (int i = 0; i < n; ++i) {
            decode(-1, embd + (size_t) i * E, &pos[4 * i]);
            if (mtp_on_ && mtp_pairs) {
                G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(hpend_.p, xn_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                const int po = pos_off_; pos_off_ = 0;   // the MTP row's positions are the image row's (img_pos_)
                try {
                    set_img_pos(&pos[4 * i], 16);
                    mtp_fill(hcat_.as<float>(), nullptr, 1, n_past_ - 1, embd + (size_t) i * E);
                } catch (...) {
                    img_pos_ = nullptr;
                    pos_off_ = po;
                    (void) hipStreamSynchronize(st_);
                    if (split_) (void) hipStreamSynchronize(alt_st_);
                    go_home();
                    throw;
                }
                img_pos_ = nullptr; pos_off_ = po;
                G9_CK(hipStreamSynchronize(st_));   // pos[] / embd rows are read by async copies
            }
        }
        pos_off_ += std::max(nx, ny) - n;
        return logits_.as<float>();
    }
    const bool tied = f_.find("output.weight") == nullptr;
    const std::string lm = tied ? "token_embd.weight" : "output.weight";
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    // G9_IMG_POS_CLEAR (default 1): a throw inside an image chunk clears img_pos_ (as Qwen4's q4_prefill_image), else every
    // later attention call took the dead chunk's M-RoPE positions until the next image. 0: 2.1.2.
    static const bool ipc = !getenv("G9_IMG_POS_CLEAR") || atoi(getenv("G9_IMG_POS_CLEAR")) != 0;
    try {
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        P = (n - s + nch - ci - 1) / (nch - ci);
        go_far();   // layer split: the first layers' card (no-op on one card)
        gemm_->begin();
        G9_CK(hipMemcpyAsync(xres_[cur_].p, embd + (size_t) s * E, (size_t) P * E * 4, hipMemcpyHostToDevice, st_));
        set_img_pos(&pos[(size_t) 4 * s], (size_t) P * 16);
        int pos4[4] = {0, 0, 0, 0};   // unused: img_pos_ gives every row's positions
        const float * pend = nullptr;
        for (int il = 0; il < c.n_layer; ++il) {
            if (split_ && il == split_) { hop_x(pend, P); pend = nullptr; gemm_->begin(); }
            norm_q8(pend, Vv(L(il, "attn_norm.weight")), P);
            if (c.is_recr[il]) layer_gdn_pf(il, P); else layer_attn(il, pos4, P, n_past_);
            ts_sum(t_.as<float>(), (size_t) P * E);
            norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), P);
            layer_ffn(il, P);
            ts_sum(t_.as<float>(), (size_t) P * E);
            pend = t_.as<float>();
        }
        norm_q8(pend, Vv("output_norm.weight"), P);
        G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) P * E * 4, hipMemcpyDeviceToDevice, st_));
        if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, image row j) at the image rows' positions
            G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            if (P > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, hbuf_.p, (size_t) (P - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(hpend_.p, hbuf_.as<float>() + (size_t) (P - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            const int po = pos_off_; pos_off_ = 0;
            mtp_fill(hcat_.as<float>(), nullptr, P, n_past_, embd + (size_t) s * E);
            pos_off_ = po;
        }
        img_pos_ = nullptr;
        n_past_ += P;
        if (chunk_done) chunk_done();
        G9_CK(hipStreamSynchronize(st_));   // pos[] is a local the async copy reads
    }
    } catch (...) {
        if (ipc) { img_pos_ = nullptr; (void) hipStreamSynchronize(st_); }
        throw;
    }
    mv(lm, hbuf_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);
    last_n_ = 0;
    pos_off_ += std::max(nx, ny) - n;
    return logits_.as<float>();
}

const float * Qwen35::decode(int token, const float * embd, const int * pos4in) {
    if (ts_fan()) return ts_run([=](Qwen35 & r) { return r.decode(token, embd, pos4in); });
    if (c_.qwen4) return q4_decode(token, embd, pos4in);
    // Refuse before GDN layers advance recurrent state.
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    G9_CK(hipMemcpyAsync(xres_[cur_].p, up_rows(embd, 1), E * 4, hipMemcpyHostToDevice, st_));
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    auto body = [&]() {
    const float * pend = nullptr;   // residual not yet added (the last FFN output): fused into the next norm
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, 1); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")));
        if (c.is_recr[il]) layer_gdn(il); else layer_attn(il, pos4, 1, n_past_);
        ts_sum(t_.as<float>(), E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")));
        layer_ffn(il);
        ts_sum(t_.as<float>(), E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"));
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>());
    };
    body();
    ++n_past_;
    return logits_.as<float>();
}

const float * Qwen35::decode_batch(const int * slots, const int32_t * toks, int B) {
    if (ts_fan()) return ts_run([=](Qwen35 & r) { return r.decode_batch(slots, toks, B); });
    if (c_.qwen4) return q4_decode_batch(slots, toks, B);
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (B < 1 || B > BMAX) throw std::runtime_error("qwen35: decode_batch 1..BMAX slots");
    if (last_n_) throw std::runtime_error("qwen35: decode_batch between forward_n and commit");
    for (int b = 0; b < B; ++b) {
        if (slots[b] < 0 || slots[b] >= (int) park_.size()) throw std::runtime_error("qwen35: decode_batch: no such slot");
        for (int j = 0; j < b; ++j) if (slots[j] == slots[b]) throw std::runtime_error("qwen35: decode_batch: a slot twice");
        if (st_np(slots[b]) + 1 > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    }
    for (int b = 0; b < B; ++b) embed_row(f_, *emb_, toks[b], hrow_.data() + (size_t) b * E);
    go_far();   // layer split: the first layers' card (no-op on one card)
    G9_CK(hipMemcpyAsync(xres_[cur_].p, up_rows(hrow_.data(), B), (size_t) B * E * 4, hipMemcpyHostToDevice, st_));
    struct Cols { int & m; int v; Cols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~Cols() { m = v; } } cols(mv_cols_, BMAX);
    const float * pend = nullptr;
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, B); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")), B);
        if (c.is_recr[il]) layer_gdn_b(il, slots, B); else layer_attn_b(il, slots, B);
        ts_sum(t_.as<float>(), (size_t) B * E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), B);
        layer_ffn(il, B);
        ts_sum(t_.as<float>(), (size_t) B * E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"), B);
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>(), B);
    for (int b = 0; b < B; ++b) ++st_np(slots[b]);
    return logits_.as<float>();
}

void Qwen35::layer_gdn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state, CD = c.conv_dim(), SI = c.ssm_inner;
    mv(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkv_.as<float>(), B);
    mv(L(il, "attn_gate.weight"), xn_.as<float>(), E, z_.as<float>(), B);
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: decode_batch needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) CD * (c.ssm_conv - 1);
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;   // 0: state loaded in step 4 (A/B)
    auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                      : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
    for (int b = 0; b < B; ++b) {   // each column on its slot's state (decode()'s kernel and arithmetic)
        const int s = slots[b], p = st_np(s) & 1;
        float * cs = st_conv(s)[il].as<float>();
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p + (size_t) b * (E / 32), xn_.as<float>() + (size_t) b * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>() + (size_t) b * CD,
            cs + p * half, cs + (p ^ 1) * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), st_ssm(s)[il].as<float>(),
            z_.as<float>() + (size_t) b * SI, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + (size_t) b * SI,
            (block_q8_1 *) q8b_.p + (size_t) b * (SI / 32), Hk, c.eps, 1.0f / sqrtf((float) SV));
    }
    out_gdn(il, B);
}

void Qwen35::layer_attn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
        xn_.as<float>(), E, B);
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    if (attn_old_ || nh / nkv > 8) throw std::runtime_error("qwen35: decode_batch needs the split attention kernels");
    for (int b = 0; b < B; ++b) {   // decode()'s attention for column b on its slot's cache
        const int s = slots[b], pb = st_np(s), n_kv = pb + 1;
        uint8_t * K = (uint8_t *) st_kv(s, false)[il].p, * V = (uint8_t *) st_kv(s, true)[il].p;
        const size_t qo = (size_t) b * nh * hd;
        k_attn_prep<<<dim3(nh + nkv, 1), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) b * 2 * nh * hd, kk_.as<float>() + (size_t) b * nkv * hd,
            vv_.as<float>() + (size_t) b * nkv * hd, Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>() + qo,
            gate_.as<float>() + qo, K + (size_t) pb * nkv * kv_rb_, V + (size_t) pb * nkv * kv_rb_, nh, nkv, hd, c.eps, rp, pb + st_po(s), pb + st_po(s), pb + st_po(s), pb + st_po(s),
            kvq8_ ? 1 : 0);
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh); \
                 else k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const __half *) K, (const __half *) V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh)
        if (attn2_on() && nh / nkv == 6) {
            if (kvq8_) k_attn_split2<6, true, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
            else k_attn_split2<6, false, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
        } else
        switch (nh / nkv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh);
    }
    out_attn(il, B);
}

void Qwen35::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.forward_n(toks, n); }); return; }
    if (c_.qwen4) { q4_forward_n(toks, n); return; }
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen35: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    G9_CK(hipMemcpyAsync(xres_[cur_].p, hrow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    const float * pend = nullptr;
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, n); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")), n);
        if (c.is_recr[il]) layer_gdn_n(il, n); else layer_attn(il, pos4, n, n_past_);
        ts_sum(t_.as<float>(), (size_t) n * E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), n);
        layer_ffn(il, n);
        ts_sum(t_.as<float>(), (size_t) n * E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"), n);
    G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) n * E * 4, hipMemcpyDeviceToDevice, st_));
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>(), n);
    last_n_ = n;
}

void Qwen35::bench_depth(int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.bench_depth(n); }); return; }
    if (n >= o_.n_ctx) throw std::runtime_error("qwen35: depth >= ctx");
    zero_state(kv_k_);
    zero_state(kv_v_);
    if (idx_on_) qsa_bench_depth(n);
    G9_CK(hipStreamSynchronize(st_));
    n_past_ = n;
}

std::vector<StateRegion> Qwen35::state_regions() {
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.is_recr[il]) {   // layer split: the far card's layers are copied on its stream (host checkpoints, no peer copy)
            hipStream_t s = split_ && il < split_ ? far_st() : nullptr;
            r.push_back({saved(ssm_)[il].p, saved(ssm_)[il].n, s}); r.push_back({saved(conv_)[il].p, saved(conv_)[il].n, s});
        }
    r.push_back({hpend_.p, hpend_.n});
    if (saved(pconv_).p) r.push_back({saved(pconv_).p, saved(pconv_).n, split_ && c_.ple_layer < split_ ? far_st() : nullptr});   // prepare_checkpoint() canonicalizes the active half
    if (ts_)
        for (StateRegion x : ts_->peer->state_regions()) { x.s = ts_->peer->st_; r.push_back(x); }
    return r;
}

// layer split: each layer's rows on its own card, copied on that card's stream (as state_regions)
std::vector<StateRegion> Qwen35::seq_regions(int n) {
    std::vector<StateRegion> r;
    if (kvh_ || ts_ || n < 0 || n > o_.n_ctx) return r;
    auto sv = [&](size_t il) -> hipStream_t { return split_ && (int) il < split_ ? far_st() : nullptr; };
    const size_t kb = (size_t) n * c_.n_head_kv * kv_rb_;
    for (size_t il = 0; il < kv_k_.size(); ++il)
        if (kv_k_[il].p) { r.push_back({kv_k_[il].p, kb, sv(il)}); r.push_back({kv_v_[il].p, kb, sv(il)}); }
    if (idx_on_) {
        const size_t DI = c_.idx_dim, P = c_.idx_pool;
        for (size_t il = 0; il < ik_.size(); ++il) if (ik_[il].p) r.push_back({ik_[il].p, (size_t) n * DI * 2, sv(il)});
        for (size_t il = 0; il < ip_.size(); ++il) if (ip_[il].p) r.push_back({ip_[il].p, (size_t) n / P * DI * 2, sv(il)});
    }
    return r;
}

// Only the pool that n cuts is read again (when its last row arrives; the complete ones came back pooled, and a later
// pool's position is recorded with its first row), but the whole prefix is cheap and leaves no stale position behind.
void Qwen35::seq_restored(int n) {
    pos_off_ = 0;
    q4_record_pool_positions(0, n);   // no table (a slot that has read no image, Qwen3.8): nothing to do
}

void Qwen35::commit_table_col(DevBuf & cl, int col, int lo, int hi) {
    const QwenConfig & c = c_;
    const size_t SV = c.ssm_state, Hv = c.ssm_v_heads, Hk = c.ssm_k_heads, NM = std::max((int) NMAX, (int) VMAX);
    std::vector<GdnCommitL> tab;
    for (int il = 0, r = 0; il < c.n_layer; ++il) {
        if (!c.is_recr[il]) continue;
        float * g = saved(gsv_).as<float>() + gsv_per_ * r;
        if (il >= lo && il < hi)
            tab.push_back({saved(ssm_)[il].as<float>(), saved(conv_)[il].as<float>(), saved(qkvs_).as<float>() + qkvs_per_ * r + col * qst_, g + col * Hk * SV,
                           g + NM * Hk * SV + col * Hv * SV, g + NM * (Hk * SV + Hv * SV) + (size_t) col * 2 * Hv});
        ++r;
    }
    cl.alloc(tab.size() * sizeof(GdnCommitL));
    G9_CK(hipMemcpy(cl.p, tab.data(), cl.n, hipMemcpyHostToDevice));
}

void Qwen35::commit_col(int s, int col, int a) {
    const QwenConfig & c = c_;
    if (a < 1 || a > vc_last_ || col + a > (int) vtoks_.size()) throw std::runtime_error("qwen35: commit_col");
    use_slot(s);
    if (nr_home_ > 0) {   // layer split: the home card's layers
        // the table names the chat's state buffers, and a banked step swaps them with the spare ones: a table for each
        DevBuf & cl = vcl_[{s + (int) park_.size() * (int) (bank(s).swaps & 1), col}];
        if (!cl.p) commit_table_col(cl, col, split_, c.n_layer);
        k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr_home_), 512, 0, st_>>>((const GdnCommitL *) cl.p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
            (int64_t) c.conv_dim() * (c.ssm_conv - 1), n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_);
    }
    if (split_) pipe_commit_far(s, col, a);
    else if (c.ple_layer >= 0) ple_commit(vtoks_.data() + col, a, col);
    dfl_feed(col, a, n_past_);
    n_past_ += a;
    kvh_flush();
}

void Qwen35::commit(int a) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.commit(a); }); return; }
    const QwenConfig & c = c_;
    if (a < 1 || a > last_n_) throw std::runtime_error("qwen35: commit count");
    const int64_t half = (int64_t) c.conv_dim() * (c.ssm_conv - 1);
    bool ple_done = false;
    auto run = [&](const DevBuf & cl, int nr) {
        if (nr > 0 && rs_gdn_commit(cl, nr, a)) return;   // rs_gdn.inc (G9_RS_GDN=1)
        if (q4_r17_commit() && nr > 0 && cl.p && !split_ && !comm_ && !rs_ &&
                !o_.reader && !kvh_ && !g_q4_slots && c.qwen4 && c.ple_layer >= 0 && c.ple_conv > 1 &&
                c.ple_ngram > 0 && saved(pconv_).p && saved(pn_).p && c.ssm_k_heads > 0 && c.ssm_v_heads > 0 &&
                c.ssm_state == 128 && c.ssm_conv == 4 && c.key_dim() == (int64_t) c.ssm_k_heads * 128 &&
                c.conv_dim() == (2ll * c.ssm_k_heads + c.ssm_v_heads) * 128 && a <= 8 && qst_ >= c.conv_dim()) {
            const int C = c.conv_dim(), HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
            float * h = saved(pconv_).as<float>();
            const int nb = 4 * c.ssm_v_heads + (C + 511) / 512 + 1;
            (void) saved(nr); const bool apart = beside_units() > 0 && bank_mode() != 2;
            const hipStream_t sv = apart ? beside_open(st_) : st_;
            Bank &bk = bank(slot_);
            const bool whole = bank_mode() && bk.n == a && a == last_n_ && bk.cnt == nr;
            bk.n = bk.cnt = 0;
            if (whole && bank_mode() == 1) {
                std::swap(saved(ssm_), bk.alt); std::swap(saved(cl_), bk.cl); ++bk.swaps;
                k_bank_commit<<<dim3(nb - 4 * c.ssm_v_heads, nr), 512, 0, sv>>>(saved(cl_).as<GdnCommitL>(), a, C, qst_, n_past_ & 1,
                    h + (size_t) pcp_ * HN * HW, saved(pn_).as<float>(), h + (size_t) (pcp_ ^ 1) * HN * HW, HW, HN);
                G9_CK(hipGetLastError()); if (apart) beside_sent();
                ple_done = true;
                return;
            }
            k_q4_r17_commit<<<dim3(nb, nr), 512, 0, sv>>>((const GdnCommitL *) cl.p, a, c.ssm_k_heads, c.ssm_v_heads,
                C, qst_, n_past_ & 1, h + (size_t) pcp_ * HN * HW, saved(pn_).as<float>(), h + (size_t) (pcp_ ^ 1) * HN * HW, HW, HN);
            G9_CK(hipGetLastError()); if (apart) beside_sent();
            if (whole) {   // G9_BANK=2
                static thread_local unsigned *bad = nullptr;
                if (!bad) { G9_CK(hipMalloc((void **) &bad, 4)); G9_CK(hipMemsetAsync(bad, 0, 4, st_)); }
                for (size_t i = 0; i < saved(ssm_).size(); ++i) if (saved(ssm_)[i].n) {
                    k_bank_cmp<<<(unsigned) (saved(ssm_)[i].n / 1024), 256, 0, st_>>>(saved(ssm_)[i].as<unsigned>(), bk.alt[i].as<unsigned>(), bad); bk.same += saved(ssm_)[i].n / 4; }
                unsigned n = 0; G9_CK(hipStreamSynchronize(st_)); G9_CK(hipMemcpy(&n, bad, 4, hipMemcpyDeviceToHost));
                if (n) { fprintf(stderr, "BANK words differ %u at width %d\n", n, a); throw std::runtime_error("bank"); }
                if (++bk.swaps % 100 == 0) fprintf(stderr, "BANK check %llu passes, %llu words equal\n", bk.swaps, bk.same);
            }
            static const int logged = fprintf(stderr, "qwen4: G9_R17_COMMIT=1 dispatched\n");
            (void) logged;
            ple_done = true;
            return;
        }
        if (nr > 0)
            k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr), 512, 0, st_>>>((const GdnCommitL *) cl.p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
                half, n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_ > 0 ? qst_ : (int64_t) c.conv_dim());
    };
    if (split_) { go_far(); run(alt_cl_, nr_far_); go_home(); }
    run(saved(cl_), nr_home_);
    if (ple_done) ple_advance(fwd_toks_.data(), a);
    else if (c.qwen4 && c.ple_layer >= 0) ple_commit(fwd_toks_.data(), a);
    dfl_feed(0, a, n_past_);
    n_past_ += a;
    last_n_ = 0;
    kvh_flush();
}

void Qwen35::mtp_fill_rank(const float * h, const int32_t * toks, int n, int pos0, const float * embd) {
    struct Fill { bool & b, was; ~Fill() { b = was; } } f{mtp_fill_, mtp_fill_};
    mtp_fill_ = true;
    mtp(h, toks, n, pos0, false, embd);
}

void Qwen35::mtp_fill(const float * h, const int32_t * toks, int n, int pos0, const float * embd) {
    static const bool on = !getenv("G9_MTP_FILL") || atoi(getenv("G9_MTP_FILL")) != 0;
    if (on) mtp_fill_rank(h, toks, n, pos0, embd);
    else mtp(h, toks, n, pos0, false, embd);
}

const float * Qwen35::mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    if (ts_fan()) {
        rs_mtp_tag(h); const rsm::Scope rs_mtp_clear;   // rs_mtp.inc
        return ts_run([=, v = mtp_vocab, fill = mtp_fill_](Qwen35 & r) {
            r.mtp_vocab = v;
            if (fill) { r.mtp_fill_rank(h, toks, n, pos0, embd); return (const float *) nullptr; }
            return r.mtp(h, toks, n, pos0, want_logits, embd);
        });
    }
    const QwenConfig & c = c_;
    const int E = c.n_embd, il = c.n_layer;
    if (c.qwen4) return q4_mtp(h, toks, n, pos0, want_logits, embd);
    if (!mtp_on_) throw std::runtime_error("qwen35: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen35: mtp 1..NMAX (prefill: chunk) pairs");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    mtp_upload(embd, n);
    const std::string nx = L(il, "nextn.");
    // concat [rms(e) * enorm, rms(h) * hnorm] (llama.cpp graph_mtp order)
    k_rmsnorm<256><<<n, 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), cat_.as<float>(), E, c.eps, E, 2 * E);
    h = ts_h(h, (size_t) n * E);
    k_rmsnorm<256><<<n, 256, 0, st_>>>(h, Vv(nx + "hnorm.weight"), cat_.as<float>() + E, E, c.eps, E, 2 * E);
    mv(nx + "eh_proj.weight", cat_.as<float>(), 2 * E, xres_[cur_].as<float>(), n);
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    norm_q8(nullptr, Vv(L(il, "attn_norm.weight")), n);
    layer_attn(il, pos4, n, pos0);
    if (mtp_fill_) return nullptr;
    ts_sum(t_.as<float>(), (size_t) n * E);
    norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), n);
    layer_ffn(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    norm_q8(t_.as<float>(), Vv(nx + "shared_head_norm.weight"), n);
    const float * hl = xn_.as<float>() + (size_t) (n - 1) * E;
    G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
    if (!want_logits || (ts_rank_ && !rs_)) return nullptr;
    if (rs_) return rs_draft_head(hl);
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const bool tied = f_.find("output.weight") == nullptr;
    return draft_head(M(tied ? "token_embd.weight" : "output.weight"), hl);
}

// A draft head cut to its first `cut` rows also scores the special tokens past them (<tool_call>, </think>, <|im_end|>: on Qwen4
// two groups of 64 rows near id 248000), written after the cut's logits: Ws = those rows, dtail_ = their ids. G9_DRAFT_SPECIAL=0,
// a layer, row or tensor split: false, the cut alone.
bool Qwen35::draft_special(const DevMat & Wo, int64_t cut, DevMat & Ws) {
    dtail_ = DraftTail();
    ds_n_ = 0;
    if (!draft_special_on() || split_ || rs_ || ts_ || comm_ || !Wo.quant() || Wo.L.n_mat != 1 || cut >= Wo.L.N) return false;
    dtail_ = draft_tail(spg_, cut, Wo.L.N);
    if (!dtail_.n) return false;
    Ws = Wo;
    Ws.L.N = dtail_.n;
    if (Wo.L.row) Ws.d += (size_t) dtail_.r0 * Wo.L.row_bytes;
    else { Ws.d += (size_t) (dtail_.r0 / 64) * Wo.L.rg_bytes; Ws.L.n_rg = (Ws.L.N + 63) / 64; }
    static const int logged = fprintf(stderr, "qwen35: draft head: ids below %lld and the special tokens' rows %d .. %d\n",
                                      (long long) cut, dtail_.r0, dtail_.r0 + dtail_.n - 1);
    (void) logged;
    return true;
}

// G9_DRAFT_SHORTLIST=1 (draft_short.h), one card: 1 bit a weight of the lm head beside it
void Qwen35::ds_init() {
    static const bool on = getenv("G9_DRAFT_SHORTLIST") && atoi(getenv("G9_DRAFT_SHORTLIST")) != 0;
    if (!on || !mtp_on_ || o_.share) return;
    const std::string name = f_.find("output.weight") ? "output.weight" : "token_embd.weight";
    const char * why = nullptr;
    if (split_ || rs_ || ts_ || comm_) why = "one card only";
    else if (!draft_short_ok(M(name))) why = "not an lm head it takes (Q4_K, Q5_K, Q6_K, Q8_0 or IQ4_XS, 2048 or 5120 wide)";
    const TensorInfo & t = f_.at(name);
    const size_t need = DraftShort::bytes(t.ne[1], t.ne[0]);
    if (!why && device_free_bytes() < need + (512u << 20)) why = "not enough free VRAM";
    if (why) { fprintf(stderr, "qwen35: draft shortlist off: %s\n", why); return; }
    draft_short_build(ds_, t.type, t.ne[0], t.ne[1], f_.data(t), st_);
    ds_w_ = M(name).d;
    if (getenv("G9_DRAFT_NEAR") && atoi(getenv("G9_DRAFT_NEAR")) && short330::mode() == 1 && ds_.V == 248320 && ds_.K == 2048) {
        gguf_init_params gp = {true, nullptr}; gguf_context * g = gguf_init_from_file(f_.path().c_str(), gp);
        const int64_t k = g ? gguf_find_key(g, "tokenizer.ggml.tokens") : -1;
        std::vector<std::string> words;
        if (k >= 0) for (size_t i = 0; i < gguf_get_arr_n(g, k); ++i) words.push_back(gguf_get_arr_str(g, k, i));
        if (g) gguf_free(g);
        if (!words.empty()) short330::near_build(words, ds_.tab.as<uint32_t>(), st_);
    }
    fprintf(stderr, "qwen35: draft shortlist: signs of %d rows, %.0f MiB of VRAM\n", ds_.V, need / 1048576.0);
}

// the draft logits of x (its q8_1 in q8_) from the shortlist, into mtplog_: ids below 98304 and the special tokens' rows when mtp_vocab is
// at most that, else the full vocabulary. False: not on
// Private single-owner 212 run. No changes to Qwen35's type or the native archive.
int short245(bool,const DraftShort &,const DevMat &,const float *,const void *,
             bool,int,int,float *,hipStream_t);
struct Ledger245 {
    const void *owner=nullptr;
    int mode=0; // 0 uninstrumented, 1 stock, 2 rebuilt control, 3 candidate, 4 proof
    int seed=0,start=0,one=0,extend=0,fill=0,reference=0,control=0,trial=0,proof=0,fallback=0;
    int pending=0,prior=1,rounds=0,drops=0,commits=0;
    bool borrowed=false,score=false,copied=false,pick=false,round_open=false,terminal=false;
    int counts[9]={}; int32_t winner[2]={};float value[2]={};
};
static thread_local Ledger245 book245;
static void require245(bool ok,const char *label){
    if(!ok){std::fprintf(stderr,"BAD_RERANK245 %s\n",label);throw std::runtime_error(label);}
}
extern "C" void begin245(const void *m,int hash){
    require245(!book245.owner,"245 stale request");
    const char *s=std::getenv("G9_RERANK245");
    if(!s || !std::strcmp(s,"off"))return;
    auto &z=book245;
    if(!std::strcmp(s,"stock"))z.mode=1;
    else if(!std::strcmp(s,"control"))z.mode=2;
    else if(!std::strcmp(s,"trial"))z.mode=3;
    else if(!std::strcmp(s,"proof") && hash)z.mode=4;
    else throw std::runtime_error("245 unsupported mode");
    require245(m!=nullptr,"245 owner");z.owner=m;
}
static void input245(const void *owner,const float *h,const float *seed,const float *held,
        const float *self,int n,int pos,int past,bool fill,bool logits){
    auto &z=book245;
    if(!z.mode)return;
    require245(z.owner==owner && !z.borrowed && !z.pick && !z.round_open && !z.copied &&
         !z.terminal && h && n>=1 && n<=8 && pos>=0 && fill!=logits,"245 callback state");
    if(z.pending){
        require245(!fill && h==self && n==1 && pos==past+z.pending,"245 self input");
        ++z.extend;
    }else{
        require245(n==z.prior && pos+n==past+1 && h==(z.rounds?held:seed),"245 retained input");
        if(!z.rounds)require245(n==1&&!fill,"245 seed");
        if(fill){++z.fill;z.copied=true;return;}
        if(!z.rounds)++z.seed;else ++z.start;
        z.one+=int(n==1);
    }
    z.borrowed=true;z.score=false;
}
extern "C" void pick245(const int32_t *ids,const float *values){
    auto &z=book245;
    if(!z.mode)return;
    require245(z.borrowed && z.score && !z.copied && ids && values,"245 missing score");
    if(z.pick){
        require245(!std::memcmp(z.winner,ids,sizeof(z.winner)) &&
                   !std::memcmp(z.value,values,sizeof(z.value)),"245 live top2");
        z.pick=false;++z.proof;
    }
    ++z.pending;z.borrowed=false;z.score=false;
    // the stopping rule reads first minus second: a guesser with its own sureness moves the second (the caller's own array, used by the rule only)
    static const float shift=getenv("G9_LEAD_SHIFT")?(float)atof(getenv("G9_LEAD_SHIFT")):0.f;
    if(shift!=0.f)const_cast<float*>(values)[1]-=shift;
}
extern "C" void round245(int width,int copy){
    auto &z=book245;
    if(!z.mode)return;
    require245(!z.borrowed && !z.pick && !z.round_open && !z.terminal &&
        width>=2 && width<=8 && z.copied==bool(copy) && z.pending==(copy?0:width-1),
        "245 round ledger");
    z.counts[width]+=z.pending;z.pending=0;z.copied=false;z.round_open=true;++z.rounds;
}
extern "C" void cancel245(){
    if(book245.mode){require245(book245.round_open,"245 cancel");++book245.drops;}
}
extern "C" void keep245(int keep,int end){
    if(!book245.mode)return;
    require245(book245.round_open && keep>=1 && keep<=8,"245 settlement");
    book245.prior=keep;book245.round_open=false;book245.terminal=end!=0;++book245.commits;
}
extern "C" void end245(int cycles,int cancelled){
    auto &z=book245;
    if(!z.mode)return;
    require245(!z.pending && !z.borrowed && !z.pick && !z.round_open && !z.copied &&
        z.terminal && z.drops==cancelled && z.seed==1 && z.commits==cycles &&
        z.rounds==cycles && z.seed+z.start+z.fill==cycles,"245 unfinished");
    std::fprintf(stderr,"RERANK245 %d %d %d %d %d %d %d %d %d %d %d %d %d",
        z.mode,z.seed,z.start,z.one,z.extend,z.fill,z.reference,z.control,z.trial,z.proof,
        z.fallback,z.drops,z.commits);
    for(int k=2;k<=8;++k)std::fprintf(stderr," %d",z.counts[k]);
    std::fprintf(stderr,"\n");
    z=Ledger245{};
}

bool Qwen35::ds_head(const DevMat & Wo, const float * x) {
    ds_n_ = 0;
    if (!ds_.tab.p || !mtp_short || Wo.d != ds_w_) return false;
    const bool cut = mtp_vocab > 0 && mtp_vocab <= DraftShort::CUT;
    const DraftTail t = cut && draft_special_on() ? draft_tail(spg_, DraftShort::CUT, ds_.V) : DraftTail();
    dtail_ = DraftTail();
    const bool eligible=o_.replicas==1 &&
        c_.qwen4 && (c_.n_layer==40 || c_.n_layer==48) && c_.hc==4 && c_.n_embd==2048 &&
        !split_ && !comm_ && !rs_ && !ts_fan() && !o_.reader && !o_.share &&
        !card_shared && !kvh_ && !g_q4_slots && !mtp_fill_ &&
        !cut && !t.n && ds_.V==248320 && ds_.K==2048 && ds_.groups()==970 &&
        x==xn_.as<float>() && q8_src_==x && q8_.p && q8_.n>=2304 && mtph_.n>=32768 &&
        mtplog_.n>=1940*4 && ds_.ids.n>=1940*4 && ds_.planes.n>=257*4 &&
        Wo.L.N==ds_.V && Wo.L.K==ds_.K && Wo.L.type==GGML_TYPE_Q6_K &&
        Wo.L.row && Wo.L.row_bytes==1680 && draft_short_ok(Wo);
    if(!book245.mode && short330::near_on()){   // a server: the table is in G9_DRAFT_NEAR's order, which only this scan knows
        if(!eligible)return false;
        mtp_nlog_=ds_n_=short245(true,ds_,Wo,x,q8_.p,cut,t.r0,t.n,mtplog_.as<float>(),st_);
    }else if(!book245.mode){
        mtp_nlog_ = ds_n_ = draft_short(ds_, Wo, x, q8_.p, cut, t.r0, t.n, mtplog_.as<float>(), st_);
    }else{
        auto &z=book245;
        require245(z.owner==this && z.borrowed && !z.score && !z.pick,"245 doubled score");
        z.score=true;
        if((z.mode==1 || !eligible) && short330::near_on())throw std::runtime_error("G9_DRAFT_NEAR: another guess path");
        if(z.mode==1 || !eligible){
            z.fallback+=int(!eligible);++z.reference;
            mtp_nlog_ = ds_n_ = draft_short(ds_, Wo, x, q8_.p, cut, t.r0, t.n, mtplog_.as<float>(), st_);
        }else{
            auto alternate=[&](bool quad){
                mtp_nlog_=ds_n_=short245(quad,ds_,Wo,x,q8_.p,cut,t.r0,t.n,mtplog_.as<float>(),st_);
                require245(ds_n_==2*short330::draft_groups(),"245 candidate count");
                if(quad)++z.trial;else ++z.control;
            };
            if(z.mode==4){
                                // Same paid MTP result throughout. Never invoke mtp() a second time.
                ++z.reference;
                mtp_nlog_ = ds_n_ = draft_short(ds_, Wo, x, q8_.p, cut, t.r0, t.n, mtplog_.as<float>(), st_);
                require245(ds_n_==1940 && mtp_nlog_==1940,"245 archive count");
                struct Snapshot245 {
                    int32_t ids[1940];float logits[1940];
                    uint32_t planes[257], h[8192], x[2048], y[576];
                };
                static_assert(sizeof(Snapshot245)==(3880+257+8192+2048+576)*4);
                Snapshot245 ref,check;
                auto snapshot=[&](Snapshot245 &v){
                    auto transfer=[&](void *p,const void *d,size_t n){
                        G9_CK(hipMemcpyAsync(p,d,n,hipMemcpyDeviceToHost,st_));
                    };
                    transfer(v.ids,ds_.ids.p,sizeof(v.ids));
                    transfer(v.logits,mtplog_.p,sizeof(v.logits));
                    transfer(v.planes,ds_.planes.p,sizeof(v.planes));
                    transfer(v.h,mtph_.p,sizeof(v.h));
                    transfer(v.x,x,sizeof(v.x));
                    transfer(v.y,q8_.p,sizeof(v.y));
                    G9_CK(hipStreamSynchronize(st_));
                };
                auto compare_winners=[&](const Snapshot245 &v){
                    int lead=-1,second=-1;
                    auto above=[&](int i,int j){
                        return j<0 || v.logits[i]>v.logits[j] ||
                            (v.logits[i]==v.logits[j] && v.ids[i]<v.ids[j]);
                    };
                    for(int i=0;i<1940;++i){
                        int id=v.ids[i];
                        require245(id>=0 && id<248320 && std::isfinite(v.logits[i]),"245 invalid score");
                        int group=id<98304 ? id%384 : 384+(id-98304)%586;
                        require245(group==i/2 && (!(i&1) || id!=v.ids[i-1]),"245 group or duplicate");
                        if(above(i,lead)){second=lead;lead=i;}else if(above(i,second))second=i;
                    }
                    int result[2]={v.ids[lead],v.ids[second]};
                    float score[2]={v.logits[lead],v.logits[second]};
                    int32_t ids[2];float values[2];
                    topk_rows(mtplog_.as<float>(),0,1,2,ids,values,ds_n_);
                    require245(!std::memcmp(ids,result,sizeof(result)) &&
                               !std::memcmp(values,score,sizeof(score)),"245 ID tie or top2 value");
                };
                snapshot(ref);
                compare_winners(ref);
                topk_rows(mtplog_.as<float>(),0,1,2,z.winner,z.value,ds_n_);
                for(int candidate=0;candidate<2;++candidate){
                    // Zero is a legal address if a sign write goes missing.
                    G9_CK(hipMemsetAsync(ds_.ids.p,0,sizeof(ref.ids),st_));
                    G9_CK(hipMemsetAsync(mtplog_.p,255,sizeof(ref.logits),st_));
                    G9_CK(hipMemsetAsync(ds_.planes.p,255,sizeof(ref.planes),st_));
                    alternate(candidate!=0);
                    snapshot(check);
                    if(std::memcmp(&ref,&check,sizeof(ref))){
                        for(int i=0;i<1940;++i)if(check.ids[i]!=ref.ids[i] ||
                                std::memcmp(check.logits+i,ref.logits+i,4)){
                            std::fprintf(stderr,"BAD_RERANK245 candidate=%d call=%d row=%d\n",
                                candidate,z.reference,i);break;
                        }
                        throw std::runtime_error("245 candidate, planes or input bytes");
                    }
                    compare_winners(check);
                }
                z.pick=true;

            }else alternate(z.mode==3);
        }
    }

    return true;
}

// the draft lm_head on one row x (any model's MTP): mtp_vocab > 0 scores only the first rows of the same matrix
// (ids 0 .. mtp_vocab - 1, BPE merge order: the frequent tokens) - quantized (ROW: exact count, v4: whole 64-row
// groups) or float (v4). mtp_nlog() = the logits written, for the draft top-k.
const float * Qwen35::draft_head(const DevMat & Wo, const float * x) {
    const int64_t E = Wo.L.K;
    if (ds_.tab.p && mtp_short) {
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
        if (ds_head(Wo, x)) return mtplog_.as<float>();
    }
    DevMat Wr = Wo;
    if (mtp_vocab > 0 && Wo.L.n_mat == 1 && mtp_vocab < Wo.L.N) {
        if (Wr.L.row) Wr.L.N = mtp_vocab;
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
    }
    mtp_nlog_ = (int) Wr.L.N;
    DevMat Ws;
    const bool sp = draft_special(Wo, Wr.L.N, Ws);
    if (!Wr.quant()) { mv_f32(Wr, 0, x, E, mtplog_.as<float>(), Wr.L.N, 1, st_); return mtplog_.as<float>(); }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
    mvq(Wr, mtplog_.as<float>());
    if (sp) { mvq(Ws, mtplog_.as<float>() + mtp_nlog_); mtp_nlog_ += dtail_.n; }
    return mtplog_.as<float>();
}

// top-K, two passes of the same kernel: blocks of 1024 threads x P values held in registers, K rounds of a block
// argmax (ties: the lower id), the winner knocked out each round. Pass 1: 4096 logits a block -> K candidates a block;
// pass 2: one block over those (<= 61 x 64 for 248320 logits).
template <int P>
__global__ void __launch_bounds__(1024) k_topk(const float * __restrict__ x, int64_t xs, const int * __restrict__ xi, int n, int K,
                                               float * __restrict__ ov, int * __restrict__ oi, int os) {
    x += blockIdx.y * xs; if (xi) xi += blockIdx.y * xs;   // blockIdx.y: the row
    ov += (size_t) blockIdx.y * os; oi += (size_t) blockIdx.y * os;
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, base = blockIdx.x * 1024 * P;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        v[p] = i < n ? x[i] : -INFINITY; id[p] = i < n ? (xi ? xi[i] : i) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ov[blockIdx.x * K + k] = bv; oi[blockIdx.x * K + k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

void Qwen35::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 0, 1, K, ids, vals); }

// row split: two halves' top-K tables (topk_enqueue's layout, rows' own indices) -> the whole rows' (the larger value first, the lower id on ties)
void Qwen35::rs_merge(const float * va, const float * vb, int nrows, int K, int32_t * ids, float * vals) {
    const int32_t * ia = (const int32_t *) (va + 512), * ib = (const int32_t *) (vb + 512);
    for (int q = 0; q < nrows; ++q)
        for (int k = 0, a = q * K, b = q * K; k < K; ++k) {
            const int da = rs_id(0, ia[a]), db = rs_id(1, ib[b]);
            const bool first = va[a] > vb[b] || (va[a] == vb[b] && da < db);
            vals[q * K + k] = first ? va[a] : vb[b];
            ids[q * K + k] = first ? da : db;
            if (first) ++a; else ++b;
        }
}

void Qwen35::topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv) {
    if (ts_fan() && rs_) {   // each card's top K of its half rows, merged (the larger value first, the lower id on ties)
        const bool mtp = src >= mtplog_.as<float>() && src < mtplog_.as<float>() + mtplog_.n / 4;
        const int64_t off = src - (mtp ? mtplog_ : logits_).as<float>(), h = c_.n_vocab / 2;
        const int hn = nv > 0 && nv < c_.n_vocab ? nv / 2 : (int) h;   // nv: q4_mtp's reduced count
        ts_run([=](Qwen35 & r) {
            r.topk_enqueue((mtp ? r.mtplog_ : r.logits_).as<float>() + off + r.ts_rank_ * h, stride, nrows, K, r.tk_host_, hn);
            G9_CK(hipStreamSynchronize(r.st_));
        });
        rs_merge(tk_host_, ts_->peer->tk_host_, nrows, K, ids, vals);
        return;
    }
    if(redo330){const int n=redo330;redo330=0;mv("output.weight",xn_.as<float>(),c_.n_embd,logits_.as<float>(),n);}
    if(seen330.n){
        auto&z=seen330;const int n330=z.n;z.n=0;
        const bool clean=short330::mode()==1;
        if(src!=logits_.as<float>()){ if(clean)throw std::runtime_error("short330: another reader of the logits"); }
        else {
            if(clean&&(K!=2||nrows!=n330||nv))throw std::runtime_error("short330: reader shape");
            if(!clean)topk_enqueue(src,stride,nrows,K,tk_host_,nv);
            if(!(clean&&(poll330()&2)&&spin330(short330::landed)))G9_CK(hipStreamSynchronize(st_));
            wait_check();
            float v330[16];int i330[16],len[8];short330::collect(n330,v330,i330,len);bool over=false;
            for(int r=0;r<n330;++r){z.longest=std::max<long>(z.longest,len[r]);z.total+=len[r];over|=len[r]>short330::cap();}
            z.over+=over;
            if(!clean&&!over&&K==2&&nrows==n330)for(int r=0;r<2*n330;++r){
                z.bad_id+=((const int*)(tk_host_+512))[r]!=i330[r];
                if(((const int*)(tk_host_+512))[r]!=i330[r]){fprintf(stderr,"SHORT330 place %d of row %d: full %d %.6f, short %d %.6f\n",r&1,r/2,((const int*)(tk_host_+512))[r],((const float*)tk_host_)[r],i330[r],v330[r]);short330::explain(r/2,((const int*)(tk_host_+512))[r],((const float*)tk_host_)[r],st_);}
                z.bad_bits+=memcmp(tk_host_+r,v330+r,4)!=0;
            }
            if(clean&&over)mv("output.weight",xn_.as<float>(),c_.n_embd,logits_.as<float>(),n330);
            else{memcpy(vals,clean?v330:tk_host_,(size_t)nrows*K*4);memcpy(ids,clean?(const void*)i330:(const void*)(tk_host_+512),(size_t)nrows*K*4);return;}
        }
    }
    const bool watch330=(poll330()&1)&&near330&&tk_mapped_&&K==2&&nrows==1&&nv>0&&nv==ds_n_&&src==mtplog_.as<float>();
    if(watch330){for(int i=0;i<2;++i)((uint32_t*)tk_host_)[i]=((uint32_t*)tk_host_)[512+i]=EMPTY330;std::atomic_thread_fence(std::memory_order_seq_cst);}
    topk_enqueue(src, stride, nrows, K, tk_host_, nv);
    clk330.mark(4);
    if(!(watch330&&spin330([&]{return filled330(tk_host_,2)&&filled330(tk_host_+512,2);})))G9_CK(hipStreamSynchronize(st_));
    clk330.mark(5);clk330.mark(0);
    wait_check();
    memcpy(vals, tk_host_, (size_t) nrows * K * 4); memcpy(ids, tk_host_ + 512, (size_t) nrows * K * 4);
    if (nv > 0 && nv == mtp_nlog_ && dtail_.n) for (int i = 0; i < nrows * K; ++i) ids[i] = dtail_.id(ids[i]);   // a cut draft head's rows
}

// the K largest of each row into host (pinned: values at 0, ids at 512, [row][K]), queued on the stream
// Only the last pass, over 61 groups of two finalists from the ordinary first pass.
namespace vocab_select {
static thread_local unsigned count=0, checked=0;
struct Item { float v; int i; };
static __device__ __forceinline__ Item better(Item a, Item b){
    return b.v>a.v||(b.v==a.v&&b.i<a.i)?b:a;
}
__global__ void __launch_bounds__(64) finish(const float* v,const int* id,
                 float* out,int* ids,const float* ref,const int* refid){
    const int lane=threadIdx.x, row=blockIdx.x, base=row*122;
    Item lo={v[base+lane],id[base+lane]};
    Item hi=lane<58?Item{v[base+64+lane],id[base+64+lane]}:Item{-INFINITY,0x7fffffff};
#pragma unroll
    for(int k=0;k<2;++k){
        Item a=lo,b=hi;
#pragma unroll
        for(int off=32;off;off>>=1){
            Item ax={__shfl_xor(a.v,off,64),__shfl_xor(a.i,off,64)};
            Item bx={__shfl_xor(b.v,off,64),__shfl_xor(b.i,off,64)};
            a=better(a,ax);b=better(b,bx);
        }
        // All other waves only compare -infinity, INT_MAX sentinels.
        Item best=better(a,b);
        if(!lane){
            const unsigned z=2*row+k;
            if(ref&&(__float_as_uint(ref[z])!=__float_as_uint(best.v)||refid[z]!=best.i))__builtin_trap();
            out[z]=best.v;ids[z]=best.i;
        }
        const int win=__shfl(best.i,0,64);
        if(lo.i==win)lo.v=-INFINITY;
        if(hi.i==win)hi.v=-INFINITY;
    }
}
}

void Qwen35::topk_enqueue(const float * src, int64_t stride, int nrows, int K, float * host, int nv) {
    if (K < 1 || K > 64 || nrows < 1 || nrows * K > 512) throw std::runtime_error("qwen35: top-k 1..64, rows x K <= 512");
    if (nv > 0 && nv == ds_n_ && nrows == 1 && src == mtplog_.as<float>()) {   // a shortlist: one block over the kept rows' logits, their ids beside them
        if (K > nv) throw std::runtime_error("qwen35: top-k of a draft shortlist");
        const bool dir = tk_mapped_ && host == tk_host_ && K <= 2;
        float * fv = dir ? tk_mapped_ : tkv_.as<float>(); int * fi = dir ? (int *) (tk_mapped_ + 512) : (int *) tki_.p;
        k_topk<4><<<1, 1024, 0, st_>>>(src, 0, ds_.ids.as<int>(), nv, K, fv, fi, K);
        if (dir) return;
        G9_CK(hipMemcpyAsync(host, fv, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipMemcpyAsync(host + 512, fi, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        return;
    }
    const int n = nv > 0 && nv < c_.n_vocab ? nv : c_.n_vocab, nb = (n + 4095) / 4096, m = nb * K;
    if (m > 4096 * 4) throw std::runtime_error("qwen35: top-k pass 2 too large");
    float * cv = tkv_.as<float>(); int * ci = (int *) tki_.p;
    // all rows in one launch a pass; pass 2 writes after the rows' candidates (rows x K <= 512: the buffers hold 512 a block + 512)
    // Only the final 1-block pass benefits. rv[16], ri[16], win are fixed LDS.
    const size_t top_sm = r19_lds(nrows == 1 && n == 248320 ? 12 : 0, 1024, 132);
    k_topk<4><<<dim3(nb, nrows), 1024, 0, st_>>>(src, stride, nullptr, n, K, cv, ci, m);
    float * fv = cv + (size_t) nrows * m; int * fi = ci + (size_t) nrows * m;
    // Each final winner is stored once. For greedy/verify and draft
    // top-2, let pass two publish into coherent host memory directly.
    // topk_rows synchronizes this stream before the CPU reads the result.
    // Graph and batched queues use different buffers and keep their copies.
    const bool direct = tk_mapped_ && host == tk_host_ && K <= 2;
    if (direct) { fv = tk_mapped_; fi = (int *) (tk_mapped_ + 512); }
    if (getenv("G9_LAB_VOCAB_TOP2") && K==2 && nrows>=2 && nrows<=8 && nrows!=7 &&
        host==tk_host_ && m==122 && n==248320 && stride==n && src==logits_.as<float>() &&
        !rs_ && !comm_ && !split_ && !g_q4_slots && o_.n_slots==1) {
        const bool audit=getenv("G9_LAB_COMPARE40")!=nullptr;
        // tkv/tki each have (nb+1)*512 entries. Skip the existing direct or staged result.
        const int scratch=nrows*m+16;
        float *ref=cv+scratch;int *refid=ci+scratch;
        if(audit){
            k_topk<4><<<dim3(1,nrows),1024,top_sm,st_>>>(cv,m,ci,m,K,ref,refid,K);
            G9_CK(hipGetLastError());
            vocab_select::checked+=nrows;
        }
        vocab_select::finish<<<nrows,64,0,st_>>>(cv,ci,fv,fi,audit?ref:nullptr,audit?refid:nullptr);
        G9_CK(hipGetLastError());
        ++vocab_select::count;
    } else if (m <= 4096) k_topk<4><<<dim3(1, nrows), 1024, top_sm, st_>>>(cv, m, ci, m, K, fv, fi, K);
    else k_topk<16><<<dim3(1, nrows), 1024, 0, st_>>>(cv, m, ci, m, K, fv, fi, K);
    if (direct) return;
    G9_CK(hipMemcpyAsync(host, fv, (size_t) nrows * K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(host + 512, fi, (size_t) nrows * K * 4, hipMemcpyDeviceToHost, st_));
}

// a few logits of each row by id, straight to mapped host memory
__global__ void k_gather(const float * __restrict__ x, int64_t xs, const int * __restrict__ ids, int n, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[(size_t) blockIdx.y * n + i] = x[blockIdx.y * xs + ids[i]];
}

const float * Qwen35::gather_rows(const float * src, int64_t stride, int nrows, const int32_t * ids, int n) {
    if (rs_ || n < 1 || n > GATHER || nrows < 1 || nrows > NMAX) return nullptr;
    for (int i = 0; i < n; ++i) if (ids[i] < 0 || ids[i] >= c_.n_vocab) return nullptr;
    if (!ga_host_) {
        float * host = nullptr;
        if (hipHostMalloc((void **) &host, (size_t) (NMAX + 1) * GATHER * 4, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
        if (hipHostGetDevicePointer((void **) &ga_mapped_, host, 0) != hipSuccess) { (void) hipHostFree(host); return nullptr; }
        ga_host_ = host;
    }
    memcpy(ga_host_, ids, (size_t) n * 4);
    k_gather<<<dim3((n + 255) / 256, nrows), 256, 0, st_>>>(src, stride, (const int *) ga_mapped_, n, ga_mapped_ + GATHER);
    return ga_host_ + GATHER;
}

void Qwen35::mtp_upload(const float * rows, int n) {
    const size_t bytes = (size_t) n * c_.n_embd * 4;
    // Large Qwen4 prefill uploads from a pageable vector can leave USERPTR ranges
    // that stall unrelated decode work during compaction. Reuse the split prefill ring.
    near330=nullptr;
    static const bool direct=getenv("G9_NEAR330")&&atoi(getenv("G9_NEAR330"));
    if(direct&&n<=2&&c_.qwen4&&gq_<0){   // the card reads one or two rows straight from pinned memory; 64 rows of two before a reuse, and a round waits long before
        static thread_local float* ring=nullptr;static thread_local unsigned at=0;const size_t row=2*(size_t)c_.n_embd;
        if(!ring)G9_CK(hipHostMalloc((void**)&ring,64*row*4,hipHostMallocDefault));
        float* p=ring+(at++&63)*row;memcpy(p,rows,bytes);near330=p;return;
    }
    if (n <= NMAX || (!split_ && !c_.qwen4)) {
        G9_CK(hipMemcpyAsync(mtpe_.p, up_rows(rows, n), bytes, hipMemcpyHostToDevice, st_));
        return;
    }
    if (!mpin_[0] && mpi_ >= 0) {
        if (pin_upload_pair(mpin_, (size_t) std::max(NMAX, pm_) * c_.n_embd * 4)) {
            for (auto & ev : mpev_) {
                G9_CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
                G9_CK(hipEventRecord(ev, st_));
            }
        } else {
            fprintf(stderr, "MTP upload: pinned staging unavailable, using small pageable copies\n");
            mpi_ = -1;  // avoid retrying on every chunk
        }
    }
    if (mpi_ < 0) return upload_pageable(mtpe_.p, rows, bytes, st_);
    mpi_ ^= 1;
    G9_CK(hipEventSynchronize(mpev_[mpi_]));   // its upload two prefill chunks ago
    memcpy(mpin_[mpi_], rows, bytes);
    G9_CK(hipMemcpyAsync(mtpe_.p, mpin_[mpi_], bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(mpev_[mpi_], st_));
}

const float * Qwen35::up_rows(const float * rows, int n) {
    if (gq_ < 0) return rows;
    memcpy(gin_[gq_], rows, (size_t) n * c_.n_embd * 4);   // the group's last upload from it finished (its end waited)
    return gin_[gq_];
}

void Qwen35::decode_batch_begin(int g, const int * slots, const int32_t * toks, int B, int K) {
    if (ts_) throw std::runtime_error("qwen35: decode_batch_begin with tensor split");
    if (g < 0 || g > 1 || B < 1 || B > BMAX || K < 1 || K > 64 || B * K > 512) throw std::runtime_error("qwen35: decode_batch_begin arguments");
    if (!gev_[g]) {   // on the home card (current between calls)
        glog_[g].alloc((size_t) BMAX * c_.n_vocab * 4);
        G9_CK(hipHostMalloc((void **) &gtk_[g], 1024 * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &gin_[g], (size_t) BMAX * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&gev_[g], hipEventDisableTiming));
    }
    std::swap(logits_, glog_[g]);   // decode / decode_batch write logits_: this group's buffer
    gq_ = g;
    try {
        const float * rows;
        if (B == 1) { use_slot(slots[0]); rows = decode(toks[0]); }
        else rows = decode_batch(slots, toks, B);
        if (mtp_on_) {   // the other group's step reuses the model's h rows
            if (!gh_[g].n) gh_[g].alloc((size_t) BMAX * h_width() * 4);
            G9_CK(hipMemcpyAsync(gh_[g].p, h_dec(0), (size_t) B * h_width() * 4, hipMemcpyDeviceToDevice, st_));
        }
        topk_enqueue(rows, c_.n_vocab, B, K, gtk_[g]);
    } catch (...) { gq_ = -1; std::swap(logits_, glog_[g]); throw; }
    gq_ = -1;
    G9_CK(hipEventRecord(gev_[g], st_));
    std::swap(logits_, glog_[g]);
    gB_[g] = B; gK_[g] = K;
}

const float * Qwen35::decode_batch_end(int g, int32_t * ids, float * vals) {
    if (g < 0 || g > 1 || !gB_[g]) throw std::runtime_error("qwen35: decode_batch_end without a begin");
    G9_CK(hipEventSynchronize(gev_[g]));
    wait_check();
    memcpy(vals, gtk_[g], (size_t) gB_[g] * gK_[g] * 4); memcpy(ids, gtk_[g] + 512, (size_t) gB_[g] * gK_[g] * 4);
    gB_[g] = 0;
    return glog_[g].as<float>();
}

void Qwen35::rs_lm(const float * x, float * out, int nt, int64_t ids) {
    DevMat W = M(f_.find("output.weight") ? "output.weight" : "token_embd.weight");
    const int64_t V = c_.n_vocab;
    if (nt > mv_cols_ || 2 * W.L.N != V || !W.quant()) throw std::runtime_error("row split: lm head");
    if (ids > 0 && ids < V && ids % (2 * RS_RUN) == 0) { W.L.N = ids / 2; if (!W.L.row) W.L.n_rg = W.L.N / 64; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, W.L.K, nt, st_); q8_src_ = x; }
    mv_q8(W, 0, q8_.p, W.L.K / QK8, out + ts_rank_ * (V / 2), V, nt, st_);
}

void Qwen35::rs_row(bool mtp, int64_t off, float * out) const {
    const int64_t h = c_.n_vocab / 2, o = ts_rank_ * h;
    std::vector<float> v((size_t) h);
    G9_CK(hipMemcpyAsync(v.data(), (mtp ? mtplog_ : logits_).as<float>() + off + o, (size_t) h * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int64_t j = 0; j < h; j += RS_RUN) memcpy(out + rs_id(ts_rank_, (int) j), v.data() + j, RS_RUN * 4);
}

void Qwen35::row_to_host(const float * row, float * out) const {
    if (ts_fan() && rs_) {
        const bool mtp = row >= mtplog_.as<float>() && row < mtplog_.as<float>() + mtplog_.n / 4;
        const int64_t off = row - (mtp ? mtplog_ : logits_).as<float>();
        const_cast<Qwen35 *>(this)->ts_run([=](Qwen35 & r) { r.rs_row(mtp, off, out); });
        return;
    }
    G9_CK(hipMemcpyAsync(out, row, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
}

void Qwen35::logits_to_host(float * out) const {
    if (rs_) { row_to_host(logits_.as<float>(), out); return; }
    G9_CK(hipMemcpyAsync(out, logits_.p, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
}

#include "qwen4_host.inc"
#include "qwen4_chain.inc"   // the plain step on two queues (G9_Q4_CHAIN)
#include "qwen4_qsa.inc"
#include "qwen4_batch.inc"
#include "qwen4_verify_batch.inc"
#include "qwen4_pipe_verify.inc"
#include "qwen4_vision.inc"
#include "qwen4_ple_checkpoint.inc"
#include "qwen4_dflash.inc"
#include "rsplit27.inc"
#include "../qwen4-35b-a3b/rs_out.inc"

} // namespace g9
