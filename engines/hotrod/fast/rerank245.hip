// The draft head's shortlist (draft_short.h). The idea - signs only for every row, exact logits for about 2,000 - and the sign
// table with mean |w| a row are from llamacpp-gfx906-furnace (MIT, Copyright (c) 2023-2026 The ggml authors),
// ggml/src/ggml-cuda/mtp-shortlist.cu. Different here: the head input is cut to 4 bits, so a row's score is 4 and + popcount
// a 32-weight word instead of 8 table reads; the cut draft vocabulary has its own groups, a prefix of the table; the
// kept rows are read from the packed lm head as it is.
#include "common.cuh"
#include "vecdotq.cuh"
#include "draft_short.h"
#include "short330.h"
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace g9 {
namespace {

#define DS_GAS __attribute__((address_space(1)))
#define DS_CAS __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads
typedef uint32_t ds_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t ds_u4a __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t ds_u16 __attribute__((ext_vector_type(16)));
constexpr int BITS = DraftShort::BITS, GRP = DraftShort::GRP, KEEP = DraftShort::KEEP;
constexpr float DS_CLIP = 3.0f;   // the largest input kept, in rms (a few head inputs are 9 to 27 rms: they would leave the rest no bits)

// x -> BITS-bit integers q = round(x (2^(BITS - 1) - 1) / min(max |x|, DS_CLIP rms)), clamped; plane b of word w = bit b of its 32 values
__global__ void __launch_bounds__(256) k_ds_planes(const float * __restrict__ x, uint32_t * __restrict__ pl, int K) {
    __shared__ float sm[256], sq[256];
    __shared__ int si[256];
    const int w = threadIdx.x, nw = K / 32;
    float v[32], m = 0.0f, s = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    if (w < nw)
        for (int i = 0; i < 32; ++i) { v[i] = x[w * 32 + i]; m = fmaxf(m, fabsf(v[i])); s += v[i] * v[i]; }
    sm[w] = m; sq[w] = s;
    __syncthreads();
    m = 0.0f; s = 0.0f;
    for (int i = 0; i < nw; ++i) { m = fmaxf(m, sm[i]); s += sq[i]; }
    m = fminf(m, DS_CLIP * sqrtf(s / (float) K));
    constexpr int H = 1 << (BITS - 1);
    const float f = m > 0.0f ? (float) (H - 1) / m : 0.0f;
    int sum = 0;
    uint32_t p[BITS] = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = min(max((int) rintf(v[i] * f), -H), H - 1);
        sum += q;
#pragma unroll
        for (int b = 0; b < BITS; ++b) p[b] |= (uint32_t) (q >> b & 1) << i;
    }
    if (w < nw)
        for (int b = 0; b < BITS; ++b) pl[w * BITS + b] = p[b];
    si[w] = sum;
    __syncthreads();
    if (w == 0) {
        int t = 0;
        for (int i = 0; i < nw; ++i) t += si[i];
        pl[nw * BITS] = (uint32_t) t;
    }
}

// a wave a group of 256 rows, 4 rows a lane. score = mean |w| x (2 sum of q where the sign bit is set - sum of q). Eight words
// are read ahead of the eight being counted
template <int NW>
__global__ void __launch_bounds__(64) k_ds_signs(const uint32_t * __restrict__ tab, const uint32_t * __restrict__ planes, int V,
        int * __restrict__ ids) {
    static_assert(NW % 16 == 0 && BITS == 4 && GRP == 256);
    const int lane = threadIdx.x, g = blockIdx.x;
    const DS_GAS ds_u4 * t = (const DS_GAS ds_u4 *) (tab + (size_t) g * GRP) + lane;
    const size_t st = (size_t) V / 4;   // a word's rows, in ds_u4
    const DS_CAS ds_u16 * pp = (const DS_CAS ds_u16 *) planes;
    int c[4][BITS] = {};
    ds_u4 a[8], b[8];
    auto load = [&](ds_u4 (&d)[8], int w) {
#pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = __builtin_nontemporal_load(t + (size_t) (w + i) * st);
    };
    auto count = [&](const ds_u4 (&d)[8], int w) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const ds_u16 p = pp[w / 4 + h];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int k = 0; k < BITS; ++k) c[r][k] += __builtin_popcount(d[4 * h + i][r] & p[4 * i + k]);
        }
    };
    load(a, 0);
    for (int w = 0;; w += 16) {
        load(b, w + 8);
        count(a, w);
        if (w + 16 < NW) load(a, w + 16);
        count(b, w + 8);
        if (w + 16 >= NW) break;
    }
    const int sum = (int) ((const DS_CAS uint32_t *) planes)[NW * BITS];
    const DS_GAS float * sc = (const DS_GAS float *) (t + (size_t) NW * st);
    float v[4]; int id[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        id[r] = DraftShort::id(V, g, lane * 4 + r);
        v[r] = sc[r] * (float) (2 * (c[r][0] + 2 * c[r][1] + 4 * c[r][2] - 8 * c[r][3]) - sum);
    }
#pragma unroll
    for (int k = 0; k < KEEP; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int r = 1; r < 4; ++r) if (v[r] > bv) { bv = v[r]; bi = id[r]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) ids[g * KEEP + k] = bi;
#pragma unroll
        for (int r = 0; r < 4; ++r) if (id[r] == bi) v[r] = -INFINITY;
    }
}

template <ggml_type T> struct DQ;
#define DS_T(T, BLK, VD, VDR) template <> struct DQ<T> { static constexpr int bs = sizeof(BLK), qk = ggml_cuda_type_traits<T>::qk; \
    static __device__ __forceinline__ float dot(const void * x, const block_q8_1 * y) { float s = 0.0f; \
        _Pragma("unroll") for (int k = 0; k < ggml_cuda_type_traits<T>::qi; k += VDR) s += VD(x, y, 0, k); return s; } };
DS_T(GGML_TYPE_Q4_K,   block_q4_K,   vec_dot_q4_K_q8_1,   VDR_Q4_K_Q8_1_MMVQ)
DS_T(GGML_TYPE_Q5_K,   block_q5_K,   vec_dot_q5_K_q8_1,   VDR_Q5_K_Q8_1_MMVQ)
DS_T(GGML_TYPE_Q6_K,   block_q6_K,   vec_dot_q6_K_q8_1,   VDR_Q6_K_Q8_1_MMVQ)
DS_T(GGML_TYPE_IQ4_XS, block_iq4_xs, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
#undef DS_T
// vec_dot_q8_0_q8_1's sums with the 32 bytes, which start in the middle of a dword, joined from registers
template <> struct DQ<GGML_TYPE_Q8_0> { static constexpr int bs = sizeof(block_q8_0), qk = QK8_0;
    static __device__ __forceinline__ float dot(const uint32_t * x, const block_q8_1 * y) {
        const float d = __half2float(*(const half *) x), dy = __half2float(y->ds.x);
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            int a = 0;
#pragma unroll
            for (int i = k; i < k + 2; ++i) a = ggml_cuda_dp4a((int) (x[i] >> 16 | x[i + 1] << 16), *(const int *) (y->qs + 4 * i), a);
            s += d * dy * (float) a;
        }
        return s;
    }
};

// out[i] = row ids[i] of W . y for i < n, then rows r0 .. (their ids added to ids) up to n + nr: a lane a row, the row's superblocks
// dealt out to S waves. V4: v4 (64 rows side by side,
// quads then dwords: repack.h), else the file's rows
template <ggml_type T, bool V4, int S>
__global__ void __launch_bounds__(64 * S) k_ds_rows(const uint8_t * __restrict__ W, const block_q8_1 * __restrict__ y, int * __restrict__ ids, int n, int r0, int nr,
        size_t pitch, int nsb, float * __restrict__ out) {
    constexpr int G = DQ<T>::bs % 4 == 0 ? 1 : 2, NW = G * DQ<T>::bs / 4, Q = NW / 4, R = NW % 4, BPQ = DQ<T>::qk / QK8_1;
    static_assert(G * DQ<T>::bs % 4 == 0);
    __shared__ float red[S][64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, i = blockIdx.x * 64 + lane, r = i < n ? ids[i] : i < n + nr ? r0 + i - n : ids[0];
    const uint8_t * base = W + (size_t) (V4 ? r / 64 : r) * pitch;   // pitch: a 64-row group (V4) or a row
    const int l = r % 64;
    float acc = 0.0f;
    for (int j = wave; j < nsb; j += S) {
        uint32_t w[NW];
        const uint8_t * sb = base + (size_t) j * NW * (V4 ? 256 : 4);
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const ds_u4a v = *(const DS_GAS ds_u4a *) (sb + (V4 ? q * 1024 + l * 16 : q * 16));
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int q = 0; q < R; ++q) w[4 * Q + q] = *(const DS_GAS uint32_t *) (sb + (V4 ? Q * 1024 + q * 256 + l * 4 : Q * 16 + q * 4));
        acc += DQ<T>::dot(w, y + j * G * BPQ);
        if constexpr (G == 2) {   // the second block starts in the middle of a dword: moved to a whole one, so that it stays in registers
            constexpr int H = DQ<T>::bs / 4;
            static_assert(DQ<T>::bs % 4 == 2 && 2 * H + 1 == NW);
            uint32_t u[H + 1];
#pragma unroll
            for (int q = 0; q < H; ++q) u[q] = w[H + q] >> 16 | w[H + q + 1] << 16;
            u[H] = w[2 * H] >> 16;
            acc += DQ<T>::dot(u, y + (j * G + 1) * BPQ);
        }
    }
    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0 && i < n + nr) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < S; ++q) s += red[q][lane];
        out[i] = s;
        if (i >= n) ids[i] = r;
    }
}
template <ggml_type T, bool V4, int S>
__global__ void __launch_bounds__(64) k_ds_quad245(const uint8_t * __restrict__ W, const block_q8_1 * __restrict__ y, int * __restrict__ ids, int n, int r0, int nr,
        size_t pitch, int nsb, float * __restrict__ out) {
    constexpr int G = DQ<T>::bs % 4 == 0 ? 1 : 2, NW = G * DQ<T>::bs / 4, Q = NW / 4, R = NW % 4, BPQ = DQ<T>::qk / QK8_1;
    static_assert(G * DQ<T>::bs % 4 == 0);
    static_assert(T==GGML_TYPE_Q6_K && !V4 && S==4 && G==2 && BPQ==8 && NW==105);
    static_assert(sizeof(block_q8_1)==36 && sizeof(block_q6_K)==210);
    // Four lanes per candidate. Each lane takes a 420-byte pair exactly as stock.
    // Place each of the four groups of sixteen Q8 blocks at a distinct LDS bank.
    static_assert(alignof(block_q8_1)<=4);
    __shared__ uint32_t dest[4*17*9];
    const auto *tile=reinterpret_cast<const block_q8_1 *>(dest);
    const uint32_t *yp=reinterpret_cast<const uint32_t *>(y);
#pragma unroll
    for(int t=0;t<9;++t){
        const int i=64*t+int(threadIdx.x);
        dest[i+9*(i/144)]=yp[i];
    }
    __syncthreads();
    const int wave = threadIdx.x & 3, lane = threadIdx.x >> 2, i = blockIdx.x * 16 + lane, r = i < n ? ids[i] : i < n + nr ? r0 + i - n : ids[0];
    const uint8_t * base = W + (size_t) (V4 ? r / 64 : r) * pitch;   // pitch: a 64-row group (V4) or a row
    const int l = r % 64;
    float acc = 0.0f;
    { const int j=wave;
        uint32_t w[NW];
        const uint8_t * sb = base + (size_t) j * NW * (V4 ? 256 : 4);
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const ds_u4a v = *(const DS_GAS ds_u4a *) (sb + (V4 ? q * 1024 + l * 16 : q * 16));
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int q = 0; q < R; ++q) w[4 * Q + q] = *(const DS_GAS uint32_t *) (sb + (V4 ? Q * 1024 + q * 256 + l * 4 : Q * 16 + q * 4));
        // Scheduling boundary, never a grid barrier or a change to FP contraction.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        acc += DQ<T>::dot(w, tile + j * 17);
        if constexpr (G == 2) {   // the second block starts in the middle of a dword: moved to a whole one, so that it stays in registers
            constexpr int H = DQ<T>::bs / 4;
            static_assert(DQ<T>::bs % 4 == 2 && 2 * H + 1 == NW);
            uint32_t u[H + 1];
#pragma unroll
            for (int q = 0; q < H; ++q) u[q] = w[H + q] >> 16 | w[H + q + 1] << 16;
            u[H] = w[2 * H] >> 16;
            acc += DQ<T>::dot(u, tile + j * 17 + BPQ);
        }
    }
    float score=0.0f;
#pragma unroll
    for(int q=0;q<4;++q) score+=__shfl(acc,q,4);
    if(!wave && i<n)out[i]=score;
}


template <ggml_type T, int S>
void rows_t(const DevMat & W, const block_q8_1 * y, int * ids, int n, int r0, int nr, float * out, hipStream_t s) {
    constexpr int per = (DQ<T>::bs % 4 == 0 ? 1 : 2) * DQ<T>::qk;   // weights a superblock
    const int nsb = (int) (W.L.K / per);
    if (W.L.row) k_ds_rows<T, false, S><<<(n + nr + 63) / 64, 64 * S, 0, s>>>(W.d, y, ids, n, r0, nr, W.L.row_bytes, nsb, out);
    else k_ds_rows<T, true, S><<<(n + nr + 63) / 64, 64 * S, 0, s>>>(W.d, y, ids, n, r0, nr, W.L.rg_bytes, nsb, out);
}

} // namespace

int short245(bool use_quad,const DraftShort & S, const DevMat & W, const float * x, const void * y, bool cut, int r0, int nr, float * out, hipStream_t s) {
    const int g = cut ? DraftShort::CUT / GRP : S.groups(), n = (!cut && short330::near_on() ? short330::draft_groups() : g) * KEEP;
    const uint32_t * tab = S.tab.as<uint32_t>(), * pl = S.planes.as<uint32_t>();
    int * ids = S.ids.as<int>();
    static const bool slim330=short330::mode()==1&&(!getenv("G9_SLIM330")||atoi(getenv("G9_SLIM330")));
    if(slim330&&g==970&&S.V==248320&&S.K==2048&&!nr)short330::draft(tab,W.d,x,ids,s);
    else{
        if(short330::near_on())throw std::runtime_error("G9_DRAFT_NEAR: another scan");
        k_ds_planes<<<1, 256, 0, s>>>(x, S.planes.as<uint32_t>(), S.K);
        k_ds_signs<64><<<g,64,0,s>>>(tab,pl,S.V,ids);
    }
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if(use_quad)
        k_ds_quad245<GGML_TYPE_Q6_K,false,4><<<(n+15)/16,64,0,s>>>(W.d,yb,ids,n,r0,nr,W.L.row_bytes,4,out);
    else
        k_ds_rows<GGML_TYPE_Q6_K,false,4><<<31,256,0,s>>>(W.d,yb,ids,n,r0,nr,W.L.row_bytes,4,out);
    return n + nr;
}

} // namespace g9
