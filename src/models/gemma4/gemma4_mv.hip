// The chosen experts' matvecs in the types of the 4-bit files.
#include "gemma4_mv.h"
#include "../../kernels/mv_fast.cuh"
#include <algorithm>

namespace g9 {
namespace {
// A superblock of the experts' types against its q8_1 blocks yq (nine ints each), the activations in scalar registers: the wave's 64 rows
// share them, so a superblock's words are about all a lane holds, and two blocks fit on a compute unit. The generic kernels keep the
// activations in every lane's registers, need 128 of them and spill.
constexpr int S = 4;   // waves a block: with eight, a row's 11 superblocks left five of them idle half the time
#define TIGHT(T) template <> struct Tight<T>
template <ggml_type T> struct Tight;
__device__ __forceinline__ int dot4(uint32_t a, int b, int s) { return __builtin_amdgcn_sdot4((int) a, b, s, false); }
template <bool Q5>
__device__ __forceinline__ float k45(const uint32_t * w, const CAS int * yq) {
    constexpr int QS = Q5 ? 12 : 4;
    const float d = h2f_bits(w[0] & 0xFFFFu), dmin = h2f_bits(w[0] >> 16);
    float sd = 0, sm = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // 64 values: two q8_1 blocks, the low nibbles and the high ones of the same words
        if (j == 2) {   // the second half's activations are loaded after the first half's use: 72 scalar registers at once spill
            int o = 0;
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("" : "+v"(o), "+v"(sd));
            o = __builtin_amdgcn_readfirstlane(o);
#endif
            yq += o;
        }
        const int jm = j & 1;
        const uint32_t s0 = rd16(4 + 2 * jm), s2 = rd16(8 + 2 * jm), s4 = rd16(12 + 2 * jm);
        const uint32_t a = j < 2 ? s0 & 0x3f3fu : (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2), c = j < 2 ? s2 & 0x3f3fu : ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
        const int sc[2] = {(int) (a & 255u), (int) (a >> 8)}, m[2] = {(int) (c & 255u), (int) (c >> 8)};
        auto q = [&](int i, int k) {
            uint32_t v = (w[QS + 8 * j + k] >> (4 * i)) & 0x0F0F0F0Fu;
            if (Q5) v |= ((w[4 + k] >> (2 * j + i)) & 0x01010101u) << 4;
            return v;
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int dot = 0, sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) { const int u = YQ(2 * j + i, k); dot = dot4(q(i, k), u, dot); sum = dot4(0x01010101u, u, sum); }
            sd = fmaf(YD(2 * j + i), (float) __mul24(dot, sc[i]), sd);
            sm = fmaf(YD(2 * j + i) * (float) sum, (float) m[i], sm);
        }
    }
    return fmaf(d, sd, -dmin * sm);
}
TIGHT(GGML_TYPE_Q4_K) { static __device__ __forceinline__ void add(const uint32_t * w, const CAS int * yq, float & acc) { acc += k45<false>(w, yq); } };
TIGHT(GGML_TYPE_Q5_K) { static __device__ __forceinline__ void add(const uint32_t * w, const CAS int * yq, float & acc) { acc += k45<true>(w, yq); } };
// q5_1: d, m, qh, qs[4] of 32 values. The scales meet in fp32: as fp16 products (mv_q8_ids) the small ones are subnormal, and this matrix's
// results were 0.07 to 0.9 % off
__device__ __forceinline__ void q51_block(const uint32_t * w, const CAS int * yq, float & acc) {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t h = w[1] >> (4 * i), v = w[2 + i];
        auto bits = [](uint32_t n) { return __umul24(n & 15u, 0x00204081u) << 4 & 0x10101010u; };
        sum = dot4((v & 0x0F0F0F0Fu) | bits(h), YQ(0, i), sum);
        sum = dot4((v >> 4 & 0x0F0F0F0Fu) | bits(h >> 16), YQ(0, i + 4), sum);
    }
    acc = fmaf(h2f_bits(w[0] & 0xFFFFu) * (float) sum, h2f_bits((uint32_t) yq[0] & 0xFFFFu), acc);
    acc = fmaf(h2f_bits(w[0] >> 16), h2f_bits((uint32_t) yq[0] >> 16), acc);
}
// q5_0: d, qh, qs[4] of 32 values, each its five bits less 16; q8_0: d and 32 bytes. BO: the block's first byte in w
template <int BO>
__device__ __forceinline__ void q50_block(const uint32_t * w, const CAS int * yq, float & acc) {
    int sum = 0;
    const uint32_t h = rd32(BO + 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = rd32(BO + 6 + 4 * i);
        auto off = [](uint32_t n) { return ((__umul24(n & 15u, 0x00204081u) & 0x01010101u) ^ 0x01010101u) * 0xF0u; };   // the high bits of q - 16 where the fifth is clear
        sum = dot4((v & 0x0F0F0F0Fu) | off(h >> (4 * i)), YQ(0, i), sum);
        sum = dot4((v >> 4 & 0x0F0F0F0Fu) | off(h >> (4 * i + 16)), YQ(0, i + 4), sum);
    }
    acc += h2f_bits(rd16(BO)) * YD(0) * (float) sum;
}
template <int BO>
__device__ __forceinline__ void q80_block(const uint32_t * w, const CAS int * yq, float & acc) {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = dot4(rd32(BO + 2 + 4 * i), YQ(0, i), sum);
    acc += h2f_bits(rd16(BO)) * YD(0) * (float) sum;
}
// grid (row groups, 1, rows * TOP): block z takes expert ids[z]. Rows of a check often pick the same expert: its first block multiplies it by all
// of those rows, so that its weights are read once, and the others' end at once
template <ggml_type T, bool SHARED>
__global__ void __launch_bounds__(64 * S) __attribute__((amdgpu_waves_per_eu(SHARED ? 3 : 4))) k_g4_ids(const uint8_t * __restrict__ W, size_t mat, const int * __restrict__ ids, int top,
                                                                                          const block_q8_1 * y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb) {
    constexpr int TOP = 8, MOST = SHARED ? 8 : 1, G = g_of(QT<T>::bs), WG = QT<T>::bs * G / 4;
    extern __shared__ float red[];
    const int z = blockIdx.z, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const CAS int * pick = (const CAS int *) ids;
    const int id = pick[z];
    int n = 1;
    uint64_t slots = z;   // the (row, choice) pairs with this expert, a byte each
    if constexpr (SHARED) {
#pragma clang loop unroll(disable)
        for (int i = 0; i < z / TOP * TOP; ++i) if (pick[i] == id) return;
#pragma clang loop unroll(disable)
        for (int i = (z / TOP + 1) * TOP; i < (int) gridDim.z; ++i) if (pick[i] == id) slots |= (uint64_t) i << 8 * n++;
    }
    auto slot = [&](int c) { return (int) (slots >> 8 * c) & 255; };
    const uint8_t * base = W + (size_t) id * mat + (size_t) blockIdx.x * nsb * WG * 256;
    float acc[MOST];
#pragma unroll
    for (int c = 0; c < MOST; ++c) acc[c] = 0;
    for (int j = wave; j < nsb; j += S) {
        uint32_t w[WG];
        load_sb<WG>(base + (size_t) j * WG * 256, lane, w);
#pragma clang loop unroll(disable)
        for (int c = 0; c < n; ++c) {
#ifdef __HIP_DEVICE_COMPILE__
            if constexpr (SHARED)   // the words unpacked once for every row would be faster and do not fit in the registers
#pragma unroll
                for (int i = 0; i < WG; ++i) asm volatile("" : "+v"(w[i]));
#endif
            const CAS int * yq = (const CAS int *) (y + slot(c) / top * ys);
            float a = acc[c];
            if constexpr (T == GGML_TYPE_Q5_1) {
#pragma unroll
                for (int b = 0; b < G; ++b) q51_block(w + 6 * b, yq + (j * G + b) * 9, a);
            } else if constexpr (T == GGML_TYPE_Q5_0) {
                q50_block<0>(w, yq + j * G * 9, a);
                q50_block<22>(w, yq + (j * G + 1) * 9, a);
            } else if constexpr (T == GGML_TYPE_Q8_0) {
                q80_block<0>(w, yq + j * G * 9, a);
                q80_block<34>(w, yq + (j * G + 1) * 9, a);
            } else Tight<T>::add(w, yq + j * 72, a);
            acc[c] = a;
        }
    }
#pragma clang loop unroll(disable)
    for (int c = 0; c < n; ++c) red[c * 64 * S + threadIdx.x] = acc[c];
    __syncthreads();
    const int row = blockIdx.x * 64 + lane;
    if (wave || row >= N) return;
#pragma clang loop unroll(disable)
    for (int c = 0; c < n; ++c) {
        float s = 0;
#pragma unroll
        for (int i = 0; i < S; ++i) s += red[(c * S + i) * 64 + lane];
        out[slot(c) * os + row] = s;
    }
}
#include "gemma4_asm.inc"
// A prompt pass's experts: an item (expert | rows << 16, first row) is 8 to 32 rows of y, a multiple of 8. A block is four waves on four
// neighbouring row groups, which read the same activations through one scalar cache. The loop: gemma4_asm.py
template <bool Q51>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3, 3), amdgpu_num_vgpr(84)))
k_g4_mmq(const uint8_t * __restrict__ W, size_t mat_bytes, size_t rg_bytes, const int2 * __restrict__ items, const uint8_t * __restrict__ y, int ys, float * __restrict__ out, int os,
         int N, int K) {
    const int2 it = items[blockIdx.y];
    const int lane = threadIdx.x % 64, rg = blockIdx.x * 4 + __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const uint32_t nr = it.x >> 16;
    if (rg * 64 >= N || !nr) return;   // the whole wave (no barriers)
    typedef int i4v __attribute__((ext_vector_type(4)));
    const uint64_t wa = (uint64_t) (uintptr_t) (W + (size_t) (it.x & 0xFFFF) * mat_bytes + (size_t) rg * rg_bytes), yq = (uint64_t) (uintptr_t) (y + (size_t) it.y * ys);
    const i4v rw = {(int) (uint32_t) wa, (int) (uint32_t) (wa >> 32), -1, 0x00020000};   // raw buffer resource (gfx9)
    uint32_t cnt = K / 64, sw = 0, ko, oq, od, step;
    const uint32_t swl = Q51 ? (cnt - 1) * 3072 : (cnt - 1) / 4 * 9216 + (cnt - 1) % 4 * 2048, wo = lane * 16, wot = lane * 4;
    const uint32_t at = min(lane % 32u, nr - 1) * ys, ptb = at + 72 + (lane < 32 ? 0 : 68), ptm = at + K / 32 * 36 - 4;
    float acc[32] = {};
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (Q51) G4_MMQ_Q51_ASM(acc);
    else G4_MMQ_Q4K_ASM(acc);
#endif
    const int row = rg * 64 + lane;
    if (row >= N) return;
    float * o = out + (size_t) it.y * os + row;
#pragma unroll
    for (int h = 0; h < 32; h += 8)
        if (h < (int) nr)
#pragma unroll
            for (int t = h; t < h + 8; ++t) o[(size_t) t * os] = acc[t];
}
} // namespace
int g4_mmq_rows(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.row || L.rem || L.r4 || L.r11 || L.K % 64) return 0;
    return (L.type == GGML_TYPE_Q4_K && L.K % 256 == 0) || (L.type == GGML_TYPE_Q5_1 && L.W == 6) ? 32 : 0;
}
void g4_mmq(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    for (int i = 0; i < n; i += 65535) {   // the grid's limit
        const dim3 grid((unsigned) (L.n_rg + 3) / 4, (unsigned) std::min(65535, n - i));
#define AR (W.d, L.mat_bytes, L.rg_bytes, (const int2 *) items + i, (const uint8_t *) y, (int) ys * 36, out, (int) os, (int) L.N, (int) L.K)
        if (L.type == GGML_TYPE_Q5_1) k_g4_mmq<true><<<grid, 256, 0, s>>>AR;
        else k_g4_mmq<false><<<grid, 256, 0, s>>>AR;
#undef AR
    }
}
bool g4_ids_ok(const DevMat & W) {
    return !W.L.row && !W.L.rem && (W.L.type == GGML_TYPE_Q4_K || W.L.type == GGML_TYPE_Q5_K || W.L.type == GGML_TYPE_Q5_1 ||
                                         W.L.type == GGML_TYPE_Q5_0 || W.L.type == GGML_TYPE_Q8_0);
}
bool g4_ids(const DevMat & W, const int * ids, int nz, int top, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    if (!g4_ids_ok(W)) return false;
    for (int z = 0; z < nz; z += 64, ids += 64, out += 64 * os, y = (const block_q8_1 *) y + 64 / top * ys) {   // eight rows a launch
        const int n = std::min(64, nz - z);
        const dim3 g((unsigned) W.L.n_rg, 1, (unsigned) n);
#define AR (W.d, W.L.mat_bytes, ids, top, (const block_q8_1 *) y, ys, out, os, (int) W.L.N, (int) W.L.nsb_full)
#define C(T) if (W.L.type == T) { if (n > 8) k_g4_ids<T, true><<<g, 64 * S, 256 * S * 8, s>>>AR; else k_g4_ids<T, false><<<g, 64 * S, 256 * S, s>>>AR; }
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q8_0)
#undef C
#undef AR
    }
    return true;
}
} // namespace g9
