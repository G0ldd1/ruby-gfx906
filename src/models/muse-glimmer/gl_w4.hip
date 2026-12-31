// k_gl_w4: Q4_K matvecs of 1 .. 16 columns, the weights read once (gl_w4.h has the why and the arithmetic). Moved out of
// glimmer.hip (Wave 2A) so Glimmer's passes and the DFlash-2 drafter run the same kernel. Built -ffp-contract=off (CMake).
#include "gl_w4.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace g9 {
namespace {

struct w4_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(w4_q8_1) == 36, "q8_1");

#define GL_CAS __attribute__((address_space(4)))
#define GL_GAS __attribute__((address_space(1)))
typedef uint32_t gl_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t gl_u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t gl_u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t gl_u32x2 __attribute__((ext_vector_type(2)));

constexpr int GW_SMAX = 8;     // maximum waves a block (used for read-ahead scratch sizing)
constexpr int GW_REC = 20;     // dwords an activation record: 16 int16 pairs, d, -(d * sum q), 2 pad (80 B: cuts K$ footprint 37.5%)
constexpr int GW_REC_D4 = 10;  // dot4: the block's 32 int8 as 8 dwords, d, -(d * sum q) (40 B)
constexpr int GW_JOBS = GLW4_JOBS;
constexpr int GW_NT = GLW4_NT;

struct GlW4Job { const uint8_t * W; float * out; int64_t os; int64_t rowb; int64_t rgb; int N; int row; };
struct GlW4A { GlW4Job j[GW_JOBS]; int rg0[GW_JOBS + 1]; int nsb, nt; };

// record (32-block b, column t) at dword (b ntl + t) GW_REC: dwords 0 .. 15 glw4::rec_word; 16: d, 17: -(d * sum q)
// (fp32, the sum of the int8s). 16 threads a (b, t) record: coalesced writes, warp-shuffle sum, no divergence.
// D4: at dword (b ntl + t) GW_REC_D4, dwords 0 .. 7 glw4::rec_dot4 (the q8_1 block's own bytes); 8: d, 9: -(d * sum q).
template <bool D4>
__global__ void __launch_bounds__(256) k_gl_w4y(const w4_q8_1 * __restrict__ y, int64_t ys, uint32_t * __restrict__ yl, int nb, int nt, int ntl) {
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int r = gid >> 4, w = gid & 15;
    if (r >= nb * ntl) return;
    const int t = r % ntl, b = r / ntl;
    if constexpr (D4) {
        uint32_t * dst = yl + (size_t) r * GW_REC_D4;
        if (t < nt) {
            const w4_q8_1 * q = y + t * ys + b;
            int sum = 0;
            if (w < 8) {
                const int8_t * a = q->qs + 4 * w;
                dst[w] = glw4::rec_dot4(q->qs, w);
                sum = (int) a[0] + (int) a[1] + (int) a[2] + (int) a[3];
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            if (w == 0) {
                const float d = __low2float(q->ds);
                dst[8] = __float_as_uint(d);
                dst[9] = __float_as_uint(-(d * (float) sum));
            }
        } else if (w < GW_REC_D4) dst[w] = 0;
        return;
    }
    uint32_t * dst = yl + (size_t) r * GW_REC;
    if (t < nt) {
        const w4_q8_1 * q = y + t * ys + b;
        const int c = w >> 1, o = w & 1;
        const int8_t a = q->qs[4 * c + o], bb = q->qs[4 * c + o + 2];
        dst[w] = (uint32_t) (uint16_t) (int16_t) a | ((uint32_t) (uint16_t) (int16_t) bb << 16);
        int sum = (int) a + (int) bb;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
        if (w == 0) {
            const float d = __low2float(q->ds);
            dst[16] = __float_as_uint(d);
            dst[17] = __float_as_uint(-(d * (float) sum));
        }
    } else {
        dst[w] = 0;
        if (w == 0) { dst[16] = 0; dst[17] = 0; }
    }
}

// scalar loads return in any order: a wait for one is a wait for all (mv_gfx900.hip's sync_s). Take the loaded value here,
// then issue the next load from p, which comes out of the asm: the next loads cannot move above the wait.
template <typename P, typename V> static __device__ __forceinline__ void gl_sync_s(P & p, const V & v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(p) : "s"(v));
#endif
}

// (float) sum over 16 pairs of w[k] . y[k] (int16 halves): v_pk_mad_i16 chains, the halves added (sign-extended) at the end
static __device__ __forceinline__ float gl_dot16(const uint32_t (&w)[16], const gl_u32x16 & y) {
    uint32_t r = 0;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_pk_mul_lo_u16 %0, %1, %9\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
    asm volatile("v_pk_mad_i16 %0, %1, %9, %0\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0\n\t"
        "v_add_u32_sdwa %0, sext(%0), sext(%0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1\n\tv_cvt_f32_i32_e32 %0, %0"
        : "+&v"(r) : "v"(w[8]), "v"(w[9]), "v"(w[10]), "v"(w[11]), "v"(w[12]), "v"(w[13]), "v"(w[14]), "v"(w[15]),
          "s"(y[8]), "s"(y[9]), "s"(y[10]), "s"(y[11]), "s"(y[12]), "s"(y[13]), "s"(y[14]), "s"(y[15]));
#else
    (void) w; (void) y;
#endif
    return __uint_as_float(r);
}

// (float) sum over 8 dwords of w[k] . y[k] (4 int8 products each): v_dot4_i32_i8, the weights' nibbles as bytes
static __device__ __forceinline__ float gl_dot8(const uint32_t (&w)[8], const gl_u32x8 & y) {
    uint32_t r = 0;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_dot4_i32_i8 %0, %1, %9, 0\n\tv_dot4_i32_i8 %0, %2, %10, %0\n\tv_dot4_i32_i8 %0, %3, %11, %0\n\tv_dot4_i32_i8 %0, %4, %12, %0\n\t"
        "v_dot4_i32_i8 %0, %5, %13, %0\n\tv_dot4_i32_i8 %0, %6, %14, %0\n\tv_dot4_i32_i8 %0, %7, %15, %0\n\tv_dot4_i32_i8 %0, %8, %16, %0\n\t"
        "v_cvt_f32_i32_e32 %0, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
#else
    (void) w; (void) y;
#endif
    return __uint_as_float(r);
}

// a 32-weight sub-block ready for its columns: D4, 8 dwords of 4 nibbles as bytes for gl_dot8 on the 10-dword records;
// else 16 dwords of int16 pairs (glw4::unpack's order) for gl_dot16 on the 20-dword ones. The same integers either way.
template <bool D4> struct GlW4Sub {
    typedef typename std::conditional<D4, gl_u32x8, gl_u32x16>::type Y;
    static constexpr int YW = D4 ? 8 : 16;                    // dwords of int8s in a record (then d, -(d * sum q))
    static constexpr int REC = D4 ? GW_REC_D4 : GW_REC;       // dwords a record
    uint32_t w[D4 ? 8 : 16];
    // qs: the 8 dwords of sub-blocks 2p (u 0, low nibbles) and 2p + 1 (u 1, high nibbles)
    __device__ __forceinline__ void unpack(const uint32_t (&qs)[8], int u) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint32_t v = qs[c] >> (4 * u);
            if constexpr (D4) w[c] = v & 0x0F0F0F0Fu;   // glw4::unpack_dot4
            else {
                w[2 * c]     = v & 0x000F000Fu;
                w[2 * c + 1] = (v >> 8) & 0x000F000Fu;
            }
        }
    }
    __device__ __forceinline__ float dot(const Y & y) const {
        if constexpr (D4) return gl_dot8(w, y);
        else return gl_dot16(w, y);
    }
};

// a superblock's 9 quads of this lane's row: ROW (ggml rows, 144 B blocks) or v4 (lane-major quads 1 KiB apart)
static __device__ __forceinline__ void gl_w4_load(gl_u32x4 (&w)[9], const uint8_t * p, int64_t qst) {
#pragma unroll
    for (int q = 0; q < 9; ++q) w[q] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (p + q * qst));
}

// S waves a block. NT <= 4: top-of-loop 9-quad prefetch hides full HBM2 latency (~380-417 GB/s on nt=1).
// NT >= 6: staggered in-place prefetching avoids double-buffering 36 VGPRs. The sums meet in LDS: S = 8 two columns at a time
// (4 KiB), S = 4 all columns at once (up to 16 KiB).
// D4: v_dot4_i32_i8 on the 10-dword records (GlW4Sub): the same integer sums, the same float steps in the same order.
// C: the sums a row's superblocks go into (superblock j into sum j % C), added in order at the end: this, not S, decides the bits.
// S 4, C 8: a wave works out sum wv, then sum wv + 4. The layer matrices have 26 superblocks a row: 4 rounds of 8 waves (3.25
// needed) or 7 of 4 (6.5 needed). Wide passes are bound by the arithmetic and win (gate + up, 16 columns: 425 -> 351 us); one
// column is bound by the memory and does not.
template <int NT, int S, bool D4, int C>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(S == 4 && NT >= 6 && NT <= 12 ? 3 : 2)))
#endif
k_gl_w4(GlW4A A, const uint32_t * __restrict__ ylg) {
    typedef GlW4Sub<D4> Sub;
    typedef typename Sub::Y YV;
    constexpr bool TOP_PREF = (NT <= 4);
    constexpr bool WSUM = S == 4 && NT >= 6;   // every wave adds up its share of the columns at the end, instead of wave 0 all of them
    static_assert(C == S || (C == 2 * S && WSUM), "k_gl_w4 sums");
    __shared__ float red[NT == 1 ? 1 : WSUM ? NT : 2][S * 64];   // two blocks a compute unit must fit into its 64 KB
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    int i = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    const uint8_t * Wm = A.j[i].W;
    const int N = A.j[i].N, rg = blockIdx.x - A.rg0[i], row = rg * 64 + lane;
    const uint8_t * lp;
    int64_t sbs, qst;
    if (A.j[i].row) { lp = Wm + (int64_t) min(row, N - 1) * A.j[i].rowb; sbs = 144; qst = 16; }
    else { lp = Wm + (int64_t) rg * A.j[i].rgb + lane * 16; sbs = 36 * 256; qst = 1024; }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const int nsb = A.nsb;
    if (wv < nsb) {
        constexpr int64_t SBR = 8 * NT * Sub::REC;   // dwords of a superblock's records
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wv * SBR;
        // GR records a load and a wait: a scalar load waited for is a wait for all of them, so one record at a time leaves only
        // that record's 12 instructions to hide the round trip to L2 (the records do not fit the scalar cache)
        constexpr int GR = !D4 || NT < 4 ? 1 : 2;
        static_assert(NT % GR == 0, "k_gl_w4: records a load must divide the columns");
        YV n[GR];
        gl_u32x2 nd[GR];
        const auto load = [&](const GL_CAS uint32_t * at) {
            if constexpr (GR == 2 && D4) {   // two records are 20 dwords in a row: two loads instead of four
                const gl_u32x16 v = *(const GL_CAS gl_u32x16 *) at;
                const gl_u32x4 z = *(const GL_CAS gl_u32x4 *) (at + 16);
                const gl_u32x16 zz = __builtin_shufflevector(z, z, 0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                n[0] = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
                nd[0] = __builtin_shufflevector(v, v, 8, 9);
                n[1] = __builtin_shufflevector(v, zz, 10, 11, 12, 13, 14, 15, 16, 17);
                nd[1] = __builtin_shufflevector(z, z, 2, 3);
            } else
#pragma unroll
            for (int g = 0; g < GR; ++g) { n[g] = *(const GL_CAS YV *) (at + g * Sub::REC); nd[g] = *(const GL_CAS gl_u32x2 *) (at + g * Sub::REC + Sub::YW); }
        };
        load(q);
        gl_u32x4 wn[9];
        gl_w4_load(wn, lp + wv * sbs, qst);
        int half = 0;   // C == 2 S: 0 while in sum wv, 1 in sum wv + S
#pragma clang loop unroll(disable)
        for (int j = wv; j < nsb;) {
            int jn = j + C;
            const bool turn = C != S && half == 0 && jn >= nsb;
            if (turn) jn = wv + S;
            const uint8_t * lp_next = jn < nsb ? lp + jn * sbs : lp;   // branchless: single basic block
            gl_u32x4 cur[TOP_PREF ? 9 : 1];
            if constexpr (TOP_PREF) {
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                if (jn < nsb) gl_w4_load(wn, lp_next, qst);
            }
            const gl_u32x4 * wp = TOP_PREF ? cur : wn;
            const float dx = __half2float(__ushort_as_half((unsigned short) (wp[0].x & 0xFFFFu)));
            const float dy = __half2float(__ushort_as_half((unsigned short) (wp[0].x >> 16)));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int sb = 2 * p + u;
                    const uint32_t hr[4] = {wp[0].x, wp[0].y, wp[0].z, wp[0].w};
                    int sc, mm;
                    glw4::scale_min(hr, sb, sc, mm);
                    if constexpr (!TOP_PREF) {
                        if (sb == 7) wn[0] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) lp_next);
                    }
                    const float dsc = dx * (float) sc, dm = dy * (float) mm;
                    const uint32_t qs[8] = {wp[1 + 2 * p].x, wp[1 + 2 * p].y, wp[1 + 2 * p].z, wp[1 + 2 * p].w,
                                            wp[2 + 2 * p].x, wp[2 + 2 * p].y, wp[2 + 2 * p].z, wp[2 + 2 * p].w};
                    Sub wq;
                    wq.unpack(qs, u);
                    if constexpr (!TOP_PREF) {
                        if (u == 1) {
                            wn[1 + 2 * p] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (lp_next + (1 + 2 * p) * qst));
                            wn[2 + 2 * p] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (lp_next + (2 + 2 * p) * qst));
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; t += GR) {
                        YV y[GR];
                        gl_u32x2 yd[GR];
#pragma unroll
                        for (int g = 0; g < GR; ++g) { gl_sync_s(q, n[g][Sub::YW - 1]); gl_sync_s(q, nd[g][1]); y[g] = n[g]; yd[g] = nd[g]; }
                        // the next records: this superblock's next, or (after the last) the next superblock of this wave's
                        // (past the end: the scratch has GW_SMAX superblocks of room)
                        const int64_t nx = sb == 7 && t + GR == NT ? (jn - j) * SBR : (int64_t) (sb * NT + t + GR) * Sub::REC;
                        load(q + nx);
#pragma unroll
                        for (int g = 0; g < GR; ++g) {
                            const float f = wq.dot(y[g]);
                            acc[t + g] = fmaf(__uint_as_float(yd[g][0]) * dsc, f, acc[t + g]);
                            acc[t + g] = fmaf(__uint_as_float(yd[g][1]), dm, acc[t + g]);
                        }
                    }
                    if constexpr (!TOP_PREF) __builtin_amdgcn_sched_barrier(0);
                }
            }
            q += (jn - j) * SBR;
            if (turn) {
#pragma unroll
                for (int t = 0; t < NT; ++t) { red[t][wv * 64 + lane] = acc[t]; acc[t] = 0.0f; }
                half = 1;
            }
            j = jn;
        }
    }
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;
    if constexpr (NT == 1) {
        red[0][wv * 64 + lane] = acc[0];
        __syncthreads();
        if (wv == 0 && row < N && A.nt > 0) {
            float s0 = 0.0f;
#pragma unroll
            for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
            out[row] = s0;
        }
    } else if constexpr (WSUM) {
        // columns wv, wv + S, .. are this wave's to add up. C == 2 S: red has sums 0 .. S - 1 already; add them, then the others
        float s0[(NT + S - 1) / S];
#pragma unroll
        for (int k = 0; k < (NT + S - 1) / S; ++k) s0[k] = 0.0f;
        const auto add = [&] {
            __syncthreads();
#pragma unroll
            for (int t = 0; t < NT; ++t) if (t % S == wv)
#pragma unroll
                for (int v = 0; v < S; ++v) s0[t / S] += red[t][v * 64 + lane];
        };
        if constexpr (C != S) { add(); __syncthreads(); }
#pragma unroll
        for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
        add();
        if (row < N)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (t % S == wv && t < A.nt) out[t * os + row] = s0[t / S];
    } else {
        static_assert(NT % 2 == 0, "NT even");
#pragma unroll
        for (int t0 = 0; t0 < NT; t0 += 2) {
            red[0][wv * 64 + lane] = acc[t0];
            red[1][wv * 64 + lane] = acc[t0 + 1];
            __syncthreads();
            if (wv == 0 && row < N) {
                if (t0 < A.nt) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                    out[t0 * os + row] = s0;
                }
                if (t0 + 1 < A.nt) {
                    float s1 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                    out[(t0 + 1) * os + row] = s1;
                }
            }
            if (t0 + 2 < NT) __syncthreads();
        }
    }
}

template <int NT, int C, bool D4>
static void launch_w4_nt(dim3 g, const GlW4A & a, const uint32_t * y, hipStream_t st, int waves) {
    if constexpr (C == 8 && NT >= 6) {
        if (waves != 8) { k_gl_w4<NT, 4, D4, C><<<g, 4 * 64, 0, st>>>(a, y); return; }
    }
    k_gl_w4<NT, C, D4, C><<<g, C * 64, 0, st>>>(a, y);
}
template <int C, bool D4>
static void launch_w4(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, hipStream_t st, int waves) {
    switch (ntl) {
        case 1:  launch_w4_nt<1,  C, D4>(g, a, y, st, waves); break;
        case 2:  launch_w4_nt<2,  C, D4>(g, a, y, st, waves); break;
        case 4:  launch_w4_nt<4,  C, D4>(g, a, y, st, waves); break;
        case 6:  launch_w4_nt<6,  C, D4>(g, a, y, st, waves); break;
        case 8:  launch_w4_nt<8,  C, D4>(g, a, y, st, waves); break;
        case 10: launch_w4_nt<10, C, D4>(g, a, y, st, waves); break;
        case 12: launch_w4_nt<12, C, D4>(g, a, y, st, waves); break;
        case 14: launch_w4_nt<14, C, D4>(g, a, y, st, waves); break;
        default: launch_w4_nt<16, C, D4>(g, a, y, st, waves); break;
    }
}


// ---------------------------------------------------------------------------------------------------------------------
// G9_GL_W4_DISP=1 (off): the dot4 kernel and its dispatch as the tree before 2.2 ran them on two MI50s. What differs from
// k_gl_w4 above:
//   - PARTS 2: a launch of few row groups (a rank's q / k / v / gate, the drafter's) runs each row group as two blocks of 4
//     waves instead of one of 8, twice the blocks to fill the card with. A row's sum is then (w0 + .. + w3) + (w4 + .. + w7)
//     instead of ((w0 + w1) + ..) + w7: the last bits of a product differ from k_gl_w4's, for every width alike (decode and
//     forward_n still agree bit for bit).
//   - how far ahead the weights are asked for, by matrix and width (TOP: a superblock, 2 waves a SIMD; else a pair of quads,
//     4 waves a SIMD), where k_gl_w4 goes by the width alone.
//   - launches of up to 32 columns (G9_GL_W4_WIDE): 32 dot4 records are as large as 16 of the other kind, and past 16 columns
//     the ALUs are the bound, so a wider launch saves a reading of the weights.
// GR: activation records a load, as k_gl_w4's (2 from 4 columns; G9_GL_W4_REC2=0: 1).
constexpr int GW_NTP = 32;        // columns of a launch at most, and of a PARTS 2 partial
static_assert(GW_NTP * GW_REC_D4 <= GW_NT * GW_REC, "the widest dot4 launch fits the buffers sized for GLW4_NT");

template <int NT, int S, bool TOP_PREF, int PARTS, int GR>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(TOP_PREF ? 2 : 4)))
#endif
k_gl_w4o(GlW4A A, const uint32_t * __restrict__ ylg, int * __restrict__ flag, float * __restrict__ pbuf) {
    typedef GlW4Sub<true> Sub;
    typedef typename Sub::Y YV;
    static_assert(NT % GR == 0 && (GR == 1 || GR == 2), "k_gl_w4o: records a load must divide the columns");
    constexpr int W_TOT = S * PARTS;
    __shared__ float red[NT == 1 ? 1 : 2][S * 64];
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int pt = (PARTS > 1) ? __builtin_amdgcn_readfirstlane((int) blockIdx.y) : 0;
    const int wave = pt * S + wv;
    int i_v = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i_v += (int) blockIdx.x >= A.rg0[z];
    const int i = __builtin_amdgcn_readfirstlane(i_v);
    const uint8_t * Wm = A.j[i].W;
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x - A.rg0[i]);
    const uint8_t * lp;
    int64_t sbs, qst;
    if (A.j[i].row) { lp = Wm + (int64_t) min(rg * 64 + lane, A.j[i].N - 1) * A.j[i].rowb; sbs = 144; qst = 16; }
    else { lp = Wm + (int64_t) rg * A.j[i].rgb + lane * 16; sbs = 36 * 256; qst = 1024; }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const int nsb = A.nsb;
    if (wave < nsb) {
        constexpr int64_t SBR = 8 * NT * Sub::REC;   // dwords of a superblock's records
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wave * SBR;
        YV n[GR];
        gl_u32x2 nd[GR];
        const auto load = [&](const GL_CAS uint32_t * at) {
            if constexpr (GR == 2) {   // two records are 20 dwords in a row: two loads instead of four
                const gl_u32x16 v = *(const GL_CAS gl_u32x16 *) at;
                const gl_u32x4 z = *(const GL_CAS gl_u32x4 *) (at + 16);
                const gl_u32x16 zz = __builtin_shufflevector(z, z, 0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                n[0] = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
                nd[0] = __builtin_shufflevector(v, v, 8, 9);
                n[1] = __builtin_shufflevector(v, zz, 10, 11, 12, 13, 14, 15, 16, 17);
                nd[1] = __builtin_shufflevector(z, z, 2, 3);
            } else { n[0] = *(const GL_CAS YV *) at; nd[0] = *(const GL_CAS gl_u32x2 *) (at + Sub::YW); }
        };
        load(q);
// the columns of sub-block sb on the unpacked weights wq (scales dsc, dm): the records one load ahead, as k_gl_w4's
#define G9_W4O_COLS \
        for (int t = 0; t < NT; t += GR) { \
            YV y[GR]; \
            gl_u32x2 yd[GR]; \
            _Pragma("unroll") for (int g = 0; g < GR; ++g) { gl_sync_s(q, n[g][Sub::YW - 1]); gl_sync_s(q, nd[g][1]); y[g] = n[g]; yd[g] = nd[g]; } \
            const int64_t nx = sb == 7 && t + GR == NT ? W_TOT * SBR : (int64_t) (sb * NT + t + GR) * Sub::REC; \
            load(q + nx); \
            _Pragma("unroll") for (int g = 0; g < GR; ++g) { \
                const float f = wq.dot(y[g]); \
                acc[t + g] = fmaf(__uint_as_float(yd[g][0]) * dsc, f, acc[t + g]); \
                acc[t + g] = fmaf(__uint_as_float(yd[g][1]), dm, acc[t + g]); \
            } \
        }
        if constexpr (TOP_PREF) {
            gl_u32x4 wn[9];
            gl_w4_load(wn, lp + wave * sbs, qst);
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const uint8_t * lp_next = j + W_TOT < nsb ? lp + (j + W_TOT) * sbs : lp;
                gl_u32x4 cur[9];
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                if (j + W_TOT < nsb) gl_w4_load(wn, lp_next, qst);
                const float dx = __half2float(__ushort_as_half((unsigned short) (cur[0].x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (cur[0].x >> 16)));
                const uint32_t hr[4] = {cur[0].x, cur[0].y, cur[0].z, cur[0].w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {cur[1 + 2 * p].x, cur[1 + 2 * p].y, cur[1 + 2 * p].z, cur[1 + 2 * p].w,
                                            cur[2 + 2 * p].x, cur[2 + 2 * p].y, cur[2 + 2 * p].z, cur[2 + 2 * p].w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        int sc, mm;
                        glw4::scale_min(hr, sb, sc, mm);
                        const float dsc = dx * (float) sc, dm = dy * (float) mm;
                        Sub wq;
                        wq.unpack(qs, u);
#pragma unroll
                        G9_W4O_COLS
                    }
                }
                q += W_TOT * SBR;
            }
        } else {
            const int is_row = __builtin_amdgcn_readfirstlane(A.j[i].row);
            const uint8_t * base_p = is_row ? Wm : (Wm + (int64_t) rg * A.j[i].rgb);
            const int64_t loff = is_row ? (int64_t) min(rg * 64 + lane, A.j[i].N - 1) * A.j[i].rowb : (int64_t) (lane << 4);
            const int64_t sbs_u = __builtin_amdgcn_readfirstlane(sbs);
            const int64_t qst_u = __builtin_amdgcn_readfirstlane(qst);
            const int64_t step_u = (int64_t) W_TOT * sbs_u;
            int64_t sb_off = (int64_t) wave * sbs_u;
            gl_u32x4 hdr = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + loff));
            gl_u32x4 q0  = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + 1 * qst_u + loff));
            gl_u32x4 q1  = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + 2 * qst_u + loff));
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                const int64_t next_sb = j + W_TOT < nsb ? sb_off + step_u : sb_off;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        const uint32_t hr[4] = {0u, h1, h2, h3};
                        int sc, mm;
                        glw4::scale_min(hr, sb, sc, mm);
                        const float dsc = dx * (float) sc, dm = dy * (float) mm;
                        Sub wq;
                        wq.unpack(qs, u);
                        if (u == 1) {
                            if (sb == 7) hdr = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + next_sb + loff));
                            const int64_t nq = p < 3 ? sb_off + (int64_t) (1 + 2 * (p + 1)) * qst_u : next_sb + qst_u;
                            q0 = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + nq + loff));
                            q1 = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + nq + qst_u + loff));
                        }
#pragma unroll
                        G9_W4O_COLS
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                sb_off = next_sb;
                q += W_TOT * SBR;
            }
        }
#undef G9_W4O_COLS
    }
    const int N = A.j[i].N, row = rg * 64 + lane;
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;
    if constexpr (PARTS > 1) {
        // the two blocks of a row group: each stores its waves' sums, counts itself in the flag, and the one that counts last
        // adds the two in order (part 0 + part 1). No block waits for the other
        int * const fl = flag + (int) blockIdx.x * 16;
        const int rg_gl = (int) blockIdx.x;
        float * const p_mine = pbuf + (size_t) (rg_gl * 2 + pt) * GW_NTP * 64;
        if constexpr (NT == 1) {
            red[0][wv * 64 + lane] = acc[0];
            __syncthreads();
            if (wv == 0) {
                if (row < N && A.nt > 0) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                    __builtin_nontemporal_store(s0, p_mine + lane);
                }
                __threadfence();
                int old = 0;
                if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                old = __shfl(old, 0, 64);
                if (old == 1) {
                    if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (row < N && A.nt > 0) {
                        const float * const p0 = pbuf + (size_t) (rg_gl * 2) * GW_NTP * 64;
                        const float * const p1 = p0 + (size_t) GW_NTP * 64;
                        out[row] = __builtin_nontemporal_load(p0 + lane) + __builtin_nontemporal_load(p1 + lane);
                    }
                }
            }
        } else {
            static_assert(NT % 2 == 0, "NT even");
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += 2) {
                red[0][wv * 64 + lane] = acc[t0];
                red[1][wv * 64 + lane] = acc[t0 + 1];
                __syncthreads();
                if (wv == 0 && row < N) {
                    if (t0 < A.nt) {
                        float s0 = 0.0f;
#pragma unroll
                        for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                        __builtin_nontemporal_store(s0, p_mine + t0 * 64 + lane);
                    }
                    if (t0 + 1 < A.nt) {
                        float s1 = 0.0f;
#pragma unroll
                        for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                        __builtin_nontemporal_store(s1, p_mine + (t0 + 1) * 64 + lane);
                    }
                }
                if (t0 + 2 < NT) __syncthreads();
            }
            if (wv == 0) {
                __threadfence();
                int old = 0;
                if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                old = __shfl(old, 0, 64);
                if (old == 1) {
                    if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (row < N) {
                        const float * const p0 = pbuf + (size_t) (rg_gl * 2) * GW_NTP * 64;
                        const float * const p1 = p0 + (size_t) GW_NTP * 64;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (t < A.nt)
                                out[t * os + row] = __builtin_nontemporal_load(p0 + t * 64 + lane)
                                                  + __builtin_nontemporal_load(p1 + t * 64 + lane);
                        }
                    }
                }
            }
        }
    } else if constexpr (NT == 1) {
        red[0][wv * 64 + lane] = acc[0];
        __syncthreads();
        if (wv == 0 && row < N && A.nt > 0) {
            float s0 = 0.0f;
#pragma unroll
            for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
            out[row] = s0;
        }
    } else {
        static_assert(NT % 2 == 0, "NT even");
#pragma unroll
        for (int t0 = 0; t0 < NT; t0 += 2) {
            red[0][wv * 64 + lane] = acc[t0];
            red[1][wv * 64 + lane] = acc[t0 + 1];
            __syncthreads();
            if (wv == 0 && row < N) {
                if (t0 < A.nt) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                    out[t0 * os + row] = s0;
                }
                if (t0 + 1 < A.nt) {
                    float s1 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                    out[(t0 + 1) * os + row] = s1;
                }
            }
            if (t0 + 2 < NT) __syncthreads();
        }
    }
}

static int w4_env(const char * n, int d) { const char * v = getenv(n); return v && *v ? atoi(v) : d; }

// a PARTS 2 launch's flags and partial sums, one set a (card, stream): the launches of a stream run one after the other,
// those of two streams may run together. Never freed or moved (a captured step keeps the pointers). false: no set (not
// enough memory, or more streams than expected), and the launch runs without PARTS 2
struct W4PartPool {
    static constexpr int MAX_RG = 256, MAX_SETS = 32;
    struct Ent { int dev; hipStream_t st; int * fl; float * pb; };
    std::mutex mu;
    std::vector<Ent> ents;
    bool get(hipStream_t st, int *& fl, float *& pb) {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        std::lock_guard<std::mutex> lk(mu);
        for (const Ent & e : ents)
            if (e.dev == dev && e.st == st) { fl = e.fl; pb = e.pb; return fl != nullptr; }
        Ent e{dev, st, nullptr, nullptr};
        const size_t fb = (size_t) MAX_RG * 16 * sizeof(int), pbb = (size_t) MAX_RG * 2 * GW_NTP * 64 * sizeof(float);
        size_t fr = 0, tot = 0;
        const bool room = (int) ents.size() < MAX_SETS && hipMemGetInfo(&fr, &tot) == hipSuccess && fr > fb + pbb + ((size_t) 64 << 20);
        if (room && hipMalloc((void **) &e.fl, fb) == hipSuccess && hipMalloc((void **) &e.pb, pbb) == hipSuccess &&
            hipMemset(e.fl, 0, fb) == hipSuccess && hipDeviceSynchronize() == hipSuccess) {
        } else {
            (void) hipGetLastError();
            if (e.fl) (void) hipFree(e.fl);
            if (e.pb) (void) hipFree(e.pb);
            e.fl = nullptr; e.pb = nullptr;
            fprintf(stderr, "g9: k_gl_w4 (G9_GL_W4_DISP): no room for a two-part launch's sums on card %d: its row groups run as one block\n", dev);
        }
        ents.push_back(e);
        fl = e.fl; pb = e.pb;
        return fl != nullptr;
    }
};
static W4PartPool g_w4_parts;

template <int S, int PARTS, int GRX>
static void launch_w4o(int ntl, bool top, dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
#define G9_W4O(NT, GR) \
    if (top) k_gl_w4o<NT, S, true,  PARTS, GR><<<g, S * 64, 0, st>>>(a, y, fl, pb); \
    else     k_gl_w4o<NT, S, false, PARTS, GR><<<g, S * 64, 0, st>>>(a, y, fl, pb); \
    break;
#define G9_W4OW(NT) case NT: k_gl_w4o<NT, S, false, PARTS, GRX><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
    switch (ntl) {
        case 1:  G9_W4O(1, 1)
        case 2:  G9_W4O(2, 1)
        case 4:  G9_W4O(4, GRX)
        case 6:  G9_W4O(6, GRX)
        case 8:  G9_W4O(8, GRX)
        case 10: G9_W4O(10, GRX)
        case 12: G9_W4O(12, GRX)
        case 14: G9_W4O(14, GRX)
        case 16: G9_W4O(16, GRX)
        G9_W4OW(18) G9_W4OW(20) G9_W4OW(22) G9_W4OW(24) G9_W4OW(26) G9_W4OW(28) G9_W4OW(30) G9_W4OW(32)
        default: throw std::runtime_error("k_gl_w4: a launch of more than 32 columns");
    }
#undef G9_W4OW
#undef G9_W4O
}

// S (from the row groups) and PARTS fix the order of a row's sum, so they depend on the matrices only, never on the width.
// How far ahead the weights are asked for is free (the same bits): a superblock ahead paid for gate / up and the lm head up
// to 4 columns on an MI50, where the memory is the bound. G9_GL_W4_PF: 9 digits (0 / 1), a superblock ahead at 1, 2, 4, 6, ..
// 16 columns, for every matrix. G9_GL_W4_P2: row groups up to which a launch is split in two parts (96; 0: never)
static void dispatch_w4o(int S, int ntl, const GlW4A & a, const uint32_t * y, hipStream_t st) {
    static const char * const pf_env = getenv("G9_GL_W4_PF");
    static const bool pf_ok = pf_env && strlen(pf_env) == 9;
    static const int p2_max = w4_env("G9_GL_W4_P2", 96);
    static const bool rec2 = w4_env("G9_GL_W4_REC2", 1) != 0;
    const int nrg = a.rg0[GW_JOBS], wi = ntl == 1 ? 0 : std::min(ntl, 16) / 2;
    int * fl = nullptr; float * pb = nullptr;
    const bool p2 = S == 8 && nrg <= p2_max && nrg <= W4PartPool::MAX_RG && a.nsb >= 12 && g_w4_parts.get(st, fl, pb);
    const bool big = !p2 && (S == 4 || !(nrg <= 72 || a.nsb <= 16));
    bool top = big && (ntl <= 1 || (nrg >= 256 && ntl <= 4));
    if (pf_ok && ntl <= 16) top = pf_env[wi] != '0';
    const dim3 g((unsigned) nrg, p2 ? 2u : 1u);
    if (rec2) {
        if (p2)          launch_w4o<4, 2, 2>(ntl, top, g, a, y, fl, pb, st);
        else if (S == 4) launch_w4o<4, 1, 2>(ntl, top, g, a, y, nullptr, nullptr, st);
        else             launch_w4o<8, 1, 2>(ntl, top, g, a, y, nullptr, nullptr, st);
    } else {
        if (p2)          launch_w4o<4, 2, 1>(ntl, top, g, a, y, fl, pb, st);
        else if (S == 4) launch_w4o<4, 1, 1>(ntl, top, g, a, y, nullptr, nullptr, st);
        else             launch_w4o<8, 1, 1>(ntl, top, g, a, y, nullptr, nullptr, st);
    }
}

// columns a launch for cw real ones: 1, else even (the kernels instantiated)
int ntl_of(int cw) { return cw == 1 ? 1 : (cw + 1) & ~1; }
static_assert(GLW4_REC == GW_REC_D4, "the record in gl_w4.h");

} // namespace

int gl_w4_cols(int nt) { return ntl_of(nt); }

bool gl_w4_use_dot4() {
    static const bool on = !getenv("G9_GL_W4_DOT4") || atoi(getenv("G9_GL_W4_DOT4")) != 0;
    return on;
}

bool gl_w4_disp() {
    static const bool on = w4_env("G9_GL_W4_DISP", 0) != 0;
    return on && gl_w4_use_dot4();
}

bool gl_w4_ok(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.type != GGML_TYPE_Q4_K || L.n_mat != 1 || L.r4 || L.rem || L.K % 256 || L.K / 256 > INT_MAX / GW_SMAX) return false;
    return L.row ? L.row_bytes == (size_t) (L.K / 256) * 144 : L.g == 1 && L.W == 36 && L.nsb_full == L.K / 256;
}

size_t gl_w4_rec_bytes(int64_t K, int nt) {
    // records for nsb + GW_SMAX superblocks (the read ahead past the last one), at the larger record (GW_REC)
    return (size_t) (K / 256 + GW_SMAX) * 8 * ntl_of(nt < GW_NT ? nt : GW_NT) * GW_REC * 4;
}

void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl, bool packed) {
    if (nw < 1 || nw > GW_JOBS) throw std::runtime_error("gl_w4_mv: 1 .. 4 matrices");
    if (nt < 1) return;
    const int64_t K = W[0]->L.K, nb = K / 32, nsb = K / 256;
    GlW4A A{};
    A.nsb = (int) nsb;
    A.rg0[0] = 0;
    for (int j = 0; j < nw; ++j) {
        const V4Layout & L = W[j]->L;
        if (L.K != K) throw std::runtime_error("gl_w4_mv: K differs");
        A.j[j] = GlW4Job{W[j]->mat(0), out[j], os[j], (int64_t) L.row_bytes, (int64_t) L.rg_bytes, (int) L.N, L.row ? 1 : 0};
        A.rg0[j + 1] = A.rg0[j] + (int) ((L.N + 63) / 64);
    }
    for (int j = nw; j < GW_JOBS; ++j) A.rg0[j + 1] = A.rg0[nw];
    // C depends only on the matrices' total row groups (never on nt), so decode (G9_GL_W4=1) and forward_n match bit for bit.
    // Very wide matrices (lm_head: 3157 rg) take 4 sums, layer matrices (<= 624 rg) 8. G9_GL_W4_S=4 / 8: that many for all.
    // G9_GL_W4_WAVES=8: wide passes on 8 waves too (the same bits)
    static const int s_env = getenv("G9_GL_W4_S") ? atoi(getenv("G9_GL_W4_S")) : 0;
    static const int waves = getenv("G9_GL_W4_WAVES") ? atoi(getenv("G9_GL_W4_WAVES")) : 4;
    const int C = s_env == 4 ? 4 : s_env == 8 ? 8 : (A.rg0[GW_JOBS] >= 1024 ? 4 : 8);
    const bool d4 = gl_w4_use_dot4();
    const bool disp = gl_w4_disp();
    static const int wide = std::max(GW_NT, std::min(GW_NTP, w4_env("G9_GL_W4_WIDE", GW_NTP)));
    const int wmax = disp ? wide : GW_NT;   // columns a launch at most
    const int nl = (nt + wmax - 1) / wmax;
    if (packed && (nl != 1 || nt > GW_NT || !d4)) throw std::runtime_error("gl_w4_mv: packed records of another shape");
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = ntl_of(cw);
        const size_t need = gl_w4_rec_bytes(K, cw);
        if (yl.n < need) yl.alloc(need);
        const int nrec = (int) (nb * ntl);
        const w4_q8_1 * yq = (const w4_q8_1 *) xq + (size_t) c0 * nb;
        if (packed) {}   // whoever made xq wrote them too
        else if (d4) k_gl_w4y<true><<<(nrec + 15) / 16, 256, 0, st>>>(yq, nb, yl.as<uint32_t>(), (int) nb, cw, ntl);
        else         k_gl_w4y<false><<<(nrec + 15) / 16, 256, 0, st>>>(yq, nb, yl.as<uint32_t>(), (int) nb, cw, ntl);
        GlW4A a = A;
        a.nt = cw;
        for (int j = 0; j < nw; ++j) a.j[j].out = out[j] + (size_t) c0 * os[j];
        const dim3 g((unsigned) A.rg0[GW_JOBS]);
        const uint32_t * y = yl.as<uint32_t>();
        const int wv = d4 && nsb >= 8 ? waves : 8;   // the int16 records have not been measured on 4
        if (disp) dispatch_w4o(C, ntl, a, y, st);
        else if (d4) {
            if (C == 4) launch_w4<4, true>(ntl, g, a, y, st, wv);
            else        launch_w4<8, true>(ntl, g, a, y, st, wv);
        } else {
            if (C == 4) launch_w4<4, false>(ntl, g, a, y, st, wv);
            else        launch_w4<8, false>(ntl, g, a, y, st, wv);
        }
        c0 += cw;
    }
}

} // namespace g9
