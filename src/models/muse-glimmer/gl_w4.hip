// k_gl_w4: Q4_K matvecs of 1 .. 16 columns, the weights read once (gl_w4.h has the why and the arithmetic). Moved out of
// glimmer.hip (Wave 2A) so Glimmer's passes and the DFlash-2 drafter run the same kernel. Built -ffp-contract=off (CMake).
#include "gl_w4.h"
#include <hip/hip_fp16.h>
#include <climits>
#include <cstdlib>
#include <stdexcept>

namespace g9 {
namespace {

struct w4_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(w4_q8_1) == 36, "q8_1");

#define GL_CAS __attribute__((address_space(4)))
#define GL_GAS __attribute__((address_space(1)))
typedef uint32_t gl_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t gl_u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t gl_u32x2 __attribute__((ext_vector_type(2)));

constexpr int GW_SMAX = 8;     // maximum waves a block (used for read-ahead scratch sizing)
constexpr int GW_REC = 20;     // dwords an activation record: 16 int16 pairs, d, -(d * sum q), 2 pad (80 B: cuts K$ footprint 37.5%)
constexpr int GW_JOBS = GLW4_JOBS;
constexpr int GW_NT = GLW4_NT;

struct GlW4Job { const uint8_t * W; float * out; int64_t os; int64_t rowb; int64_t rgb; int N; int row; };
struct GlW4A { GlW4Job j[GW_JOBS]; int rg0[GW_JOBS + 1]; int nsb, nt; };

// record (32-block b, column t) at dword (b ntl + t) GW_REC: dwords 0 .. 15 glw4::rec_word; 16: d, 17: -(d * sum q)
// (fp32, the sum of the int8s). 16 threads a (b, t) record: coalesced writes, warp-shuffle sum, no divergence.
__global__ void __launch_bounds__(256) k_gl_w4y(const w4_q8_1 * __restrict__ y, int64_t ys, uint32_t * __restrict__ yl, int nb, int nt, int ntl) {
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int r = gid >> 4, w = gid & 15;
    if (r >= nb * ntl) return;
    const int t = r % ntl, b = r / ntl;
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

// a superblock's 9 quads of this lane's row: ROW (ggml rows, 144 B blocks) or v4 (lane-major quads 1 KiB apart)
static __device__ __forceinline__ void gl_w4_load(gl_u32x4 (&w)[9], const uint8_t * p, int64_t qst) {
#pragma unroll
    for (int q = 0; q < 9; ++q) w[q] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (p + q * qst));
}

// S waves a block. NT <= 4: top-of-loop 9-quad prefetch hides full HBM2 latency (~380-417 GB/s on nt=1).
// NT >= 6: staggered in-place prefetching avoids double-buffering 36 VGPRs, 2-col LDS reduction keeps LDS at 2-4 KiB.
template <int NT, int S>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(S == 4 && NT >= 6 && NT <= 12 ? 3 : 2)))
#endif
k_gl_w4(GlW4A A, const uint32_t * __restrict__ ylg) {
    constexpr bool TOP_PREF = (NT <= 4);
    __shared__ float red[NT == 1 ? 1 : 2][S * 64];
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
        constexpr int64_t SBR = 8 * NT * GW_REC;   // dwords of a superblock's records
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wv * SBR;
        gl_u32x16 n = *(const GL_CAS gl_u32x16 *) q;
        gl_u32x2 nd = *(const GL_CAS gl_u32x2 *) (q + 16);
        gl_u32x4 wn[9];
        gl_w4_load(wn, lp + wv * sbs, qst);
#pragma clang loop unroll(disable)
        for (int j = wv; j < nsb; j += S) {
            const uint8_t * lp_next = j + S < nsb ? lp + (j + S) * sbs : lp;   // branchless: single basic block
            gl_u32x4 cur[TOP_PREF ? 9 : 1];
            if constexpr (TOP_PREF) {
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                if (j + S < nsb) gl_w4_load(wn, lp_next, qst);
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
                    uint32_t wq[16];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t v = qs[c] >> (4 * u);
                        wq[2 * c]     = v & 0x000F000Fu;
                        wq[2 * c + 1] = (v >> 8) & 0x000F000Fu;
                    }
                    if constexpr (!TOP_PREF) {
                        if (u == 1) {
                            wn[1 + 2 * p] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (lp_next + (1 + 2 * p) * qst));
                            wn[2 + 2 * p] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (lp_next + (2 + 2 * p) * qst));
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        gl_sync_s(q, n[15]); gl_sync_s(q, nd[1]);
                        const gl_u32x16 y = n;
                        const gl_u32x2 yd = nd;
                        // the next record: this superblock's next, or (after the last) the next superblock of this wave's
                        // (past the end: the scratch has GW_SMAX superblocks of room)
                        const int64_t nx = sb == 7 && t == NT - 1 ? S * SBR : (int64_t) (sb * NT + t + 1) * GW_REC;
                        n = *(const GL_CAS gl_u32x16 *) (q + nx);
                        nd = *(const GL_CAS gl_u32x2 *) (q + nx + 16);
                        const float f = gl_dot16(wq, y);
                        acc[t] = fmaf(__uint_as_float(yd[0]) * dsc, f, acc[t]);
                        acc[t] = fmaf(__uint_as_float(yd[1]), dm, acc[t]);
                    }
                    if constexpr (!TOP_PREF) __builtin_amdgcn_sched_barrier(0);
                }
            }
            q += S * SBR;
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

template <int S>
static void launch_w4(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, hipStream_t st) {
    switch (ntl) {
        case 1:  k_gl_w4<1,  S><<<g, S * 64, 0, st>>>(a, y); break;
        case 2:  k_gl_w4<2,  S><<<g, S * 64, 0, st>>>(a, y); break;
        case 4:  k_gl_w4<4,  S><<<g, S * 64, 0, st>>>(a, y); break;
        case 6:  k_gl_w4<6,  S><<<g, S * 64, 0, st>>>(a, y); break;
        case 8:  k_gl_w4<8,  S><<<g, S * 64, 0, st>>>(a, y); break;
        case 10: k_gl_w4<10, S><<<g, S * 64, 0, st>>>(a, y); break;
        case 12: k_gl_w4<12, S><<<g, S * 64, 0, st>>>(a, y); break;
        case 14: k_gl_w4<14, S><<<g, S * 64, 0, st>>>(a, y); break;
        default: k_gl_w4<16, S><<<g, S * 64, 0, st>>>(a, y); break;
    }
}

// columns a launch for cw real ones: 1, else even (the kernels instantiated)
int ntl_of(int cw) { return cw == 1 ? 1 : (cw + 1) & ~1; }

} // namespace

bool gl_w4_ok(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.type != GGML_TYPE_Q4_K || L.n_mat != 1 || L.r4 || L.rem || L.K % 256 || L.K / 256 > INT_MAX / GW_SMAX) return false;
    return L.row ? L.row_bytes == (size_t) (L.K / 256) * 144 : L.g == 1 && L.W == 36 && L.nsb_full == L.K / 256;
}

size_t gl_w4_rec_bytes(int64_t K, int nt) {
    // records for nsb + GW_SMAX superblocks (the read ahead past the last one)
    return (size_t) (K / 256 + GW_SMAX) * 8 * ntl_of(nt < GW_NT ? nt : GW_NT) * GW_REC * 4;
}

void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl) {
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
    // S depends only on the matrices' total row groups (never on nt), so decode (G9_GL_W4=1) and forward_n match bit for bit.
    // Very wide matrices (lm_head: 3157 rg) win with S=4 (4.9 ms vs 5.5 ms); layer matrices (<= 624 rg) win with S=8 (12.6 ms vs 14.6 ms).
    static const int s_env = getenv("G9_GL_W4_S") ? atoi(getenv("G9_GL_W4_S")) : 0;
    const int S = s_env == 4 ? 4 : s_env == 8 ? 8 : (A.rg0[GW_JOBS] >= 1024 ? 4 : 8);
    const int nl = (nt + GW_NT - 1) / GW_NT;
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = ntl_of(cw);
        const size_t need = gl_w4_rec_bytes(K, cw);
        if (yl.n < need) yl.alloc(need);
        const int nrec = (int) (nb * ntl);
        k_gl_w4y<<<(nrec + 15) / 16, 256, 0, st>>>((const w4_q8_1 *) xq + (size_t) c0 * nb, nb, yl.as<uint32_t>(), (int) nb, cw, ntl);
        GlW4A a = A;
        a.nt = cw;
        for (int j = 0; j < nw; ++j) a.j[j].out = out[j] + (size_t) c0 * os[j];
        const dim3 g((unsigned) A.rg0[GW_JOBS]);
        const uint32_t * y = yl.as<uint32_t>();
        if (S == 4) launch_w4<4>(ntl, g, a, y, st);
        else        launch_w4<8>(ntl, g, a, y, st);
        c0 += cw;
    }
}

} // namespace g9
