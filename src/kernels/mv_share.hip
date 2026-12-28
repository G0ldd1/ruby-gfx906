// G9_MMQK_SHARE: k_mmqk_items' work (mv_mmq.inc: K-quant expert matrices in prefill, one item = one expert and up to NC rows)
// with the activations shared. Bit-identical: the same decode, the same integer sums, the same float operations in the same order.
//
// k_mmqk_items gives each 64-row group of an item to a wave of its own, and each wave reads the item's activations again
// through scalar loads, one row at a time. Measured (micro-test, Q4_K_XL / Q5_K_XL experts, 1024 tokens): with every one of
// those reads a scalar cache hit the kernel would take 1.3 to 1.9 times less time. Here:
//  - a block is BW waves = BW row groups of one item. It reads each 256-weight block's activation words (72 a row) once, into
//    LDS: two buffers, so there is one barrier a block (the next block's words are asked for before this block's sums end)
//  - the sums take them from there as LDS direct operands (src0 of a VALU instruction is the dword at M0, for all 64 lanes): no
//    register holds an activation. Raw rate measured with three waves a SIMD: 1.19 dots a CU and ns against 0.80 with a
//    ds_read a lane and 1.59 with the word in an SGPR already
//  - weights are loaded a 64-weight chunk ahead, not a block ahead: fewer VGPRs, so more waves share a SIMD
//  - Loop: the chunks of a superblock share one copy of the sums (a switch picks the decode). Unrolled, a Q6_K superblock is
//    about 50 KB of code and runs slower than the old kernel
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "mv_share.h"
#include <algorithm>
#include <cstdlib>
#include <utility>

namespace g9 {
namespace share {

// the production load, decode and R11 routines without the generic kernels (as mv_tail4.hip)
template <ggml_type T> struct QT;
static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))
#include "mv_fast.inc"
#include "mv_mmq.inc"
typedef int i32x2 __attribute__((ext_vector_type(2)));

// superblock of a K-quant type: G blocks of 256 weights, W words, Q dword-4 groups then W % 4 tail words; block b's words start at A(b)
template <ggml_type T> struct SB {
    static constexpr int bs = T == GGML_TYPE_Q4_K ? sizeof(block_q4_K) : T == GGML_TYPE_Q5_K ? sizeof(block_q5_K) : sizeof(block_q6_K);
    static constexpr int G = g_of(bs), W = G * bs / 4, Q = W / 4, NCH = 4 * G;
    static constexpr int A(int b) { return (b * bs / 4) / 4 * 4; }
    static_assert(W % 4 <= 1, "at most one tail word");
};

// is word w of the superblock read by the decode of chunk k (block k / 4, its 64-weight chunk k % 4)?
template <ggml_type T, bool R11> constexpr bool uses(int k, int w) {
    const int b = k / 4, c = k % 4;
    if (R11 && T == GGML_TYPE_Q6_K) return (w >= 53 * b + 12 * c && w < 53 * b + 12 * c + 12) || w == 53 * b + 48 + c || w == 52;
    if (R11) { const int n = T == GGML_TYPE_Q5_K ? 10 : 8; return w < 4 || (w >= 4 + n * c && w < 4 + n * c + n); }
    if (T == GGML_TYPE_Q6_K) {   // ql, qh, scales, d (byte ranges in the block)
        const int n = c / 2, r[4][2] = {{64 * n, 64 * n + 64}, {128 + 32 * n, 160 + 32 * n}, {192 + 4 * c, 196 + 4 * c}, {208, 210}};
        for (int i = 0; i < 4; ++i) if (4 * w + 3 >= 210 * b + r[i][0] && 4 * w < 210 * b + r[i][1]) return true;
        return false;
    }
    const int h = T == GGML_TYPE_Q5_K ? 12 : 4;   // d, dmin, scales (, qh)
    return w < h || (w >= h + 8 * c && w < h + 8 * c + 8);
}
// group g (4 words; g == Q: the tail word): 0 not read by chunk k, 1 one word of it (dword load), 4 more (dword-4 load)
template <ggml_type T, bool R11> constexpr int need(int k, int g) {
    int n = 0; for (int w = 4 * g; w < 4 * g + 4 && w < SB<T>::W; ++w) n += uses<T, R11>(k, w);
    return n > 1 ? 4 : n;
}
// groups every chunk reads (Q4_K / Q5_K: scales and high bits) stay in registers for the superblock
template <ggml_type T, bool R11> constexpr bool kept(int g) { for (int k = 0; k < SB<T>::NCH; ++k) if (need<T, R11>(k, g) != 4) return false; return true; }
template <ggml_type T, bool R11> constexpr int n_kept() { int n = 0; for (int g = 0; g <= SB<T>::Q; ++g) n += kept<T, R11>(g) ? 4 : 0; return n; }
template <ggml_type T, bool R11> constexpr int kept_at(int g) { int n = 0; for (int i = 0; i < g; ++i) n += kept<T, R11>(i) ? 4 : 0; return n; }
// the other groups of a chunk: their place in the chunk's registers
template <ggml_type T, bool R11> constexpr int raw_at(int k, int g) { int n = 0; for (int i = 0; i < g; ++i) n += kept<T, R11>(i) ? 0 : need<T, R11>(k, i); return n; }
template <ggml_type T, bool R11> constexpr int n_raw() { int m = 0; for (int k = 0; k < SB<T>::NCH; ++k) m = std::max(m, raw_at<T, R11>(k, SB<T>::Q + 1)); return m; }
// group g of chunk k is already there from chunk j (the same words in the same registers: both halves of 128 Q6_K weights)
template <ggml_type T, bool R11> constexpr bool held(int j, int k, int g) {
    if (j < 0 || raw_at<T, R11>(j, g) != raw_at<T, R11>(k, g) || need<T, R11>(j, g) != need<T, R11>(k, g)) return false;
    for (int w = 4 * g; w < 4 * g + 4 && w < SB<T>::W; ++w) if (uses<T, R11>(j, w) != uses<T, R11>(k, w)) return false;
    return true;
}
template <ggml_type T, bool R11> constexpr int word_in(int k, int g) { for (int i = 0; i < 4; ++i) if (uses<T, R11>(k, 4 * g + i)) return i; return 0; }

template <ggml_type T, bool R11> struct Regs { uint32_t keep[n_kept<T, R11>() ? n_kept<T, R11>() : 1], raw[n_raw<T, R11>()]; };

// chunk k's words, after chunk k - 1's (k > 0) or as the first of a superblock (then the kept groups too)
template <ggml_type T, bool R11, int k>
static __device__ __forceinline__ void load(const uint8_t * sb, int lane, Regs<T, R11> & r) {
    [&]<int... g>(std::integer_sequence<int, g...>) { ([&] {
        constexpr int n = need<T, R11>(k, g), Q = SB<T>::Q, wi = word_in<T, R11>(k, g);
        const auto quad = [&](uint32_t * d) { const u32x4 v = ((const GAS u32x4 *) (sb + g * 1024))[lane]; d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w; };
        if constexpr (kept<T, R11>(g)) { if constexpr (k == 0) quad(r.keep + kept_at<T, R11>(g)); }
        else if constexpr (held<T, R11>(k - 1, k, g)) ;
        else if constexpr (n == 4) quad(r.raw + raw_at<T, R11>(k, g));
        else if constexpr (n == 1) r.raw[raw_at<T, R11>(k, g)] = *(const GAS uint32_t *) (g < Q ? sb + g * 1024 + wi * 4 + (size_t) lane * 16 : sb + Q * 1024 + (size_t) lane * 4);
    }(), ...); }(std::make_integer_sequence<int, SB<T>::Q + 1>());
}

template <ggml_type T, bool R11, int k>
static __device__ __forceinline__ void decode(const Regs<T, R11> & r, int (&q)[16], float (&s)[4]) {
    constexpr int b = k / 4, A = SB<T>::A(b), NW = (SB<T>::bs + 3) / 4;
    uint32_t wv[NW];
    [&]<int... w>(std::integer_sequence<int, w...>) { ([&] {
        constexpr int a = w + A, g = a / 4;
        if constexpr (uses<T, R11>(k, a)) wv[w] = kept<T, R11>(g) ? r.keep[kept_at<T, R11>(g) + a % 4] : r.raw[raw_at<T, R11>(k, g) + (need<T, R11>(k, g) == 4 ? a % 4 : 0)];
        else wv[w] = 0;
    }(), ...); }(std::make_integer_sequence<int, NW>());
    if constexpr (R11) q4_r11_mmq_decode<T, b>(wv, k % 4, q, s);
    else Mmqk<T>::decode(wv, b * SB<T>::bs - 4 * A, k % 4, q, s);
}

// One row against one chunk: Mmqk<T>::dot with the row's 18 words (two q8_1 blocks of {d, d * sum; 32 int8}) at M0 = m + off.
// M0: LDS byte address in bits 15:0, data type in 18:16 (2: dword). One wait state between a write of M0 and its use as an LDS
// direct address (LLVM's hazard rule for gfx9). Nothing else in this kernel uses M0.
#define SH_NEXT "s_add_u32 m0, m0, 4\n s_nop 0\n "
#define SH_FIRST(t, q) "v_dot4_i32_i8 " t ", src_lds_direct, " q ", 0\n "
#define SH_DOT(t, q) SH_NEXT "v_dot4_i32_i8 " t ", src_lds_direct, " q ", " t "\n "
#define SH_Q "v"(q[8 * ib]), "v"(q[8 * ib + 1]), "v"(q[8 * ib + 2]), "v"(q[8 * ib + 3]), "v"(q[8 * ib + 4]), "v"(q[8 * ib + 5]), "v"(q[8 * ib + 6]), "v"(q[8 * ib + 7])
template <ggml_type T, int off, int ib>
static __device__ __forceinline__ void dot_block(const int (&q)[16], const float (&s)[4], int m, float & acc) {
        int t;
        if constexpr (T == GGML_TYPE_Q6_K) {   // acc = fma(fma(s_b, sum_b, s_a * sum_a), d, acc)
            int u;
            asm volatile("s_add_u32 m0, %3, %4\n s_nop 0\n " SH_FIRST("%0", "%5") SH_DOT("%0", "%6") SH_DOT("%0", "%7") SH_DOT("%0", "%8")
                SH_NEXT SH_FIRST("%1", "%9") SH_DOT("%1", "%10") SH_DOT("%1", "%11") SH_DOT("%1", "%12")
                "s_sub_u32 m0, m0, 32\n v_cvt_f32_i32_e32 %0, %0\n v_cvt_f32_i32_e32 %1, %1\n v_mul_f32_e32 %0, %13, %0\n v_fma_f32 %0, %14, %1, %0\n "
                "v_fma_mix_f32 %2, src_lds_direct, %0, %2 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
                : "=&v"(t), "=&v"(u), "+v"(acc) : "s"(m), "n"(off + 36 * ib + 4), SH_Q, "v"(s[2 * ib]), "v"(s[2 * ib + 1]) : "scc", "memory");
        } else                                 // acc = fma(s * sum, d, acc); acc = fma(-min, d * sum_y, acc)
            asm volatile("s_add_u32 m0, %2, %3\n s_nop 0\n " SH_FIRST("%0", "%4") SH_DOT("%0", "%5") SH_DOT("%0", "%6") SH_DOT("%0", "%7")
                SH_DOT("%0", "%8") SH_DOT("%0", "%9") SH_DOT("%0", "%10") SH_DOT("%0", "%11")
                "s_sub_u32 m0, m0, 32\n v_cvt_f32_i32_e32 %0, %0\n v_mul_f32_e32 %0, %12, %0\n "
                "v_fma_mix_f32 %1, src_lds_direct, %0, %1 op_sel:[0,0,0] op_sel_hi:[1,0,0]\n "
                "v_fma_mix_f32 %1, src_lds_direct, -%13, %1 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
                : "=&v"(t), "+v"(acc) : "s"(m), "n"(off + 36 * ib + 4), SH_Q, "v"(s[ib]), "v"(s[2 + ib]) : "scc", "memory");
}
template <ggml_type T, int off>
static __device__ __forceinline__ void dot(const int (&q)[16], const float (&s)[4], int m, float & acc) {
    dot_block<T, off, 0>(q, s, m, acc);
    dot_block<T, off, 1>(q, s, m, acc);
}

// items[blockIdx.y] = (e | nr << 16, r0), nr <= NC; out row r0 + t (os floats apart), weight row = row group * 64 + lane
static constexpr int BW = 4;   // row groups a block
template <ggml_type T, int NC, bool R11>
__global__ void __launch_bounds__(64 * BW) __attribute__((amdgpu_waves_per_eu(2))) k_mmqk_share(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb, size_t rg_bytes) {
    constexpr int NCH = SB<T>::NCH, TR = 4 * BW, NP = 2 * ((NC + TR - 1) / TR), LB = NC * 72;   // TR: rows a pass, NP: passes
    constexpr bool Loop = T == GGML_TYPE_Q6_K;   // what measured faster, packed or not
    static_assert(NP <= 4, "a pass a chunk");
    __shared__ __align__(16) int ly[2 * LB];   // [buffer][chunk][row][18 words]
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16;
    if (nr == 0) return;
    const int tid = threadIdx.x, lane = tid % 64, rg = blockIdx.x * BW + tid / 64, nrg = (N + 63) / 64;
    // a wave past the last row group (their number need not be a multiple of BW) reads the last one and stores nothing
    const uint8_t * sb = W0 + (size_t) e * mat_bytes + (size_t) (rg < nrg ? rg : nrg - 1) * rg_bytes;
    // Activations: 18 16-byte loads a row and block. A lane does load o = tid % 16 of row tid / 16, the lanes o < 2 also load
    // o + 16 of the same rows (its place is a fixed distance away). NP passes when the block has fewer lanes than 16 a row.
    const GAS int * src = (const GAS int *) (y + (int64_t) (it.y + tid / 16) * ys) + (tid % 16) * 4;
    const int d0 = tid / 16 * 9 + tid % 16 * 2 % 9 + tid % 16 * 2 / 9 * NC * 9, d1 = tid / 16 * 9 + (tid % 16 * 2 + 1) % 9 + (tid % 16 * 2 + 1) / 9 * NC * 9;
    const int dst = d0 | d1 << 16;   // where a load's two halves go (8-byte units)
    u32x4 yv;
    const auto y_on = [&](int p) { return tid / 16 + (p >> 1) * TR < nr && (!(p & 1) || tid % 16 < 2); };   // p: pass, bit 0: loads 16, 17
    const auto y_load = [&](int m, int p) { if (y_on(p)) yv = *(const GAS u32x4 *) (src + m * 72 + (p & 1) * 64 + (int64_t) (p >> 1) * TR * ys * 9); };
    const auto y_store = [&](int m, int p) {
        if (!y_on(p)) return;
        i32x2 * l = (i32x2 *) (ly + (m & 1) * LB) + (p & 1) * (27 * NC + 5) + (p >> 1) * TR * 9;
        l[dst & 0xffff] = (i32x2) {(int) yv.x, (int) yv.y}; l[dst >> 16] = (i32x2) {(int) yv.z, (int) yv.w};
    };
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    const int nk = nsb * NCH, m0 = (2 << 16) | __builtin_amdgcn_readfirstlane((int) (size_t) (__attribute__((address_space(3))) int *) ly);
    Regs<T, R11> r;
    load<T, R11, 0>(sb, lane, r);
#pragma unroll
    for (int p = 0; p < NP; ++p) { y_load(0, p); y_store(0, p); }
    __syncthreads();
    int q[16]; float sc[4];
    // chunk c of the superblock (k: of the item): decode it, then ask for the next one's weights
    const auto weights = [&]<int c>(int k) __attribute__((always_inline)) {
        decode<T, R11, c>(r, q, sc);
        constexpr int n = (c + 1) % NCH;
        if constexpr (n == 0) sb += SB<T>::W * 256;
        if (k + 1 < nk) load<T, R11, n>(sb, lane, r);
    };
    // its sums, and a quarter of the next block's activations (that buffer's last readers passed the barrier before this block)
    const auto sums = [&](int k, int c) __attribute__((always_inline)) {
        const int m = k / 4;
        const bool more = k + 4 - c < nk;
        if (more) {
#pragma unroll
            for (int p = 0; p < NP; ++p) if (c == p) y_load(m + 1, p);
        }
        const int mb = m0 + ((m & 1) * LB + c * NC * 18) * 4;
        [&]<int... t0>(std::integer_sequence<int, t0...>) __attribute__((always_inline)) { ([&] {
            if (4 * t0 < nr) {
                dot<T, 72 * (4 * t0)>(q, sc, mb, acc[4 * t0]);
                dot<T, 72 * (4 * t0 + 1)>(q, sc, mb, acc[4 * t0 + 1]);
                dot<T, 72 * (4 * t0 + 2)>(q, sc, mb, acc[4 * t0 + 2]);
                dot<T, 72 * (4 * t0 + 3)>(q, sc, mb, acc[4 * t0 + 3]);
            }
        }(), ...); }(std::make_integer_sequence<int, NC / 4>());
        if (more) {
#pragma unroll
            for (int p = 0; p < NP; ++p) if (c == p) y_store(m + 1, p);
            if (c == 3) __syncthreads();
        }
    };
    const auto chunks = std::make_integer_sequence<int, NCH>();
    if constexpr (Loop) {   // one copy of the sums
#pragma unroll 1
        for (int k = 0; k < nk; ++k) {
            const int kc = k % NCH;
            [&]<int... c>(std::integer_sequence<int, c...>) __attribute__((always_inline)) { ([&] { if (kc == c) weights.template operator()<c>(k); }(), ...); }(chunks);
            sums(k, k % 4);
        }
    } else {
#pragma unroll 1
        for (int k = 0; k < nk; k += NCH)
            [&]<int... c>(std::integer_sequence<int, c...>) __attribute__((always_inline)) { ([&] { weights.template operator()<c>(k + c); sums(k + c, c % 4); }(), ...); }(chunks);
    }
    const int row = rg * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) it.y * os + row;
#pragma unroll
    for (int t0 = 0; t0 < NC; t0 += 4)
        if (t0 < nr)
#pragma unroll
            for (int t = t0; t < t0 + 4; ++t) if (t < nr) o[(int64_t) t * os] = acc[t];
}

template <ggml_type T, int NC, bool R11>
static void launch(const V4Layout & L, const void * W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    for (int i = 0; i < n; i += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) (L.n_rg + BW - 1) / BW, (unsigned) std::min(65535, n - i));
        k_mmqk_share<T, NC, R11><<<grid, 64 * BW, 0, s>>>((const uint8_t *) W, L.mat_bytes, it + i, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes);
    }
}

template <ggml_type T, bool R11>
static bool pick(int nc, const V4Layout & L, const void * W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    if (nc == 16) { launch<T, 16, R11>(L, W, it, n, y, ys, out, os, s); return true; }
    if constexpr (T != GGML_TYPE_Q6_K) if (nc == 8) { launch<T, 8, R11>(L, W, it, n, y, ys, out, os, s); return true; }   // Q6_K at 8 rows: no faster
    return false;
}

} // namespace share

bool mv_mmqk_share(const V4Layout & L, const void * W, int nc, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    static const bool on = [] { const char * v = getenv("G9_MMQK_SHARE"); return !v || atoi(v) != 0; }();
    if (!on || n < 1 || L.row || L.r4 || L.rem || L.nsb_full < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T: return L.r11 ? share::pick<T, true>(nc, L, W, it, n, yb, ys, out, os, s) : share::pick<T, false>(nc, L, W, it, n, yb, ys, out, os, s);
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
#undef C
        default: return false;
    }
}

} // namespace g9
