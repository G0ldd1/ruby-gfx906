// G9_FN_XG (default 1; 0: the launches it replaces): Flash-Next's routed experts at an MTP verify (nt 2..5 tokens, top K
// each): every distinct expert is read and decoded once for all the tokens that chose it. Included by mv_xg.hip.
//
//   k_xg_gu   = k_moe_rows + k_mv_x_ids2 (gate, up) + k_swiglu_q8: hidden rows h_z = silu(g) u as q8_1, one launch
//   k_xg_dn   = k_mv_x_ids / k_mv_fast_ids (down) + k_moe_out: the tokens' outputs, one launch
//
// A "pair" z = t K + k is token t's k-th expert, ids[z] its matrix. Every value a pair gets comes from the integer sums, the
// float expressions and the order of sums of the launches above (the same S logical waves over the superblocks), so the
// output is bit-identical; what is shared is the loads and the decode (grid lookup, signs) of the weights.
//
// Groups without a host sync: the grid has nz = nt K slots of blockIdx.z, the most distinct experts there can be. A block
// finds the g-th distinct expert (in order of first pair) itself: lane i holds ids[i], a compare with one id gives the
// 64-bit mask of the pairs that chose it. Blocks past the last group return at once and come last in the dispatch order.
//
// k_xg_gu, block (b, g): 32 rows b of group g's expert, lanes 0-31 = gate's rows, 32-63 = up's same rows (the v4 layout has
// 64 rows side by side, so a half is half of each 1 KB load). A block ends with g and u of one q8_1 block in one wave: SwiGLU
// and the conversion need no other block. 10 blocks an expert for a half (320 rows), as many as gate + up had row groups.
// k_xg_dn, block (rg, g): 64 rows of down. The block that brings a row group's count of finished pairs to nz sums the
// tokens' experts in slot order and adds the shared expert (no block ever waits for another).
#pragma clang fp contract(off)

#define XGAS __attribute__((address_space(1)))
#define XCAS __attribute__((address_space(4)))
typedef uint32_t xg4 __attribute__((ext_vector_type(4)));
#define XGI static __device__ __forceinline__

struct XgGu {
    const uint8_t * Wg, * Wu;        // gate / up expert stacks (v4, one type and shape)
    const int * ids, * idu;          // nz matrix indices each (idu differs from ids only with the expert cache)
    size_t mat_bytes, rg_bytes;
    const block_q8_1 * y;            // nt rows of x, yz blocks apart
    block_q8_1 * hq;                 // nz rows, hz blocks apart
    int64_t yz, hz;
    int nz, tinv;                    // tinv: z -> its token = z tinv >> 16
};
struct XgDn {
    const uint8_t * W;
    const int * ids;
    size_t mat_bytes, rg_bytes;
    const block_q8_1 * y;            // nz hidden rows, yz blocks apart
    float * dn;                      // nz rows of n floats (scratch)
    int * cnt;                       // n_rg counters, 0 before and after the launch
    const float * w, * sh, * sg;     // pair weights, shared expert rows (os apart), its gate
    float * out;                     // nt rows, os floats apart
    int64_t yz, os;
    int nz, K, nt, n;
};

// ---------------------------------------------------------------- groups
// the pairs of the g-th distinct id, in order of first pair (bits of the result; 0: there are fewer). No loop over the groups: a
// lane ands, over the id's bits, the mask of the lanes with the same bit, which leaves its own group's mask; the lanes that are
// the first of theirs number the groups. A token's ids are distinct (top K), so a group has at most nt pairs
#define XG_IDBITS 12
XGI uint64_t xg_group(int v, int nz, int g) {
    const uint64_t all = nz >= 64 ? ~0ull : (1ull << nz) - 1;
    uint32_t lo = ~0u, hi = ~0u;
#pragma unroll
    for (int b = 0; b < XG_IDBITS; ++b) {
        const uint32_t sb = (uint32_t) __builtin_amdgcn_sbfe(v, b, 1);   // the lane's bit, 32 times
        const uint64_t z = __builtin_amdgcn_uicmp(sb, 0u, 32);           // lanes whose bit is 0
        lo &= sb ^ (uint32_t) z; hi &= sb ^ (uint32_t) (z >> 32);
    }
    const uint64_t first = __builtin_amdgcn_uicmp(__builtin_amdgcn_mbcnt_hi(hi, __builtin_amdgcn_mbcnt_lo(lo, 0u)), 0u, 32) & all;   // none of its group in a lane below
    const uint32_t nth = __builtin_amdgcn_mbcnt_hi((uint32_t) (first >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t) first, 0u));
    const uint64_t at = __builtin_amdgcn_uicmp(nth, (uint32_t) g, 32) & first;
    if (!at) return 0;
    return __builtin_amdgcn_uicmp((uint32_t) v, (uint32_t) __builtin_amdgcn_readlane(v, __builtin_ctzll(at)), 32) & all;
}

// ---------------------------------------------------------------- decode
// bytes of a superblock's words (B constant once unrolled)
template <int BO> struct XgA {
    const uint32_t * w;
    __device__ __forceinline__ uint32_t r32(int B) const { B += BO; return B & 3 ? __builtin_amdgcn_alignbyte(w[(B >> 2) + 1], w[B >> 2], B & 3) : w[B >> 2]; }
    __device__ __forceinline__ uint32_t r16(int B) const { B += BO; return (w[B >> 2] >> (8 * (B & 3))) & 0xFFFFu; }
    __device__ __forceinline__ uint32_t r8(int B) const { B += BO; return (w[B >> 2] >> (8 * (B & 3))) & 0xFFu; }
};
// the same read with s_set_gpr_idx, for a rolled loop (G9_XG_ROLL)
typedef uint32_t xg32 __attribute__((ext_vector_type(32)));
struct XgR {
    const xg32 & v; int bo;
    __device__ __forceinline__ uint32_t r32(int B) const { B += bo; return __builtin_amdgcn_alignbyte(v[(B >> 2) + 1], v[B >> 2], B & 3); }
    __device__ __forceinline__ uint32_t r8(int B) const { B += bo; return __builtin_amdgcn_ubfe(v[B >> 2], 8 * (B & 3), 8); }
    __device__ __forceinline__ uint32_t r16(int B) const { B += bo; return __builtin_amdgcn_ubfe(v[B >> 2], 8 * (B & 3), 16); }
};
XGI uint32_t xrd32(const uint32_t * w, int B) { return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4); }
XGI uint32_t xrd16(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu; }
XGI uint32_t xrd8(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
XGI float xh2f(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
// bytes of g negated where t's byte is 1 (t: bytes of 0 / 1)
XGI int xsgn(uint32_t g, uint32_t t) { return (int) ((g ^ __builtin_amdgcn_perm(0u, 0x0000FF00u, t)) + t); }
// 7 sign bits and their parity as the 8th: a product of copies at 0, 7, 14, 21 (no carries), the bit count's low bit at 28
XGI void xsgn7(uint32_t s7, uint32_t & a, uint32_t & b) {
    const uint32_t p = __umul24(s7, 0x00204081u) + ((uint32_t) __builtin_popcount(s7) << 28);
    a = p & 0x01010101u; b = (p >> 4) & 0x01010101u;
}
// the same from a table in LDS behind the grid: entry s = 8 bytes, 0xFF where the weight is negative (bit i of s)
template <int AT> XGI void xslut(const uint32_t * lds, uint32_t s, uint32_t g0, uint32_t g1, int & a, int & b) {
    const uint32_t m0 = lds[AT + 2 * s], m1 = lds[AT + 2 * s + 1];
    a = (int) ((g0 ^ m0) + (m0 & 0x01010101u)); b = (int) ((g1 ^ m1) + (m1 & 0x01010101u));
}
// entry i of that table; P: 7 signs and their parity
template <bool P> XGI void xslut_fill(uint32_t * lds, int i) {
    uint32_t a, b;
    if constexpr (P) xsgn7(i, a, b);
    else { a = __umul24(i & 15, 0x00204081u) & 0x01010101u; b = __umul24(i >> 4, 0x00204081u) & 0x01010101u; }
    lds[2 * i] = a * 255u; lds[2 * i + 1] = b * 255u;
}
XGI uint32_t xsgn4(uint32_t nib) { return __umul24(nib, 0x00204081u) & 0x01010101u; }

#ifndef G9_XG_SLUT
#define G9_XG_SLUT 1
#endif
#ifndef G9_XG_TOUCH
#define G9_XG_TOUCH 1
#endif
#ifndef G9_XG_ROLL
#define G9_XG_ROLL 0
#endif
#ifndef G9_XG_FULL
#define G9_XG_FULL 0     // superblocks of up to this many words are loaded whole, the others a block at a time
#endif
#define XG_NSB 5          // superblocks a row of gate / up (2560 weights), one a wave
// a 32-weight sub-block of type T: g = its 8 signed 4-byte groups, sc = its scale; fin = the integer ggml gets from the dots
template <ggml_type T> struct Xg { static constexpr bool ok = false; };

// a q8_1 block's 9 ints (d and its sum, 32 x int8). The loads of every token go out before a sub-block's decode and land under it;
// volatile keeps them there (the compiler sinks a plain one into the token's branch, where the wave waits for it)
struct XgY { int v[9]; __device__ __forceinline__ int operator[](int i) const { return v[i]; } };
typedef int xg8i __attribute__((ext_vector_type(8), aligned(4)));
XGI void xg_ly(const XCAS int * p, XgY & y) {
    const xg8i a = *(const volatile XCAS xg8i *) p;
#pragma unroll
    for (int i = 0; i < 8; ++i) y.v[i] = a[i];
    y.v[8] = *(const volatile XCAS int *) (p + 8);
}
// touches the 64-byte lines of [p, p + 576 B) (p + B for a smaller B): the scalar cache starts a launch empty, and a wave would
// wait for each line in turn. The words land in d, which must stay untouched until xg_tdone
template <int B>
XGI void xg_touch(const XCAS int * p, int & d) {
    if constexpr (B == 576) asm volatile(".irp o,0x0,0x40,0x80,0xc0,0x100,0x140,0x180,0x1c0,0x200,0x23c\ns_load_dword %0, %1, \\o\n.endr" : "=&s"(d) : "s"(p));
    else if constexpr (B == 144) asm volatile(".irp o,0x0,0x40,0x80,0x8c\ns_load_dword %0, %1, \\o\n.endr" : "=&s"(d) : "s"(p));
    else asm volatile("s_load_dword %0, %1, 0x0\ns_load_dword %0, %1, 0x40\ns_load_dword %0, %1, 0x44" : "=&s"(d) : "s"(p));
}
XGI void xg_tdone(int d) { asm volatile("s_waitcnt lgkmcnt(0)" :: "s"(d)); }
XGI int xdot8(const int (&g)[8], const XgY & y) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_sdot4(g[i], y[1 + i], s, false);
    return s;
}
XGI int xdot44(const int (&g)[8], uint32_t sc, const XgY & y) {   // IQ2_XS / IQ2_S: a 4-bit scale a half
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) s0 = __builtin_amdgcn_sdot4(g[i], y[1 + i], s0, false);
#pragma unroll
    for (int i = 4; i < 8; ++i) s1 = __builtin_amdgcn_sdot4(g[i], y[1 + i], s1, false);
    return (__mul24(s0, (int) (sc & 15)) + __mul24(s1, (int) (sc >> 4)) + (s0 + s1) / 2) / 4;
}

template <> struct Xg<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    static constexpr int SG = 128;   // sign table entries
    static constexpr int LW = 512, BS = sizeof(block_iq2_xxs);
    static __device__ const uint32_t * grid() { return (const uint32_t *) iq2xxs_grid; }
    template <class R> XGI void dec(const R & w, int ib, const uint32_t * lds, int (&g)[8], uint32_t & sc) {
        const uint32_t q = w.r32(2 + 8 * ib), aux = w.r32(6 + 8 * ib);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t gi = (q >> (8 * k)) & 0xFF;
            if constexpr (G9_XG_SLUT) xslut<LW>(lds, __builtin_amdgcn_ubfe(aux, 7 * k, 7), lds[2 * gi], lds[2 * gi + 1], g[2 * k], g[2 * k + 1]);
            else { uint32_t a, b; xsgn7(__builtin_amdgcn_ubfe(aux, 7 * k, 7), a, b); g[2 * k] = xsgn(lds[2 * gi], a); g[2 * k + 1] = xsgn(lds[2 * gi + 1], b); }
        }
        sc = aux >> 27 | 1;
    }
    XGI int fin(const int (&g)[8], uint32_t sc, const XgY & y) { return __mul24(xdot8(g, y), (int) sc) / 8; }
};
template <> struct Xg<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    static constexpr int SG = 128;   // sign table entries
    static constexpr int LW = 1024, BS = sizeof(block_iq2_xs);
    static __device__ const uint32_t * grid() { return (const uint32_t *) iq2xs_grid; }
    template <class R> XGI void dec(const R & w, int ib, const uint32_t * lds, int (&g)[8], uint32_t & sc) {
        const uint32_t qa = w.r32(2 + 8 * ib), qb = w.r32(6 + 8 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = l < 2 ? qa : qb, gi = __builtin_amdgcn_ubfe(q, 16 * (l & 1), 9);
            const uint32_t s = __builtin_amdgcn_ubfe(q, 16 * (l & 1) + 9, 7);
            if constexpr (G9_XG_SLUT) xslut<LW>(lds, s, lds[2 * gi], lds[2 * gi + 1], g[2 * l], g[2 * l + 1]);
            else { uint32_t a, b; xsgn7(s, a, b); g[2 * l] = xsgn(lds[2 * gi], a); g[2 * l + 1] = xsgn(lds[2 * gi + 1], b); }
        }
        sc = w.r8(66 + ib);
    }
    XGI int fin(const int (&g)[8], uint32_t sc, const XgY & y) { return xdot44(g, sc, y); }
};
template <> struct Xg<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true;
    static constexpr int SG = 0;   // no sign table: with the 8 KB grid fewer blocks would fit a CU
    static constexpr int LW = 2048, BS = sizeof(block_iq2_s);
    static __device__ const uint32_t * grid() { return (const uint32_t *) iq2s_grid; }
    template <class R> XGI void dec(const R & w, int ib, const uint32_t * lds, int (&g)[8], uint32_t & sc) {
        const uint32_t qs = w.r32(2 + 4 * ib), sg = w.r32(34 + 4 * ib), qh = w.r8(66 + ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            g[2 * l] = xsgn(lds[2 * gi], xsgn4(__builtin_amdgcn_ubfe(sg, 8 * l, 4)));
            g[2 * l + 1] = xsgn(lds[2 * gi + 1], xsgn4(__builtin_amdgcn_ubfe(sg, 8 * l + 4, 4)));
        }
        sc = w.r8(74 + ib);
    }
    XGI int fin(const int (&g)[8], uint32_t sc, const XgY & y) { return xdot44(g, sc, y); }
};
template <> struct Xg<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true;
    static constexpr int SG = 128;   // sign table entries
    static constexpr int LW = 256, BS = sizeof(block_iq3_xxs);
    static __device__ const uint32_t * grid() { return (const uint32_t *) iq3xxs_grid; }
    template <class R> XGI void dec(const R & w, int ib, const uint32_t * lds, int (&g)[8], uint32_t & sc) {
        const uint32_t aux = w.r32(66 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = lds[w.r8(2 + 8 * ib + 2 * l)], g1 = lds[w.r8(3 + 8 * ib + 2 * l)], s = __builtin_amdgcn_ubfe(aux, 7 * l, 7);
            if constexpr (G9_XG_SLUT) xslut<LW>(lds, s, g0, g1, g[2 * l], g[2 * l + 1]);
            else { uint32_t a, b; xsgn7(s, a, b); g[2 * l] = xsgn(g0, a); g[2 * l + 1] = xsgn(g1, b); }
        }
        sc = aux >> 28;
    }
    XGI int fin(const int (&g)[8], uint32_t sc, const XgY & y) { const int s = xdot8(g, y); return (__mul24(s, (int) sc) + s / 2) / 2; }
};
template <> struct Xg<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true;
    static constexpr int SG = 256;   // sign table entries
    static constexpr int LW = 512, BS = sizeof(block_iq3_s);
    static __device__ const uint32_t * grid() { return (const uint32_t *) iq3s_grid; }
    template <class R> XGI void dec(const R & w, int ib, const uint32_t * lds, int (&g)[8], uint32_t & sc) {
        const uint32_t qh = w.r8(66 + ib), sg = w.r32(74 + 4 * ib);
        const uint32_t qa = w.r32(2 + 8 * ib), qb = w.r32(6 + 8 * ib);
        uint32_t g0[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) g0[i] = lds[(((i < 4 ? qa : qb) >> (8 * (i & 3))) & 0xFF) | ((qh << (8 - i)) & 0x100)];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            if constexpr (G9_XG_SLUT) xslut<LW>(lds, __builtin_amdgcn_ubfe(sg, 8 * l, 8), g0[2 * l], g0[2 * l + 1], g[2 * l], g[2 * l + 1]);
            else { g[2 * l] = xsgn(g0[2 * l], xsgn4(__builtin_amdgcn_ubfe(sg, 8 * l, 4))); g[2 * l + 1] = xsgn(g0[2 * l + 1], xsgn4(__builtin_amdgcn_ubfe(sg, 8 * l + 4, 4))); }
        }
        sc = 1 + 2 * ((w.r8(106 + ib / 2) >> (4 * (ib & 1))) & 15);
    }
    XGI int fin(const int (&g)[8], uint32_t sc, const XgY & y) { return __mul24(xdot8(g, y), (int) sc); }
};

// sub-block ib for tokens t .. n - 1: s[t] += d dy sumi (nested, so a group of n tokens takes one branch)
template <ggml_type T, int MT, int t>
XGI void xg_tok(const int (&g)[8], uint32_t sc, float dw, const XgY (&y)[MT], int n, float (&s)[MT]) {
    if constexpr (t < MT) {
        if (t == 0 || n > t) {
            s[t] += dw * xh2f((uint32_t) y[t][0] & 0xFFFFu) * Xg<T>::fin(g, sc, y[t]);
            xg_tok<T, MT, t + 1>(g, sc, dw, y, n, s);
        }
    }
}
// one ggml block (256 weights) for the group's tokens, its float sum a token; o: its first int in a q8_1 row
template <ggml_type T, int MT, class R>
XGI void xg_blk(const R & w, const XCAS int * const (&y)[MT], int o, int n, const uint32_t * lds, float (&s)[MT]) {
    const float dw = xh2f(w.r16(0));
#pragma unroll
    for (int t = 0; t < MT; ++t) s[t] = 0.0f;
    auto sub = [&](int ib) {   // 32 weights: one q8_1 block (9 ints) of each token
        int g[8]; uint32_t sc;
        XgY yb[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) xg_ly(y[t] + o + 9 * ib, yb[t]);
        Xg<T>::dec(w, ib, lds, g, sc);
        xg_tok<T, MT, 0>(g, sc, dw, yb, n, s);
    };
    if constexpr (G9_XG_ROLL) {
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) sub(ib);
    } else {
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) sub(ib);
    }
}
// the words [LO, HI) of a full superblock of W words; p: its bytes at this lane's 16-byte column, l: the lane's column
template <int W, int LO, int HI>
XGI void xg_load(const uint8_t * sb, int l, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = LO / 4; q <= (HI - 1) / 4 && q < Q; ++q) {
        const xg4 v = __builtin_nontemporal_load((const XGAS xg4 *) (sb + q * 1024) + l);
        wv[4 * q] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q > LO ? 4 * Q : LO; w < HI; ++w) wv[w] = __builtin_nontemporal_load((const XGAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256) + l);
}

// block b (0, 1) of a superblock into w; returns its first byte there
template <int BS>
XGI int xg_lblk(const uint8_t * sb, int l, int b, xg32 & w) {
    constexpr int W = BS / 2, L1 = BS / 4 / 4 * 4;   // the second block's first 16-byte column
    uint32_t a[W];
    if (!b) {
        xg_load<W, 0, (BS + 3) / 4>(sb, l, a);
#pragma unroll
        for (int i = 0; i < (BS + 3) / 4; ++i) w[i] = a[i];
        return 0;
    }
    xg_load<W, L1, W>(sb, l, a);
#pragma unroll
    for (int i = L1; i < W; ++i) w[i - L1] = a[i];
    return BS - 4 * L1;
}

#ifndef G9_XG_WPE
#define G9_XG_WPE 5
#endif
// q8_1 of 32 values, one a lane (lanes 0-31): q8_1_store's formula
XGI void xg_q8(float v, block_q8_1 * b, int l) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    b->qs[l] = q;
    if (l == 0) b->ds = make_half2(d, d * sum);
}

template <ggml_type T, int MT>
__global__ void __launch_bounds__(XG_NSB * 64) __attribute__((amdgpu_waves_per_eu(G9_XG_WPE))) k_xg_gu(XgGu a) {
    constexpr int BS = Xg<T>::BS, W = BS / 2, LW = Xg<T>::LW;   // two blocks (of 4 k + 2 bytes) a superblock of BS / 2 words
    __shared__ float red[7 * MT * 64];
    __shared__ __attribute__((aligned(8))) uint32_t lds[LW + (G9_XG_SLUT ? 2 * Xg<T>::SG : 0)];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    // loads first: the ids, then the grid, then (once the group is known) this wave's first superblock
    int v = a.ids[lane < a.nz ? lane : 0];
    constexpr int U = (LW + XG_NSB * 64 - 1) / (XG_NSB * 64);
    uint32_t gv[U];
    const uint32_t * grid = Xg<T>::grid();
#pragma unroll
    for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * XG_NSB * 64; gv[u] = grid[i < LW ? i : LW - 1]; }
    const uint64_t m = xg_group(v, a.nz, blockIdx.z);
    if (!m) return;
    const int n = __builtin_popcountll(m), z0 = __builtin_ctzll(m);
    int zt[MT];
    const XCAS int * y[MT];
    uint64_t r = m;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        zt[t] = r ? __builtin_ctzll(r) : z0; r &= r - 1;
        y[t] = (const XCAS int *) (a.y + (int64_t) ((zt[t] * a.tinv) >> 16) * a.yz);
    }
#if G9_XG_TOUCH
    int tc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xg_touch<576>(y[t] + wave * 144, tc[t]);
#endif
    const int hb = blockIdx.x, l = (hb & 1) * 32 + (lane & 31);   // the rows' column in their 64-row group
    const uint8_t * base = (lane < 32 ? a.Wg + (size_t) ((const XCAS int *) a.ids)[z0] * a.mat_bytes : a.Wu + (size_t) ((const XCAS int *) a.idu)[z0] * a.mat_bytes)
        + (size_t) (hb >> 1) * a.rg_bytes;
    const uint8_t * sb = base + wave * (size_t) (W * 256);
#if G9_XG_ROLL
    xg32 w; int bo = xg_lblk<BS>(sb, l, 0, w);
#else
    uint32_t w[W];
    xg_load<W, 0, W <= G9_XG_FULL ? W : (BS + 3) / 4>(sb, l, w);
#endif
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * XG_NSB * 64; if (i < LW) lds[i] = gv[u]; }
    if constexpr (G9_XG_SLUT && Xg<T>::SG > 0) if ((int) threadIdx.x < Xg<T>::SG) xslut_fill<Xg<T>::SG == 128>(lds + LW, threadIdx.x);
#if G9_XG_TOUCH
#pragma unroll
    for (int t = 0; t < MT; ++t) xg_tdone(tc[t]);
#endif
    __syncthreads();
    // S = 3 logical waves of the sums before: p_w = superblock w's two blocks, then those of w + 3, added one at a time
    float s0[MT], s1[MT];
#if G9_XG_ROLL
#pragma clang loop unroll(disable)
    for (int b = 0; b < 2; ++b) {
        float q[MT];
        xg_blk<T, MT>(XgR{w, bo}, y, wave * 144 + b * 72, n, lds, q);
        if (!b) bo = xg_lblk<BS>(sb, l, 1, w);
#pragma unroll
        for (int t = 0; t < MT; ++t) { if (b) s1[t] = q[t]; else s0[t] = q[t]; }
    }
#else
    xg_blk<T, MT>(XgA<0>{w}, y, wave * 144, n, lds, s0);
    if constexpr (W > G9_XG_FULL) { __builtin_amdgcn_sched_barrier(0); xg_load<W, BS / 4, W>(sb, l, w); __builtin_amdgcn_sched_barrier(0); }
    xg_blk<T, MT>(XgA<BS>{w}, y, wave * 144 + 72, n, lds, s1);
#endif
#pragma unroll
    for (int t = 0; t < MT; ++t) if (t < n) {
        float * p = red + t * 7 * 64 + lane;
        if (wave < 3) p[wave * 64] = (0.0f + s0[t]) + s1[t];
        else { p[(2 * wave - 3) * 64] = s0[t]; p[(2 * wave - 2) * 64] = s1[t]; }
    }
    __syncthreads();
    if (wave < n) {   // a wave a token
        const float * p = red + wave * 7 * 64 + lane;
        const float s = ((0.0f + ((p[0] + p[3 * 64]) + p[4 * 64])) + ((p[64] + p[5 * 64]) + p[6 * 64])) + p[2 * 64];
        const float u = __shfl_xor(s, 32, 64);
        if (lane < 32) xg_q8((s / (1.0f + expf(-s))) * u, a.hq + (int64_t) zt[wave] * a.hz + hb, lane);
    }
}

// ---------------------------------------------------------------- down
// a superblock is 9 words, two 18-byte blocks. The launches before summed a row's NS superblocks as S logical waves (w:
// superblocks w, w + S, ..); here P waves of two superblocks: a logical wave's two, or two logical waves of one
template <ggml_type T> struct XgD { static constexpr bool ok = false; };
template <> struct XgD<GGML_TYPE_IQ4_NL> {   // 32-weight blocks, two float terms each (Fast<IQ4_NL>::block)
    static constexpr bool ok = true;
    static constexpr int NS = 10, S = 8, P = 5, YB = 1;
    static constexpr int J0(int w) { return w < 2 ? w : 2 * w - 2; }
    static constexpr int J1(int w) { return w < 2 ? w + 8 : 2 * w - 1; }
    XGI int tab(uint32_t n) {   // the 16-entry table (kvalues_iq4nl) at the low nibbles of n's bytes
        const uint32_t k = n & 0x07070707u, m = __builtin_amdgcn_perm(0u, 0x00008000u, n & 0x08080808u);   // selector 8: bit 15 as a byte
        return (int) ((__builtin_amdgcn_perm(0x71594535u, 0x26190D01u, k) & m) | (__builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, k) & ~m));
    }
    template <int MT, int BO> XGI void blk(const uint32_t * w, const XCAS int * const (&y)[MT], int o, int n, float (&acc)[MT]) {
        const float dw = xh2f(xrd16(w, BO));
        int lo[4], hi[4];
        XgY yb[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) xg_ly(y[t] + o, yb[t]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const uint32_t q = xrd32(w, BO + 2 + 4 * i); lo[i] = tab(q); hi[i] = tab(q >> 4); }
        tok<MT, 0>(lo, hi, dw, yb, n, acc);
    }
    template <int MT, int t> XGI void tok(const int (&lo)[4], const int (&hi)[4], float dw, const XgY (&y)[MT], int n, float (&acc)[MT]) {
        if constexpr (t < MT) {
            if (t == 0 || n > t) {
                const XgY & yb = y[t];
                const float d = dw * xh2f((uint32_t) yb[0] & 0xFFFFu);
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int q = 0;
#pragma unroll
                    for (int i = 2 * h; i < 2 * h + 2; ++i) { q = __builtin_amdgcn_sdot4(lo[i], yb[1 + i], q, false); q = __builtin_amdgcn_sdot4(hi[i], yb[5 + i], q, false); }
                    s += d * q;
                }
                acc[t] += s;
                tok<MT, t + 1>(lo, hi, dw, y, n, acc);
            }
        }
    }
};
template <> struct XgD<GGML_TYPE_Q2_0> {   // 64-weight blocks, one float term a 32 (vec_dot_q2_0_q8_1)
    static constexpr bool ok = true;
    static constexpr int NS = 5, S = 3, P = 3, YB = 2;
    static constexpr int J0(int w) { return w; }
    static constexpr int J1(int w) { return w + 3; }   // 5: none
    XGI int crumbs(uint32_t x) {   // a byte's 4 crumbs - 1 as 4 bytes
        x = (x | x << 12) & 0x000F000Fu; x = (x | x << 6) & 0x03030303u;
        return (int) __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, x);
    }
    template <int MT, int BO> XGI void blk(const uint32_t * w, const XCAS int * const (&y)[MT], int o, int n, float (&acc)[MT]) {
        const float dw = xh2f(xrd16(w, BO));
        float s[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int g[8];
            XgY yb[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) xg_ly(y[t] + o + 9 * c, yb[t]);
#pragma unroll
            for (int i = 0; i < 8; ++i) g[i] = crumbs(xrd8(w, BO + 2 + 8 * c + i));
            tok<MT, 0>(g, dw, yb, n, s);
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] += s[t];
    }
    template <int MT, int t> XGI void tok(const int (&g)[8], float dw, const XgY (&y)[MT], int n, float (&s)[MT]) {
        if constexpr (t < MT) {
            if (t == 0 || n > t) {
                const XgY & yb = y[t];
                s[t] += dw * xh2f((uint32_t) yb[0] & 0xFFFFu) * xdot8(g, yb);
                tok<MT, t + 1>(g, dw, y, n, s);
            }
        }
    }
};

#define XG_K 10   // experts a token

#ifndef G9_XG_DWPE
#define G9_XG_DWPE 6
#endif
template <ggml_type T, int MT>
__global__ void __launch_bounds__(XgD<T>::P * 64) __attribute__((amdgpu_waves_per_eu(G9_XG_DWPE))) k_xg_dn(XgDn a) {
    using D = XgD<T>;
    __shared__ float red[D::S * MT * 64];
    __shared__ int cnt;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int v = a.ids[lane < a.nz ? lane : 0], rg = blockIdx.x;
    const uint64_t m = xg_group(v, a.nz, blockIdx.z);
    if (!m) return;
    const int n = __builtin_popcountll(m), z0 = __builtin_ctzll(m);
    int zt[MT];
    const XCAS int * y[MT];
    uint64_t r = m;
#pragma unroll
    for (int t = 0; t < MT; ++t) { zt[t] = r ? __builtin_ctzll(r) : z0; r &= r - 1; y[t] = (const XCAS int *) (a.y + (int64_t) zt[t] * a.yz); }
    const uint8_t * base = a.W + (size_t) ((const XCAS int *) a.ids)[z0] * a.mat_bytes + (size_t) rg * a.rg_bytes;
    const int j0 = D::J0(wave), j1 = D::J1(wave);
    const bool two = j1 < D::NS, chain = j1 == j0 + D::S;
    uint32_t w0[9], w1[9];
#if G9_XG_TOUCH
    int tc[2 * MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) { xg_touch<72 * D::YB>(y[t] + j0 * 18 * D::YB, tc[2 * t]); xg_touch<72 * D::YB>(y[t] + (two ? j1 : j0) * 18 * D::YB, tc[2 * t + 1]); }
#endif
    xg_load<9, 0, 9>(base + j0 * 9 * 256, lane, w0);
    xg_load<9, 0, 9>(base + (two ? j1 : j0) * 9 * 256, lane, w1);
    __builtin_amdgcn_sched_barrier(0);
#if G9_XG_TOUCH
#pragma unroll
    for (int t = 0; t < 2 * MT; ++t) xg_tdone(tc[t]);
#endif
    float p[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) p[t] = 0.0f;
    D::template blk<MT, 0>(w0, y, j0 * 2 * D::YB * 9, n, p);
    D::template blk<MT, 18>(w0, y, (j0 * 2 + 1) * D::YB * 9, n, p);
    if (!chain) {
#pragma unroll
        for (int t = 0; t < MT; ++t) { if (t < n) red[(t * D::S + j0) * 64 + lane] = p[t]; p[t] = 0.0f; }
    }
    if (two) {
        D::template blk<MT, 0>(w1, y, j1 * 2 * D::YB * 9, n, p);
        D::template blk<MT, 18>(w1, y, (j1 * 2 + 1) * D::YB * 9, n, p);
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) if (t < n) red[(t * D::S + (chain ? j0 : j1)) * 64 + lane] = p[t];
    __syncthreads();
    const int row = rg * 64 + lane;
    for (int t = wave; t < n; t += D::P) {   // the tokens shared out over the waves
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < D::S; ++w) s += red[(t * D::S + w) * 64 + lane];
        a.dn[(int64_t) zt[t] * a.n + row] = s;
    }
    // the row group's last block: k_moe_out (its fma chain in slot order, then the shared expert)
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) cnt = __hip_atomic_fetch_add(a.cnt + rg, n, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + n;
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(cnt) != a.nz) return;
    __threadfence();
    if (threadIdx.x == 0) a.cnt[rg] = 0;
    for (int t = wave; t < a.nt; t += D::P) {
        float d[XG_K], o = 0.0f;
#pragma unroll
        for (int k = 0; k < XG_K; ++k) d[k] = *(const volatile float *) (a.dn + (int64_t) (t * XG_K + k) * a.n + row);
#pragma unroll
        for (int k = 0; k < XG_K; ++k) o = fmaf(((const XCAS float *) a.w)[t * XG_K + k], d[k], o);
        a.out[t * a.os + row] = fmaf(a.sh[t * a.os + row], ((const XCAS float *) a.sg)[t], o);
    }
}
