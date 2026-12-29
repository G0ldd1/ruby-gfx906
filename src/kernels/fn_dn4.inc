// ---------------------------------------------------------------- Flash-Next dense matvecs of an MTP verify (G9_FN_DN4)
// Included at the end of mv.hip (ffp-contract off: every fused multiply-add below is written as one).
//
// k_fn_dn<NT>: up to 3 matrices on the same q8_1 input (GDN qkv + gate, attention q + k + v, an output matrix or the lm head
// alone) against 2 to 5 columns in one launch. Every output is bit for bit mv_q8's: the per-chunk / per-superblock
// arithmetic and the order of each float sum are the old kernels'; only which wave does what, and when, is different.
//
// A block is one wave of 64 threads, so the card spreads the work over its SIMDs evenly: the old blocks of 5 waves put 2
// waves on one SIMD and 1 on the others and waited for the slowest. A wave works alone:
//  - ROW matrices (lane = a 32-weight chunk): S rows. Chunks 0..63 of each row first, a row a step, their sums kept in LDS;
//    then the last 16 chunks, four rows a step (2560 columns). 6144 columns: three times 64 chunks of each row. The
//    activations are loaded once a pass.
//  - v4 matrices (lane = a row of a 64-row group): one superblock. The sums go to memory, and the row group's last wave
//    adds them in the old order (chains c, c + S, c + 2 S, .. first, then the S chains).
namespace fk4 {
using fk::u4v; using fk::dot4; using fk::ldw; using fk::h2f_lo; using fk::h2f_hi;

// T: ggml type, + 64 for v4; rb: bytes a row (ROW) / row group (v4); b0: first block; S: ROW: rows a wave (a multiple of 4), v4: the
// old kernel's waves; nb: superblocks a row (10 or 24); g0: v4: the first of the matrix's superblocks in the scratch
struct DnMat { const uint8_t * W; float * out; int T, N, rb, os, b0, S, nb, g0; };

#define DN_OPQ(p) __asm__ volatile("" : "+s"(p))   // the scalar loads behind this pointer cannot be hoisted over it (bounds the SGPRs alive)
#define DN_FIX(x) __asm__ volatile("" : "+v"(x))   // x is computed here, not sunk to its use: one column's temporaries die before the next one's
typedef const CAS uint32_t * csp;

// Lane exchanges without address registers (__shfl / __shfl_xor keep one VGPR a distance alive): partner l ^ O by ds_bpermute
// (32), ds_swizzle (16, 4) or DPP (8, 2, 1), which has no LDS round trip
template <int C> static __device__ __forceinline__ float dpp(float v) { return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), C, 0xF, 0xF, true)); }
template <int O> static __device__ __forceinline__ float sx(float v, int l) {
    if constexpr (O == 32) return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ 32) << 2, __float_as_int(v)));
    else if constexpr (O == 8) return dpp<0x128>(v);   // row_ror:8
    else if constexpr (O == 2) return dpp<0x4E>(v);    // quad_perm 2 3 0 1
    else if constexpr (O == 1) return dpp<0xB1>(v);    // quad_perm 1 0 3 2
    else return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (O << 10) | 0x1F));
}
// fk::rs_red's reduce-scatter over the 64 lanes: v[idx] of M columns ends in lanes l with the same l / (64 / M)
template <int M, int O, bool S8> static __device__ __forceinline__ void rsum(float * v, int l, int & idx) {
    if constexpr (O > 0) {
        if constexpr (M > 1) {
            constexpr int h = M / 2;
            const bool hi = (l & O) != 0;
#pragma unroll
            for (int i = 0; i < h; ++i) {
                const float keep = hi ? v[h + i] : v[i], send = hi ? v[i] : v[h + i];
                v[i] = keep + sx<O>(send, l);
            }
            idx += hi ? h : 0;
            rsum<h, O / 2, false>(v, l, idx);
        } else {   // S8: lanes l and l ^ 8 hold the same sum, so row_ror:4 is as good as l ^ 4
            if constexpr (O == 4 && S8) v[0] += dpp<0x124>(v[0]); else v[0] += sx<O>(v[0], l);
            rsum<1, O / 2, S8 || O == 8>(v, l, idx);
        }
    }
}
// the sum over each 16 lanes, same order (8, 4, 2, 1)
static __device__ __forceinline__ float sum16(float v) { v += dpp<0x128>(v); v += dpp<0x124>(v); v += dpp<0x4E>(v); v += dpp<0xB1>(v); return v; }

static __device__ __forceinline__ uint32_t lo16(const void * p) { return (uint32_t) *(const unsigned short *) p; }

// ---- ROW: a lane's chunk of every column (y), one row's weights decoded once (g), one column's partial (dot)
struct YP { u4v a, b; uint32_t ds, sm; };          // ds: the two q8_1 scales, sm: the two sums of 16 quants, as fp16 (|sum| <= 2032: exact)
struct Y6 { u4v a, b; uint32_t ds; int na, nb; };   // na, nb: -32 x the sums of 16 quants
static __device__ __forceinline__ int sum_q(const u4v & a) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) s = dot4(0x01010101, (int) a[k], s);
    return s;
}
static __device__ __forceinline__ uint32_t i2h(int v) { const __half h = __float2half((float) v); return (uint32_t) *(const unsigned short *) &h; }

// A lane's weights of one row. The 4 lanes of a quad (chunks 4 n .. 4 n + 3) load the superblock's header between them, a
// word or two each (Wr), and read each other's by DPP (full): a superblock's bytes are read about once. The addresses are a
// scalar row pointer + a lane offset that stays the same for every row (Of), so a step costs no address arithmetic.
struct Of { uint32_t h, q, e; };
template <int C> static __device__ __forceinline__ uint32_t qp(uint32_t v) { return (uint32_t) __builtin_amdgcn_update_dpp((int) v, (int) v, C, 0xF, 0xF, true); }   // quad_perm
template <class X> static __device__ __forceinline__ X gl(const uint8_t * row, uint32_t o) { return *(const GAS X *) ((const GAS uint8_t *) row + o); }
static __device__ __forceinline__ uint2 gl2(const uint8_t * row, uint32_t o) { const uint64_t x = gl<uint64_t>(row, o); uint2 r; r.x = (uint32_t) x; r.y = (uint32_t) (x >> 32); return r; }
template <ggml_type T> struct Wl;
template <> struct Wl<GGML_TYPE_Q4_K> {
    struct Wr { uint32_t h; u4v q; };
    static __device__ __forceinline__ Of of(uint32_t o, int c) { return {o + 4 * (c & 3), o + 16 + 16 * c, 0}; }
    static __device__ __forceinline__ void load(const uint8_t * r, const Of & o, Wr & w) { w.h = gl<uint32_t>(r, o.h); w.q = gl<u4v>(r, o.q); }
    static __device__ __forceinline__ void full(const Wr & r, int, fk::kq<GGML_TYPE_Q4_K>::W & w) { w.h[0] = qp<0x00>(r.h); w.h[1] = qp<0x55>(r.h); w.h[2] = qp<0xAA>(r.h); w.h[3] = qp<0xFF>(r.h); w.q = r.q; }
};
template <> struct Wl<GGML_TYPE_Q5_K> {   // e: two of the 8 qh words: lanes 0, 2 words 0-3 (even chunks use them), lanes 1, 3 words 4-7 (odd)
    struct Wr { uint32_t h; uint2 e; u4v q; };
    static __device__ __forceinline__ Of of(uint32_t o, int c) { return {o + 4 * (c & 3), o + 48 + 16 * c, o + 16 + 16 * (c & 1) + 4 * (c & 2)}; }
    static __device__ __forceinline__ void load(const uint8_t * r, const Of & o, Wr & w) { w.h = gl<uint32_t>(r, o.h); w.e = gl2(r, o.e); w.q = gl<u4v>(r, o.q); }
    static __device__ __forceinline__ void full(const Wr & r, int, fk::kq<GGML_TYPE_Q5_K>::W & w) {
        w.h[0] = qp<0x00>(r.h); w.h[1] = qp<0x55>(r.h); w.h[2] = qp<0xAA>(r.h); w.h[3] = qp<0xFF>(r.h);
        w.qh[0] = qp<0x44>(r.e.x); w.qh[1] = qp<0x44>(r.e.y); w.qh[2] = qp<0xEE>(r.e.x); w.qh[3] = qp<0xEE>(r.e.y); w.q = r.q; }
};
template <> struct Wl<GGML_TYPE_Q6_K> {   // h: lanes 0, 1 the quad's two scale words, lanes 2, 3 bytes 206..209: d in the upper half
    struct Wr { uint32_t h; u4v e, q; };
    static __device__ __forceinline__ Of of(uint32_t o, int c) {
        const int n = c >> 2, k = c & 3; return {o + (k < 2 ? 192 + 8 * n + 4 * k : 206), o + 64 * n + 16 * k, o + 128 + 32 * n + 16 * (k & 1)}; }
    static __device__ __forceinline__ void load(const uint8_t * r, const Of & o, Wr & w) { w.h = gl<uint32_t>(r, o.h); w.e = gl<u4v>(r, o.e); w.q = gl<u4v>(r, o.q); }
};
struct WlX {   // IQ4_XS, R4S: lanes 0, 1 the two header words
    struct Wr { uint32_t h; u4v q; };
    static __device__ __forceinline__ Of of(uint32_t o, int c) { return {o + 4 * (c & 1), o + 8 + 16 * c, 0}; }
    static __device__ __forceinline__ void load(const uint8_t * r, const Of & o, Wr & w) { w.h = gl<uint32_t>(r, o.h); w.q = gl<u4v>(r, o.q); }
};
template <> struct Wl<GGML_TYPE_IQ4_XS> : WlX {
    static __device__ __forceinline__ void full(const Wr & r, int, fk::kq<GGML_TYPE_IQ4_XS>::W & w) { w.h.x = qp<0x00>(r.h); w.h.y = qp<0x55>(r.h); w.q = r.q; }
};
template <> struct Wl<G9_R4S> : WlX {
    static __device__ __forceinline__ void full(const Wr & r, int, fk::kq<G9_R4S>::W & w) { w.hx = qp<0x00>(r.h); w.s0 = qp<0x55>(r.h); w.s1 = 0u; w.q = r.q; }
};
template <> struct Wl<GGML_TYPE_IQ3_S> {   // h: d, the scales, the quad's qh word
    struct Wr { uint32_t h, sg; uint2 q; };
    static __device__ __forceinline__ Of of(uint32_t o, int c) { const int k = c & 3; return {o + (k == 0 ? 0 : k == 1 ? 106 : 66 + 4 * (c >> 2)), o + 2 + 8 * c, o + 74 + 4 * c}; }
    static __device__ __forceinline__ void load(const uint8_t * r, const Of & o, Wr & w) { w.h = gl<uint32_t>(r, o.h); w.q = gl2(r, o.q); w.sg = gl<uint32_t>(r, o.e); }
    static __device__ __forceinline__ void full(const Wr & r, int, fk::kq<GGML_TYPE_IQ3_S>::W & w) { w.d = qp<0x00>(r.h); w.sc = qp<0x55>(r.h); w.qhw = qp<0xAA>(r.h); w.sg = r.sg; w.q = r.q; }
};

template <ggml_type T> struct Rw {   // IQ4_XS, R4S, IQ3_S: fk::kq's own decode and scaling
    typedef fk::kq<T> Q; typedef typename Q::Y Y; typedef typename Q::S S;
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { Q::load_y(y, c, v); }
    static __device__ __forceinline__ void dec(const typename Wl<T>::Wr & r, int c, S & s, int (&g)[8]) { typename Q::W w; Wl<T>::full(r, c, w); Q::prep(w, c, s); Q::dec(w, s, g); }
    static __device__ __forceinline__ float dot(const int (&g)[8], const S & s, const Y & v) {
        int r = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) r = dot4(g[k], (int) v.a[k], r);
#pragma unroll
        for (int k = 0; k < 4; ++k) r = dot4(g[4 + k], (int) v.b[k], r);
        return Q::comb(r, 0, s, v);
    }
};
// fp16 (low / high half of a word) x fp32, rounded once, in one instruction (v_fma_mix_f32 x, y, -0). As assembly so that the
// conversions are not hoisted out of the row loop (2 registers a column each)
static __device__ __forceinline__ float mxl(uint32_t h, float f) { float r; __asm__("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel_hi:[1,0,0]" : "=v"(r) : "v"(h), "v"(f)); return r; }
static __device__ __forceinline__ float mxh(uint32_t h, float f) { float r; __asm__("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(h), "v"(f)); return r; }
template <ggml_type T> struct RwK {   // Q4_K, Q5_K: kq::dot / fin_k with the weights decoded once and the sums of y kept
    typedef fk::kq<T> Q; typedef YP Y; struct S { float da, db, ma, mb; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const block_q8_1 * ya = y + 2 * (c >> 1); const int l0 = (c & 1) * 16;
        v.a = fk::ld16(ya->qs + l0); v.b = fk::ld16(ya[1].qs + l0); v.ds = lo16(&ya->ds) | (lo16(&ya[1].ds) << 16);
        v.sm = i2h(sum_q(v.a)) | (i2h(sum_q(v.b)) << 16);
    }
    static __device__ __forceinline__ void dec(const typename Wl<T>::Wr & r, int c, S & s, int (&g)[8]) {
        typename Q::W w; Wl<T>::full(r, c, w); typename Q::S k; Q::prep(w, c, k);
        // exact: a 11-bit d times a 6-bit scale. d x (scale x sum) and (d x scale) x sum then round the same exact product
        s.da = k.d * (float) k.sa; s.db = k.d * (float) k.sb; s.ma = k.dmin * (float) k.ma; s.mb = k.dmin * (float) k.mb;
        const int ja = 2 * (c >> 1), jb = ja + 1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k];
            if constexpr (T == GGML_TYPE_Q5_K) {
                const uint32_t h = w.qh[k];
                g[k] = (int) ((q & 0x0F0F0F0Fu) | (((h >> ja) & 0x01010101u) << 4)); g[4 + k] = (int) (((q >> 4) & 0x0F0F0F0Fu) | (((h >> jb) & 0x01010101u) << 4));
            } else { g[k] = (int) (q & 0x0F0F0F0Fu); g[4 + k] = (int) ((q >> 4) & 0x0F0F0F0Fu); }
        }
    }
    static __device__ __forceinline__ float dot(const int (&g)[8], const S & s, const Y & v) {
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { ia = dot4(g[k], (int) v.a[k], ia); ib = dot4(g[4 + k], (int) v.b[k], ib); }
        return mxl(v.ds, s.da * (float) ia - mxl(v.sm, s.ma)) + mxh(v.ds, s.db * (float) ib - mxh(v.sm, s.mb));
    }
};
template <> struct Rw<GGML_TYPE_Q4_K> : RwK<GGML_TYPE_Q4_K> {};
template <> struct Rw<GGML_TYPE_Q5_K> : RwK<GGML_TYPE_Q5_K> {};
template <> struct Rw<GGML_TYPE_Q6_K> {
    typedef Y6 Y; struct S { float fa, fb; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const int n = c >> 2, sub = c & 3, off = 16 * (sub & 1);
        const block_q8_1 * ya = y + 4 * n + (sub >> 1), * yb = ya + 2;
        v.a = fk::ld16(ya->qs + off); v.b = fk::ld16(yb->qs + off); v.ds = lo16(&ya->ds) | (lo16(&yb->ds) << 16);
        v.na = -32 * sum_q(v.a); v.nb = -32 * sum_q(v.b);
    }
    static __device__ __forceinline__ void dec(const Wl<GGML_TYPE_Q6_K>::Wr & r, int c, S & s, int (&g)[8]) {
        const int k8 = 8 * (c & 3), sh = c & 2;   // kq::prep: scales 8 n + sub, 8 n + 4 + sub
        const float d = h2f_hi(qp<0xAA>(r.h));
        s.fa = d * (float) (int) (int8_t) (qp<0x00>(r.h) >> k8); s.fb = d * (float) (int) (int8_t) (qp<0x55>(r.h) >> k8);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = r.q[k], h = r.e[k] >> sh;
            g[k] = (int) ((q & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4)); g[4 + k] = (int) (((q >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4));
        }
    }
    static __device__ __forceinline__ float dot(const int (&g)[8], const S & s, const Y & v) {
        int ia = v.na, ib = v.nb;
#pragma unroll
        for (int k = 0; k < 4; ++k) { ia = dot4(g[k], (int) v.a[k], ia); ib = dot4(g[4 + k], (int) v.b[k], ib); }
        return mxl(v.ds, s.fa) * (float) ia + mxh(v.ds, s.fb) * (float) ib;
    }
};

#ifndef FN_DN4_PF
#define FN_DN4_PF 0   // ROW: the next row's weights in flight
#endif
static constexpr int dn_p(int nt) { return nt <= 1 ? 1 : nt <= 2 ? 2 : nt <= 4 ? 4 : 8; }   // LDS floats a row and pass

// chunks ch .. ch + 63 of n rows from r0 on: sums to L[(s * NP + p) * P + column]
template <ggml_type T, int NT, int NP>
static __device__ __forceinline__ void dn_heads(const DnMat & m, int r0, int n, int p, const block_q8_1 * y, int ys, float * L) {
    using WL = Wl<T>; using R = Rw<T>;
    constexpr int P = dn_p(NT);
    const int lane = threadIdx.x, cc = lane & 7, sbk = p * 8 + (lane >> 3);
    typename R::Y Y[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) R::load_y(y + j * ys + sbk * 8, cc, Y[j]);
    const Of of = WL::of((uint32_t) (sbk * fk::kq<T>::BS), cc);
    const uint8_t * w = m.W + (size_t) r0 * m.rb;
    typename WL::Wr w0, w1;
    WL::load(w, of, w0);
    const bool wr = (lane & (64 / P - 1)) == 0;
#pragma clang loop unroll(disable)
    for (int s = 0; s < n; ++s) {
        w += m.rb;
        if (FN_DN4_PF) WL::load(s + 1 < n ? w : m.W, of, w1);
        typename R::S sc; int gd[8];
        R::dec(w0, cc, sc, gd);
        float v[P];
#pragma unroll
        for (int j = NT; j < P; ++j) v[j] = 0.0f;
#pragma unroll
        for (int j = 0; j < NT; ++j) { v[j] = R::dot(gd, sc, Y[j]); DN_FIX(v[j]); }   // (no 0 + x first: the last sum starts at 0, so a zero's sign cannot differ)
        if (FN_DN4_PF) w0 = w1; else WL::load(s + 1 < n ? w : m.W, of, w0);
        int idx = 0;
        rsum<P, 32, false>(v, lane, idx);
        if (wr) L[(s * NP + p) * P + idx] = v[0];
    }
}
template <ggml_type T, int NT>
static __device__ __forceinline__ void dn_row(const DnMat & m, int b, const block_q8_1 * y, int ys, float * L) {
    using WL = Wl<T>; using R = Rw<T>;
    constexpr int P = dn_p(NT);
    const int lane = threadIdx.x, r0 = b * m.S, n = min(m.S, m.N - r0);   // S % 4 == 0, N % 4 == 0 (the host checks)
    if constexpr (fk::ktab<T>::N > 0) { fk::ktab<T>::fill(lane, 64); __syncthreads(); }
    if (T == GGML_TYPE_Q6_K && m.nb == 24) {
#pragma clang loop unroll(disable)
        for (int p = 0; p < 3; ++p) dn_heads<T, NT, 3>(m, r0, n, p, y, ys, L);
        for (int i = lane; i < n * P; i += 64) {
            const int r = i / P, j = i - r * P;
            if (j < NT) m.out[(size_t) j * m.os + r0 + r] = ((0.0f + L[3 * r * P + j]) + L[(3 * r + 1) * P + j]) + L[(3 * r + 2) * P + j];
        }
        return;
    }
    dn_heads<T, NT, 1>(m, r0, n, 0, y, ys, L);
    const int cc = lane & 7, sbk = 8 + (lane >> 3 & 1), g = lane >> 4;
    typename R::Y Y[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) R::load_y(y + j * ys + sbk * 8, cc, Y[j]);
    const Of of = WL::of((uint32_t) (g * m.rb + sbk * fk::kq<T>::BS), cc);
    const uint8_t * w = m.W + (size_t) r0 * m.rb;
    typename WL::Wr w0;
    WL::load(w, of, w0);
    const bool wr = (lane & 15) == 0;
    float * o = m.out + r0 + g;
    const float * l = L + g * P;
#pragma clang loop unroll(disable)
    for (int s = 0; s < n; s += 4) {
        w += 4 * m.rb;
        typename R::S sc; int gd[8];
        R::dec(w0, cc, sc, gd);
        float v[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) { v[j] = R::dot(gd, sc, Y[j]); DN_FIX(v[j]); }
        WL::load(s + 4 < n ? w : m.W, of, w0);
#pragma unroll
        for (int j = 0; j < NT; ++j) { v[j] = sum16(v[j]); DN_FIX(v[j]); }
        if (wr) {
#pragma unroll
            for (int j = 0; j < NT; ++j) o[(size_t) j * m.os + s] = (0.0f + l[s * P + j]) + v[j];
        }
    }
}

// ---- v4: one superblock (256 weights, a row a lane) against all columns; s[t]: the old kernels' sum of the superblock
template <ggml_type T, int NT> struct V4 {   // IQ4_XS (FastN's math)
    static constexpr int W = 34;
    static __device__ __forceinline__ void run(const uint32_t * w, const block_q8_1 * y, int ys, float (&s)[NT]) {
        const float dw = h2f_bits(w[0] & 0xFFFFu);
        const uint32_t sh = w[0] >> 16;
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            csp p = (csp) (y + ib); DN_OPQ(p);
            int g[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) { const uint32_t q = w[2 + 4 * ib + j]; g[j] = fk::kq<GGML_TYPE_IQ4_XS>::lut_s(q); g[4 + j] = fk::kq<GGML_TYPE_IQ4_XS>::lut_s(q >> 4); }
            const int ls = (int) (((w[1] >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                csp q = p + (int64_t) t * ys * 9;
                int r = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) { r = dot4(g[j], (int) q[1 + j], r); r = dot4(g[4 + j], (int) q[5 + j], r); }
                r = __mul24(r, ls);
                s[t] += dw * h2f_bits(q[0] & 0xFFFFu) * (float) r;
                DN_FIX(s[t]);
            }
        }
    }
};
template <ggml_type T, int NT> struct V4K {   // Q4_K, Q5_K (vec_dot_q4_K_q8_1 / q5_K, iqs = 0, 2, .. 30)
    static constexpr int W = T == GGML_TYPE_Q5_K ? 44 : 36, Q0 = T == GGML_TYPE_Q5_K ? 12 : 4;
    static __device__ __forceinline__ void run(const uint32_t * w, const block_q8_1 * y, int ys, float (&s)[NT]) {
        const float dx = h2f_lo(w[0]), dm = h2f_hi(w[0]);
        const uint32_t sc16[6] = {w[1] & 0xFFFFu, w[1] >> 16, w[2] & 0xFFFFu, w[2] >> 16, w[3] & 0xFFFFu, w[3] >> 16};
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int jm = p & 1;
            const uint32_t a0 = sc16[jm], a2 = sc16[jm + 2], a4 = sc16[jm + 4];
            const uint32_t x0 = p < 2 ? a0 & 0x3f3fu : (a4 & 0x0f0fu) | ((a0 & 0xc0c0u) >> 2), x1 = p < 2 ? a2 & 0x3f3fu : ((a4 >> 4) & 0x0f0fu) | ((a2 & 0xc0c0u) >> 2);
            const int sc[2] = {(int) (x0 & 255u), (int) (x0 >> 8)}, mn[2] = {(int) (x1 & 255u), (int) (x1 >> 8)};
            int g[4][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v0 = w[Q0 + 8 * p + k], v1 = w[Q0 + 8 * p + k + 4];
                g[k][0] = (int) (v0 & 0x0F0F0F0Fu); g[k][1] = (int) (v1 & 0x0F0F0F0Fu); g[k][2] = (int) ((v0 >> 4) & 0x0F0F0F0Fu); g[k][3] = (int) ((v1 >> 4) & 0x0F0F0F0Fu);
                if constexpr (T == GGML_TYPE_Q5_K) {
                    const uint32_t h0 = w[4 + k] >> (2 * p), h1 = w[8 + k] >> (2 * p);
                    g[k][0] |= (int) ((h0 << 4) & 0x10101010u); g[k][1] |= (int) ((h1 << 4) & 0x10101010u);
                    g[k][2] |= (int) (((h0 >> 1) << 4) & 0x10101010u); g[k][3] |= (int) (((h1 >> 1) << 4) & 0x10101010u);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                csp q = (csp) (y + 2 * p + (int64_t) t * ys); DN_OPQ(q);
                const float d0 = h2f_bits(q[0] & 0xFFFFu), d1 = h2f_bits(q[9] & 0xFFFFu);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float fd = 0.0f, fm = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u0 = (int) q[9 * i + 1 + k], u1 = (int) q[9 * i + 5 + k];
                        const int dot1 = dot4(g[k][2 * i + 1], u1, dot4(g[k][2 * i], u0, 0)), dot2 = dot4(0x01010101, u1, dot4(0x01010101, u0, 0));
                        fd += (i ? d1 : d0) * (float) __mul24(dot1, sc[i]);
                        fm += (i ? d1 : d0) * (float) __mul24(dot2, mn[i]);
                    }
                    s[t] += dx * fd - dm * fm;
                    DN_FIX(s[t]);
                }
            }
        }
    }
};
template <int NT> struct V4<GGML_TYPE_Q4_K, NT> : V4K<GGML_TYPE_Q4_K, NT> {};
template <int NT> struct V4<GGML_TYPE_Q5_K, NT> : V4K<GGML_TYPE_Q5_K, NT> {};

// Wave b of the matrix: superblock b % nb of row group b / nb; a row group's last wave adds the nb sums
template <ggml_type T, int NT>
static __device__ __forceinline__ void dn_v4(const DnMat & m, int b, const block_q8_1 * y, int ys, float * tmp, unsigned int * cnt) {
    using V = V4<T, NT>;
    const int lane = threadIdx.x, nb = m.nb, rg = b / nb, j = b - rg * nb;
    float s[NT];
    {
        uint32_t w[V::W];
        load_sb<V::W>(m.W + (size_t) rg * m.rb + (size_t) j * V::W * 256, lane, w);
        V::run(w, y + (int64_t) j * 8, ys, s);
    }
    float * tr = tmp + (size_t) (m.g0 + rg * nb) * 64 * NT + lane;
#pragma unroll
    for (int t = 0; t < NT; ++t) tr[(j * NT + t) * 64] = s[t];
    __threadfence();
    unsigned int * c = cnt + m.g0 / 10 + rg;   // (g0 counts superblocks, 10 or more a row group)
    unsigned int old = 0;
    if (lane == 0) old = atomicAdd(c, 1u);
    if ((int) __builtin_amdgcn_readfirstlane(old) != nb - 1) return;
    __threadfence();
    if (lane == 0) atomicExch(c, 0u);
    const int row = rg * 64 + lane, S = m.S;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v[3][8];
        // (a term that does not exist adds nothing; v holds some other superblock's sum there)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            if (i == 2 && nb <= 2 * S) break;
#pragma unroll
            for (int k = 0; k < 8; ++k) v[i][k] = __hip_atomic_load(tr + (min(i * S + k, nb - 1) * NT + t) * 64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= S) break;
            float x = v[0][k];
            if (S + k < nb) x += v[1][k];
            if (nb > 2 * S && 2 * S + k < nb) x += v[2][k];
            a += x;
        }
        if (row < m.N) m.out[(size_t) t * m.os + row] = a;
    }
}

template <int NT>
static __device__ __forceinline__ void dn_mat(const DnMat & m, int b, const block_q8_1 * y, int ys, float * L, float * tmp, unsigned int * cnt) {
    switch (m.T) {
        case GGML_TYPE_Q4_K:         dn_row<GGML_TYPE_Q4_K, NT>(m, b, y, ys, L); break;
        case GGML_TYPE_Q5_K:         dn_row<GGML_TYPE_Q5_K, NT>(m, b, y, ys, L); break;
        case GGML_TYPE_Q6_K:         dn_row<GGML_TYPE_Q6_K, NT>(m, b, y, ys, L); break;
        case GGML_TYPE_IQ4_XS:       dn_row<GGML_TYPE_IQ4_XS, NT>(m, b, y, ys, L); break;
        case GGML_TYPE_IQ3_S:        dn_row<GGML_TYPE_IQ3_S, NT>(m, b, y, ys, L); break;
        case (int) G9_R4S:           dn_row<G9_R4S, NT>(m, b, y, ys, L); break;
        case 64 + GGML_TYPE_Q4_K:    dn_v4<GGML_TYPE_Q4_K, NT>(m, b, y, ys, tmp, cnt); break;
        case 64 + GGML_TYPE_Q5_K:    dn_v4<GGML_TYPE_Q5_K, NT>(m, b, y, ys, tmp, cnt); break;
        case 64 + GGML_TYPE_IQ4_XS:  dn_v4<GGML_TYPE_IQ4_XS, NT>(m, b, y, ys, tmp, cnt); break;
        default: break;
    }
}
}   // namespace fk4

#ifndef FN_DN4_WPE
#define FN_DN4_WPE 3
#endif
// L: the largest S x passes x dn_p(NT) floats. tmp: 64 x NT floats a v4 superblock; cnt: a counter a v4 row group, 0 before and after a launch
template <int NT>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(FN_DN4_WPE))) k_fn_dn(fk4::DnMat m0, fk4::DnMat m1, fk4::DnMat m2, const block_q8_1 * __restrict__ y, int ys,
        float * __restrict__ tmp, unsigned int * cnt) {
    extern __shared__ float L[];
    const int b = blockIdx.x;
    const fk4::DnMat m = b < m1.b0 ? m0 : b < m2.b0 ? m1 : m2;
    fk4::dn_mat<NT>(m, b - m.b0, y, ys, L, tmp, cnt);
}

// ---- host side
static bool fn_dn4_on() { static const bool on = !getenv("G9_FN_DN4") || atoi(getenv("G9_FN_DN4")) != 0; return on; }
// n <= 3 matrices of 2560 (or one of 6144) columns on the same q8_1 input (nt rows of ys blocks), out[i] with os[i] floats
// between columns. false: a type, shape or column count it does not serve, nothing ran
bool mv_fn_dn(const DevMat * const * W, float * const * out, const int64_t * os, int n, const void * y, int64_t ys, int nt, hipStream_t s) {
    if (!fn_dn4_on() || g_generic || nt < 2 || nt > 5 || n < 1 || n > 3) return false;
    fk4::DnMat m[3] = {};
    const int K = (int) W[0]->L.K, NP = K == 6144 ? 3 : 1;
    if (K != 2560 && (K != 6144 || n > 1)) return false;
    int g0 = 0, S = 4;
    for (int i = 0; i < n; ++i) {
        const V4Layout & L = W[i]->L;
        if (!W[i]->quant() || L.n_mat != 1 || L.K != K || L.rem || L.N < 4) return false;
        m[i].W = W[i]->mat(0); m[i].out = out[i]; m[i].N = (int) L.N; m[i].os = (int) os[i]; m[i].nb = K / 256;
        if (L.row) {
            const ggml_type t = r4_ptype(L);
            if (!(t == GGML_TYPE_Q6_K || (K == 2560 && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ3_S || t == G9_R4S))) || L.N % 4) return false;
            m[i].T = (int) t; m[i].rb = (int) L.row_bytes;
        } else {
            if (!(L.type == GGML_TYPE_IQ4_XS || L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K) || L.nsb_full != K / 256) return false;
            m[i].T = 64 + (int) L.type; m[i].rb = (int) L.rg_bytes; m[i].S = waves_for(L); m[i].g0 = g0;
            if (m[i].S > 8 || m[i].S * (K == 6144 ? 3 : 2) < K / 256) return false;   // dn_v4 adds chains of up to 2 (3) superblocks
            g0 += (int) ((L.N + 63) / 64) * (K / 256);
        }
    }
    constexpr int G0 = 2560;   // superblocks the scratch holds
    if (g0 > G0) return false;
    for (; S < 64; S += 4) {   // rows a ROW wave: as few as keep the waves within 3 a SIMD
        int w = 0;
        for (int i = 0; i < n; ++i) if (m[i].T < 64) w += (m[i].N + S - 1) / S;
        if (w <= 720) break;
    }
    int b = 0;
    for (int i = 0; i < 3; ++i) {
        if (i >= n) { m[i].b0 = INT_MAX; continue; }
        m[i].b0 = b;
        if (m[i].T >= 64) b += (m[i].N + 63) / 64 * m[i].nb;
        else { m[i].S = S; b += (m[i].N + S - 1) / S; }
    }
    float * tmp = nullptr; unsigned int * cnt = nullptr;
    if (g0) {   // a stream's scratch on its card: 3.3 MB, kept for the life of the process
        static std::mutex mx; static std::map<std::pair<int, hipStream_t>, char *> scr;
        int dev = 0; G9_CK(hipGetDevice(&dev));
        const size_t nf = (size_t) G0 * 64 * 5 * sizeof(float), nc = (G0 / 10 + 8) * sizeof(int);
        std::lock_guard<std::mutex> lk(mx);
        char *& p = scr[{dev, s}];
        if (!p) { G9_CK(hipMalloc((void **) &p, nf + nc)); G9_CK(hipMemsetAsync(p + nf, 0, nc, s)); }
        tmp = (float *) p; cnt = (unsigned int *) (p + nf);
    }
    const block_q8_1 * yb = (const block_q8_1 *) y;
    const size_t lds = (size_t) S * NP * fk4::dn_p(nt) * sizeof(float);
    switch (nt) {
#define C(NT) case NT: k_fn_dn<NT><<<b, 64, lds, s>>>(m[0], m[1], m[2], yb, (int) ys, tmp, cnt); break;
        C(2) C(3) C(4) C(5)
#undef C
    }
    return true;
}
bool mv_fn_out(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s) {
    const DevMat * p = &W;
    return mv_fn_dn(&p, &out, &os, 1, y, ys, nt, s);
}
