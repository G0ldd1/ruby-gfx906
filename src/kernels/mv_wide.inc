// mv_wide.inc (included by mv.hip): 5 to 8 columns of a dense matrix in one launch, the weights read and decoded once.
// Without it mv_q8 runs 4 + 1 .. 4 columns (ROW), or 8 / 4 + n with a decode a column (v4): a second pass over the weights.
// A draft check of 5 to 8 tokens (copied text) is where it counts. Per column the sums and their order are the
// one-column kernel's, so the output is the same bit for bit. G9_MV_WIDE=0: off.
static bool g_wide = !getenv("G9_MV_WIDE") || atoi(getenv("G9_MV_WIDE")) != 0;
static bool g_q4kn = !getenv("G9_MV_Q4KN") || atoi(getenv("G9_MV_Q4KN")) != 0;   // two-column Q4_K launches, below
void mv_set_wide(bool on) { g_wide = g_q4kn = on; }

// two columns of a v4 Q4_K matrix, the weights decoded once (mv_wide.hip)
static bool mv_q4kn(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    if (!g_q4kn || g_generic || L.row || L.type != GGML_TYPE_Q4_K || L.rem || L.n_mat != 1) return false;
    const int S = waves_for(L);
    if (nt < 2) return false;
    for (; nt > 1; nt -= 2, y += 2 * ys, out += 2 * os)   // two columns a launch: wider ones spill and measured slower
        mvk_q4kn<2>(dim3((unsigned) L.n_rg, ks), 64 * S, 2 * S * 64 * sizeof(float), s, W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, ps);
    if (nt) dispatch_q8<1>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

template <ggml_type T, int NT>
static void wide_v4(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    mvk_fastn<T, NT, 2>(dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s, W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full,
        L.rem, L.W_tail, L.rg_bytes, ps);
}

// the types and widths where one launch measured faster than the split (g9-vbench --mv on the two 27B files)
template <int NT>
static bool mv_wide8(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    if (!g_wide || g_generic) return false;
    if (L.row) {
        if ((L.K / 32 + 255) / 256 != 1) return false;   // one chunk a lane: NT columns of activations in registers
#define C(T) case T: return mvk_row<T, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
        if constexpr (NT == 5 || NT == 8) switch (r4_ptype(L)) {
            C(G9_R4X) C(G9_R4S) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_IQ2_XXS)
            default: break;
        }
        if constexpr (NT == 5 || NT == 6) switch (r4_ptype(L)) {
            C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K)
            default: break;
        }
        if constexpr (NT == 5) switch (r4_ptype(L)) {
            C(GGML_TYPE_Q3_K) C(GGML_TYPE_IQ1_S) C(GGML_TYPE_Q2_K)
            default: break;
        }
#undef C
        return false;
    }
#define C(T) case T: wide_v4<T, NT>(W, m, y, ys, out, os, s, ks, ps); return true;
    switch (L.type) {
        C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ2_XXS)
        default: break;
    }
    if constexpr (NT == 5) switch (L.type) {
        C(GGML_TYPE_IQ4_XS)
        default: break;
    }
#undef C
    return false;
}
// the widest v4 launch of a type that still fits its registers: 8 columns of the 2-bit types measured 4 times a 4-column one
static int mv_v4_max(ggml_type t, int c) {
    if (!g_wide || g_generic) return c;
    if (t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XS) return std::min(c, 4);
    if (t == GGML_TYPE_IQ1_M && c >= 4) return 2;
    return c;
}

static bool mv_wide_n(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    switch (nt) {
        case 5: return mv_wide8<5>(W, m, y, ys, out, os, s, ks, ps);
        case 6: return mv_wide8<6>(W, m, y, ys, out, os, s, ks, ps);
        case 7: return mv_wide8<7>(W, m, y, ys, out, os, s, ks, ps);
        case 8: return mv_wide8<8>(W, m, y, ys, out, os, s, ks, ps);
        default: return false;
    }
}
