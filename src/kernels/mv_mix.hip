// One column, several matrices of different types in one launch (mv.h: mv_row_mix): ROW layout matrices of one K, each row the sums
// of mmvq1_kernel<type, 1, false, false, 2, 1> in the same order, and fp32 rows as quad_f32's. A file that mixes K-quants in a
// layer's projections ran a launch a matrix, each waiting for the last one's stragglers.
#include "mv_row.cuh"
#include "mv.h"

namespace g9 {

namespace {
struct MixArgs {
    const uint8_t * W[4]; const block_q8_1 * y[4]; float * o[4];
    int type[4], N[4], rb[4], b0[5];   // matrix i: blocks [b0[i], b0[i + 1]), two rows each
    int n;
    F32Jobs f;                         // then a block a row
};

// two rows of a matrix: this thread's partial sums
template <ggml_type T>
__device__ __forceinline__ void mix_rows(const uint8_t * W, const block_q8_1 * y, int nch, int row0, int N, int rb, float * acc) {
#if G906_DEVICE
    using Q = fk::kq<T>;
    using Q2 = fk::kq2<T>;
    static_assert(fk::ktab<T>::N == 0, "a type without LDS tables");
    const int t = threadIdx.x, base = t & 63 & ~7;
    const bool live = t < nch;
    const int ic = live ? t : nch - 1, cc = ic & 7, sb = ic >> 3;
    typename Q::Y Y;
    Q::load_y(y + sb * 8, cc, Y);
    typename Q2::Wr Wr[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) Q2::load(W + (size_t) min(row0 + r, N - 1) * rb + (size_t) sb * Q::BS, cc, Wr[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        typename Q::W w;
        typename Q::S sc;
        Q2::full(Wr[r], base, cc, w);
        Q::prep(w, cc, sc);
        const float v = Q::dot(w, sc, Y, cc);
        acc[r] = 0.0f;
        acc[r] += live ? v : 0.0f;
    }
#endif
}

__global__ void __launch_bounds__(128) k_row_mix(MixArgs a, int nch) {
    __shared__ float part[4];
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 63, wv = t >> 6;
    if (b >= a.b0[a.n]) {   // an fp32 row: its 256 threads' chains, two a thread
        const int rg = b - a.b0[a.n], K = a.f.K;
        int i = 0;
        while (i + 1 < a.f.nj && rg >= a.f.n0[i + 1]) ++i;
        const float * __restrict__ w = a.f.W[i] + (int64_t) (rg - a.f.n0[i]) * K, * __restrict__ x = a.f.x[i];
        float s[2] = {0.0f, 0.0f};
        for (int k0 = t; k0 < K; k0 += 9 * 256) {
            float va[18], vb[18];
#pragma unroll
            for (int u = 0; u < 18; ++u) { const int k = k0 + u * 128; va[u] = k < K ? w[k] : 0.0f; vb[u] = k < K ? x[k] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 18; ++u) if (k0 + u * 128 < K) s[u & 1] = fmaf(va[u], vb[u], s[u & 1]);
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) { s[0] += __shfl_xor(s[0], o, 64); s[1] += __shfl_xor(s[1], o, 64); }
        if (lane == 0) { part[wv] = s[0]; part[2 + wv] = s[1]; }
        __syncthreads();
        if (t == 0) {
            float r = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) r += part[j];
            a.f.y[i][rg - a.f.n0[i]] = r;
        }
        return;
    }
    int i = 0;
    while (b >= a.b0[i + 1]) ++i;
    const int row0 = (b - a.b0[i]) * 2, N = a.N[i];
    float acc[2];
    switch (a.type[i]) {
#define C(T) case T: mix_rows<T>(a.W[i], a.y[i], nch, row0, N, a.rb[i], acc); break;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return;
    }
    int idx = 0;
    fk::rs_red<2, 32>::go(acc, lane, idx);
    if ((lane & 31) == 0) part[wv * 2 + idx] = acc[0];
    __syncthreads();
    if (t < 2 && row0 + t < N) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 2; ++w) s += part[w * 2 + t];
        a.o[i][row0 + t] = s;
    }
}
} // namespace

bool mv_row_mix_ok(const DevMat & W) {
    const V4Layout & L = W.L;
    return W.quant() && L.row && !L.r4 && L.K % 256 == 0 && L.K / 32 > 64 && L.K / 32 <= 128 && L.N < 4096 &&
           (L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K || L.type == GGML_TYPE_Q6_K || L.type == GGML_TYPE_IQ4_XS);
}

void mv_row_mix(const DevMat * const * W, const void * const * y, float * const * o, int n, const F32Jobs * f, hipStream_t s) {
    mv_units_load();
    MixArgs a{};
    a.n = n;
    for (int i = 0; i < n; ++i) {
        const V4Layout & L = W[i]->L;
        a.W[i] = W[i]->d; a.y[i] = (const block_q8_1 *) y[i]; a.o[i] = o[i];
        a.type[i] = L.type; a.N[i] = (int) L.N; a.rb[i] = (int) L.row_bytes; a.b0[i + 1] = a.b0[i] + (int) (L.N + 1) / 2;
    }
    if (f) a.f = *f;
    k_row_mix<<<a.b0[n] + (f ? f->n0[f->nj] : 0), 128, 0, s>>>(a, (int) (W[0]->L.K / 32));
}

} // namespace g9
