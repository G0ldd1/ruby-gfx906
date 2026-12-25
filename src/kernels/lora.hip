// GPU kernels for runtime LoRA (gfx906). Compiled with -ffp-contract=off so decode (nt=1) and
// multi-token forward_n / decode_batch (nt=2..8) produce bit-identical sums per column.
#include "lora.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <stdexcept>

namespace g9 {
namespace {

#define G9_LORA_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) \
    throw std::runtime_error(std::string("lora rocblas: ") + rocblas_status_to_string(e_) + " at " #x); } while (0)

// Step 1 (nt <= 8): h[t][r] = scale_r[r] * sum_k (__half2float(A[r][k]) * x[t][k]).
// Grid: R blocks of 256 threads (4 waves). Reads A[r] once for all NT columns; per-column sum order
// is identical across NT = 1..8.
template <int NT>
__global__ void __launch_bounds__(256) k_lora_a(const __half * __restrict__ A, const float * __restrict__ scale_r,
        const float * __restrict__ x, int64_t ldx, float * __restrict__ h, int K, int R) {
    const int r = blockIdx.x, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const __half * ar = A + (int64_t) r * K;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int K4 = K & ~3;
    for (int k = tid * 4; k < K4; k += 256 * 4) {
        const uint2 av = *(const uint2 *) (ar + k);
        const __half2 h0 = *reinterpret_cast<const __half2 *>(&av.x);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(&av.y);
        const float a0 = __low2float(h0), a1 = __high2float(h0);
        const float a2 = __low2float(h1), a3 = __high2float(h1);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = *(const float4 *) (x + (int64_t) t * ldx + k);
            acc[t] += a0 * xv.x;
            acc[t] += a1 * xv.y;
            acc[t] += a2 * xv.z;
            acc[t] += a3 * xv.w;
        }
    }
    for (int k = K4 + tid; k < K; k += 256) {
        const float a = __half2float(ar[k]);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += a * x[(int64_t) t * ldx + k];
    }

    __shared__ float sh[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
        if (lane == 0) sh[wave][t] = v;
    }
    __syncthreads();
    if (tid < NT) {
        const float s = ((sh[0][tid] + sh[1][tid]) + sh[2][tid]) + sh[3][tid];
        h[(int64_t) tid * R + r] = scale_r[r] * s;
    }
}

// Step 2 (nt <= 8): y[t][n] += sum_r (__half2float(Bt[r][n]) * h[t][r]).
// Grid: ceil(n_eff / 256) blocks of 256 threads. Coalesced reads of Bt[r][n], broadcast of h[t][r].
template <int NT>
__global__ void __launch_bounds__(256) k_lora_b(const __half * __restrict__ Bt, const float * __restrict__ h,
        float * __restrict__ y, int64_t ldy, int N, int n_eff, int R) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= n_eff) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int r = 0; r < R; ++r) {
        const float b = __half2float(Bt[(int64_t) r * N + n]);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += b * h[(int64_t) t * R + r];
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + n] += acc[t];
}

// Prefill helper: f32 [nt][K] (stride ldx) -> packed f16 [nt][K]
__global__ void __launch_bounds__(256) k_lora_x_f16(const float * __restrict__ x, int64_t ldx,
        __half * __restrict__ xh, int K, int nt) {
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t tot = (int64_t) nt * K;
    if (idx >= tot) return;
    const int t = (int) (idx / K), k = (int) (idx % K);
    xh[idx] = __float2half(x[(int64_t) t * ldx + k]);
}

// Prefill helper: H_f32 [nt][R] * rel_scale_r[r] -> H_f16 [nt][R]
__global__ void __launch_bounds__(256) k_lora_scale_h(const float * __restrict__ hf32,
        const float * __restrict__ rel_scale_r, __half * __restrict__ hf16, int R, int nt) {
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t tot = (int64_t) nt * R;
    if (idx >= tot) return;
    const int r = (int) (idx % R);
    hf16[idx] = __float2half(hf32[idx] * rel_scale_r[r]);
}

} // namespace

LoraScratch::~LoraScratch() {
    if (blas_) {
        (void) rocblas_destroy_handle((rocblas_handle) blas_);
        blas_ = nullptr;
    }
}

void LoraScratch::prealloc(int max_r, int max_nt_dec) {
    if (max_r <= 0) return;
    const size_t need = (size_t) std::max(max_nt_dec, 8) * (size_t) max_r * sizeof(float);
    if (h_.n < need) h_.alloc(need);
}

void LoraScratch::apply(const LoraMat & m, const float * x, int64_t ldx, float * y, int64_t ldy,
                        int nt, hipStream_t st, int n_limit) {
    if (nt <= 0 || m.R <= 0 || m.host_b_scale == 0.0f) return;
    const int n_eff = (n_limit > 0 && n_limit < m.N) ? n_limit : m.N;
    const __half * A = reinterpret_cast<const __half *>(m.A);
    const __half * Bt = reinterpret_cast<const __half *>(m.Bt);

    if (nt <= 8) {
        const size_t need_h = (size_t) nt * (size_t) m.R * sizeof(float);
        if (h_.n < need_h) h_.alloc(need_h);
        const int gb = (n_eff + 255) / 256;
#define G9_LORA_DEC(N_) case N_: \
        k_lora_a<N_><<<m.R, 256, 0, st>>>(A, m.scale_r, x, ldx, h_.as<float>(), m.K, m.R); \
        k_lora_b<N_><<<gb, 256, 0, st>>>(Bt, h_.as<float>(), y, ldy, m.N, n_eff, m.R); \
        break
        switch (nt) {
            G9_LORA_DEC(1); G9_LORA_DEC(2); G9_LORA_DEC(3); G9_LORA_DEC(4);
            G9_LORA_DEC(5); G9_LORA_DEC(6); G9_LORA_DEC(7); default: G9_LORA_DEC(8);
        }
#undef G9_LORA_DEC
        return;
    }

    // Prefill path (nt > 8): chunked FP16 rocBLAS GEMM with FP32 accumulate + in-place beta = 1.0
    if (!blas_) {
        rocblas_handle h = nullptr;
        G9_LORA_RB(rocblas_create_handle(&h));
        blas_ = h;
    }
    if (blas_st_ != st) {
        G9_LORA_RB(rocblas_set_stream((rocblas_handle) blas_, st));
        blas_st_ = st;
    }
    rocblas_handle bh = (rocblas_handle) blas_;
    constexpr int CHUNK = 256;
    const int nc_max = std::min(nt, CHUNK);
    const size_t need_xh = (size_t) nc_max * (size_t) m.K * sizeof(__half);
    const size_t need_h  = (size_t) nc_max * (size_t) m.R * sizeof(float);
    const size_t need_hf = (size_t) nc_max * (size_t) m.R * sizeof(__half);
    if (xh_.n < need_xh) xh_.alloc(need_xh);
    if (h_.n  < need_h)  h_.alloc(need_h);
    if (hf_.n < need_hf) hf_.alloc(need_hf);

    const float one = 1.0f, zero = 0.0f, alpha_b = m.host_b_scale;
    for (int t0 = 0; t0 < nt; t0 += CHUNK) {
        const int c = std::min(CHUNK, nt - t0);
        const int64_t nx = (int64_t) c * m.K;
        k_lora_x_f16<<<(int) ((nx + 255) / 256), 256, 0, st>>>(x + (int64_t) t0 * ldx, ldx, xh_.as<__half>(), m.K, c);

        // H_f32[c][R] = X_f16[c][K] @ A_f16^T[K][R]
        // Col-major: H_f32^T[R][c] = A_f16(trans, lda=K) @ X_f16^T(none, ldb=K)
        G9_LORA_RB(rocblas_gemm_ex(bh, rocblas_operation_transpose, rocblas_operation_none,
            m.R, c, m.K, &one,
            A, rocblas_datatype_f16_r, m.K,
            xh_.p, rocblas_datatype_f16_r, m.K,
            &zero,
            h_.p, rocblas_datatype_f32_r, m.R,
            h_.p, rocblas_datatype_f32_r, m.R,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));

        const int64_t nh = (int64_t) c * m.R;
        k_lora_scale_h<<<(int) ((nh + 255) / 256), 256, 0, st>>>(h_.as<float>(), m.rel_scale_r, hf_.as<__half>(), m.R, c);

        // Y_f32[c][n_eff] += host_b_scale * (H_f16[c][R] @ Bt_f16[R][n_eff])
        // Col-major: Y^T[n_eff][c] += alpha_b * Bt^T[n_eff][R](none, lda=N) @ H^T[R][c](none, ldb=R)
        float * yc = y + (int64_t) t0 * ldy;
        G9_LORA_RB(rocblas_gemm_ex(bh, rocblas_operation_none, rocblas_operation_none,
            n_eff, c, m.R, &alpha_b,
            Bt, rocblas_datatype_f16_r, m.N,
            hf_.p, rocblas_datatype_f16_r, m.R,
            &one,
            yc, rocblas_datatype_f32_r, (rocblas_int) ldy,
            yc, rocblas_datatype_f32_r, (rocblas_int) ldy,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }
}

} // namespace g9
