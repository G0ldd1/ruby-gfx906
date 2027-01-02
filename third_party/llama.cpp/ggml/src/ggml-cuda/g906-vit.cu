#include "g906-vit.cuh"

#include <atomic>

static std::atomic<int64_t> g906_vit_count[3];

int64_t ggml_cuda_g906_vit_launches(const int kind) {
    return kind >= 0 && kind < 3 ? g906_vit_count[kind].load() : 0;
}

#if defined(GGML_USE_HIP)
#include "g906-vit-attn.cuh"
#include "g906-vit-mm.cuh"
#include "g906-vit-norm.cuh"

#include <cstdlib>
#include <cstring>

// read at every call: the test switches between the kernels in one process
static int g906_vit_env(const char * name, const int def) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : def;
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_g906_vit_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int64_t D = q->ne[0], N = q->ne[1], H = q->ne[2];

    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA20 || g906_vit_env("G9_VISION_ATTN", 1) == 0) {
        return false;
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if ((D != 64 && D != 72) || N < 64 || N > INT_MAX/2 || max_bias != 0.0f || softcap != 0.0f ||
            dst->src[3] || dst->src[4] || dst->src[5] ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    for (const ggml_tensor * t : {q, k, v}) {
        if (t->ne[0] != D || t->ne[1] != N || t->ne[2] != H || t->ne[3] != 1 || t->nb[0] != ggml_type_size(t->type) ||
                t->nb[1] % 4 != 0 || t->nb[2] % 4 != 0) {
            return false;
        }
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    const dim3 grid((N + 63)/64, H);
    const auto launch = D == 72 ? k_g906_vit_attn<72> : k_g906_vit_attn<64>;
    launch<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) q->data, (const _Float16 *) k->data, (const _Float16 *) v->data, (float *) dst->data,
        q->nb[1]/sizeof(float), q->nb[2]/sizeof(float), k->nb[1]/sizeof(_Float16), k->nb[2]/sizeof(_Float16),
        v->nb[1]/sizeof(_Float16), v->nb[2]/sizeof(_Float16), (int) N, (int) H, scale);
    CUDA_CHECK(cudaGetLastError());
    g906_vit_count[0]++;
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_g906_vit_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];

    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA20) {
        return false;
    }
    const int  mode = g906_vit_env("G9_VISION_MM", 1);
    const ggml_prec prec = ggml_prec_get_acc(dst);
    const bool bf16 = src0->type == GGML_TYPE_BF16;
    if (mode == 0 || (src0->type != GGML_TYPE_F16 && !(bf16 && mode == 2)) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F16)) {
        return false;
    }
    if (K < 64 || K % 8 != 0 || M < 64 || N < 64 || K > INT_MAX/2 || M > INT_MAX/2 || N > INT_MAX/2 ||
            ggml_nrows(src0) != M || ggml_nrows(src1) != N ||
            src0->nb[0] != sizeof(uint16_t) || src0->nb[1] % 4 != 0 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const dim3 grid((M + 63)/64, (N + 63)/64);
    const auto launch = bf16 ? k_g906_vit_mm<true> : k_g906_vit_mm<false>;
    launch<<<grid, 256, 0, ctx.stream()>>>(
        (const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data,
        src0->nb[1]/sizeof(uint16_t), src1->nb[1]/sizeof(float), dst->nb[1]/sizeof(float), (int) K, (int) M, (int) N);
    CUDA_CHECK(cudaGetLastError());
    g906_vit_count[1]++;
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_g906_vit_rms_norm_takes(const ggml_tensor * norm, const ggml_tensor * mul) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * x = norm->src[0];
    const int64_t D = x->ne[0];
    return ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VEGA20 && g906_vit_env("G9_VISION_NORM", 1) != 0 &&
        (D == 64 || D == 72) && x->ne[3] == 1 && ggml_nrows(x) <= INT_MAX/2 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
        (uintptr_t) x->data % 16 == 0 && x->nb[1] % 16 == 0 && x->nb[2] % 16 == 0 &&
        (!mul || (mul->type == GGML_TYPE_F32 && mul->ne[0] == D && ggml_nrows(mul) == 1 && mul->nb[0] == sizeof(float) &&
                  (uintptr_t) mul->data % 16 == 0));
#else
    GGML_UNUSED(norm);
    GGML_UNUSED(mul);
    return false;
#endif // defined(GGML_USE_HIP)
}

bool ggml_cuda_g906_vit_rms_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * mul, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_g906_vit_rms_norm_takes(norm, mul) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || (uintptr_t) dst->data % 16 != 0) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    const int64_t R = x->ne[1], C = x->ne[2];
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const auto launch = x->ne[0] == 72 ? k_g906_vit_rms<72> : k_g906_vit_rms<64>;
    launch<<<(R*C + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) x->data, mul ? (const float *) mul->data : nullptr, (float *) dst->data,
        x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), (int) R, (int) C, eps);
    CUDA_CHECK(cudaGetLastError());
    g906_vit_count[2]++;
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(norm);
    GGML_UNUSED(mul);
    GGML_UNUSED(dst);
    return false;
#endif // defined(GGML_USE_HIP)
}
