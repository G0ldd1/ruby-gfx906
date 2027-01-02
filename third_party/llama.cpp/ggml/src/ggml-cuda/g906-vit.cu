#include "g906-vit.cuh"

#include <atomic>

static std::atomic<int64_t> g906_vit_count[2];

int64_t ggml_cuda_g906_vit_launches(const int kind) {
    return kind >= 0 && kind < 2 ? g906_vit_count[kind].load() : 0;
}

#if defined(GGML_USE_HIP)
#include "g906-vit-attn.cuh"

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
