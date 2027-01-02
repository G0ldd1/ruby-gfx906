// Single-token Q4 projection with convolution and history update in R22's epilogue.
// Compile in qwen35.hip so the conv expressions use the same FP contraction as RSG.
#define G9_R22_BODY_ONLY
#include "mv_r22.hip"
#undef G9_R22_BODY_ONLY
#include "llama.h"

namespace g9 {

namespace {
constexpr int plain_dense_channels = 8192;
constexpr int plain_dense_rows = 12288;
constexpr int plain_dense_superblocks = 32;

struct PlainDenseEpilogue {
    const float *history;
    const float *conv;
    float *next;
    float *prepared;

    __device__ __forceinline__ void operator()(float *out, int64_t ch, float value) const {
        out[ch] = value;
        if (ch >= plain_dense_channels) return;   // z is consumed by the gated norm
        const float *old = history + 3 * ch;
        const float *weights = conv + 4 * ch;
        const float win[4] = {old[0], old[1], old[2], value};
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s += win[i] * weights[i];
        prepared[ch] = s / (1.f + expf(-s));
#pragma unroll
        for (int i = 0; i < 3; ++i) next[3 * ch + i] = win[i + 1];
    }
};

__global__ void __launch_bounds__(512) k_q4_plain_dense(const uint8_t *weights, const void *xq,
                                                       float *out, PlainDenseEpilogue epilogue) {
    r22_body<1, 1>(weights, xq, 0, out, 0, plain_dense_superblocks, 1, blockIdx.x, epilogue);
}
} // namespace

bool Qwen35::q4_plain_dense_project(int il, const float *history, const float *conv, float *next) {
    const QwenConfig &c = c_;
    if (!o_.plain_q4_opt || !q4_plain_step_ || o_.n_slots != 1 || o_.replicas != 1 || o_.share || o_.reader ||
        o_.load_mtp || !o_.dflash_path.empty() ||
        !c.qwen4 || !fuse_ || split_ || rs_ || comm_ || ts_ || ts_home_ || chain_ ||
        mtp_on_ || dfl_ || !lora_.empty() || f_.replaced() ||
        c.n_embd != 2048 || c.ssm_state != 128 || c.ssm_v_heads != 32 || c.ssm_k_heads != 16 ||
        c.ssm_conv != 4 || c.conv_dim() != plain_dense_channels || c.ssm_inner != 4096 ||
        co_.n < plain_dense_channels * sizeof(float)) return false;
    if (q4_plain_dense_device_ < 0) {
        int device;
        hipDeviceProp_t properties{};
        q4_plain_dense_device_ = 0;
        if (hipGetDevice(&device) == hipSuccess &&
            hipGetDeviceProperties(&properties, device) == hipSuccess &&
            (!strcmp(properties.gcnArchName, "gfx906") || !strncmp(properties.gcnArchName, "gfx906:", 7))) {
            const auto type = f_.get_int("general.file_type", -1);
            q4_plain_dense_device_ = type == LLAMA_FTYPE_MOSTLY_Q4_K_S || type == LLAMA_FTYPE_MOSTLY_Q4_K_M;
        }
    }
    if (!q4_plain_dense_device_ || !q4_opt("G9_R22_SEG")) return false;
    const DevMat *matrix = q4_qkvz_mat(il);
    if (!matrix || !mv_q8_r22_plain_compatible(*matrix)) return false;

    const float *x = xn_.as<float>();
    if (q8_src_ != x) {
        quantize_q8_1(x, q8_.p, c.n_embd, 1, st_);
        q8_src_ = x;
    }
    k_q4_plain_dense<<<plain_dense_rows / 64, 512, 8 * 64 * sizeof(float), st_>>>(
        matrix->d, q8_.p, qkv_.as<float>(), {history, conv, next, co_.as<float>()});
    G9_CK(hipGetLastError());
    return true;
}

} // namespace g9
