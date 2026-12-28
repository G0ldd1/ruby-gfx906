#include "cascade.h"
#include "dgraph.h"
#include "gemm.h"
#include "model.h"
#include "planner.h"
#include "upload.h"
#include <algorithm>
#include <cmath>
#include <hip/hip_fp16.h>
#include <type_traits>
namespace g9 {
namespace {
// One 64-lane wave per reduction on gfx906.
__device__ float sum64(float a) {
    for (int j = 32; j; j >>= 1)
        a += __shfl_xor(a, j, 64);
    return a;
}
// Only embeddings stay in native GGUF layout for direct graph-safe indexing.
__device__ float half_at(const unsigned char *p) { return float(*reinterpret_cast<const __half *>(p)); }
__device__ float readw(const float *w, int t, size_t i) {
    if (!t)
        return w[i];
    auto bytes = reinterpret_cast<const unsigned char *>(w);
    int k = i % 32;
    if (t == GGML_TYPE_IQ4_NL) {
        const signed char lut[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        auto b = bytes + i / 32 * 18;
        return half_at(b) * lut[(b[2 + k % 16] >> (4 * (k / 16))) & 15];
    }
    if (t == GGML_TYPE_Q2_0) {
        auto b = bytes + i / 64 * 18;
        return half_at(b) * (int((b[2 + i % 64 / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    if (t == GGML_TYPE_Q8_0) {
        auto b = bytes + i / 32 * 34;
        return half_at(b) * int((signed char)b[2 + k]);
    }
    if (t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1) {
        bool affine = t == GGML_TYPE_Q5_1;
        auto b = bytes + i / 32 * (affine ? 24 : 22);
        auto h = b + (affine ? 4 : 2);
        int q = ((h[4 + k % 16] >> (4 * (k / 16))) & 15) | (((h[k / 8] >> (k % 8)) & 1) << 4);
        return affine ? half_at(b) * q + half_at(b + 2) : half_at(b) * (q - 16);
    }
    int j = i % 256;
    if (t == GGML_TYPE_Q6_K) {
        auto b = bytes + i / 256 * 210;
        int lo = (b[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2))) & 15;
        int hi = (b[128 + j / 128 * 32 + j % 32] >> (2 * (j / 32 % 4))) & 3;
        return half_at(b + 208) * int((signed char)b[192 + j / 16]) * (lo + 16 * hi - 32);
    }
    bool five = t == GGML_TYPE_Q5_K;
    auto b = bytes + i / 256 * (five ? 176 : 144);
    auto sc = b + 4;
    int g = j / 32;
    int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
    int minv = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    int q = (b[(five ? 48 : 16) + j / 64 * 32 + k] >> (4 * (g % 2))) & 15;
    if (five)
        q += ((b[16 + k] >> g) & 1) * 16;
    return half_at(b) * scale * q - half_at(b + 2) * minv;
}

__global__ void fp32_dot(const float *w, int type, const float *x, float *out, int K, int N,
                         const int *ids, bool relu, int xdiv = 1) {
    int row = blockIdx.x, z = blockIdx.y;
    int expert = ids ? ids[z] : 0;
    const float *xr = x + size_t(z / xdiv) * K;
    size_t woff = (size_t(expert) * N + row) * K;
    float s = 0;
    for (int i = threadIdx.x; i < K; i += 64) {
        float v = xr[i];
        if (relu) {
            v = fmaxf(v, 0.f);
            v *= v;
        }
        s = fmaf(v, readw(w, type, woff + i), s);
    }
    s = sum64(s);
    if (!threadIdx.x)
        out[size_t(z) * N + row] = s;
}

__global__ void embed(float *x, const float *w, int t, const int *tokens) {
    int id = tokens[blockIdx.y];
    x += blockIdx.y * 2688;
    int i = blockIdx.x * 64 + threadIdx.x;
    x[i] = readw(w, t, id * 2688 + i);
}
__global__ void norm(float *y, const float *x, const float *w, int n, int groups = 1) {
    // Each token reuses the same norm weights. Only SSM has eight distinct groups.
    int off = blockIdx.x * n;
    int weightOffset = (blockIdx.x % groups) * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 64) {
        float v = x[off + j];
        a += v * v;
    }
    float scale = rsqrtf(sum64(a) / n + 1e-5f);
    for (int j = threadIdx.x; j < n; j += 64)
        y[off + j] = x[off + j] * scale * w[weightOffset + j];
}
__global__ void residual(float *x, const float *y, const float *experts, const float *scores, const int *perm) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x += row * 2688;
    y += row * 2688;
    scores += row * 6;

    float v = 0;
    if (experts)
        for (int e = 0; e < 6; e++)
            v += experts[(perm ? perm[row * 6 + e] : row * 6 + e) * 2688 + i] * scores[e];
    x[i] += v + y[i];
}
// F32 router weights must not be rounded to q8.
__global__ void router(float *out, const float *x, const float *w) {
    int h = blockIdx.x, t = blockIdx.y;
    float s = 0;
    for (int i = threadIdx.x; i < 2688; i += 64)
        s = fmaf(x[t * 2688 + i], w[h * 2688 + i], s);
    s = sum64(s);
    if (!threadIdx.x)
        out[t * 128 + h] = s;
}
__global__ void route(const float *logits, const float *bias, int *ids, float *scores) {
    int row = blockIdx.x, l = threadIdx.x;
    float p[2];
    for (int j = 0; j < 2; j++)
        p[j] = 1.f / (1.f + expf(-logits[128 * row + l + j * 64]));
    float sum = 0, values[6];
    for (int e = 0; e < 6; e++) {
        int id = l;
        float v = p[0] + bias[l], alt = p[1] + bias[l + 64];
        if (alt > v) {
            v = alt;
            id += 64;
        }
        for (int k = 32; k; k >>= 1) {
            float q = __shfl_xor(v, k, 64);
            int r = __shfl_xor(id, k, 64);
            if (q > v || (q == v && r < id)) {
                v = q;
                id = r;
            }
        }
        float s = __shfl(p[id / 64], id % 64, 64);
        if (l == id % 64)
            p[id / 64] = -INFINITY;
        if (!l)
            ids[row * 6 + e] = id;
        sum += s;
        values[e] = s;
    }
    if (!l)
        for (int e = 0; e < 6; e++)
            scores[row * 6 + e] = values[e] / fmaxf(sum, 6.103515625e-5f) * 2.5f;
}
// GGML's affine Q5 dot uses the unrounded scale to form the block sum.
// The shared q8_1 path rounds ties away from zero. For Q5 matrices use
// nearest-even, as in the CPU reference. ReLU squared runs before packing.
struct Activation {
    __half2 ds;
    int8_t q[32];
};
static_assert(sizeof(Activation) == Q8_BYTES);
// Q5_1 has an additive offset. Match the reference's independent offset
// accumulator and its eight lanes of four products, reading packed v4 directly.
__global__ void affine_dot(const uint8_t *weights, const Activation *x, float *out, int K, int N, const int *ids,
                           bool up) {
    int row = blockIdx.x * 8 + threadIdx.x / 8, l = threadIdx.x % 8, z = blockIdx.y;
    int blocks = K / 32;
    int expert = ids ? ids[z] : 0;
    x += blocks * (up ? z / 6 : z);
    float sum = 0, bias = 0;
    for (int i = 0; i < blocks; i++) {
        auto w = weights + ((size_t(expert) * N + row) / 64 * blocks + i) * 1536;
        auto first = w + (row % 64) * 16;
        unsigned high = first[4 + l / 2] >> (4 * (l % 2));
        const uint8_t *low = l % 4 < 2 ? first + 8 + (l % 4) * 4 : w + 1024 + (l % 4 - 2) * 256 + (row % 64) * 4;
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int u = ((low[j] >> (4 * (l / 4))) & 15) | (((high >> j) & 1) << 4);
            dot += u * x[i].q[l * 4 + j];
        }
        float2 ds = __half22float2(x[i].ds);
        sum = fmaf(float(dot), half_at(first) * ds.x, sum);
        bias += half_at(first + 2) * ds.y;
    }
    for (int j = 4; j; j >>= 1)
        sum += __shfl_xor(sum, j, 8);
    if (!l)
        out[z * N + row] = sum + bias;
}
template <bool Relu, bool Even> __global__ void pack(const float *x, Activation *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i];
    if constexpr (Relu) {
        v = fmaxf(v, 0.f);
        v *= v;
    }
    float a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127.f;
    int q = a ? (Even ? nearbyintf(v * (127.f / a)) : roundf(v / d)) : 0;
    int total = q;
    for (int j = 16; j; j >>= 1)
        total += __shfl_xor(total, j, 32);
    out[i / 32].q[i % 32] = q;
    if (!(i % 32))
        out[i / 32].ds = make_half2(d, d * total);
}
__global__ void square(float *x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}
// Scatter into contiguous, independently padded expert rows. The inverse
// permutation lets the residual sum in the original selection order.
__global__ void group(const int *ids, int count, int width, int up, int down, int *perm, int *src, int2 *iu,
                      int2 *idn, int *total) {
    __shared__ int counts[128], offset[128], begin[128];
    int e = threadIdx.x;
    counts[e] = 0;
    offset[e] = 0;
    __syncthreads();
    for (int j = e; j < count; j += 128)
        atomicAdd(counts + ids[j], 1);
    __syncthreads();
    int start = 0;
    for (int j = 0; j < e; j++)
        start += (counts[j] + width - 1) / width * width;
    int end = start + (counts[e] + width - 1) / width * width;
    begin[e] = start;
    for (int i = start; i < end; i += up)
        iu[i / up] = make_int2(e, i);
    for (int i = start; i < end; i += down)
        idn[i / down] = make_int2(e, i);
    for (int i = start + counts[e]; i < end; i++)
        src[i] = 0;
    if (e == 127)
        *total = end;
    __syncthreads();
    for (int j = e; j < count; j += 128) {
        int h = ids[j], r = begin[h] + atomicAdd(offset + h, 1);
        perm[j] = r;
        src[r] = j / 6;
    }
}
__global__ void gather(const int *src, const int *x, int *out) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < 756; i += 256)
        out[t * 756 + i] = x[src[t] * 756 + i];
}
__global__ void conv(float *out, float *past, const float *in, const float *w, const float *b, int batch) {
    // Serialize time within each channel; the projection batch is parallel.
    for (int row = 0; row < batch; row++, in += 10304, out += 6144) {
        int i = blockIdx.x * 64 + threadIdx.x;
        float v = b[i] + in[i] * w[4 * i + 3];
        for (int j = 0; j < 3; j++) {
            v += past[3 * i + j] * w[4 * i + j];
            past[3 * i + j] = j == 2 ? in[i] : past[3 * i + j + 1];
        }
        out[i] = v / (1 + expf(-v));
    }
}
__global__ void scan(float *out, float *st, const float *z, const float *x, const float *A, const float *D,
                     const float *bias, int batch) {
    for (int row = 0; row < batch; row++, z += 10304, x += 6144, out += 4096) {
        int i = blockIdx.x, h = i / 64, g = h / 8;
        float dt = z[10240 + h] + bias[h];
        if (dt < 20)
            dt = log1pf(expf(dt));
        float decay = expf(dt * A[h]), s = 0;
        for (int j = threadIdx.x; j < 128; j += 64) {
            int k = 128 * i + j, p = 4096 + 128 * g + j;
            float v = st[k] * decay + x[i] * dt * x[p];
            st[k] = v;
            s += v * x[p + 1024];
        }
        s = sum64(s);
        if (!threadIdx.x)
            out[i] = (s + x[i] * D[h]) * (z[i] / (1 + expf(-z[i])));
    }
}
// Online softmax, no positional rotation in Nemotron-H.
// Eight independent segments per query. Each wave carries an unnormalised
// value sum and its own softmax maximum. Merge them in a fixed order so
// prefill and graph replay use the same key order for every absolute row.
__global__ void attention(float *out, const float *q, const __half *cache, const int *base) {
    constexpr int parts = 8;
    __shared__ float partial[parts][130];
    int pos = *base + blockIdx.y;
    int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    int i = blockIdx.y * 4096 + blockIdx.x * 128 + lane;
    float qa = q[i], qb = q[i + 64], m = -INFINITY, d = 0, a = 0, b = 0;
    int n = pos + 1;
    int stride = pos < 128 ? n : (n + parts - 1) / parts;
    for (int j = wave * stride; j < min(n, (wave + 1) * stride); ++j) {
        auto k = cache + size_t(j) * 512 + (blockIdx.x / 16) * 128 + lane;
        float s = sum64(qa * float(k[0]) + qb * float(k[64])) * 0.08838834765f;
        float mx = fmaxf(m, s), u = expf(m - mx), v = expf(s - mx);
        a = a * u + v * float(k[256]);
        b = b * u + v * float(k[320]);
        d = d * u + v;
        m = mx;
    }
    if (pos < 128) {
        if (!wave) {
            out[i] = a / d;
            out[i + 64] = b / d;
        }
        return;
    }
    partial[wave][lane] = a;
    partial[wave][lane + 64] = b;
    if (!lane) {
        partial[wave][128] = m;
        partial[wave][129] = d;
    }
    __syncthreads();
    if (wave)
        return;
    float mx = partial[0][128];
    for (int j = 1; j < parts; j++)
        mx = fmaxf(mx, partial[j][128]);
    a = b = d = 0;
    for (int j = 0; j < parts; j++) {
        float w = expf(partial[j][128] - mx);
        d += partial[j][129] * w;
        a += partial[j][lane] * w;
        b += partial[j][lane + 64] * w;
    }
    out[i] = a / d;
    out[i + 64] = b / d;
}
__global__ void save(__half *dst, const float *src, int batch, const int *pos) {
    dst += 512 * (*pos);
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[blockIdx.y * 512 + i] = __half(src[(i / 256 * batch + blockIdx.y) * 256 + i % 256]);
}
constexpr int recurrent = 4096 * 128 + 6144 * 3;
} // namespace
static constexpr char pattern[] = "SESESAESESESAESESESAESESESAESESESAESESESESAESESESESE";
size_t Cascade::validate(const GGUFFile &f, const ModelConfig &mc, std::vector<const TensorInfo *> &tensors) {
    const auto &c = mc.qwen;
    tensors.clear();
    if (!matches(mc) || mc.qwen.n_vocab != 131072 || mc.qwen.eps != 1e-5f || mc.qwen.n_head != 32 ||
        f.get_int(".expert_used_count") != 6 || f.get_f(".expert_weights_scale") != 2.5 || !c.exp_weights_norm ||
        c.n_embd != 2688 || c.head_dim != 128 || c.n_expert != 128 || c.n_shexp != 1 || c.expert_ff != 1856 ||
        c.shexp_ff != 3712 || c.ssm_inner != 4096 || c.ssm_state != 128 || c.ssm_conv != 4 ||
        c.ssm_v_heads != 64 || c.ssm_k_heads != 8 || c.n_ctx_train > 1048576 ||
        f.get_int(".attention.value_length") != 128 || f.get_int(".expert_group_count", 1) != 1)
        throw std::runtime_error("expected Cascade-3 30B configuration");
    size_t bytes = 0;

    auto supported = [](ggml_type type) {
        switch (type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
        }
    };
    auto require = [&](std::string name, int a, int b, int c, ggml_type t = GGML_TYPE_COUNT) {
        auto w = f.find(name);
        if (!w || w->ne[0] != a || w->ne[1] != b || w->ne[2] != c || w->ne[3] != 1 ||
            (t != GGML_TYPE_COUNT ? w->type != t : !supported(w->type)))
            throw std::runtime_error("Cascade: unsupported shape or type for " + name);
        tensors.push_back(w);
        const size_t size =
            w->type == GGML_TYPE_F32 || name == "token_embd.weight" ? w->nbytes : weight_layout(*w).bytes;
        bytes += ((size + 255) & ~size_t(255)) + 256;
    };
    require("output.weight", 2688, 131072, 1);
    require("output_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
    require("token_embd.weight", 2688, 131072, 1);
    for (int i = 0; i < 52; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        if (pattern[i] == 'S') {
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_a", 1, 64, 1, GGML_TYPE_F32);
            require(p + "ssm_conv1d.bias", 6144, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_conv1d.weight", 4, 6144, 1, GGML_TYPE_F32);
            require(p + "ssm_d", 1, 64, 1, GGML_TYPE_F32);
            require(p + "ssm_dt.bias", 64, 1, 1, GGML_TYPE_F32);
            require(p + "ssm_in.weight", 2688, 10304, 1);
            require(p + "ssm_norm.weight", 512, 8, 1, GGML_TYPE_F32);
            require(p + "ssm_out.weight", 4096, 2688, 1);
        }
        if (pattern[i] == 'E') {
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "exp_probs_b.bias", 128, 1, 1, GGML_TYPE_F32);
            require(p + "ffn_down_exps.weight", 1856, 2688, 128);
            require(p + "ffn_down_shexp.weight", 3712, 2688, 1);
            require(p + "ffn_gate_inp.weight", 2688, 128, 1, GGML_TYPE_F32);
            require(p + "ffn_up_exps.weight", 2688, 1856, 128);
            require(p + "ffn_up_shexp.weight", 2688, 3712, 1);
        }
        if (pattern[i] == 'A') {
            require(p + "attn_k.weight", 2688, 256, 1);
            require(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            require(p + "attn_output.weight", 4096, 2688, 1);
            require(p + "attn_q.weight", 2688, 4096, 1);
            require(p + "attn_v.weight", 2688, 256, 1);
        }
    }
    if (tensors.size() != f.tensors().size())
        throw std::runtime_error("unexpected Cascade tensors");
    return bytes;
}
struct Cascade::Engine {
    struct Layer {
        const float *norm, *conv, *bias, *dt, *a, *d, *groupNorm, *router, *correction;
        const DevMat *in, *out, *q, *k, *v, *up, *down, *sharedUp, *sharedDown;
        const float *inRaw = nullptr, *outRaw = nullptr, *qRaw = nullptr, *kRaw = nullptr, *vRaw = nullptr;
        const float *upRaw = nullptr, *downRaw = nullptr, *sharedUpRaw = nullptr, *sharedDownRaw = nullptr;
        int inType = 0, outType = 0, qType = 0, kType = 0, vType = 0;
        int upType = 0, downType = 0, sharedUpType = 0, sharedDownType = 0;
        int upWidth, downWidth;
        bool affine;
    } layers[52]{};
    Weights weights;
    DevBuf embedding, input;
    std::vector<DevBuf> rawBufs;
    int type;
    const float *finalNorm;
    const DevMat *head = nullptr;
    const float *headRaw = nullptr;
    int headType = 0;
    hipStream_t stream = nullptr;
    std::unique_ptr<Gemm> gemm;
    DGraphs graph;
    DStepBuf step;
    bool wide, even, mixed;
    bool fp32Down = false, fp32Head = false, fp32Ssm = false, fp32Up = false, fp32Attn = false, noPair = false;
    Engine(const GGUFFile &f) {
        auto &emb = f.at("token_embd.weight");
        // The mixed Q5_0/Q5_1 family needs separate affine offsets. Uniform
        // Q5_1 keeps the shared packed kernels, which have lower KLD there.
        type = emb.type;
        mixed = type == GGML_TYPE_Q5_0;
        even = type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1;
        const char *fp32env = getenv("G9_CASCADE_FP32");
        std::string fp32s = fp32env ? fp32env : "";
        auto has_flag = [&](const char *name) {
            return fp32s == "all" || fp32s == "1" || fp32s.find(name) != std::string::npos;
        };
        fp32Down = has_flag("down");
        fp32Head = has_flag("head");
        fp32Ssm = has_flag("ssm");
        fp32Up = has_flag("up");
        fp32Attn = has_flag("attn");
        noPair = fp32s.find("nopair") != std::string::npos;
        if (fp32s.find("even") != std::string::npos) even = true;
        if (fp32Down || fp32Head || fp32Ssm || fp32Up || fp32Attn || noPair || !fp32s.empty())
            fprintf(stderr, "Cascade fp32 ablation: down=%d head=%d ssm=%d up=%d attn=%d even=%d nopair=%d\n",
                    fp32Down, fp32Head, fp32Ssm, fp32Up, fp32Attn, even, noPair);
        fprintf(stderr,
                "Cascade types: emb=%d head=%d ssm_in=%d ssm_out=%d attn_q=%d attn_k=%d attn_v=%d attn_o=%d "
                "up=%d down=%d sh_up=%d sh_down=%d\n",
                f.at("token_embd.weight").type, f.at("output.weight").type,
                f.at("blk.0.ssm_in.weight").type, f.at("blk.0.ssm_out.weight").type,
                f.at("blk.5.attn_q.weight").type, f.at("blk.5.attn_k.weight").type,
                f.at("blk.5.attn_v.weight").type, f.at("blk.5.attn_output.weight").type,
                f.at("blk.1.ffn_up_exps.weight").type, f.at("blk.1.ffn_down_exps.weight").type,
                f.at("blk.1.ffn_up_shexp.weight").type, f.at("blk.1.ffn_down_shexp.weight").type);
        rawBufs.reserve(200);
        auto is_raw = [&](const TensorInfo &t) {
            if (t.name == "token_embd.weight") return true;
            if (fp32Head && t.name == "output.weight") return true;
            if (fp32Down && (t.name.find("ffn_down_exps.weight") != std::string::npos ||
                             t.name.find("ffn_down_shexp.weight") != std::string::npos)) return true;
            if (fp32Up && (t.name.find("ffn_up_exps.weight") != std::string::npos ||
                           t.name.find("ffn_up_shexp.weight") != std::string::npos)) return true;
            if (fp32Ssm && (t.name.find("ssm_in.weight") != std::string::npos ||
                            t.name.find("ssm_out.weight") != std::string::npos)) return true;
            if (fp32Attn && (t.name.find("attn_q.weight") != std::string::npos ||
                             t.name.find("attn_k.weight") != std::string::npos ||
                             t.name.find("attn_v.weight") != std::string::npos ||
                             t.name.find("attn_output.weight") != std::string::npos)) return true;
            return false;
        };
        auto load_raw = [&](const std::string &name, int &outType) -> const float * {
            auto &t = f.at(name);
            outType = t.type;
            rawBufs.emplace_back();
            rawBufs.back().alloc(t.nbytes);
            upload_pageable(rawBufs.back().p, f.data(t), t.nbytes, nullptr);
            return rawBufs.back().as<float>();
        };
        embedding.alloc(emb.nbytes);
        upload_pageable(embedding.p, f.data(emb), emb.nbytes, nullptr);
        weights.load(
            f, [](const TensorInfo &t) { return t.type != GGML_TYPE_F32; }, is_raw);
        finalNorm = weights.vec("output_norm.weight");
        if (fp32Head)
            headRaw = load_raw("output.weight", headType);
        else
            head = &weights.mat("output.weight");
        for (int i = 0; i < 52; i++) {
            auto &l = layers[i];
            auto p = "blk." + std::to_string(i) + ".";
            auto mat = [&](const char *name) { return &weights.mat(p + name + ".weight"); };
            auto vec = [&](const char *name) { return weights.vec(p + name); };
            l.norm = vec("attn_norm.weight");
            if (pattern[i] == 'S') {
                if (fp32Ssm) {
                    l.inRaw = load_raw(p + "ssm_in.weight", l.inType);
                    l.outRaw = load_raw(p + "ssm_out.weight", l.outType);
                } else {
                    l.in = mat("ssm_in");
                    l.out = mat("ssm_out");
                }
                l.conv = vec("ssm_conv1d.weight");
                l.bias = vec("ssm_conv1d.bias");
                l.dt = vec("ssm_dt.bias");
                l.a = vec("ssm_a");
                l.d = vec("ssm_d");
                l.groupNorm = vec("ssm_norm.weight");
            } else if (pattern[i] == 'A') {
                if (fp32Attn) {
                    l.qRaw = load_raw(p + "attn_q.weight", l.qType);
                    l.kRaw = load_raw(p + "attn_k.weight", l.kType);
                    l.vRaw = load_raw(p + "attn_v.weight", l.vType);
                    l.outRaw = load_raw(p + "attn_output.weight", l.outType);
                } else {
                    l.q = mat("attn_q");
                    l.k = mat("attn_k");
                    l.v = mat("attn_v");
                    l.out = mat("attn_output");
                }
            } else {
                l.router = vec("ffn_gate_inp.weight");
                l.correction = vec("exp_probs_b.bias");
                if (fp32Up) {
                    l.upRaw = load_raw(p + "ffn_up_exps.weight", l.upType);
                    l.sharedUpRaw = load_raw(p + "ffn_up_shexp.weight", l.sharedUpType);
                    l.upWidth = 1;
                } else {
                    l.up = mat("ffn_up_exps");
                    l.sharedUp = mat("ffn_up_shexp");
                    l.upWidth = mv_q8_items_nt(*l.up);
                }
                if (fp32Down) {
                    l.downRaw = load_raw(p + "ffn_down_exps.weight", l.downType);
                    l.sharedDownRaw = load_raw(p + "ffn_down_shexp.weight", l.sharedDownType);
                    l.downWidth = l.upWidth;
                } else {
                    l.down = mat("ffn_down_exps");
                    l.sharedDown = mat("ffn_down_shexp");
                    l.affine = mixed && l.down->L.type == GGML_TYPE_Q5_1;
                    l.downWidth = mv_q8_items_nt(*l.down);
                }
                if (!l.upWidth || !l.downWidth || l.upWidth > 8 || l.downWidth > 8)
                    throw std::runtime_error("Cascade needs packed expert weights");
            }
        }
        step.alloc();
        input.alloc(chunk * 4);
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        // Wide GEMM is opt-in: its activation arithmetic differs from the
        // decode kernels. Default packed batches preserve byte-exact replay.
        wide = !even && type == GGML_TYPE_IQ4_NL && getenv("G9_CASCADE_GEMM") && atoi(getenv("G9_CASCADE_GEMM"));
        if (wide) {
            try {
                gemm = std::make_unique<Gemm>(stream);
            } catch (...) {
                (void)hipStreamDestroy(stream);
                throw;
            }
        }
    }
    ~Engine() {
        graph.invalidate();
        gemm.reset();
        if (stream)
            (void)hipStreamDestroy(stream);
    }
};
Cascade::Cascade(const GGUFFile &f, int ctx) : capacity(ctx) {
    auto mc = load_config(f);
    std::vector<const TensorInfo *> tensors;
    size_t bytes = validate(f, mc, tensors);
    if (ctx <= 0)
        throw std::invalid_argument("invalid Cascade context");
    size_t free, total;
    G9_CK(hipMemGetInfo(&free, &total));
    auto plan = plan_memory(mc, bytes, free, ctx, 1, KvType::F16, 0);
    fprintf(stderr, "%s\n", plan.summary().c_str());
    work.alloc(plan.scratch);
    state.alloc(plan.state_per_slot);
    kv.alloc(ctx * plan.kv_per_token);
    engine = std::make_unique<Engine>(f);
    reset();
}
Cascade::~Cascade() {
    if (engine)
        (void)hipStreamSynchronize(engine->stream);
}
void Cascade::reset() {
    history.clear();
    G9_CK(hipMemsetAsync(state.p, 0, state.n, engine->stream));
}
void Cascade::rewind(size_t pos) {
    if (pos > history.size())
        throw std::out_of_range("Cascade rewind");
    auto old = history;
    old.resize(pos);
    reset();
    if (pos)
        prefill(old);
}
bool Cascade::prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled) {
    if (tokens.empty() || tokens.size() > capacity - history.size())
        throw std::invalid_argument("Cascade prompt length");
    for (auto t : tokens)
        if (t < 0 || t >= n_vocab())
            throw std::out_of_range("Cascade token");
    for (size_t i = 0; i < tokens.size(); i += chunk) {
        if (cancelled && cancelled()) {
            reset();
            return false;
        }
        int n = std::min<size_t>(chunk, tokens.size() - i);
        forward(tokens.data() + i, n, i + n == tokens.size());
    }
    return true;
}
void Cascade::logits_to_host(float *dest) {
    if (history.empty())
        throw std::logic_error("no Cascade logits");
    G9_CK(hipMemcpyAsync(dest, work.p, 131072 * 4, hipMemcpyDeviceToHost, engine->stream));
    G9_CK(hipStreamSynchronize(engine->stream));
    for (int i = 0; i < n_vocab(); i++)
        if (!std::isfinite(dest[i]))
            throw std::runtime_error("Cascade nonfinite logits");
}
void Cascade::decode(int32_t token) {
    if (token < 0 || token >= 131072 || history.size() >= capacity)
        throw std::out_of_range("Cascade token or position");
    forward(&token, 1, true);
}
void Cascade::forward(const int32_t *tokens, int batch, bool output) {
    auto &e = *engine;
    auto stream = e.stream;
    int pos = history.size();
    // DStepBuf is ordered by the stream. This avoids a pageable host
    // copy racing the first kernel in a replayed graph.
    e.step.set(stream, 0, tokens[0], pos);
    if (batch > 1)
        G9_CK(hipMemcpyAsync(e.input.p, tokens, batch * 4, hipMemcpyHostToDevice, stream));
    auto run = [&] {
        // Each expert wastes at most seven rows when both item widths are
        // powers of two <= 8. Only real rows appear in the inverse map.
        constexpr int padded = chunk * 6 + 128 * 7;
        auto logits = work.as<float>(), x = logits + 131072, y = x + chunk * 2688, z = y + chunk * 2688,
             a = z + chunk * 2688, b = a + chunk * 10304, c = b + padded * 1856, qbuf = c + padded * 2688,
             tmp = qbuf + chunk * 4096, scores = tmp + padded * 756;
        int *ids = (int *)(scores + 6 * chunk), *perm = ids + 6 * chunk, *src = perm + 6 * chunk,
            *used = src + padded;
        auto iu = reinterpret_cast<int2 *>(used + 2), idn = iu + padded;
        static_assert((131072 + chunk * (3 * 2688 + 10304 + 4096 + 18) + padded * (1856 + 2688 + 756 + 5) + 2) *
                          4 <=
                      scratch_bytes);
        const int *base = e.step.pos();
        auto quant = [&](float *in, float *out, int cols, int rows, bool relu = false) {
            int count = cols * rows;
            auto dst = reinterpret_cast<Activation *>(out);
            if (relu) {
                if (e.even)
                    pack<true, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
                else
                    pack<true, false><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
            } else if (e.even)
                pack<false, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
            else
                quantize_q8_1(in, out, cols, rows, stream);
        };
        auto dense = [&](const DevMat *m, float *dst, float *in, int nt, bool ready = false) {
            if (nt >= 16 && e.wide) {
                e.gemm->run(*m, in, m->L.K, dst, m->L.N, nt);
                return;
            }
            if (!ready)
                quant(in, qbuf, m->L.K, nt);
            if (e.mixed && m->L.type == GGML_TYPE_Q5_1) {
                affine_dot<<<dim3(m->L.N / 8, nt), 64, 0, stream>>>(m->d, (Activation *)qbuf, dst, m->L.K, m->L.N,
                                                                    nullptr, false);
                return;
            }
            mv_q8(*m, 0, qbuf, m->L.K / 32, dst, m->L.N, nt, stream);
        };
        if (batch >= 16 && e.wide)
            e.gemm->begin();
        embed<<<dim3(42, batch), 64, 0, stream>>>(x, e.embedding.as<float>(), e.type,
                                                  batch == 1 ? e.step.tok() : e.input.as<int>());
        auto st = state.as<float>();
        auto cache = kv.as<__half>();
        for (auto &l : e.layers) {
            norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
            if (l.in || l.inRaw) {
                if (e.fp32Ssm)
                    fp32_dot<<<dim3(10304, batch), 64, 0, stream>>>(l.inRaw, l.inType, y, a, 2688, 10304, nullptr,
                                                                    false);
                else
                    dense(l.in, a, y, batch);
                conv<<<96, 64, 0, stream>>>(b, st, a + 4096, l.conv, l.bias, batch);
                scan<<<4096, 64, 0, stream>>>(c, st + 6144 * 3, a, b, l.a, l.d, l.dt, batch);
                norm<<<8 * batch, 64, 0, stream>>>(b, c, l.groupNorm, 512, 8);
                if (e.fp32Ssm)
                    fp32_dot<<<dim3(2688, batch), 64, 0, stream>>>(l.outRaw, l.outType, b, z, 4096, 2688, nullptr,
                                                                   false);
                else
                    dense(l.out, z, b, batch);
                st += recurrent;
            } else if (l.q || l.qRaw) {
                if (e.fp32Attn) {
                    fp32_dot<<<dim3(4096, batch), 64, 0, stream>>>(l.qRaw, l.qType, y, a, 2688, 4096, nullptr, false);
                    fp32_dot<<<dim3(256, batch), 64, 0, stream>>>(l.kRaw, l.kType, y, b, 2688, 256, nullptr, false);
                    fp32_dot<<<dim3(256, batch), 64, 0, stream>>>(l.vRaw, l.vType, y, b + 256 * batch, 2688, 256, nullptr, false);
                } else if (batch >= 16 && e.wide) {
                    const DevMat *m[] = {l.q, l.k, l.v};
                    float *o[] = {a, b, b + batch * 256};
                    e.gemm->run_multi(m, 3, y, 2688, o, batch);
                } else {
                    dense(l.q, a, y, batch);
                    if (e.noPair || batch != 1 || !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + 256, stream)) {
                        dense(l.k, b, y, batch, true);
                        dense(l.v, b + 256 * batch, y, batch, true);
                    }
                }
                save<<<dim3(8, batch), 64, 0, stream>>>(cache, b, batch, base);
                attention<<<dim3(32, batch), 512, 0, stream>>>(c, a, cache, base);
                if (e.fp32Attn)
                    fp32_dot<<<dim3(2688, batch), 64, 0, stream>>>(l.outRaw, l.outType, c, z, 4096, 2688, nullptr, false);
                else
                    dense(l.out, z, c, batch);
                cache += capacity * 512;
            } else {
                router<<<dim3(128, batch), 64, 0, stream>>>(a, y, l.router);
                route<<<batch, 64, 0, stream>>>(a, l.correction, ids, scores);
                quant(y, qbuf, 2688, batch);
                if (e.fp32Down || e.fp32Up) {
                    if (e.fp32Up) {
                        fp32_dot<<<dim3(1856, 6 * batch), 64, 0, stream>>>(l.upRaw, l.upType, y, b, 2688, 1856,
                                                                           ids, false, 6);
                    } else {
                        for (int j = 0; j < batch; j++)
                            mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856,
                                      1856, stream);
                    }
                    if (e.fp32Down) {
                        fp32_dot<<<dim3(2688, 6 * batch), 64, 0, stream>>>(l.downRaw, l.downType, b, c, 1856, 2688,
                                                                           ids, true);
                    } else {
                        quant(b, tmp, 1856, batch * 6, true);
                        if (l.down->L.type == GGML_TYPE_Q5_1)
                            affine_dot<<<dim3(2688 / 8, 6 * batch), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c,
                                                                                     1856, 2688, ids, false);
                        else
                            mv_q8_ids(*l.down, ids, batch * 6, tmp, 58, c, 2688, stream);
                    }
                } else if (l.affine) {
                    if (l.up->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(1856 / 8, 6 * batch), 64, 0, stream>>>(l.up->d, (Activation *)qbuf, b,
                                                                                 2688, 1856, ids, true);
                    else {
                        for (int j = 0; j < batch; j++)
                            mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856,
                                      1856, stream);
                    }
                    quant(b, tmp, 1856, batch * 6, true);
                    if (l.down->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(2688 / 8, 6 * batch), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c,
                                                                                 1856, 2688, ids, false);
                    else
                        mv_q8_ids(*l.down, ids, batch * 6, tmp, 58, c, 2688, stream);
                } else if (batch == 1) {
                    mv_q8_ids(*l.up, ids, 6, qbuf, 0, b, 1856, stream);
                    quant(b, tmp, 1856, 6, true);
                    mv_q8_ids(*l.down, ids, 6, tmp, 1856 / 32, c, 2688, stream);
                } else {
                    int width = std::max(l.upWidth, l.downWidth), n = 0;
                    group<<<1, 128, 0, stream>>>(ids, 6 * batch, width, l.upWidth, l.downWidth, perm, src, iu, idn,
                                                 used);
                    G9_CK(hipMemcpyAsync(&n, used, 4, hipMemcpyDeviceToHost, stream));
                    G9_CK(hipStreamSynchronize(stream));
                    if (n < batch * 6 || n > padded || n % width)
                        throw std::runtime_error("Cascade invalid expert group size");
                    gather<<<n, 256, 0, stream>>>(src, (int *)qbuf, (int *)tmp);
                    mv_q8_items(*l.up, (int *)iu, n / l.upWidth, tmp, 2688 / 32, b, 1856, stream);
                    quant(b, tmp, 1856, n, true);
                    mv_q8_items(*l.down, (int *)idn, n / l.downWidth, tmp, 1856 / 32, c, 2688, stream);
                }
                if (e.fp32Up)
                    fp32_dot<<<dim3(3712, batch), 64, 0, stream>>>(l.sharedUpRaw, l.sharedUpType, y, a, 2688,
                                                                   3712, nullptr, false);
                else
                    dense(l.sharedUp, a, y, batch, true);
                if (e.fp32Down) {
                    fp32_dot<<<dim3(2688, batch), 64, 0, stream>>>(l.sharedDownRaw, l.sharedDownType, a, z, 3712,
                                                                   2688, nullptr, true);
                } else {
                    if (batch >= 16 && e.wide)
                        square<<<(batch * 3712 + 255) / 256, 256, 0, stream>>>(a, batch * 3712);
                    else
                        quant(a, qbuf, 3712, batch, true);
                    dense(l.sharedDown, z, a, batch, true);
                }
            }
            residual<<<dim3(42, batch), 64, 0, stream>>>(x, z, (l.up || l.upRaw) ? c : nullptr, scores,
                                                         batch > 1 && !l.affine && !e.fp32Down && !e.fp32Up ? perm : nullptr);
        }
        if (output) {
            norm<<<1, 64, 0, stream>>>(y, x + (batch - 1) * 2688, e.finalNorm, 2688);
            if (e.fp32Head)
                fp32_dot<<<dim3(131072, 1), 64, 0, stream>>>(e.headRaw, e.headType, y, logits, 2688, 131072,
                                                             nullptr, false);
            else
                dense(e.head, logits, y, 1);
        }
    };
    if (batch == 1 && DGraphs::enabled())
        e.graph.launch(DGraphs::key(1, output ? 1 : 0), stream, run);
    else
        run();
    G9_CK(hipGetLastError());
    history.insert(history.end(), tokens, tokens + batch);
}
} // namespace g9
