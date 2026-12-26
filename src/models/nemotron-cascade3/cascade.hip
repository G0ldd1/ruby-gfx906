#include "cascade.h"
#include "planner.h"
#include "upload.h"
#include <algorithm>
#include <cmath>
#include <hip/hip_fp16.h>
#include <type_traits>
namespace g9 {
namespace {
// One gfx906 wave per output. Inputs to quantized projections use the
// reference Q8_0 activation rounding, including the fp16 block scale.
__device__ float sum64(float a) {
    for (int j = 32; j; j >>= 1)
        a += __shfl_xor(a, j, 64);
    return a;
}
__global__ void round8(float *out, const float *x) {
    int i = blockIdx.x * 32 + threadIdx.x;
    float v = x[i], a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127;
    out[i] = d ? nearbyintf(v * (1 / d)) * float(__half(d)) : 0;
}
// Q5_1 uses Q8_1 activations. GGML rounds the block sum separately
// from the scale. Reconstructing it from rounded values changes routing.
__global__ void round81(float *out, const float *x) {
    int i = blockIdx.x * 32 + threadIdx.x;
    float v = x[i], a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127.f, q = a ? nearbyintf(v * (127.f / a)) : 0.f;
    out[i] = q;
    for (int j = 16; j; j >>= 1)
        q += __shfl_xor(q, j, 32);
    if (!threadIdx.x) {
        out[gridDim.x * 32 + blockIdx.x] = float(__half(q * d));
        out[gridDim.x * 33 + blockIdx.x] = float(__half(d));
    }
}
// K-quants use 256-element Q8_K activation blocks with an fp32 scale.
__global__ void roundK(float *dst, const float *src) {
    int j = blockIdx.x * 256 + threadIdx.x;
    float a = 0;
    for (int i = 0; i < 256; i += 64)
        a = fmaxf(a, fabsf(src[j + i]));
    for (int i = 32; i; i >>= 1)
        a = fmaxf(a, __shfl_xor(a, i, 64));
    float inv = a ? 127.f / a : 0.f;
    for (int i = 0; i < 256; i += 64)
        dst[j + i] = inv ? nearbyintf(src[j + i] * inv) * (1.f / inv) : 0;
}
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

// Group up to eight token/expert pairs so a wave reuses one weight row.
// The output scatter preserves each token's original top-six order.
struct Tile {
    int expert, count, slot[8];
};
__global__ void group_routes(const int *ids, int count, Tile *tiles, int *used) {
    __shared__ int counts[128], first[128], offsets[128];
    int e = threadIdx.x;
    counts[e] = 0;
    offsets[e] = 0;
    __syncthreads();
    for (int i = e; i < count; i += 128)
        atomicAdd(&counts[ids[i]], 1);
    __syncthreads();
    // The sum of ceil(count[e]/8) never exceeds either count
    // or 128+ceil(count/8), so no device-to-host dispatch count is needed.
    int start = 0;
    for (int i = 0; i < e; i++)
        start += (counts[i] + 7) / 8;
    first[e] = start;
    for (int i = 0; i < counts[e]; i += 8) {
        auto &t = tiles[start + i / 8];
        t.expert = e;
        t.count = min(8, counts[e] - i);
    }
    if (e == 127)
        *used = start + (counts[e] + 7) / 8;
    __syncthreads();
    for (int i = e; i < count; i += 128) {
        int id = ids[i], s = atomicAdd(&offsets[id], 1);
        tiles[first[id] + s / 8].slot[s % 8] = i;
    }
}
template <int Width, int Type>
__global__ void mv(float *out, const float *x, const float *w, int t, int n, int rows, int batch, const int *ids,
                   const Tile *tiles, const int *used, bool down, bool relu) {
    constexpr bool affine = Type == GGML_TYPE_Q5_1;
    int r = affine ? 8 * blockIdx.x + threadIdx.x / 8 : blockIdx.x;
    int l = affine ? threadIdx.x % 8 : threadIdx.x, group = blockIdx.y;
    int count = min(Width, batch - group * Width), expert = 0, slot[Width];
    if (ids) {
        if constexpr (Width == 1) {
            expert = ids[group];
            count = 1;
            slot[0] = group;
        } else {
            if (group >= *used)
                return;
            auto &tile = tiles[group];
            expert = tile.expert;
            count = tile.count;
#pragma unroll
            for (int j = 0; j < Width; j++)
                slot[j] = j < count ? tile.slot[j] : 0;
        }
    } else {
#pragma unroll
        for (int j = 0; j < Width; j++)
            slot[j] = j < count ? group * Width + j : 0;
    }
    size_t base = (size_t(r) + expert * rows) * n;
    float s[Width] = {};
    if constexpr (affine) {
        // Eight lanes per row, each accumulating a four-value integer dot
        // before applying the block scale, as in ggml_vec_dot_q5_1_q8_1.
        int blocks = n / 32;
        int total = batch * (down ? 6 : 1) * blocks;
        const float *sums = x + total * 32, *scales = sums + total;
        float offset[Width] = {};
        for (int i = 0; i < blocks; i++) {
            auto b = reinterpret_cast<const unsigned char *>(w) + (base / 32 + i) * 24;
            float d = half_at(b), m = half_at(b + 2);
            unsigned high = b[4 + l / 2] >> (4 * (l % 2));
            int q[4];
#pragma unroll
            for (int k = 0; k < 4; k++)
                q[k] = ((b[8 + (l % 4) * 4 + k] >> (4 * (l / 4))) & 15) | (((high >> k) & 1) << 4);
#pragma unroll
            for (int j = 0; j < Width; j++) {
                int a = (ids && !down ? slot[j] / 6 : slot[j]) * blocks + i;
                int dot = 0;
#pragma unroll
                for (int k = 0; k < 4; k++)
                    dot += q[k] * int(x[a * 32 + l * 4 + k]);
                s[j] = fmaf(float(dot), d * scales[a], s[j]);
                offset[j] += m * sums[a];
            }
        }
#pragma unroll
        for (int j = 0; j < Width; j++) {
            for (int mask = 4; mask; mask >>= 1)
                s[j] += __shfl_xor(s[j], mask, 8);
            s[j] += offset[j];
        }
    } else {
        for (int i = l; i < n; i += 64) {
            float a = readw(w, Type < 0 ? t : Type, base + i);
#pragma unroll
            for (int j = 0; j < Width; j++)
                s[j] = fmaf(x[(ids && !down ? slot[j] / 6 : slot[j]) * n + i], a, s[j]);
        }
#pragma unroll
        for (int j = 0; j < Width; j++)
            s[j] = sum64(s[j]);
    }
    if (!l) {
        for (int j = 0; j < count; j++) {
            float v = s[j];
            out[r + slot[j] * rows] = relu ? fmaxf(v, 0.f) * fmaxf(v, 0.f) : v;
        }
    }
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
__global__ void residual(float *x, const float *y, const float *experts, const float *scores) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x += row * 2688;
    y += row * 2688;
    scores += row * 6;
    if (experts)
        experts += row * 6 * 2688;
    float v = 0;
    if (experts)
        for (int e = 0; e < 6; e++)
            v += experts[e * 2688 + i] * scores[e];
    x[i] += v + y[i];
}
__global__ void route(float *logits, const float *bias, int *ids, float *scores) {
    logits += 128 * blockIdx.x;
    ids += 6 * blockIdx.x;
    scores += 6 * blockIdx.x;
    for (int i = 0; i < 128; i++)
        logits[i] = 1 / (1 + expf(-logits[i]));
    float total = 0;
    for (int e = 0; e < 6; e++) {
        int k = 0;
        for (int i = 1; i < 128; i++)
            if (logits[i] + bias[i] > logits[k] + bias[k])
                k = i;
        ids[e] = k;
        total += scores[e] = logits[k];
        logits[k] = -INFINITY;
    }
    for (int e = 0; e < 6; e++)
        scores[e] = scores[e] / fmaxf(6.103515625e-5f, total) * 2.5f;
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
__global__ void attention(float *out, const float *q, const __half *cache, int pos) {
    pos += blockIdx.y;
    q += blockIdx.y * 4096;
    out += blockIdx.y * 4096;
    int i = blockIdx.x * 128 + threadIdx.x;
    float m = -INFINITY, d = 0, a = 0, b = 0;
    for (int j = 0; j <= pos; j++) {
        auto k = cache + j * 512 + (blockIdx.x / 16) * 128 + threadIdx.x;
        float s = sum64(q[i] * float(k[0]) + q[i + 64] * float(k[64])) * 0.08838834765f;
        float mx = fmaxf(m, s), u = expf(m - mx), v = expf(s - mx);
        a = a * u + v * float(k[256]);
        b = b * u + v * float(k[320]);
        d = d * u + v;
        m = mx;
    }
    out[i] = a / d;
    out[i + 64] = b / d;
}
__global__ void save(__half *dst, const float *src, int batch) {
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
        bytes += (w->nbytes + 255) & ~size_t(255);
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
Cascade::Cascade(const GGUFFile &f, int ctx) : capacity(ctx) {
    auto mc = load_config(f);
    std::vector<const TensorInfo *> tensors;
    size_t bytes = validate(f, mc, tensors);
    if (ctx <= 0)
        throw std::invalid_argument("invalid Cascade context");
    std::string reason;
    if (!kernels_match_device(reason))
        throw std::runtime_error(reason);
    size_t free, total;
    G9_CK(hipMemGetInfo(&free, &total));
    auto plan = plan_memory(mc, bytes, free, ctx, 1, KvType::F16, 0);
    fprintf(stderr, "%s\n", plan.summary().c_str());
    weights.alloc(bytes);
    work.alloc(plan.scratch);
    state.alloc(plan.state_per_slot);
    kv.alloc(ctx * plan.kv_per_token);
    size_t off = 0;
    for (auto t : tensors) {
        auto dst = weights.as<char>() + off;
        upload_pageable(dst, f.data(*t), t->nbytes, nullptr);
        table.emplace(t->name, Matrix{(float *)dst, t->type});
        off += (t->nbytes + 255) & ~size_t(255);
    }
    reset();
}
void Cascade::reset() {
    history.clear();
    G9_CK(hipMemset(state.p, 0, state.n));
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
    G9_CK(hipMemcpy(dest, work.p, 131072 * 4, hipMemcpyDeviceToHost));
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
    int pos = history.size();
    // Scratch offsets are in floats and use the live chunk size.
    auto logits = work.as<float>(), x = logits + 131072, y = x + batch * 2688, z = y + batch * 2688,
         a = z + batch * 2688, b = a + batch * 16384, c = b + batch * 16384, tmp = c + batch * 16384,
         scores = tmp + batch * 16384;
    static_assert(sizeof(Tile) * 6 + 14 * sizeof(int) <= 400 * sizeof(float));
    int *ids = (int *)(scores + 6 * batch), *input = ids + 6 * batch, *used = input + batch;
    auto tiles = reinterpret_cast<Tile *>(used + 1);
    G9_CK(hipMemcpy(input, tokens, batch * 4, hipMemcpyHostToDevice));
    std::string p;
    auto w = [&](const char *name) { return table.at(p + name).p; };
    auto project = [&](const char *name, float *dst, float *src, int n, int rows, bool experts = false,
                       bool down = false, bool act = false) {
        auto m = table.at(p + name);
        int nt = dst == logits ? 1 : batch;
        if (m.type) {
            int elems = n * nt * (down ? 6 : 1);
            if (m.type == GGML_TYPE_Q4_K || m.type == GGML_TYPE_Q5_K || m.type == GGML_TYPE_Q6_K)
                roundK<<<elems / 256, 64>>>(tmp, src);
            else if (m.type == GGML_TYPE_Q5_1)
                round81<<<elems / 32, 32>>>(tmp, src);
            else
                round8<<<elems / 32, 32>>>(tmp, src);
            src = tmp;
        }
        auto launch = [&](auto width, auto type) {
            constexpr int W = decltype(width)::value;
            int groups = experts ? (W == 1 ? 6 * nt : std::min(6 * nt, 128 + (6 * nt + 7) / 8)) : (nt + W - 1) / W;
            mv<W, decltype(type)::value><<<dim3(m.type == GGML_TYPE_Q5_1 ? rows / 8 : rows, groups), 64>>>(
                dst, src, m.p, m.type, n, rows, nt, experts ? ids : nullptr, tiles, used, down, act);
        };
        auto dispatch = [&](auto width) {
            if (m.type == GGML_TYPE_IQ4_NL)
                launch(width, std::integral_constant<int, GGML_TYPE_IQ4_NL>{});
            else if (m.type == GGML_TYPE_Q5_1)
                launch(width, std::integral_constant<int, GGML_TYPE_Q5_1>{});
            else if (m.type == GGML_TYPE_Q2_0)
                launch(width, std::integral_constant<int, GGML_TYPE_Q2_0>{});
            else
                launch(width, std::integral_constant<int, -1>{});
        };
        if (nt < 8)
            dispatch(std::integral_constant<int, 1>{});
        else
            dispatch(std::integral_constant<int, 8>{});
    };
    auto emb = table.at("token_embd.weight");
    embed<<<dim3(42, batch), 64>>>(x, emb.p, emb.type, input);
    auto st = state.as<float>();
    auto cache = kv.as<__half>();
    for (int i = 0; i < 52; i++) {
        p = "blk." + std::to_string(i) + ".";
        norm<<<batch, 64>>>(y, x, w("attn_norm.weight"), 2688);
        if (pattern[i] == 'S') {
            project("ssm_in.weight", a, y, 2688, 10304);
            conv<<<96, 64>>>(b, st, a + 4096, w("ssm_conv1d.weight"), w("ssm_conv1d.bias"), batch);
            scan<<<4096, 64>>>(c, st + 6144 * 3, a, b, w("ssm_a"), w("ssm_d"), w("ssm_dt.bias"), batch);
            norm<<<8 * batch, 64>>>(b, c, w("ssm_norm.weight"), 512, 8);
            project("ssm_out.weight", z, b, 4096, 2688);
            st += recurrent;
        } else if (pattern[i] == 'A') {
            project("attn_q.weight", a, y, 2688, 4096);
            project("attn_k.weight", b, y, 2688, 256);
            project("attn_v.weight", b + 256 * batch, y, 2688, 256);
            save<<<dim3(8, batch), 64>>>(cache + pos * 512, b, batch);
            attention<<<dim3(32, batch), 64>>>(c, a, cache, pos);
            project("attn_output.weight", z, c, 4096, 2688);
            cache += capacity * 512;
        } else {
            project("ffn_gate_inp.weight", a, y, 2688, 128);
            route<<<batch, 1>>>(a, w("exp_probs_b.bias"), ids, scores);
            if (batch >= 8)
                group_routes<<<1, 128>>>(ids, 6 * batch, tiles, used);
            project("ffn_up_exps.weight", b, y, 2688, 1856, true, false, true);
            project("ffn_down_exps.weight", c, b, 1856, 2688, true, true);
            project("ffn_up_shexp.weight", a, y, 2688, 3712, false, false, true);
            project("ffn_down_shexp.weight", z, a, 3712, 2688);
        }
        residual<<<dim3(42, batch), 64>>>(x, z, pattern[i] == 'E' ? c : nullptr, scores);
    }
    if (output) {
        p.clear();
        norm<<<1, 64>>>(y, x + (batch - 1) * 2688, w("output_norm.weight"), 2688);
        project("output.weight", logits, y, 2688, 131072);
    }
    G9_CK(hipGetLastError());
    history.insert(history.end(), tokens, tokens + batch);
}
} // namespace g9
