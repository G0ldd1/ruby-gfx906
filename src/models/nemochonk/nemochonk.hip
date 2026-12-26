#include "nemochonk.h"
#include "device.h"
#include "mv.h"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace g9 {
namespace {

constexpr int block = 256;
int grid(int n) { return (n + block - 1) / block; }

template<int N>
__device__ float sum_block(float value, float * scratch) {
    const int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();
    for (int size = N / 2; size; size /= 2) {
        if (lane < size) scratch[lane] += scratch[lane + size];
        __syncthreads();
    }
    value = scratch[0];
    __syncthreads();
    return value;
}

__global__ void replicate(const float * x, float * streams, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) for (int j = 0; j < 3; ++j) streams[j * n + i] = x[i];
}

__global__ void weighted_read(const float * x, const float * read, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = read[0] * x[i] + read[1] * x[n + i] + read[2] * x[2 * n + i];
}

__global__ void weighted_write(float * x, const float * update, const float * write, const float * mix, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = x[i], b = x[n + i], c = x[2 * n + i];
    for (int j = 0; j < 3; ++j)
        x[j * n + i] = mix[3 * j] * a + mix[3 * j + 1] * b + mix[3 * j + 2] * c + write[j] * update[i];
}

__global__ void norm(float * x, const float * weight, const float * bias, float eps, int n) {
    __shared__ float scratch[block];
    x += blockIdx.x * n;
    const int lane = threadIdx.x;
    float mean = 0;
    if (bias) {
        for (int i = lane; i < n; i += block) mean += x[i];
        mean = sum_block<block>(mean, scratch) / n;
    }
    float squares = 0;
    for (int i = lane; i < n; i += block) {
        const float v = x[i] - mean;
        squares += v * v;
    }
    const float inverse = rsqrtf(sum_block<block>(squares, scratch) / n + eps);
    for (int i = lane; i < n; i += block) {
        float v = (x[i] - mean) * inverse;
        if (weight) v *= weight[i];
        if (bias) v += bias[i];
        x[i] = v;
    }
}

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float silu(float x) { return x * sigmoid(x); }

__global__ void convolve(const float * input, const float * weights, float * history, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = history[i], b = history[n + i], c = history[2 * n + i], d = input[i];
    const float * w = weights + 4 * i;
    y[i] = silu(a * w[0] + b * w[1] + c * w[2] + d * w[3]);
    history[i] = b;
    history[n + i] = c;
    history[2 * n + i] = d;
}

__global__ void gdp(float * state, const float * mixed, const float * alpha, const float * beta,
                    const float * rate, const float * dt_bias, float decay_min, const float * gate,
                    float * out, int heads) {
    constexpr int d = NemoChonkConfig::state_width, v = NemoChonkConfig::value_width;
    constexpr int steps = NemoChonkConfig::gdp_steps;
    __shared__ float scratch[d];
    const int head = blockIdx.x, col = blockIdx.y, i = threadIdx.x;
    float * cell = state + (head * v + col) * d + i;
    const float q = mixed[head * d + i];
    const float * keys = mixed + heads * d;
    const float * vals = mixed + (1 + steps) * heads * d;
    const float dt = alpha[head] + dt_bias[head];
    const float softplus = fmaxf(dt, 0.0f) + log1pf(expf(-fabsf(dt)));
    float g = softplus * rate[head];
    if (decay_min < 0.0f) g = fminf(0.0f, fmaxf(decay_min, g));
    float s = *cell * expf(g);
    for (int step = 0; step < steps; ++step) {
        const int group = step * heads + head;
        float k = keys[group * d + i];
        k *= rsqrtf(sum_block<d>(k * k, scratch) + 1e-6f);
        const float dot = sum_block<d>(s * k, scratch);
        const float delta = (vals[group * v + col] - dot) * sigmoid(beta[group]);
        s += k * delta;
    }
    *cell = s;
    const float qscale = rsqrtf(sum_block<d>(q * q, scratch) + 1e-6f) * rsqrtf(float(d));
    const float result = sum_block<d>(s * q * qscale, scratch);
    if (i == 0) out[head * v + col] = result * silu(gate[head * v + col]);
}

__global__ void put_half(const float * x, __half * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(x[i]);
}

__global__ void index_scores(const float * q, const float * weights, const __half * keys,
                             float * scores, int dim, int heads) {
    __shared__ float scratch[block];
    const int pos = blockIdx.x, lane = threadIdx.x;
    const float k = lane < dim ? __half2float(keys[size_t(pos) * dim + lane]) : 0;
    float score = 0;
    for (int h = 0; h < heads; ++h) {
        const float qk = lane < dim ? q[h * dim + lane] * k : 0;
        score += fmaxf(0, sum_block<block>(qk, scratch)) * weights[h];
    }
    if (lane == 0) scores[pos] = score * rsqrtf(float(dim * heads));
}

__global__ void attention(const float * q, const __half * k, const __half * v, const int * positions,
                          float * out, int dim, int count) {
    __shared__ float scratch[block];
    const int h = blockIdx.x, lane = threadIdx.x;
    const float scale = rsqrtf(float(dim));
    const float query = lane < dim ? q[h * dim + lane] : 0;
    float largest = -INFINITY, total = 0, result = 0;
    for (int i = 0; i < count; ++i) {
        const size_t off = size_t(positions ? positions[i] : i) * dim + lane;
        const float qk = lane < dim ? query * __half2float(k[off]) : 0;
        const float score = sum_block<block>(qk, scratch) * scale;
        const float max_score = fmaxf(largest, score);
        const float carry = expf(largest - max_score), add = expf(score - max_score);
        total = total * carry + add;
        if (lane < dim) result = result * carry + add * __half2float(v[off]);
        largest = max_score;
    }
    if (lane < dim) out[h * dim + lane] = result / total;
}

__global__ void relu_square(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float & value = x[blockIdx.y * n + i];
    // The reference applies tanh soft clipping before the rectifier.
    const float rectified = fmaxf(0.0f, 16.0f * tanhf(value / 16.0f));
    value = rectified * rectified;
}

__global__ void route(const float * logits, const float * bias, int n, int top,
                      bool normalize, bool bias_on_logits, float scale, int * ids, float * weights) {
    float total = 0;
    for (int j = 0; j < top; ++j) {
        int best = -1;
        float best_score = -INFINITY;
        for (int e = 0; e < n; ++e) {
            bool used = false;
            for (int i = 0; i < j; ++i) used |= e == ids[i];
            if (used) continue;
            const float score = (bias_on_logits ? logits[e] : sigmoid(logits[e])) + bias[e];
            if (best < 0 || score > best_score) {
                best = e;
                best_score = score;
            }
        }
        ids[j] = best;
        const float w = sigmoid(logits[best]);
        weights[j] = w;
        total += w;
    }
    const float factor = normalize ? scale / fmaxf(total, 6.103515625e-5f) : scale;
    for (int i = 0; i < top; ++i) weights[i] *= factor;
}

__global__ void expert_sum(const float * x, const float * weights, float * y, int n, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float total = 0;
    for (int j = 0; j < top; ++j) total += x[j * n + i] * weights[j];
    y[i] = total;
}

template<bool Multiply>
__global__ void combine(float * x, const float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if constexpr (Multiply) x[i] *= y[i];
        else x[i] += y[i];
    }
}

class Stream {
public:
    Stream() { G9_CK(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
    ~Stream() { (void) hipStreamDestroy(value); }
    hipStream_t value = nullptr;
};

void select_positions(std::vector<int> & positions, const std::vector<float> & scores, int count, int top) {
    std::iota(positions.begin(), positions.begin() + count, 0);
    std::partial_sort(positions.begin(), positions.begin() + top, positions.begin() + count, [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    std::sort(positions.begin(), positions.begin() + top);
}

} // namespace

class NemoChonk::Impl {
public:
    Impl(const GGUFFile & f, int ctx, bool side = false) : file(f), cfg(load_nemochonk_config(f)), context(ctx) {
        if (cfg.draft_only != side || cfg.nextn != int(side))
            throw std::runtime_error("NemoChonk expected separate trunk and single-block draft GGUFs");
        if (ctx < 1 || ctx > cfg.max_ctx)
            throw std::runtime_error("NemoChonk context is outside the trained range");
        std::string why;
        if (!kernels_match_device(why)) throw std::runtime_error(why);

        const auto plan = fit_nemochonk(f, cfg);
        const auto free = device_free_bytes();
        const size_t payload = plan.bytes(ctx);
        fprintf(stderr, "NemoChonk fit: weights=%zu state=%zu scratch=%zu cache_per_token=%zu context=%d"
                        " payload=%zu reserve=%zu free=%zu total=%zu\n",
                plan.weights, plan.state, plan.scratch, plan.cache_per_token, ctx,
                payload, plan.reserve, free, device_total_bytes());
        if (ctx > plan.max_ctx(free, cfg.max_ctx))
            throw std::runtime_error("NemoChonk VRAM fit refused: max context " + std::to_string(plan.max_ctx(free, cfg.max_ctx)));

        stream = std::make_unique<Stream>();
        weights.alloc(plan.weights);
        upload();
        memory.alloc(plan.state + plan.scratch + plan.cache_per_token * ctx);
        assign_memory();
        tokens.resize(cfg.width);
        logits.resize(cfg.vocab);
        positions.resize(ctx);
        scores.resize(ctx);
        reset();
        fprintf(stderr, "NemoChonk loaded: %s, free_after=%zu\n", device_caps_line().c_str(), device_free_bytes());
    }

    void attach(const std::string & path) {
        if (path.empty()) return;
        side_file = std::make_unique<GGUFFile>();
        side_file->open(path);
        const auto c = load_nemochonk_config(*side_file);
        if (!c.draft_only || c.layers != cfg.layers || c.width != cfg.width || c.vocab != cfg.vocab ||
            c.scratch_width() < 2 * c.width || c.head_dim != cfg.head_dim || c.heads != cfg.heads ||
            c.experts != cfg.experts || c.latent != cfg.latent)
            throw std::runtime_error("incompatible NemoChonk --mtp-file");
        draft = std::make_unique<Impl>(*side_file, context, true);
    }

    // Only committed inputs advance either cache. A mismatch discards the candidate
    // before any GDP history or indexed KV row is written for it.
    int32_t verify(int32_t target) {
        if (candidate < 0) return target;
        const auto proposed = candidate;
        candidate = -1;
        if (getenv("G9_NEMO_TRACE"))
            fprintf(stderr, "draft=%d target=%d accepted=%d\n", proposed, target, proposed == target);
        return proposed == target ? proposed : target;
    }

    void save_prompt() {
        if (!pos) throw std::logic_error("empty NemoChonk checkpoint");
        saved_pos = 0;
        saved_state.resize(state_bytes);
        G9_CK(hipMemcpy(saved_state.data(), memory.p, state_bytes, hipMemcpyDeviceToHost));
        if (draft) {
            saved_hidden.resize(cfg.width);
            G9_CK(hipMemcpy(saved_hidden.data(), work[0], cfg.width * sizeof(float), hipMemcpyDeviceToHost));
        }
        saved_logits = logits;
        saved_candidate = candidate;
        saved_pos = pos;
    }

    const std::vector<float> & restore_prompt() {
        if (!saved_pos) throw std::logic_error("no NemoChonk checkpoint");
        // KV and index rows are append-only. Rewinding the cursors hides every
        // later row. GDP and convolution history are updated in place.
        G9_CK(hipMemcpy(memory.p, saved_state.data(), state_bytes, hipMemcpyHostToDevice));
        if (draft) {
            G9_CK(hipMemcpy(work[0], saved_hidden.data(), cfg.width * sizeof(float), hipMemcpyHostToDevice));
            draft->pos = saved_pos - 1;
        }
        pos = saved_pos;
        candidate = saved_candidate;
        logits = saved_logits;
        return logits;
    }

    void reset() {
        saved_pos = 0;
        if (draft) draft->reset();
        candidate = -1;
        if (state_bytes) G9_CK(hipMemsetAsync(memory.p, 0, state_bytes, s()));
        G9_CK(hipStreamSynchronize(s()));
        pos = 0;
    }

    const std::vector<float> & prefill(const std::vector<int32_t> & ids) {
        if (ids.empty() || ids.size() > size_t(context - pos))
            throw std::runtime_error("NemoChonk prefill needs a nonempty prompt within the remaining context");
        for (int32_t id : ids) check_token(id);
        for (size_t i = 0; i < ids.size(); ++i) step(ids[i], i + 1 == ids.size());
        return logits;
    }

    const std::vector<float> & decode(int32_t id) {
        if (pos >= context) throw std::runtime_error("NemoChonk context exhausted");
        check_token(id);
        step(id, true);
        return logits;
    }

private:
    struct LayerMemory {
        float * state = nullptr, * history = nullptr;
        __half * k = nullptr, * v = nullptr, * idx = nullptr;
    };

    std::unique_ptr<GGUFFile> side_file;
    std::unique_ptr<Impl> draft;
    int32_t candidate = -1;
    const GGUFFile & file;
    const NemoChonkConfig cfg;
    const int context;
    int pos = 0, saved_pos = 0;
    int32_t saved_candidate = -1;
    std::vector<uint8_t> saved_state;
    std::vector<float> saved_hidden, saved_logits;
    std::unique_ptr<Stream> stream;
    DevBuf weights, memory;
    std::unordered_map<std::string, DevMat> tensors;
    std::vector<LayerMemory> layers;
    std::vector<float> tokens, logits, scores;
    std::vector<int> positions;
    size_t state_bytes = 0;
    float * work[8]{}, * streams = nullptr, * output = nullptr, * expert_up = nullptr, * expert_down = nullptr;
    float * route_weights = nullptr, * device_scores = nullptr;
    int * route_ids = nullptr, * device_positions = nullptr;
    void * quant = nullptr;

    hipStream_t s() const { return stream->value; }

    void upload() {
        std::vector<uint8_t> packed;
        for (const auto & w : plan_nemochonk_weights(file, cfg)) {
            auto * target = weights.as<uint8_t>() + w.offset;
            const auto * source = file.data(*w.tensor);
            if (w.layout.blck) {
                packed.resize(w.bytes);
                v4_pack(w.layout, source, packed.data());
                G9_CK(hipMemcpy(target, packed.data(), w.bytes, hipMemcpyHostToDevice));
            } else if (w.tensor->type == GGML_TYPE_F16) {
                std::vector<float> expanded(w.bytes / sizeof(float));
                ggml_get_type_traits(GGML_TYPE_F16)->to_float(source, expanded.data(), expanded.size());
                G9_CK(hipMemcpy(target, expanded.data(), w.bytes, hipMemcpyHostToDevice));
            } else {
                G9_CK(hipMemcpy(target, source, w.bytes, hipMemcpyHostToDevice));
            }
            tensors.emplace(w.tensor->name, DevMat{w.layout, target});
        }
    }

    void assign_memory() {
        uint8_t * p = memory.as<uint8_t>();
        auto take = [&p](size_t bytes) { auto * start = p; p += bytes; return start; };
        auto floats = [&](size_t count) { return reinterpret_cast<float *>(take(count * sizeof(float))); };
        auto halves = [&](size_t count) { return reinterpret_cast<__half *>(take(count * sizeof(__half))); };
        layers.resize(cfg.layers + cfg.nextn);
        for (int i = 0; !cfg.draft_only && i < cfg.layers; ++i) {
            if (cfg.kv_heads[i]) continue;
            layers[i].state = floats(cfg.gdp_heads * cfg.state_width * cfg.value_width);
            layers[i].history = floats((cfg.conv_width - 1) * cfg.conv_channels());
        }
        state_bytes = p - memory.as<uint8_t>();
        const int n = cfg.scratch_width(), top = cfg.active_experts;
        for (auto & b : work) b = floats(n);
        streams = floats(cfg.streams * cfg.width);
        output = floats(cfg.vocab);
        expert_up = floats(top * cfg.max_ff());
        expert_down = floats(top * cfg.latent);
        route_weights = floats(top);
        route_ids = reinterpret_cast<int *>(floats(top));
        device_positions = reinterpret_cast<int *>(floats(cfg.index_top));
        device_scores = floats(context);
        quant = take(top * q8_bytes((n + 31) / 32 * 32));
        for (int i = cfg.draft_only ? cfg.layers : 0; i < int(layers.size()); ++i) {
            if (!cfg.kv_heads[i]) continue;
            layers[i].k = halves(size_t(context) * cfg.head_dim);
            layers[i].v = halves(size_t(context) * cfg.head_dim);
            layers[i].idx = halves(size_t(context) * cfg.index_dim);
        }
        if (size_t(p - memory.as<uint8_t>()) != memory.n) throw std::logic_error("NemoChonk fit and allocation disagree");
    }

    void check_token(int32_t id) const {
        if (id < 0 || id >= cfg.vocab) throw std::runtime_error("NemoChonk token outside vocabulary");
    }

    const float * scalar(const std::string & key) const {
        return reinterpret_cast<const float *>(tensors.at(key).d);
    }

    void mv(const std::string & key, const float * x, float * y) {
        const auto & w = tensors.at(key);
        if (w.quant()) {
            quantize_q8_1(x, quant, w.L.K, 1, s());
            mv_q8(w, 0, quant, w.L.K / 32, y, w.L.N, 1, s());
        } else {
            mv_f32(w, 0, x, w.L.K, y, w.L.N, 1, s());
        }
    }

    void read(const std::string & hc, const std::string & weight, float * y) {
        weighted_read<<<grid(cfg.width), block, 0, s()>>>(streams, scalar(hc), y, cfg.width);
        norm<<<1, block, 0, s()>>>(y, scalar(weight), nullptr, cfg.rms_eps, cfg.width);
    }

    void write(const std::string & p, const float * update) {
        weighted_write<<<grid(cfg.width), block, 0, s()>>>(
            streams, update, scalar(p + "_write.weight"), scalar(p + "_mix.weight"), cfg.width);
    }

    void recurrent(const std::string & p, LayerMemory & cache) {
        const int h = cfg.gdp_heads, d = cfg.state_width, v = cfg.value_width;
        float * x = work[0], * packed = work[2], * mixed = work[3];
        mv(p + "attn_q.weight", x, packed);
        mv(p + "attn_k.weight", x, packed + d * h);
        mv(p + "attn_v.weight", x, packed + 4 * d * h);
        mv(p + "ssm_alpha.weight", x, work[4]);
        mv(p + "ssm_beta.weight", x, work[5]);
        mv(p + "attn_gate.weight", x, work[6]);
        convolve<<<grid(cfg.conv_channels()), block, 0, s()>>>(
            packed, scalar(p + "ssm_conv1d.weight"), cache.history, mixed, cfg.conv_channels());
        gdp<<<dim3(h, v), d, 0, s()>>>(cache.state, mixed, work[4], work[5], scalar(p + "ssm_a.weight"),
            scalar(p + "ssm_dt.bias"), cfg.decay_min, work[6], work[7], h);
        norm<<<h, block, 0, s()>>>(work[7], nullptr, nullptr, cfg.rms_eps, v);
        combine<true><<<grid(h * v), block, 0, s()>>>(work[7], scalar(p + "ssm_norm.weight"), h * v);
        mv(p + "attn_output.weight", work[7], x);
    }

    void attend(const std::string & p, LayerMemory & cache) {
        float * x = work[0], * q = work[2], * tmp = work[3], * aq = work[4], * aw = work[5];
        const int d = cfg.head_dim, index = cfg.index_dim;
        mv(p + "attn_q.weight", x, q);
        mv(p + "attn_k.weight", x, tmp);
        put_half<<<grid(d), block, 0, s()>>>(tmp, cache.k + size_t(pos) * d, d);
        mv(p + "attn_v.weight", x, tmp);
        put_half<<<grid(d), block, 0, s()>>>(tmp, cache.v + size_t(pos) * d, d);
        mv(p + "indexer.attn_k.weight", x, tmp);
        norm<<<1, block, 0, s()>>>(tmp, scalar(p + "indexer.k_norm.weight"), scalar(p + "indexer.k_norm.bias"), cfg.index_eps, index);
        put_half<<<grid(index), block, 0, s()>>>(tmp, cache.idx + size_t(pos) * index, index);
        const int count = pos + 1, top = cfg.index_top;
        const int * selected = nullptr;
        if (count > top) {
            mv(p + "indexer.proj.weight", x, aw);
            norm<<<1, block, 0, s()>>>(x, scalar(p + "indexer.q_norm.weight"), scalar(p + "indexer.q_norm.bias"), cfg.index_eps, cfg.width);
            mv(p + "indexer.attn_q_b.weight", x, aq);
            index_scores<<<count, block, 0, s()>>>(aq, aw, cache.idx, device_scores, index, cfg.index_heads);
            G9_CK(hipMemcpyAsync(scores.data(), device_scores, count * sizeof(float), hipMemcpyDeviceToHost, s()));
            G9_CK(hipStreamSynchronize(s()));
            if (std::any_of(scores.begin(), scores.begin() + count, [](float v) { return !std::isfinite(v); }))
                throw std::runtime_error("NemoChonk indexer produced a non-finite score");
            select_positions(positions, scores, count, top);
            G9_CK(hipMemcpyAsync(device_positions, positions.data(), top * sizeof(int), hipMemcpyHostToDevice, s()));
            selected = device_positions;
        }
        attention<<<cfg.heads, block, 0, s()>>>(q, cache.k, cache.v, selected, tmp, d, std::min(count, top));
        mv(p + "attn_output.weight", tmp, x);
    }

    void ffn(const std::string & p, int layer) {
        float * x = work[0], * tmp = work[2];
        if (const int dense = cfg.dense_ff[layer]) {
            mv(p + "ffn_up.weight", x, tmp);
            relu_square<<<grid(dense), block, 0, s()>>>(tmp, dense);
            mv(p + "ffn_down.weight", tmp, x);
            return;
        }
        const int h = cfg.expert_ff[layer], l = cfg.latent, top = cfg.active_experts;
        float * shortcut = work[1], * gate = work[3], * latent = work[4], * routed = work[5];
        mv(p + "ffn_gate_inp.weight", shortcut, gate);
        route<<<1, 1, 0, s()>>>(gate, scalar(p + "exp_probs_b.bias"), cfg.experts, top,
            cfg.norm_experts, cfg.bias_on_logits, cfg.expert_scale, route_ids, route_weights);
        mv(p + "ffn_latent_down.weight", shortcut, latent);
        quantize_q8_1(latent, quant, l, 1, s());
        const auto & up = tensors.at(p + "ffn_up_exps.weight");
        const auto & down = tensors.at(p + "ffn_down_exps.weight");
        if (!mv_q8_ids(up, route_ids, top, quant, 0, expert_up, h, s()))
            throw std::runtime_error("NemoChonk expert up matvec rejected its layout");
        relu_square<<<dim3(grid(h), top), block, 0, s()>>>(expert_up, h);
        quantize_q8_1(expert_up, quant, h, top, s());
        if (!mv_q8_ids(down, route_ids, top, quant, h / 32, expert_down, l, s()))
            throw std::runtime_error("NemoChonk expert down matvec rejected its layout");
        expert_sum<<<grid(l), block, 0, s()>>>(expert_down, route_weights, latent, l, top);
        norm<<<1, block, 0, s()>>>(latent, scalar(p + "ffn_routed_norm.weight"), nullptr, cfg.rms_eps, l);
        mv(p + "ffn_latent_up.weight", latent, routed);
        mv(p + "ffn_up_shexp.weight", x, tmp);
        relu_square<<<grid(h), block, 0, s()>>>(tmp, h);
        mv(p + "ffn_down_shexp.weight", tmp, x);
        combine<false><<<grid(cfg.width), block, 0, s()>>>(x, routed, cfg.width);
    }

    void embedding(int32_t id) {
        const int e = cfg.width;
        const auto & emb = file.at("token_embd.weight");
        const auto * row = file.data(emb) + size_t(id) * emb.row_bytes();
        if (emb.type == GGML_TYPE_F32) {
            G9_CK(hipMemcpyAsync(work[0], row, e * sizeof(float), hipMemcpyHostToDevice, s()));
        } else {
            ggml_get_type_traits(emb.type)->to_float(row, tokens.data(), e);
            G9_CK(hipMemcpyAsync(work[0], tokens.data(), e * sizeof(float), hipMemcpyHostToDevice, s()));
        }
    }

    // Pair the previous normalized trunk output with the next committed token.
    // During prompt ingestion only the draft attention cache is needed.
    int32_t predict(int32_t id, const float * hidden, bool score) {
        const int e = cfg.width;
        const std::string p = "blk." + std::to_string(cfg.layers) + ".";
        embedding(id);
        float * x = work[0], * residual = streams;
        auto copy = [&](float * dst, const float * src) {
            G9_CK(hipMemcpyAsync(dst, src, e * sizeof(float), hipMemcpyDeviceToDevice, s()));
        };
        auto rms = [&](float * v, const std::string & name) {
            norm<<<1, block, 0, s()>>>(v, scalar(p + name + ".weight"), nullptr, cfg.rms_eps, e);
        };
        copy(x + e, hidden);
        rms(x, "nextn.enorm");
        rms(x + e, "nextn.hnorm");
        mv(p + "nextn.eh_proj.weight", x, residual);
        copy(x, residual);
        rms(x, "attn_norm");
        attend(p, layers.back());
        if (score) {
            copy(work[1], residual);
            combine<false><<<grid(e), block, 0, s()>>>(residual, x, e);
            copy(x, residual);
            rms(x, "ffn_norm");
            if (file.find(p + "ffn_pre_exp_norm.weight")) rms(work[1], "ffn_pre_exp_norm");
            else copy(work[1], x);
            ffn(p, cfg.layers);
            combine<false><<<grid(e), block, 0, s()>>>(x, residual, e);
            rms(x, "nextn.shared_head_norm");
            mv("output.weight", x, output);
            G9_CK(hipMemcpyAsync(logits.data(), output, logits.size() * sizeof(float), hipMemcpyDeviceToHost, s()));
        }
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        ++pos;
        if (!score) return -1;
        if (std::any_of(logits.begin(), logits.end(), [](float v) { return !std::isfinite(v); }))
            throw std::runtime_error("NemoChonk draft produced non-finite logits");
        return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    void step(int32_t id, bool want_logits) {
        const int e = cfg.width;
        if (draft && pos) candidate = draft->predict(id, work[0], want_logits);
        embedding(id);
        replicate<<<grid(e), block, 0, s()>>>(work[0], streams, e);
        for (int i = 0; i < cfg.layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            read(p + "hc_attn_read.weight", p + "attn_norm.weight", work[0]);
            if (cfg.expert_ff[i]) read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", work[1]);
            if (cfg.kv_heads[i]) attend(p, layers[i]);
            else recurrent(p, layers[i]);
            write(p + "hc_attn", work[0]);
            if (cfg.dense_ff[i] || cfg.expert_ff[i]) {
                read(p + "hc_ffn_read.weight", p + "ffn_norm.weight", work[0]);
                ffn(p, i);
                write(p + "hc_ffn", work[0]);
            }
        }
        if (want_logits || draft) read("hc_head_read.weight", "output_norm.weight", work[0]);
        if (want_logits) {
            mv("output.weight", work[0], output);
            G9_CK(hipMemcpyAsync(logits.data(), output, logits.size() * sizeof(float), hipMemcpyDeviceToHost, s()));
        }
        G9_CK(hipGetLastError());
        G9_CK(hipStreamSynchronize(s()));
        ++pos;
    }
};

NemoChonk::NemoChonk(const GGUFFile & file, int context, const std::string & draft)
    : impl_(std::make_unique<Impl>(file, context)) { impl_->attach(draft); }
int32_t NemoChonk::verify(int32_t target) { return impl_->verify(target); }
NemoChonk::~NemoChonk() = default;
void NemoChonk::save_prompt() { impl_->save_prompt(); }
const std::vector<float> & NemoChonk::restore_prompt() { return impl_->restore_prompt(); }
void NemoChonk::reset() { impl_->reset(); }
const std::vector<float> & NemoChonk::prefill(const std::vector<int32_t> & tokens) { return impl_->prefill(tokens); }
const std::vector<float> & NemoChonk::decode(int32_t token) { return impl_->decode(token); }

namespace {

DevBuf upload_f32(const std::vector<float> & values) {
    DevBuf b(values.size() * sizeof(float));
    G9_CK(hipMemcpy(b.p, values.data(), b.n, hipMemcpyHostToDevice));
    return b;
}

std::vector<float> fetch_f32(const DevBuf & b) {
    std::vector<float> result(b.n / sizeof(float));
    G9_CK(hipMemcpy(result.data(), b.p, b.n, hipMemcpyDeviceToHost));
    return result;
}

double compare(const char * stage, const std::vector<float> & gpu, const std::vector<double> & cpu) {
    double worst = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double err = std::abs(gpu.at(i) - cpu[i]);
        if (!std::isfinite(err) || err > 2e-6 + 2e-5 * std::abs(cpu[i]))
            throw std::runtime_error(std::string(stage) + " differs at index " + std::to_string(i));
        worst = std::max(worst, err);
    }
    printf("PASS %s %zu elements max_abs=%.9g\n", stage, cpu.size(), worst);
    return worst;
}

void test_recurrent() {
    constexpr int d = 128, v = 64, h = 2, channels = h * (4 * d + 3 * v);
    std::vector<float> input(channels), kernel(4 * channels), gate(h * v);
    std::vector<float> alpha{0.4f, -0.3f}, rate{-0.8f, -0.7f}, dt{0.06f, 0.12f};
    std::vector<float> beta{-0.5f, 0.2f, -0.8f, 0.4f, 0.7f, -0.15f};
    for (int i = 0; i < 4 * channels; ++i) kernel[i] = float(std::cos(i * 0.13) * 0.30);
    for (int i = 0; i < h * v; ++i) gate[i] = float(std::cos(i * 0.57));
    auto wk = upload_f32(kernel), ga = upload_f32(gate), al = upload_f32(alpha);
    auto be = upload_f32(beta), ra = upload_f32(rate), bias = upload_f32(dt);
    DevBuf in(channels * 4), mixed(channels * 4), history(3 * channels * 4), state(h * v * d * 4), out(h * v * 4);
    G9_CK(hipMemset(history.p, 0, history.n));
    G9_CK(hipMemset(state.p, 0, state.n));
    std::vector<double> history_ref(3 * channels), mixed_ref(channels), state_ref(h * v * d), out_ref(h * v);
    auto sigmoid_ref = [](double x) { return 1 / (1 + std::exp(-x)); };
    for (int t = 0; t < 5; ++t) {
        for (int i = 0; i < channels; ++i) {
            input[i] = float(std::sin(0.43 * t + i * 0.31) * 0.8);
            double w = double(input[i]) * kernel[4 * i + 3];
            for (int j = 0; j < 3; ++j) w += history_ref[j * channels + i] * kernel[4 * i + j];
            mixed_ref[i] = w * sigmoid_ref(w);
            history_ref[i] = history_ref[channels + i];
            history_ref[channels + i] = history_ref[2 * channels + i];
            history_ref[2 * channels + i] = input[i];
        }
        for (int head = 0; head < h; ++head) {
            const double decay = std::exp(std::log1p(std::exp(double(alpha[head]) + dt[head])) * rate[head]);
            const auto * q = &mixed_ref[head * d];
            const double qnorm = std::sqrt(std::inner_product(q, q + d, q, 1e-6) * d);
            for (int col = 0; col < v; ++col) {
                double * row = &state_ref[(head * v + col) * d];
                for (int i = 0; i < d; ++i) row[i] *= decay;
                for (int r = 0; r < 3; ++r) {
                    const int group = r * h + head;
                    const auto * k = &mixed_ref[(h + group) * d];
                    const double knorm = std::sqrt(std::inner_product(k, k + d, k, 1e-6));
                    const double dot = std::inner_product(k, k + d, row, 0.0) / knorm;
                    const double delta = (mixed_ref[4 * h * d + group * v + col] - dot) * sigmoid_ref(beta[group]);
                    for (int i = 0; i < d; ++i) row[i] += k[i] * delta / knorm;
                }
                const int i = head * v + col;
                out_ref[i] = std::inner_product(q, q + d, row, 0.0) / qnorm * gate[i] * sigmoid_ref(gate[i]);
            }
        }
        G9_CK(hipMemcpy(in.p, input.data(), in.n, hipMemcpyHostToDevice));
        convolve<<<grid(channels), block>>>(in.as<float>(), wk.as<float>(), history.as<float>(), mixed.as<float>(), channels);
        gdp<<<dim3(h, v), d>>>(state.as<float>(), mixed.as<float>(), al.as<float>(), be.as<float>(),
                             ra.as<float>(), bias.as<float>(), 0.0f, ga.as<float>(), out.as<float>(), h);
        G9_CK(hipGetLastError());
        compare("GDP conv", fetch_f32(mixed), mixed_ref);
        compare("GDP state", fetch_f32(state), state_ref);
        compare("GDP readout", fetch_f32(out), out_ref);
    }
}

void test_indexed_attention(int rows, int top) {
    constexpr int d = 128, heads = 4;
    fprintf(stderr, "indexed attention fixture: %d rows, top %d\n", rows, top);
    std::vector<float> q(d * heads), k(d * rows), v(d * rows), weight{0.27f, -0.71f, 0.24f, 0.38f};
    for (int i = 0; i < d * heads; ++i) q[i] = float(std::sin(i * 0.29));
    for (int i = 0; i < d * rows; ++i) {
        k[i] = float(std::cos(i * 0.51));
        v[i] = float(std::sin(i * 0.39));
    }
    auto dev_q = upload_f32(q), dev_k = upload_f32(k), dev_v = upload_f32(v), dev_w = upload_f32(weight);
    DevBuf kh(2 * d * rows), vh(2 * d * rows), sc(rows * 4), selection(top * 4), out(d * heads * 4);
    put_half<<<grid(d * rows), block>>>(dev_k.as<float>(), kh.as<__half>(), d * rows);
    put_half<<<grid(d * rows), block>>>(dev_v.as<float>(), vh.as<__half>(), d * rows);
    index_scores<<<rows, block>>>(dev_q.as<float>(), dev_w.as<float>(), kh.as<__half>(), sc.as<float>(), d, heads);
    G9_CK(hipGetLastError());
    std::vector<double> ref(rows);
    for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
            double dot = 0;
            for (int i = 0; i < d; ++i)
                dot += double(q[head * d + i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[row * d + i]));
            ref[row] += std::max(0.0, dot) * weight[head] / std::sqrt(double(d * heads));
        }
    }
    const auto scores = fetch_f32(sc);
    compare("lightning indexer", scores, ref);
    std::vector<int> positions(rows), ranked(rows);
    select_positions(positions, scores, rows, top);
    std::iota(ranked.begin(), ranked.end(), 0);
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return ref[a] > ref[b]; });
    std::sort(ranked.begin(), ranked.begin() + top);
    if (!std::equal(ranked.begin(), ranked.begin() + top, positions.begin()))
        throw std::runtime_error("lightning indexer selected different positions");
    G9_CK(hipMemcpy(selection.p, positions.data(), selection.n, hipMemcpyHostToDevice));
    attention<<<heads, block>>>(dev_q.as<float>(), kh.as<__half>(), vh.as<__half>(), selection.as<int>(), out.as<float>(), d, top);
    G9_CK(hipGetLastError());
    std::vector<double> values(d * heads);
    for (int head = 0; head < heads; ++head) {
        double total = 0;
        for (int j = 0; j < top; ++j) {
            const int row = ranked[j];
            double dot = 0;
            for (int i = 0; i < d; ++i)
                dot += double(q[head * d + i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(k[row * d + i]));
            const double p = std::exp(dot / std::sqrt(double(d)));
            total += p;
            for (int i = 0; i < d; ++i)
                values[head * d + i] += p * ggml_fp16_to_fp32(ggml_fp32_to_fp16(v[row * d + i]));
        }
        for (int i = 0; i < d; ++i) values[head * d + i] /= total;
    }
    compare("indexed MQA", fetch_f32(out), values);
}

void test_activation() {
    const std::vector<float> inputs{-32, -16, -1, 0, 0.5f, 4, 8, 16, 24, 32};
    auto values = upload_f32(inputs);
    relu_square<<<1, block>>>(values.as<float>(), int(inputs.size()));
    G9_CK(hipGetLastError());
    std::vector<double> expected;
    for (double input : inputs) {
        const double limited = 16 * std::tanh(std::max(0.0, input) / 16);
        expected.push_back(limited * limited);
    }
    compare("soft-clipped squared ReLU", fetch_f32(values), expected);
}

void test_route() {
    auto logits = upload_f32({0, 1, -1, 0.5f, -0.5f, 0.9f});
    auto bias = upload_f32({0, -0.125f, 0.9f, -1, 0, -1});
    DevBuf ids(3 * sizeof(int)), weights(3 * sizeof(float));
    for (bool logit : {false, true}) {
        const std::vector<int> expected = logit ? std::vector<int>{1, 0, 2} : std::vector<int>{2, 1, 0};
        route<<<1, 1>>>(logits.as<float>(), bias.as<float>(), 6, 3, true, logit, 3.16f,
                        ids.as<int>(), weights.as<float>());
        G9_CK(hipGetLastError());
        std::vector<int> observed(3);
        G9_CK(hipMemcpy(observed.data(), ids.p, ids.n, hipMemcpyDeviceToHost));
        if (observed != expected) throw std::runtime_error("router selected different expert IDs");
        const double raw[] = {0.5, 1 / (1 + std::exp(-1.0)), 1 / (1 + std::exp(1.0))};
        std::vector<double> ref;
        for (const auto id : expected) ref.push_back(3.16 * raw[id] / 1.5);
        compare(logit ? "MoE weights logit bias" : "MoE weights score bias", fetch_f32(weights), ref);
    }
}

} // namespace

void test_nemochonk_gpu_math() {
    test_recurrent();
    test_indexed_attention(11, 5);
    test_indexed_attention(8192, 2048);
    test_indexed_attention(16384, 2048);
    test_route();
    test_activation();
}

} // namespace g9
