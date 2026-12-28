#include "adapter.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

namespace g9 {

static std::vector<float> to_f32(const GGUFFile & f, const TensorInfo & t) {
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    std::vector<float> v((size_t) n);
    if (t.type == GGML_TYPE_F32) memcpy(v.data(), f.data(t), (size_t) n * 4);
    else {
        const auto * tr = ggml_get_type_traits(t.type);
        if (!tr->to_float) throw std::runtime_error("adapter: cannot read " + t.name);
        tr->to_float(f.data(t), v.data(), n);
    }
    return v;
}

// the dense Qwen model's matrices that lora_add covers (qwen35.hip)
static bool can_beside(const GGUFFile & f, const std::string & n) {
    if (f.arch() != "qwen35" || n.rfind("blk.", 0) != 0) return false;
    const size_t dot = n.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string e = n.substr(dot + 1);
    for (const char * s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
        if (e == s) return true;
    return false;
}

static AdapterInfo adapter_run(GGUFFile & f, const std::string & path, float scale, int64_t max_grow, int beside, bool plan) {
    GGUFFile a;
    a.open(path);
    if (a.get_str("general.type") != "adapter" || a.get_str("adapter.type") != "lora")
        throw std::runtime_error("adapter: " + path + " is not a LoRA adapter");
    if (a.arch() != f.arch()) throw std::runtime_error("adapter: " + path + " is for " + a.arch() + ", the model is " + f.arch());
    if (!std::isfinite(scale)) throw std::runtime_error("adapter: bad scale");
    AdapterInfo in;
    in.path = path;
    in.name = a.get_str("general.name", path);
    const double alpha = a.get_f("adapter.lora.alpha", 0);

    struct Pair { const TensorInfo * A = nullptr, * B = nullptr, * W = nullptr; ggml_type type; size_t bytes = 0; bool beside = false; };
    std::map<std::string, Pair> ps;
    for (auto & t : a.tensors()) {
        const size_t n = t.name.size();
        const std::string end = n > 7 ? t.name.substr(n - 7) : "";
        if (end == ".lora_a") ps[t.name.substr(0, n - 7)].A = &t;
        else if (end == ".lora_b") ps[t.name.substr(0, n - 7)].B = &t;
        else throw std::runtime_error("adapter: " + t.name + " is neither lora_a nor lora_b");
    }
    if (ps.empty()) throw std::runtime_error("adapter: " + path + " has no matrices");
    for (auto & [name, p] : ps) {   // all checks before the first change
        if (!p.A || !p.B) throw std::runtime_error("adapter: half of " + name + " is missing");
        p.W = f.find(name);
        if (!p.W) throw std::runtime_error("adapter: the model has no " + name);
        const TensorInfo & W = *p.W;
        const int64_t r = p.A->ne[1];
        if (W.ne[2] * W.ne[3] != 1 || p.A->ne[0] != W.ne[0] || p.B->ne[1] != W.ne[1] || p.B->ne[0] != r || r < 1 ||
            p.A->ne[2] * p.A->ne[3] != 1 || p.B->ne[2] * p.B->ne[3] != 1)
            throw std::runtime_error("adapter: " + name + " has another shape than the model's");
        const bool keep = W.type == GGML_TYPE_Q8_0 || W.type == GGML_TYPE_F16 || W.type == GGML_TYPE_BF16 || W.type == GGML_TYPE_F32;
        in.rank = std::max(in.rank, (int) r);
        if (beside != 0 && (beside == 1 || !keep) && can_beside(f, name)) { p.beside = true; continue; }
        if (!keep && W.ne[0] % 32) throw std::runtime_error("adapter: " + name + " cannot be stored as Q8_0");
        p.type = keep ? W.type : GGML_TYPE_Q8_0;
        p.bytes = ggml_row_size(p.type, W.ne[0]) * (size_t) W.ne[1];
        in.grown += (int64_t) p.bytes - (int64_t) W.nbytes;
        in.rank = std::max(in.rank, (int) r);
    }
    if (in.grown > max_grow)
        throw std::runtime_error("adapter: " + path + " would make the model " + std::to_string(in.grown / 1000000) + " MB larger: use a model file with the adapter merged in");

    if (plan) {
        for (auto & [name, p] : ps) {
            if (p.beside) f.planned_beside[name] = (size_t) (p.A->ne[1] + 3) / 4 * 4 * (size_t) (p.W->ne[0] + p.W->ne[1]) * 2;   // rows of four (lora_load)
            else f.planned_type[name] = p.type;
        }
        return in;
    }

    double d2 = 0, w2 = 0;
    std::map<std::string, std::vector<LowRank>> low;
    std::vector<std::pair<std::string, std::vector<uint8_t>>> done;
    for (auto & [name, p] : ps) {
        const std::vector<float> A = to_f32(a, *p.A), B = to_f32(a, *p.B);
        const TensorInfo & W = *p.W;
        const int64_t K = W.ne[0], N = W.ne[1], r = p.A->ne[1];
        const float s = scale * (alpha != 0 ? (float) (alpha / (double) r) : 1.0f);
        if (p.beside) {
            LowRank l;
            l.K = K; l.N = N; l.r = r; l.s = s;
            std::vector<float> bt(B.size());
            for (int64_t n = 0; n < N; ++n)
                for (int64_t j = 0; j < r; ++j) bt[(size_t) (j * N + n)] = B[(size_t) (n * r + j)];
            for (const std::vector<float> * v : {&A, static_cast<const std::vector<float> *>(&bt)})
                for (const float x : *v)
                    if (!(std::fabs(x) < 65504.0f)) throw std::runtime_error("adapter: " + name + " has a value fp16 cannot hold");
            l.A.resize(A.size()); l.B.resize(bt.size());
            ggml_fp32_to_fp16_row(A.data(), l.A.data(), (int64_t) A.size());
            ggml_fp32_to_fp16_row(bt.data(), l.B.data(), (int64_t) bt.size());
            in.beside_bytes += (int64_t) l.bytes();
            ++in.beside;
            low[name].push_back(std::move(l));
            continue;
        }
        const auto * tr = ggml_get_type_traits(W.type);
        if (W.type != GGML_TYPE_F32 && !tr->to_float) throw std::runtime_error("adapter: cannot read " + name);
        const uint8_t * src = f.data(W);
        const ggml_type ty = p.type;   // OpenMP cannot capture p
        const size_t rb = W.row_bytes(), ob = ggml_row_size(p.type, K);
        std::vector<uint8_t> out(p.bytes);
        ggml_quantize_init(p.type);
        double dd = 0, ww = 0;
#pragma omp parallel for reduction(+ : dd, ww) schedule(static)
        for (int64_t n = 0; n < N; ++n) {
            std::vector<float> w((size_t) K), d((size_t) K, 0.0f);
            if (W.type == GGML_TYPE_F32) memcpy(w.data(), src + (size_t) n * rb, (size_t) K * 4);
            else tr->to_float(src + (size_t) n * rb, w.data(), K);
            for (int64_t j = 0; j < r; ++j) {
                const float b = s * B[(size_t) (n * r + j)], * aj = A.data() + j * K;
                for (int64_t k = 0; k < K; ++k) d[(size_t) k] += b * aj[k];
            }
            for (int64_t k = 0; k < K; ++k) {
                ww += (double) w[(size_t) k] * w[(size_t) k];
                dd += (double) d[(size_t) k] * d[(size_t) k];
                w[(size_t) k] += d[(size_t) k];
            }
            ggml_quantize_chunk(ty, w.data(), out.data() + (size_t) n * ob, 0, 1, K, nullptr);
        }
        if (!std::isfinite(dd)) throw std::runtime_error("adapter: " + name + " has a value that is not finite");
        d2 += dd, w2 += ww;
        done.emplace_back(name, std::move(out));
    }
    for (auto & [name, v] : done) f.replace(name, ps[name].type, std::move(v));
    in.matrices = (int) (done.size() + low.size());
    f.low_rank = std::move(low);
    in.rel = w2 > 0 ? std::sqrt(d2 / w2) : 0;
    return in;
}

AdapterInfo apply_adapter(GGUFFile & f, const std::string & path, float scale, int64_t max_grow, int beside) {
    return adapter_run(f, path, scale, max_grow, beside, false);
}

static bool from_env(GGUFFile & f, bool plan) {
    const char * p = getenv("G9_ADAPTER"), * s = getenv("G9_ADAPTER_SCALE");
    if (!p || !*p || !strcmp(p, "off")) return false;
    float scale = 1;
    if (s && *s) {
        char * end = nullptr;
        scale = strtof(s, &end);
        if (end == s || *end) throw std::runtime_error("adapter: bad G9_ADAPTER_SCALE");
    }
    const char * b = getenv("G9_ADAPTER_BESIDE");
    const int beside = b && *b ? atoi(b) : -1;
    const AdapterInfo a = adapter_run(f, p, scale, beside == 0 ? INT64_MAX : (int64_t) 1 << 30, beside, plan);
    if (plan) return true;
    if (a.beside) {
        fprintf(stderr, "adapter: %s (%s): %d matrices, rank %d, %d of them beside the weights (%.0f MB)\n", a.name.c_str(), p, a.matrices, a.rank, a.beside,
                a.beside_bytes / 1e6);
        return true;
    }
    fprintf(stderr, "adapter: %s (%s): %d matrices, rank %d, changes them by %.2f %%%s\n", a.name.c_str(), p, a.matrices, a.rank, 100 * a.rel,
            a.grown > 0 ? (", " + std::to_string(a.grown / 1000000) + " MB more weights").c_str() : "");
    return true;
}

bool adapter_from_env(GGUFFile & f) { return from_env(f, false); }
void adapter_plan(GGUFFile & f) { from_env(f, true); }

} // namespace g9
