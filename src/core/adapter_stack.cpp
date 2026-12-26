// PEFT/GGUF stack loading, adapted from Glukhov Oleg's #96 loader (62775b41).
// Use Ruby's existing weight replacement and dense low-rank evaluator.
#include "adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g9 {
namespace {

using json = nlohmann::json;
constexpr size_t max_header = 16 << 20;
constexpr size_t max_growth = size_t(1) << 30;
constexpr size_t max_adapters = 8;

void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error("lora: " + why);
}

bool ends(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

size_t mul(size_t a, size_t b) {
    require(!b || a <= SIZE_MAX / b, "size overflow");
    return a * b;
}

size_t plus(size_t a, size_t b) {
    require(a <= SIZE_MAX - b, "size overflow");
    return a + b;
}

struct Mapped {
    const uint8_t * data;
    size_t size;
    explicit Mapped(const std::string & path) {
        const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        require(fd >= 0, "cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 8) {
            close(fd);
            throw std::runtime_error("lora: invalid or empty file " + path);
        }
        size = (size_t) st.st_size;
        void * p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(p != MAP_FAILED, "cannot map " + path);
        data = static_cast<const uint8_t *>(p);
    }
    ~Mapped() { munmap(const_cast<uint8_t *>(data), size); }
    Mapped(const Mapped &) = delete;
    Mapped & operator=(const Mapped &) = delete;
};

struct Matrix {
    const uint8_t * data = nullptr;
    ggml_type type = GGML_TYPE_F32;
    size_t rows = 0, cols = 0;

    float value(size_t row, size_t col) const {
        const size_t i = row * cols + col;
        if (type == GGML_TYPE_F32) {
            float x;
            memcpy(&x, data + i * 4, 4);
            return x;
        }
        uint16_t x;
        memcpy(&x, data + i * 2, 2);
        if (type == GGML_TYPE_F16) return ggml_fp16_to_fp32(x);
        const uint32_t bits = uint32_t(x) << 16;
        float result;
        memcpy(&result, &bits, 4);
        return result;
    }
};

struct Pair { Matrix a, b; };
struct Slice { Pair pair; size_t start, count, row; float scale; };
struct Target {
    const TensorInfo * w = nullptr;
    std::vector<Slice> slices;
    ggml_type type = GGML_TYPE_F32;
    bool beside = false;
};

struct Plan {
    std::vector<std::unique_ptr<GGUFFile>> gguf;
    std::vector<std::unique_ptr<Mapped>> peft;
    std::map<std::string, Target> targets;  // per-target slice order is the CLI order
    size_t active = 0, contributions = 0, budget = 0;
};

bool keeps_type(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F32;
}

bool beside_target(const GGUFFile & f, const std::string & name) {
    if (f.arch() != "qwen35" || blk_index(name) < 0) return false;
    const std::string suffix = name.substr(name.find('.', 4) + 1);
    for (const char * s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
        if (suffix == s) return true;
    return false;
}

void add(Plan & plan, const GGUFFile & f, std::map<std::string, std::vector<std::pair<size_t, size_t>>> & seen,
         const std::string & canonical, Pair pair, size_t start, size_t count, float scale) {
    std::string name = canonical;
    if (name != "output.weight") {
        const int layer = blk_index(name);
        const int64_t layers = f.get_int(".block_count") - f.get_int(".nextn_predict_layers", 0);
        require(layer >= 0 && layer < layers, "target is not a trunk projection: " + name);
        const auto suffix = name.substr(name.find('.', 4) + 1);
        static const char * supported[] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight",
            "ssm_alpha.weight", "ssm_beta.weight", "ssm_beta_alpha.weight", "ssm_out.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            "indexer.q_proj.weight", "indexer.k_proj.weight",
        };
        require(std::find(std::begin(supported), std::end(supported), suffix) != std::end(supported),
                "unsupported target: " + name);
    }
    size_t row = 0, width = count;
    if (!f.find(name) && f.arch() == "qwen4exp" && blk_index(name) >= 0) {
        const auto n = name.find('.', 4) + 1;
        const auto suffix = name.substr(n);
        if (suffix == "attn_qkv.weight" || suffix == "attn_gate.weight") {
            name.replace(n, std::string::npos, "attn_qkv_gate.weight");
            const auto & merged = f.at(name);
            const int64_t inner = f.get_int(".ssm.inner_size");
            require(inner > 0 && merged.ne[1] > inner, "bad merged recurrent shape");
            const size_t qkv = merged.ne[1] - inner;
            width = suffix == "attn_gate.weight" ? (size_t) inner : qkv;
            row = suffix == "attn_gate.weight" ? qkv : 0;
        } else if (suffix == "ssm_beta.weight" || suffix == "ssm_alpha.weight") {
            name.replace(n, std::string::npos, "ssm_beta_alpha.weight");
            const auto & merged = f.at(name);
            require(merged.ne[1] > 0 && merged.ne[1] % 2 == 0, "bad merged recurrent heads");
            width = merged.ne[1] / 2;
            row = suffix == "ssm_alpha.weight" ? width : 0;
        }
    }
    const auto & w = f.at(name);
    require(w.ne[0] > 0 && w.ne[1] > 0 && w.ne[2] == 1 && w.ne[3] == 1, "expected 2D base: " + name);
    if (name == canonical) width = w.ne[1];
    require(width == count && pair.a.cols == (size_t) w.ne[0] && start <= pair.b.rows &&
            count <= pair.b.rows - start && row + count <= (size_t) w.ne[1], "shape mismatch for " + canonical);
    require(pair.a.rows == pair.b.cols && pair.a.rows > 0 && pair.a.rows <= 4096, "bad rank for " + canonical);
    require(std::isfinite(scale), "non-finite effective scale for " + canonical);
    for (const auto & [lo, hi] : seen[name])
        require(row + count <= lo || row >= hi, "overlapping target in one adapter: " + canonical);
    seen[name].emplace_back(row, row + count);
    if (scale == 0) return;
    auto & target = plan.targets[name];
    target.w = &w;
    target.beside = name == canonical && beside_target(f, name) && !keeps_type(w.type);
    target.type = keeps_type(w.type) ? w.type : GGML_TYPE_Q8_0;
    target.slices.push_back({pair, start, count, row, scale});
    ++plan.contributions;
}

Matrix gguf_matrix(const GGUFFile & f, const TensorInfo & t) {
    require(t.ne[0] > 0 && t.ne[1] > 0 && t.ne[2] == 1 && t.ne[3] == 1, "expected 2D tensor: " + t.name);
    require(t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16 || t.type == GGML_TYPE_BF16,
            "unsupported GGUF adapter dtype: " + t.name);
    const auto rows = (size_t) t.ne[1], cols = (size_t) t.ne[0];
    require(mul(mul(rows, cols), ggml_type_size(t.type)) == t.nbytes, "bad adapter extent: " + t.name);
    return {f.data(t), t.type, rows, cols};
}

void load_gguf(Plan & plan, const GGUFFile & f, const AdapterSpec & spec) {
    auto a = std::make_unique<GGUFFile>();
    a->open(spec.path);
    require(a->arch() == f.arch() && a->get_str("general.type") == "adapter" &&
            a->get_str("adapter.type") == "lora", "wrong architecture or not a GGUF LoRA: " + spec.path);
    const double alpha = a->get_f("adapter.lora.alpha", 0);
    require(std::isfinite(alpha) && alpha >= 0, "invalid GGUF alpha");
    std::map<std::string, Pair> pairs;
    for (const auto & t : a->tensors()) {
        const bool is_a = ends(t.name, ".lora_a");
        require(is_a || ends(t.name, ".lora_b"), "unexpected GGUF tensor: " + t.name);
        auto & pair = pairs[t.name.substr(0, t.name.size() - 7)];
        auto & mat = is_a ? pair.a : pair.b;
        require(!mat.data, "duplicate GGUF tensor: " + t.name);
        mat = gguf_matrix(*a, t);
    }
    require(!pairs.empty(), "empty GGUF adapter");
    std::map<std::string, std::vector<std::pair<size_t, size_t>>> seen;
    for (const auto & [name, pair] : pairs) {
        require(pair.a.data && pair.b.data, "incomplete GGUF pair: " + name);
        const float scale = spec.scale * (alpha ? (float) (alpha / pair.a.rows) : 1.0f);
        add(plan, f, seen, name, pair, 0, pair.b.rows, scale);
    }
    plan.gguf.push_back(std::move(a));
}

std::string strip_prefix(std::string name) {
    for (;;) {
        bool changed = false;
        for (const std::string p : {"base_model.", "model.", "language_model.", "transformer.", "backbone."}) {
            if (name.rfind(p, 0) != 0) continue;
            name.erase(0, p.size());
            changed = true;
            break;
        }
        if (!changed) return name;
    }
}

std::vector<std::string> target_names(const std::string & raw) {
    const auto name = strip_prefix(raw);
    if (name == "lm_head") return {"output.weight"};
    const size_t begin = name.rfind("layers.", 0) == 0 ? 7 : name.rfind("h.", 0) == 0 ? 2 : 0;
    const size_t dot = name.find('.', begin);
    require(begin && dot != std::string::npos && dot > begin &&
            name.find_first_not_of("0123456789", begin) == dot, "unsupported PEFT module: " + raw);
    const std::string layer = "blk." + name.substr(begin, dot - begin) + ".";
    static const std::map<std::string, std::vector<std::string>> targets = {
        {"self_attn.q_proj", {"attn_q"}}, {"self_attn.k_proj", {"attn_k"}},
        {"self_attn.v_proj", {"attn_v"}}, {"self_attn.o_proj", {"attn_output"}},
        {"self_attn.indexer.q_proj", {"indexer.q_proj"}}, {"self_attn.indexer.k_proj", {"indexer.k_proj"}},
        {"linear_attn.in_proj_qkv", {"attn_qkv"}}, {"linear_attn.in_proj_z", {"attn_gate"}},
        {"linear_attn.in_proj_qkvz", {"attn_qkv", "attn_gate"}},
        {"linear_attn.in_proj_a", {"ssm_alpha"}}, {"linear_attn.in_proj_b", {"ssm_beta"}},
        {"linear_attn.in_proj_ba", {"ssm_beta", "ssm_alpha"}}, {"linear_attn.out_proj", {"ssm_out"}},
        {"mlp.gate_proj", {"ffn_gate"}}, {"mlp.up_proj", {"ffn_up"}}, {"mlp.down_proj", {"ffn_down"}},
        {"mlp.gate_up_proj", {"ffn_gate", "ffn_up"}},
        {"mlp.shared_expert.gate_proj", {"ffn_gate_shexp"}},
        {"mlp.shared_expert.up_proj", {"ffn_up_shexp"}},
        {"mlp.shared_expert.down_proj", {"ffn_down_shexp"}},
        {"mlp.shared_expert.gate_up_proj", {"ffn_gate_shexp", "ffn_up_shexp"}},
    };
    const auto it = targets.find(name.substr(dot + 1));
    require(it != targets.end(), "unsupported PEFT module: " + raw);
    std::vector<std::string> names;
    for (const auto & t : it->second) names.push_back(layer + t + ".weight");
    return names;
}

size_t positive(const json & n, const std::string & what, bool zero = false) {
    require(n.is_number_integer() && (n.is_number_unsigned() || n.get<int64_t>() >= 0), "invalid " + what);
    const uint64_t v = n.get<uint64_t>();
    require(v <= SIZE_MAX && (v || zero), "invalid " + what);
    return (size_t) v;
}

Matrix safe_matrix(const Mapped & f, size_t base, const json & meta, const std::string & key,
                   std::vector<std::pair<size_t, size_t>> & extents) {
    const auto fmt = meta.at("dtype").get<std::string>();
    require(fmt == "F32" || fmt == "F16" || fmt == "BF16", "unsupported safetensors dtype: " + key);
    const auto type = fmt == "F32" ? GGML_TYPE_F32 : fmt == "F16" ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    const auto & shape = meta.at("shape"), & offsets = meta.at("data_offsets");
    require(shape.is_array() && shape.size() == 2 && offsets.is_array() && offsets.size() == 2,
            "invalid safetensors shape or offsets: " + key);
    const size_t rows = positive(shape[0], "row count"), cols = positive(shape[1], "column count");
    const size_t lo = positive(offsets[0], "offset", true), hi = positive(offsets[1], "offset");
    require(lo < hi && hi <= f.size - base && hi - lo == mul(mul(rows, cols), ggml_type_size(type)),
            "out-of-bounds safetensors extent: " + key);
    extents.emplace_back(lo, hi);
    return {f.data + base + lo, type, rows, cols};
}

double pattern(const json & rules, const std::string & raw, double value) {
    require(rules.is_object(), "rank/alpha pattern must be an object");
    size_t best = 0;
    for (auto it = rules.begin(); it != rules.end(); ++it) {
        require(!it.key().empty() && it.value().is_number(), "invalid rank/alpha pattern");
        if (it.key().size() > best && (raw == it.key() || ends(raw, "." + it.key()))) {
            best = it.key().size();
            value = it.value().get<double>();
        }
    }
    return value;
}

void load_peft(Plan & plan, const GGUFFile & f, const AdapterSpec & spec, bool directory) {
    const auto sep = spec.path.find_last_of('/');
    const auto dir = directory ? spec.path : sep == std::string::npos ? "." : spec.path.substr(0, sep);
    const auto path = directory ? dir + "/adapter_model.safetensors" : spec.path;
    require(ends(path, ".safetensors"), "expected PEFT directory, safetensors or GGUF: " + spec.path);
    const auto config_path = dir + "/adapter_config.json";
    Mapped config(config_path);
    require(config.size <= (1 << 20), "adapter_config.json is too large");
    const auto cfg = json::parse(config.data, config.data + config.size);
    require(cfg.value("peft_type", "") == "LORA" && cfg.value("bias", "none") == "none" &&
            !cfg.value("use_dora", false) && !cfg.value("fan_in_fan_out", false) &&
            !cfg.value("lora_bias", false) && !cfg.value("use_qalora", false) &&
            (!cfg.contains("modules_to_save") || cfg["modules_to_save"].empty()),
            "unsupported PEFT variant (requires plain LoRA or rsLoRA)");
    const double rank = (double) positive(cfg.at("r"), "configured rank");
    const double alpha = cfg.at("lora_alpha").get<double>();
    require(std::isfinite(alpha) && alpha >= 0, "invalid PEFT alpha");
    const bool rs = cfg.value("use_rslora", false);
    const auto ranks = cfg.value("rank_pattern", json::object()), alphas = cfg.value("alpha_pattern", json::object());
    auto file = std::make_unique<Mapped>(path);
    uint64_t length = 0;
    memcpy(&length, file->data, 8);  // PEFT safetensors is little endian, like gfx906's host.
    require(length && length <= max_header && length <= file->size - 8, "invalid safetensors header");
    const auto header = json::parse(file->data + 8, file->data + 8 + length);
    require(header.is_object(), "safetensors header must be an object");
    std::map<std::string, Pair> pairs;
    std::vector<std::pair<size_t, size_t>> extents;
    for (auto it = header.begin(); it != header.end(); ++it) {
        const auto & key = it.key();
        if (key == "__metadata__") continue;
        bool matched = false;
        for (const std::string suffix : {".lora_A.weight", ".lora_B.weight",
                                         ".lora_A.default.weight", ".lora_B.default.weight"}) {
            if (!ends(key, suffix)) continue;
            auto & p = pairs[key.substr(0, key.size() - suffix.size())];
            Matrix & m = suffix[6] == 'A' ? p.a : p.b;
            require(!m.data, "duplicate PEFT tensor: " + key);
            m = safe_matrix(*file, 8 + length, it.value(), key, extents);
            matched = true;
            break;
        }
        require(matched, "unsupported PEFT tensor: " + key);
    }
    std::sort(extents.begin(), extents.end());
    for (size_t i = 1; i < extents.size(); ++i)
        require(extents[i-1].second <= extents[i].first, "overlapping safetensors tensors");
    require(!pairs.empty(), "empty PEFT adapter");
    std::map<std::string, std::vector<std::pair<size_t, size_t>>> seen;
    for (const auto & [raw, pair] : pairs) {
        require(pair.a.data && pair.b.data, "incomplete PEFT pair: " + raw);
        require(pattern(ranks, raw, rank) == (double) pair.a.rows, "PEFT rank mismatch: " + raw);
        const double a = pattern(alphas, raw, alpha);
        require(std::isfinite(a) && a >= 0, "invalid PEFT alpha: " + raw);
        const float scale = spec.scale * (float) (a / (rs ? std::sqrt((double) pair.a.rows) : pair.a.rows));
        const auto names = target_names(raw);
        size_t start = 0;
        for (const auto & name : names) {
            size_t count = pair.b.rows;
            if (names.size() > 1) {
                if (const auto * t = f.find(name)) count = t->ne[1];
                else if (ends(name, ".attn_qkv.weight")) {
                    const auto & w = f.at(name.substr(0, name.find('.', 4) + 1) + "attn_qkv_gate.weight");
                    count = w.ne[1] - f.get_int(".ssm.inner_size");
                } else if (ends(name, ".attn_gate.weight")) count = f.get_int(".ssm.inner_size");
                else if (ends(name, ".ssm_beta.weight") || ends(name, ".ssm_alpha.weight"))
                    count = f.get_int(".ssm.time_step_rank");
                else throw std::runtime_error("lora: no base target " + name);
            }
            add(plan, f, seen, name, pair, start, count, scale);
            start += count;
        }
        require(start == pair.b.rows, "unmatched PEFT output rows: " + raw);
    }
    plan.peft.push_back(std::move(file));
}

Plan make_plan(const GGUFFile & f, const std::vector<AdapterSpec> & specs) {
    require(f.arch() == "qwen4exp" || f.arch() == "qwen35", "stacked adapters require a supported Qwen model");
    require(specs.size() <= max_adapters, "at most eight adapters");
    Plan plan;
    for (const auto & spec : specs) {
        require(std::isfinite(spec.scale), "invalid adapter scale");
        struct stat st{};
        require(stat(spec.path.c_str(), &st) == 0 && (S_ISDIR(st.st_mode) || S_ISREG(st.st_mode)),
                "adapter path not found or not regular: " + spec.path);
        const size_t before = plan.contributions;
        if (S_ISREG(st.st_mode) && ends(spec.path, ".gguf")) load_gguf(plan, f, spec);
        else load_peft(plan, f, spec, S_ISDIR(st.st_mode));
        plan.active += plan.contributions != before;
    }
    size_t growth = 0, beside = 0, max_rank = 0;
    for (auto & [name, t] : plan.targets) {
        const size_t k = t.w->ne[0], n = t.w->ne[1];
        if (t.beside) {
            require(k % 4 == 0, "incompatible dense input extent: " + name);
            // Each original adapter keeps its own FP32 scale and rank padding.
            for (const auto & s : t.slices) {
                const size_t r = (s.pair.a.rows + 3) / 4 * 4;
                beside = plus(beside, mul(mul(plus(k, n), r), 2));
                max_rank = std::max(max_rank, r);
            }
        } else {
            require(k % ggml_blck_size(t.type) == 0, "cannot store adapted matrix: " + name);
            const size_t bytes = mul(ggml_row_size(t.type, k), n);
            growth = plus(growth, bytes > t.w->nbytes ? bytes - t.w->nbytes : 0);
            require(t.w->type == GGML_TYPE_F32 || ggml_get_type_traits(t.w->type)->to_float,
                    "cannot dequantize base: " + name);
        }
    }
    require(growth <= max_growth, "adapted weights would grow by more than 1 GiB");
    plan.budget = plus(plus(growth, beside), max_rank ? (8 << 20) : 0);
    return plan;
}

LowRank beside_slice(const Slice & s) {
    const auto & p = s.pair;
    LowRank out;
    out.K = p.a.cols; out.N = s.count; out.r = p.a.rows; out.s = s.scale;
    out.A.resize(mul(out.K, out.r)); out.B.resize(mul(out.N, out.r));
    auto half = [](float x) {
        require(std::isfinite(x) && std::fabs(x) <= 65504.0f, "adapter value does not fit FP16");
        return ggml_fp32_to_fp16(x);
    };
    for (size_t r = 0; r < p.a.rows; ++r) {
        for (size_t k = 0; k < p.a.cols; ++k) out.A[r * p.a.cols + k] = half(p.a.value(r, k));
        for (size_t n = 0; n < s.count; ++n) out.B[r * s.count + n] = half(p.b.value(s.start + n, r));
    }
    return out;
}

std::vector<uint8_t> merge_target(const GGUFFile & f, const Target & t) {
    const auto & w = *t.w;
    const size_t k = w.ne[0], n = w.ne[1];
    const size_t src_row = w.row_bytes(), dst_row = ggml_row_size(t.type, k);
    const auto * src = f.data(w);
    const auto * traits = ggml_get_type_traits(w.type);
    std::vector<uint8_t> bytes(mul(n, dst_row));
    const float limit = t.type == GGML_TYPE_F16 || t.type == GGML_TYPE_Q8_0 ? 65504.0f :
                        t.type == GGML_TYPE_BF16 ? 3.38953139e38f : INFINITY;
    struct Values {
        const Slice * slice;
        std::vector<float> a, b;
    };
    std::vector<Values> operands;
    for (const auto & s : t.slices) {
        const auto & p = s.pair;
        Values values{&s, std::vector<float>(mul(p.a.rows, k)), std::vector<float>(mul(s.count, p.a.rows))};
        for (size_t r = 0; r < p.a.rows; ++r)
            for (size_t j = 0; j < k; ++j) values.a[r * k + j] = p.a.value(r, j);
        for (size_t row = 0; row < s.count; ++row)
            for (size_t r = 0; r < p.a.rows; ++r) values.b[row * p.a.rows + r] = p.b.value(s.start + row, r);
        operands.push_back(std::move(values));
    }
    ggml_quantize_init(t.type);
    int bad = 0;
#pragma omp parallel for reduction(| : bad) schedule(static)
    for (size_t row = 0; row < n; ++row) {
        std::vector<float> value(k), delta(k, 0.0f);
        if (w.type == GGML_TYPE_F32) memcpy(value.data(), src + row * src_row, k * 4);
        else traits->to_float(src + row * src_row, value.data(), k);
        bool touched = false;
        for (const auto & values : operands) {
            const Slice & s = *values.slice;
            if (row < s.row || row - s.row >= s.count) continue;
            touched = true;
            const size_t rank = s.pair.a.rows;
            const float * b_row = values.b.data() + (row - s.row) * rank;
            for (size_t r = 0; r < rank; ++r) {
                const float b = s.scale * b_row[r];
                const float * a_row = values.a.data() + r * k;
                for (size_t j = 0; j < k; ++j) delta[j] += b * a_row[j];
            }
        }
        if (!touched && t.type == w.type) {
            memcpy(bytes.data() + row * dst_row, src + row * src_row, src_row);
            continue;
        }
        int row_bad = 0;
        for (size_t j = 0; j < k; ++j) {
            value[j] += delta[j];
            row_bad |= !std::isfinite(value[j]) || std::fabs(value[j]) > limit;
        }
        bad |= row_bad;
        if (!row_bad) ggml_quantize_chunk(t.type, value.data(), bytes.data() + row * dst_row, 0, 1, k, nullptr);
    }
    require(!bad, "non-finite or out-of-range merged weight: " + w.name);
    return bytes;
}

} // namespace

float adapter_stack_scale(const std::string & arg) {
    char * end = nullptr;
    const float x = strtof(arg.c_str(), &end);
    require(end != arg.c_str() && *end == 0 && std::isfinite(x), "invalid scale: " + arg);
    return x;
}

AdapterSpec adapter_stack_spec(const std::string & arg) {
    require(!arg.empty(), "empty adapter path");
    struct stat st{};
    const auto colon = arg.rfind(':');
    if (stat(arg.c_str(), &st) == 0 || colon == std::string::npos) return {arg, 1};
    require(colon > 0, "empty adapter path");
    return {arg.substr(0, colon), adapter_stack_scale(arg.substr(colon + 1))};
}

std::vector<AdapterSpec> adapter_stack_from_env() {
    std::vector<AdapterSpec> specs;
    const char * env = getenv("G9_LORA");
    if (!env || !*env) return specs;
    const std::string list = env;
    for (size_t start = 0;;) {
        const auto end = list.find(',', start);
        const auto raw = list.substr(start, end == std::string::npos ? end : end - start);
        const auto first = raw.find_first_not_of(" \t");
        require(first != std::string::npos, "empty item in G9_LORA");
        specs.push_back(adapter_stack_spec(raw.substr(first, raw.find_last_not_of(" \t") + 1 - first)));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return specs;
}

void check_adapter_stack_mode(const std::vector<AdapterSpec> & specs, bool incompatible) {
    if (specs.empty()) return;
    const char * legacy = getenv("G9_ADAPTER");
    require(!legacy || !*legacy || !strcmp(legacy, "off"), "cannot combine --adapter/G9_ADAPTER with --lora/G9_LORA");
    for (const char * k : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT", "G9_DFLASH"}) {
        const char * value = getenv(k);
        incompatible |= value && *value && strcmp(value, "0");
    }
    require(!incompatible, "stacked adapters currently require one card without DFlash");
}

size_t adapter_stack_budget(const GGUFFile & f, const std::vector<AdapterSpec> & specs) {
    return specs.empty() ? 0 : make_plan(f, specs).budget;
}

void apply_adapter_stack(GGUFFile & f, const std::vector<AdapterSpec> & specs) {
    if (specs.empty()) return;
    require(!f.replaced() && f.low_rank.empty(), "model already has an adapter");
    auto plan = make_plan(f, specs);
    std::map<std::string, std::vector<uint8_t>> merged;
    std::map<std::string, std::vector<LowRank>> beside;
    for (const auto & [name, t] : plan.targets) {
        if (t.beside) {
            for (const auto & s : t.slices) beside[name].push_back(beside_slice(s));
        } else merged.emplace(name, merge_target(f, t));
    }
    // No model change until every pair, target and replacement is valid.
    for (auto & [name, bytes] : merged) f.replace(name, plan.targets.at(name).type, std::move(bytes));
    f.low_rank = std::move(beside);
    f.stacked_adapters = !plan.targets.empty();
    fprintf(stderr, "lora: %zu requested, %zu active, %zu merged and %zu beside targets; fit extra <= %zu bytes\n",
            specs.size(), plan.active, merged.size(), f.low_rank.size(), plan.budget);
}

} // namespace g9
