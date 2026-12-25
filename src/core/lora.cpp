// Runtime LoRA loader (PEFT .safetensors + adapter_config.json, and GGUF LoRA).
#include "lora.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g9 {
namespace {

using json = nlohmann::json;

bool path_exists(const std::string & p, bool * is_dir = nullptr) {
    struct stat st{};
    if (stat(p.c_str(), &st) != 0) return false;
    if (is_dir) *is_dir = S_ISDIR(st.st_mode);
    return true;
}

std::string dirname_of(const std::string & p) {
    const size_t s = p.find_last_of('/');
    return s == std::string::npos ? std::string(".") : (s == 0 ? std::string("/") : p.substr(0, s));
}

bool ends_with(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string & s, const std::string & pre) {
    return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct MmapFile {
    const uint8_t * data = nullptr;
    size_t size = 0;
    int fd = -1;
    explicit MmapFile(const std::string & path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("lora: cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            close(fd); fd = -1;
            throw std::runtime_error("lora: invalid or empty file " + path);
        }
        size = (size_t) st.st_size;
        void * m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            close(fd); fd = -1;
            throw std::runtime_error("lora: mmap failed for " + path);
        }
        data = (const uint8_t *) m;
    }
    ~MmapFile() {
        if (data) munmap((void *) data, size);
        if (fd >= 0) close(fd);
    }
    MmapFile(const MmapFile &) = delete;
    MmapFile & operator=(const MmapFile &) = delete;
};

struct HostSlice {
    int K = 0, N = 0, R = 0;
    std::vector<float> A;   // [R][K] row-major
    std::vector<float> B;   // [N][R] row-major
    float scale = 1.0f;
};

// Map a PEFT module prefix (stripped of ".lora_A.weight" / ".lora_B.weight") into one or two
// canonical GGUF target tensor names + optional row slice [row0, row_n) of B (for fused HF modules
// like in_proj_qkvz, in_proj_ba, gate_up_proj).
struct TargetMap {
    std::string gguf_name;
    int64_t row0 = 0;
    int64_t row_n = 0;   // 0 = full matrix
    int layer = -1;      // -1 for global (output.weight)
    bool is_shexp = false;
    bool is_gdn_ab = false;
};

// Strip common PEFT / HF wrappers to get either "layers.<L>.<rest>" or a top-level name like "lm_head".
std::string strip_peft_prefix(std::string s) {
    static const char * prefixes[] = {
        "base_model.model.", "base_model.", "model.", "language_model.", "transformer.", "backbone."
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (const char * p : prefixes) {
            const size_t n = strlen(p);
            if (s.size() > n && s.compare(0, n, p) == 0) {
                s.erase(0, n);
                changed = true;
                break;
            }
        }
    }
    return s;
}

std::vector<TargetMap> map_peft_module(const std::string & raw_mod, const GGUFFile & f, const QwenConfig & c) {
    const std::string s = strip_peft_prefix(raw_mod);
    if (s == "lm_head") {
        const std::string lm = f.find("output.weight") ? "output.weight" : "token_embd.weight";
        return {{lm, 0, 0, -1, false, false}};
    }
    // Parse "layers.<L>.<rest>" or "h.<L>.<rest>"
    std::string rest;
    int il = -1;
    if (starts_with(s, "layers.") || starts_with(s, "h.")) {
        const size_t p0 = s.find('.') + 1;
        const size_t p1 = s.find('.', p0);
        if (p1 == std::string::npos || p1 == p0) return {};
        for (size_t i = p0; i < p1; ++i) if (s[i] < '0' || s[i] > '9') return {};
        il = std::stoi(s.substr(p0, p1 - p0));
        rest = s.substr(p1 + 1);
    } else {
        return {};
    }
    if (il < 0 || il >= c.n_layer) return {};
    const std::string blk = "blk." + std::to_string(il) + ".";

    // Tier 1: Full self-attention
    if (rest == "self_attn.q_proj") return {{blk + "attn_q.weight", 0, 0, il, false, false}};
    if (rest == "self_attn.k_proj") return {{blk + "attn_k.weight", 0, 0, il, false, false}};
    if (rest == "self_attn.v_proj") return {{blk + "attn_v.weight", 0, 0, il, false, false}};
    if (rest == "self_attn.o_proj") return {{blk + "attn_output.weight", 0, 0, il, false, false}};
    if (rest == "self_attn.indexer.q_proj") return {{blk + "indexer.q_proj.weight", 0, 0, il, false, false}};
    if (rest == "self_attn.indexer.k_proj") return {{blk + "indexer.k_proj.weight", 0, 0, il, false, false}};

    // Tier 2: Gated DeltaNet (linear_attn)
    if (rest == "linear_attn.in_proj_qkv") return {{blk + "attn_qkv.weight", 0, 0, il, false, false}};
    if (rest == "linear_attn.in_proj_z")   return {{blk + "attn_gate.weight", 0, 0, il, false, false}};
    if (rest == "linear_attn.in_proj_qkvz") {
        return {
            {blk + "attn_qkv.weight", 0, c.conv_dim(), il, false, false},
            {blk + "attn_gate.weight", c.conv_dim(), c.ssm_inner, il, false, false},
        };
    }
    if (rest == "linear_attn.in_proj_b") return {{blk + "ssm_beta.weight", 0, 0, il, false, true}};
    if (rest == "linear_attn.in_proj_a") return {{blk + "ssm_alpha.weight", 0, 0, il, false, true}};
    if (rest == "linear_attn.in_proj_ba") {
        return {
            {blk + "ssm_beta.weight", 0, c.ssm_v_heads, il, false, true},
            {blk + "ssm_alpha.weight", c.ssm_v_heads, c.ssm_v_heads, il, false, true},
        };
    }
    if (rest == "linear_attn.out_proj") return {{blk + "ssm_out.weight", 0, 0, il, false, false}};

    // Tier 2: MoE shared expert
    if (rest == "mlp.shared_expert.gate_proj") return {{blk + "ffn_gate_shexp.weight", 0, 0, il, true, false}};
    if (rest == "mlp.shared_expert.up_proj")   return {{blk + "ffn_up_shexp.weight", 0, 0, il, true, false}};
    if (rest == "mlp.shared_expert.down_proj") return {{blk + "ffn_down_shexp.weight", 0, 0, il, true, false}};
    if (rest == "mlp.shared_expert.gate_up_proj") {
        return {
            {blk + "ffn_gate_shexp.weight", 0, c.shexp_ff, il, true, false},
            {blk + "ffn_up_shexp.weight", c.shexp_ff, c.shexp_ff, il, true, false},
        };
    }

    // Tier 2: Dense MLP (Qwen3.8-27B)
    if (!c.moe) {
        if (rest == "mlp.gate_proj") return {{blk + "ffn_gate.weight", 0, 0, il, false, false}};
        if (rest == "mlp.up_proj")   return {{blk + "ffn_up.weight", 0, 0, il, false, false}};
        if (rest == "mlp.down_proj") return {{blk + "ffn_down.weight", 0, 0, il, false, false}};
        if (rest == "mlp.gate_up_proj") {
            return {
                {blk + "ffn_gate.weight", 0, c.n_ff, il, false, false},
                {blk + "ffn_up.weight", c.n_ff, c.n_ff, il, false, false},
            };
        }
    }

    return {};
}

// Lookup pattern overrides in PEFT rank_pattern / alpha_pattern (matches exact key or suffix).
double lookup_pattern(const json & pat, const std::string & mod_name, double fallback) {
    if (!pat.is_object() || pat.empty()) return fallback;
    if (pat.contains(mod_name) && pat[mod_name].is_number()) return pat[mod_name].get<double>();
    // PEFT keys are often without "base_model.model." or just the leaf/suffix
    for (auto it = pat.begin(); it != pat.end(); ++it) {
        if (!it.value().is_number()) continue;
        const std::string & k = it.key();
        if (mod_name == k || (mod_name.size() > k.size() &&
            mod_name.compare(mod_name.size() - k.size(), k.size(), k) == 0 &&
            mod_name[mod_name.size() - k.size() - 1] == '.'))
            return it.value().get<double>();
    }
    return fallback;
}

std::vector<float> decode_safetensor_2d(const MmapFile & mm, size_t data_base, const json & meta,
                                        int64_t & rows, int64_t & cols, const std::string & key) {
    const std::string dtype = meta.at("dtype").get<std::string>();
    const auto & shape = meta.at("shape");
    if (!shape.is_array() || shape.size() != 2)
        throw std::runtime_error("lora: expected 2D tensor for " + key);
    rows = shape[0].get<int64_t>();
    cols = shape[1].get<int64_t>();
    const auto & offs = meta.at("data_offsets");
    const size_t o0 = offs[0].get<size_t>(), o1 = offs[1].get<size_t>();
    const size_t nelem = (size_t) rows * (size_t) cols;
    const size_t elem_sz = (dtype == "F32") ? 4 : (dtype == "F16" || dtype == "BF16") ? 2 : 0;
    if (!elem_sz) throw std::runtime_error("lora: unsupported safetensors dtype '" + dtype + "' for " + key);
    if (o1 < o0 || o1 - o0 != nelem * elem_sz || data_base + o1 > mm.size)
        throw std::runtime_error("lora: out-of-bounds safetensors slice for " + key);
    const uint8_t * src = mm.data + data_base + o0;
    std::vector<float> out(nelem);
    if (dtype == "F32") {
        memcpy(out.data(), src, nelem * 4);
    } else if (dtype == "F16") {
        const uint16_t * p = (const uint16_t *) src;
        for (size_t i = 0; i < nelem; ++i) out[i] = ggml_fp16_to_fp32(p[i]);
    } else {
        const uint16_t * p = (const uint16_t *) src;
        for (size_t i = 0; i < nelem; ++i) out[i] = bf16_to_f32(p[i]);
    }
    return out;
}

// Validate expected (K, N) of a canonical GGUF target tensor (handles Qwen4 row views too).
bool expected_kn(const GGUFFile & f, const QwenConfig & c, const std::string & name, int64_t & K, int64_t & N) {
    if (const TensorInfo * t = f.find(name)) {
        K = t->ne[0];
        N = t->ne[1];
        return true;
    }
    if (c.qwen4) {
        const int il = blk_index(name);
        if (il >= 0 && il < c.n_layer && c.is_recr[il]) {
            const std::string blk = "blk." + std::to_string(il) + ".";
            if (name == blk + "attn_qkv.weight") { K = c.n_embd; N = c.conv_dim(); return true; }
            if (name == blk + "attn_gate.weight") { K = c.n_embd; N = c.ssm_inner; return true; }
            if (name == blk + "ssm_beta.weight" || name == blk + "ssm_alpha.weight") { K = c.n_embd; N = c.ssm_v_heads; return true; }
        }
    }
    return false;
}

struct DevGuard {
    int prev = -1;
    explicit DevGuard(int dev) {
        if (dev >= 0) {
            G9_CK(hipGetDevice(&prev));
            if (prev != dev) G9_CK(hipSetDevice(dev));
        }
    }
    ~DevGuard() {
        if (prev >= 0) (void) hipSetDevice(prev);
    }
};

// Dequantize one 2D matrix from GGUF (or a row-view slice of Qwen4's merged ssm_beta_alpha) to FP32 [N][K].
std::vector<float> dequant_base_matrix(const GGUFFile & f, const QwenConfig & c, const std::string & name) {
    const TensorInfo * t = f.find(name);
    int64_t row0 = 0, N = 0;
    if (t) {
        N = t->ne[1];
    } else if (c.qwen4) {
        const int il = blk_index(name);
        const std::string blk = "blk." + std::to_string(il) + ".";
        t = &f.at(blk + "ssm_beta_alpha.weight");
        if (name == blk + "ssm_beta.weight") { row0 = 0; N = c.ssm_v_heads; }
        else if (name == blk + "ssm_alpha.weight") { row0 = c.ssm_v_heads; N = c.ssm_v_heads; }
        else throw std::runtime_error("lora: base tensor not found: " + name);
    } else {
        throw std::runtime_error("lora: base tensor not found: " + name);
    }
    const int64_t K = t->ne[0];
    const size_t rb = ggml_row_size(t->type, K);
    const uint8_t * base = f.data(*t);
    const auto * tr = ggml_get_type_traits(t->type);
    if (t->type != GGML_TYPE_F32 && (!tr || !tr->to_float))
        throw std::runtime_error("lora: cannot dequantize base tensor " + name);
    std::vector<float> out((size_t) N * (size_t) K);
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t * src = base + (size_t) (row0 + r) * rb;
        float * dst = out.data() + (size_t) r * (size_t) K;
        if (t->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) K * 4);
        else tr->to_float(src, dst, K);
    }
    return out;
}

} // namespace

LoraSpec parse_lora_spec(const std::string & arg) {
    if (arg.empty()) throw std::runtime_error("lora: empty --lora path");
    if (path_exists(arg)) return {arg, 1.0f};
    const size_t col = arg.rfind(':');
    if (col != std::string::npos && col > 0 && col + 1 < arg.size()) {
        const std::string p = arg.substr(0, col);
        const std::string sc_str = arg.substr(col + 1);
        char * end = nullptr;
        const float sc = strtof(sc_str.c_str(), &end);
        if (end && *end == '\0' && std::isfinite(sc) && path_exists(p))
            return {p, sc};
    }
    return {arg, 1.0f};
}

std::vector<LoraSpec> parse_lora_env(const char * env) {
    std::vector<LoraSpec> out;
    if (!env || !*env) return out;
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0, b = item.size();
        while (a < b && (item[a] == ' ' || item[a] == '\t')) ++a;
        while (b > a && (item[b - 1] == ' ' || item[b - 1] == '\t')) --b;
        if (b > a) out.push_back(parse_lora_spec(item.substr(a, b - a)));
    }
    return out;
}

size_t lora_estimate_vram(const std::vector<LoraSpec> & specs) {
    if (specs.empty()) return 0;
    size_t total = 8ull << 20;   // scratch + alignment margin
    for (const auto & sp : specs) {
        bool is_dir = false;
        std::string p = sp.path;
        if (path_exists(p, &is_dir) && is_dir) p += "/adapter_model.safetensors";
        struct stat st{};
        if (stat(p.c_str(), &st) == 0 && st.st_size > 0)
            total += (size_t) st.st_size;   // upper bound (FP16 weights are <= FP32 file size)
    }
    return total;
}

void LoraSet::load(const std::vector<LoraSpec> & specs, const GGUFFile & f, const QwenConfig & c,
                   int split, int far_dev) {
    arenas_.clear();
    mats_.clear();
    merged_.clear();
    shexp_mask_.assign(c.n_layer, 0);
    gdn_ab_mask_.assign(c.n_layer, 0);
    max_r_ = max_k_ = 0;
    vram_bytes_ = 0;
    n_adapters_ = 0;
    n_skipped_ = 0;
    if (specs.empty()) return;

    // Collect stacked slices per canonical GGUF tensor name
    std::unordered_map<std::string, std::vector<HostSlice>> pending;
    std::unordered_map<std::string, int> layer_of;

    auto add_slice = [&](const TargetMap & tm, HostSlice sl) {
        int64_t exp_K = 0, exp_N = 0;
        if (!expected_kn(f, c, tm.gguf_name, exp_K, exp_N)) {
            ++n_skipped_;
            return;
        }
        if (sl.K != exp_K || sl.N != exp_N) {
            throw std::runtime_error("lora: shape mismatch for " + tm.gguf_name +
                                     " (adapter K=" + std::to_string(sl.K) + " N=" + std::to_string(sl.N) +
                                     ", model K=" + std::to_string(exp_K) + " N=" + std::to_string(exp_N) + ")");
        }
        if (tm.is_shexp && tm.layer >= 0 && tm.layer < c.n_layer) shexp_mask_[tm.layer] = 1;
        if (tm.is_gdn_ab && tm.layer >= 0 && tm.layer < c.n_layer) gdn_ab_mask_[tm.layer] = 1;
        layer_of[tm.gguf_name] = tm.layer;
        pending[tm.gguf_name].push_back(std::move(sl));
    };

    for (const auto & sp : specs) {
        bool is_dir = false;
        if (!path_exists(sp.path, &is_dir))
            throw std::runtime_error("lora: path not found: " + sp.path);

        if (!is_dir && ends_with(sp.path, ".gguf")) {
            // ---- GGUF LoRA format ----
            GGUFFile lf;
            lf.open(sp.path);
            const float alpha_def = (float) lf.get_f("adapter.lora.alpha", 0.0);
            struct Pair { const TensorInfo * a = nullptr; const TensorInfo * b = nullptr; };
            std::unordered_map<std::string, Pair> pairs;
            for (const auto & t : lf.tensors()) {
                if (ends_with(t.name, ".lora_a")) {
                    pairs[t.name.substr(0, t.name.size() - 7)].a = &t;
                } else if (ends_with(t.name, ".lora_b")) {
                    pairs[t.name.substr(0, t.name.size() - 7)].b = &t;
                } else {
                    ++n_skipped_;
                }
            }
            for (const auto & kv : pairs) {
                const std::string & name = kv.first;
                const Pair & pr = kv.second;
                if (!pr.a || !pr.b) throw std::runtime_error("lora: incomplete GGUF pair for " + name);
                const int64_t K = pr.a->ne[0], R = pr.a->ne[1], Rb = pr.b->ne[0], N = pr.b->ne[1];
                if (R != Rb || R <= 0) throw std::runtime_error("lora: rank mismatch in GGUF pair " + name);
                auto read_gguf_2d = [&](const TensorInfo & t) {
                    const int64_t cols = t.ne[0], rows = t.ne[1];
                    const size_t rb = ggml_row_size(t.type, cols);
                    const uint8_t * base = lf.data(t);
                    const auto * tr = ggml_get_type_traits(t.type);
                    if (t.type != GGML_TYPE_F32 && (!tr || !tr->to_float))
                        throw std::runtime_error("lora: unsupported GGUF tensor type for " + t.name);
                    std::vector<float> buf((size_t) rows * (size_t) cols);
                    for (int64_t r = 0; r < rows; ++r) {
                        if (t.type == GGML_TYPE_F32) memcpy(buf.data() + (size_t) r * cols, base + (size_t) r * rb, (size_t) cols * 4);
                        else tr->to_float(base + (size_t) r * rb, buf.data() + (size_t) r * cols, cols);
                    }
                    return buf;
                };
                HostSlice sl;
                sl.K = (int) K; sl.N = (int) N; sl.R = (int) R;
                sl.A = read_gguf_2d(*pr.a);
                sl.B = read_gguf_2d(*pr.b);
                sl.scale = sp.scale * (alpha_def > 0.0f ? (alpha_def / (float) R) : 1.0f);
                const int il = blk_index(name);
                const bool is_shexp = name.find("_shexp.weight") != std::string::npos;
                const bool is_gdn_ab = name.find("ssm_alpha.weight") != std::string::npos ||
                                       name.find("ssm_beta.weight") != std::string::npos;
                add_slice({name, 0, 0, il, is_shexp, is_gdn_ab}, std::move(sl));
            }
            ++n_adapters_;
            continue;
        }

        // ---- HuggingFace PEFT (.safetensors + adapter_config.json) ----
        const std::string st_path = is_dir ? (sp.path + "/adapter_model.safetensors") : sp.path;
        const std::string cfg_path = is_dir ? (sp.path + "/adapter_config.json")
                                            : (dirname_of(sp.path) + "/adapter_config.json");
        if (!path_exists(st_path))
            throw std::runtime_error("lora: safetensors file not found: " + st_path);

        double def_r = 0.0, def_alpha = 0.0;
        bool use_rslora = false, fan_in_fan_out = false;
        json rank_pat = json::object(), alpha_pat = json::object();
        if (path_exists(cfg_path)) {
            std::ifstream ifs(cfg_path);
            if (!ifs) throw std::runtime_error("lora: cannot read " + cfg_path);
            json cfg = json::parse(ifs);
            const std::string ptype = cfg.value("peft_type", "LORA");
            if (ptype != "LORA")
                throw std::runtime_error("lora: unsupported peft_type '" + ptype + "' in " + cfg_path + " (only LORA is supported)");
            if (cfg.value("use_dora", false))
                throw std::runtime_error("lora: DoRA (use_dora=true) is not supported yet: " + cfg_path);
            const std::string bias = cfg.value("bias", "none");
            if (bias != "none")
                throw std::runtime_error("lora: bias='" + bias + "' is not supported yet: " + cfg_path);
            if (cfg.contains("r") && cfg["r"].is_number()) def_r = cfg["r"].get<double>();
            if (cfg.contains("lora_alpha") && cfg["lora_alpha"].is_number()) def_alpha = cfg["lora_alpha"].get<double>();
            use_rslora = cfg.value("use_rslora", false);
            fan_in_fan_out = cfg.value("fan_in_fan_out", false);
            if (cfg.contains("rank_pattern") && cfg["rank_pattern"].is_object()) rank_pat = cfg["rank_pattern"];
            if (cfg.contains("alpha_pattern") && cfg["alpha_pattern"].is_object()) alpha_pat = cfg["alpha_pattern"];
        }

        MmapFile mm(st_path);
        uint64_t hlen = 0;
        memcpy(&hlen, mm.data, 8);
        if (hlen == 0 || 8 + hlen > mm.size)
            throw std::runtime_error("lora: corrupted safetensors header in " + st_path);
        const json hdr = json::parse(mm.data + 8, mm.data + 8 + hlen);
        const size_t data_base = 8 + (size_t) hlen;

        struct StPair { std::string ka, kb; };
        std::unordered_map<std::string, StPair> pairs;
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            const std::string & k = it.key();
            if (k == "__metadata__") continue;
            if (ends_with(k, ".lora_A.weight")) {
                pairs[k.substr(0, k.size() - 14)].ka = k;
            } else if (ends_with(k, ".lora_B.weight")) {
                pairs[k.substr(0, k.size() - 14)].kb = k;
            } else {
                ++n_skipped_;
            }
        }

        for (const auto & kv : pairs) {
            const std::string & mod = kv.first;
            const StPair & pr = kv.second;
            if (pr.ka.empty() || pr.kb.empty()) {
                ++n_skipped_;
                continue;
            }
            const auto targets = map_peft_module(mod, f, c);
            if (targets.empty()) {
                ++n_skipped_;
                continue;
            }
            int64_t rA = 0, cA = 0, rB = 0, cB = 0;
            std::vector<float> A = decode_safetensor_2d(mm, data_base, hdr.at(pr.ka), rA, cA, pr.ka);
            std::vector<float> B = decode_safetensor_2d(mm, data_base, hdr.at(pr.kb), rB, cB, pr.kb);
            // PEFT standard: A is [R, K], B is [N, R]. If fan_in_fan_out: B is [R, N] -> transpose B.
            if (fan_in_fan_out && rB == rA && cB != rA) {
                std::vector<float> Bt((size_t) cB * (size_t) rB);
                for (int64_t r = 0; r < rB; ++r)
                    for (int64_t n = 0; n < cB; ++n)
                        Bt[(size_t) n * rB + r] = B[(size_t) r * cB + n];
                B = std::move(Bt);
                std::swap(rB, cB);
            }
            if (rA != cB || rA <= 0)
                throw std::runtime_error("lora: rank mismatch between " + pr.ka + " and " + pr.kb);
            const int64_t R = rA, K = cA, N_full = rB;
            const double alpha_m = lookup_pattern(alpha_pat, mod, def_alpha > 0.0 ? def_alpha : (double) R);
            const double denom = use_rslora ? std::sqrt((double) R) : (double) R;
            const float eff_scale = sp.scale * (float) (alpha_m / denom);

            if (targets.size() == 1 && targets[0].row_n == 0) {
                HostSlice sl;
                sl.K = (int) K; sl.N = (int) N_full; sl.R = (int) R;
                sl.A = std::move(A);
                sl.B = std::move(B);
                sl.scale = eff_scale;
                add_slice(targets[0], std::move(sl));
            } else {
                // Fused HF module split across 2 canonical GGUF targets (e.g. in_proj_qkvz, in_proj_ba, gate_up_proj)
                for (const auto & tm : targets) {
                    if (tm.row0 + tm.row_n > N_full)
                        throw std::runtime_error("lora: fused module " + mod + " rows (" + std::to_string(N_full) +
                                                 ") smaller than expected split for " + tm.gguf_name);
                    HostSlice sl;
                    sl.K = (int) K; sl.N = (int) tm.row_n; sl.R = (int) R;
                    sl.A = A;
                    sl.B.resize((size_t) tm.row_n * (size_t) R);
                    memcpy(sl.B.data(), B.data() + (size_t) tm.row0 * (size_t) R, (size_t) tm.row_n * (size_t) R * sizeof(float));
                    sl.scale = eff_scale;
                    add_slice(tm, std::move(sl));
                }
            }
        }
        ++n_adapters_;
    }

    if (pending.empty())
        throw std::runtime_error("lora: no supported target tensors matched this model (" +
                                 std::to_string(n_skipped_) + " skipped)");

    // Ensure that on any GDN layer where EITHER ssm_alpha OR ssm_beta has a LoRA,
    // BOTH are promoted to F32 ROW merged matrices so fused k_gdn_head<128, 2> stays active.
    for (int il = 0; il < c.n_layer; ++il) {
        if (!gdn_ab_mask_[il]) continue;
        for (const char * suf : {"ssm_alpha.weight", "ssm_beta.weight"}) {
            const std::string nm = "blk." + std::to_string(il) + "." + suf;
            if (!pending.count(nm)) {
                layer_of[nm] = il;
                pending[nm] = {};   // empty slices -> pure dequantized F32 ROW base
            }
        }
    }

    // Build per-device arenas (0 = home device, 1 = far_dev if layer-split)
    int home_dev = 0;
    G9_CK(hipGetDevice(&home_dev));
    auto dev_for_layer = [&](int il) -> int {
        return (split > 0 && far_dev >= 0 && il >= 0 && il < split) ? far_dev : home_dev;
    };

    struct PackedEntry {
        std::string name;
        int dev = 0;
        bool is_merged = false;
        int K = 0, N = 0, R = 0;
        std::vector<uint16_t> A_h;
        std::vector<uint16_t> Bt_h;
        std::vector<float> scale_r;
        std::vector<float> rel_scale_r;
        float host_b_scale = 0.0f;
        std::vector<float> merged_w;
    };

    std::vector<PackedEntry> entries;
    entries.reserve(pending.size());

    for (auto & kv : pending) {
        const std::string & name = kv.first;
        const auto & slices = kv.second;
        const int il = layer_of[name];
        const bool is_gdn_ab = il >= 0 && il < c.n_layer && gdn_ab_mask_[il] &&
                               (ends_with(name, ".ssm_alpha.weight") || ends_with(name, ".ssm_beta.weight"));

        PackedEntry pe;
        pe.name = name;
        pe.dev = dev_for_layer(il);

        if (is_gdn_ab) {
            pe.is_merged = true;
            int64_t K64 = 0, N64 = 0;
            expected_kn(f, c, name, K64, N64);
            pe.K = (int) K64; pe.N = (int) N64;
            pe.merged_w = dequant_base_matrix(f, c, name);
            // Exact FP64 merge: W[n][k] += sum_s scale_s * sum_r B_s[n][r] * A_s[r][k]
            for (const auto & sl : slices) {
                for (int n = 0; n < pe.N; ++n) {
                    float * wrow = pe.merged_w.data() + (size_t) n * pe.K;
                    for (int k = 0; k < pe.K; ++k) {
                        double acc = 0.0;
                        for (int r = 0; r < sl.R; ++r)
                            acc += (double) sl.B[(size_t) n * sl.R + r] * (double) sl.A[(size_t) r * pe.K + k];
                        wrow[k] = (float) ((double) wrow[k] + (double) sl.scale * acc);
                    }
                }
            }
            entries.push_back(std::move(pe));
            continue;
        }

        // Standard low-rank matrix: concatenate all slices along R, normalize each rank to [-1, 1] FP16
        int K = slices[0].K, N = slices[0].N, R_tot = 0;
        for (const auto & sl : slices) R_tot += sl.R;
        pe.K = K; pe.N = N; pe.R = R_tot;
        pe.A_h.resize((size_t) R_tot * K);
        pe.Bt_h.resize((size_t) R_tot * N);
        pe.scale_r.resize((size_t) R_tot, 0.0f);
        pe.rel_scale_r.resize((size_t) R_tot, 0.0f);

        int r_out = 0;
        float max_abs_sc = 0.0f;
        for (const auto & sl : slices) {
            for (int r = 0; r < sl.R; ++r, ++r_out) {
                const float * arow = sl.A.data() + (size_t) r * K;
                float a_max = 0.0f;
                for (int k = 0; k < K; ++k) a_max = std::max(a_max, std::fabs(arow[k]));
                float b_max = 0.0f;
                for (int n = 0; n < N; ++n) b_max = std::max(b_max, std::fabs(sl.B[(size_t) n * sl.R + r]));
                if (a_max == 0.0f || b_max == 0.0f || sl.scale == 0.0f) {
                    memset(pe.A_h.data() + (size_t) r_out * K, 0, (size_t) K * 2);
                    memset(pe.Bt_h.data() + (size_t) r_out * N, 0, (size_t) N * 2);
                    pe.scale_r[r_out] = 0.0f;
                    continue;
                }
                const float inv_a = 1.0f / a_max, inv_b = 1.0f / b_max;
                uint16_t * adst = pe.A_h.data() + (size_t) r_out * K;
                for (int k = 0; k < K; ++k) adst[k] = ggml_fp32_to_fp16(arow[k] * inv_a);
                uint16_t * bdst = pe.Bt_h.data() + (size_t) r_out * N;
                for (int n = 0; n < N; ++n) bdst[n] = ggml_fp32_to_fp16(sl.B[(size_t) n * sl.R + r] * inv_b);
                const float sc = a_max * b_max * sl.scale;
                pe.scale_r[r_out] = sc;
                max_abs_sc = std::max(max_abs_sc, std::fabs(sc));
            }
        }
        if (max_abs_sc == 0.0f) continue;   // identically zero delta
        pe.host_b_scale = max_abs_sc;
        const float inv_bs = 1.0f / max_abs_sc;
        for (int r = 0; r < R_tot; ++r) pe.rel_scale_r[r] = pe.scale_r[r] * inv_bs;
        max_r_ = std::max(max_r_, R_tot);
        max_k_ = std::max(max_k_, K);
        entries.push_back(std::move(pe));
    }

    // Allocate one contiguous arena per device and upload
    auto align64 = [](size_t x) { return (x + 63) & ~(size_t) 63; };
    std::unordered_map<int, size_t> dev_bytes;
    for (const auto & pe : entries) {
        size_t & sz = dev_bytes[pe.dev];
        if (pe.is_merged) {
            sz = align64(sz + pe.merged_w.size() * 4);
        } else {
            sz = align64(sz + pe.A_h.size() * 2);
            sz = align64(sz + pe.Bt_h.size() * 2);
            sz = align64(sz + pe.scale_r.size() * 4);
            sz = align64(sz + pe.rel_scale_r.size() * 4);
        }
    }

    std::unordered_map<int, uint8_t *> dev_ptr;
    for (const auto & kv : dev_bytes) {
        DevGuard dg(kv.first);
        arenas_.emplace_back(kv.second);
        dev_ptr[kv.first] = (uint8_t *) arenas_.back().p;
        vram_bytes_ += kv.second;
    }

    std::unordered_map<int, size_t> dev_off;
    for (const auto & pe : entries) {
        DevGuard dg(pe.dev);
        uint8_t * base = dev_ptr[pe.dev];
        size_t & off = dev_off[pe.dev];
        if (pe.is_merged) {
            const size_t nb = pe.merged_w.size() * 4;
            uint8_t * dst = base + off;
            G9_CK(hipMemcpy(dst, pe.merged_w.data(), nb, hipMemcpyHostToDevice));
            off = align64(off + nb);
            DevMat dm{};
            dm.L.type = GGML_TYPE_F32;
            dm.L.K = pe.K;
            dm.L.N = pe.N;
            dm.L.n_mat = 1;
            dm.L.row = true;
            dm.L.row_bytes = (size_t) pe.K * 4;
            dm.L.mat_bytes = nb;
            dm.d = dst;
            merged_[pe.name] = dm;
        } else {
            LoraMat lm{};
            lm.K = pe.K; lm.N = pe.N; lm.R = pe.R;
            lm.host_b_scale = pe.host_b_scale;
            lm.dev = pe.dev;

            const size_t nbA = pe.A_h.size() * 2;
            G9_CK(hipMemcpy(base + off, pe.A_h.data(), nbA, hipMemcpyHostToDevice));
            lm.A = (const uint16_t *) (base + off);
            off = align64(off + nbA);

            const size_t nbB = pe.Bt_h.size() * 2;
            G9_CK(hipMemcpy(base + off, pe.Bt_h.data(), nbB, hipMemcpyHostToDevice));
            lm.Bt = (const uint16_t *) (base + off);
            off = align64(off + nbB);

            const size_t nbS = pe.scale_r.size() * 4;
            G9_CK(hipMemcpy(base + off, pe.scale_r.data(), nbS, hipMemcpyHostToDevice));
            lm.scale_r = (const float *) (base + off);
            off = align64(off + nbS);

            G9_CK(hipMemcpy(base + off, pe.rel_scale_r.data(), nbS, hipMemcpyHostToDevice));
            lm.rel_scale_r = (const float *) (base + off);
            off = align64(off + nbS);

            mats_[pe.name] = lm;
        }
    }

    fprintf(stderr, "g9: lora loaded: %d adapter(s), %d target matrices (max r=%d, %.2f MB VRAM)%s\n",
            n_adapters_, n_targets(), max_r_, vram_bytes_ / 1e6,
            n_skipped_ ? (", skipped " + std::to_string(n_skipped_) + " unsupported tensors").c_str() : "");
}

void LoraSet::load_test_mat(const std::string & name, int K, int N, int R,
                            const float * A_host, const float * B_host, float scale) {
    std::vector<uint16_t> A_h((size_t) R * K), Bt_h((size_t) R * N);
    std::vector<float> sc_r((size_t) R, 0.0f), rel_r((size_t) R, 0.0f);
    float max_sc = 0.0f;
    for (int r = 0; r < R; ++r) {
        float am = 0.0f, bm = 0.0f;
        for (int k = 0; k < K; ++k) am = std::max(am, std::fabs(A_host[(size_t) r * K + k]));
        for (int n = 0; n < N; ++n) bm = std::max(bm, std::fabs(B_host[(size_t) n * R + r]));
        if (am == 0.0f || bm == 0.0f || scale == 0.0f) continue;
        for (int k = 0; k < K; ++k) A_h[(size_t) r * K + k] = ggml_fp32_to_fp16(A_host[(size_t) r * K + k] / am);
        for (int n = 0; n < N; ++n) Bt_h[(size_t) r * N + n] = ggml_fp32_to_fp16(B_host[(size_t) n * R + r] / bm);
        sc_r[r] = am * bm * scale;
        max_sc = std::max(max_sc, std::fabs(sc_r[r]));
    }
    const float inv_bs = max_sc > 0.0f ? 1.0f / max_sc : 0.0f;
    for (int r = 0; r < R; ++r) rel_r[r] = sc_r[r] * inv_bs;

    auto align64 = [](size_t x) { return (x + 63) & ~(size_t) 63; };
    const size_t nbA = A_h.size() * 2, nbB = Bt_h.size() * 2, nbS = sc_r.size() * 4;
    const size_t tot = align64(nbA) + align64(nbB) + 2 * align64(nbS);
    arenas_.emplace_back(tot);
    uint8_t * base = (uint8_t *) arenas_.back().p;
    size_t off = 0;
    LoraMat lm{};
    lm.K = K; lm.N = N; lm.R = R; lm.host_b_scale = max_sc;
    G9_CK(hipMemcpy(base + off, A_h.data(), nbA, hipMemcpyHostToDevice));
    lm.A = (const uint16_t *) (base + off); off = align64(off + nbA);
    G9_CK(hipMemcpy(base + off, Bt_h.data(), nbB, hipMemcpyHostToDevice));
    lm.Bt = (const uint16_t *) (base + off); off = align64(off + nbB);
    G9_CK(hipMemcpy(base + off, sc_r.data(), nbS, hipMemcpyHostToDevice));
    lm.scale_r = (const float *) (base + off); off = align64(off + nbS);
    G9_CK(hipMemcpy(base + off, rel_r.data(), nbS, hipMemcpyHostToDevice));
    lm.rel_scale_r = (const float *) (base + off);
    mats_[name] = lm;
    max_r_ = std::max(max_r_, R);
    max_k_ = std::max(max_k_, K);
    vram_bytes_ += tot;
}

} // namespace g9
