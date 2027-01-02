// Tensor table for the qualified UD layouts. Compare roles, order within
// the trunk, dimensions and GGML types. Shard boundaries and filenames vary.
#pragma once
#include "ggml.h"
#include "hash/hash.h"
#include <initializer_list>
#include <string>

namespace g9 {
// The Qwen4-35B-A3B layer that layer i comes from. Agnes 3.1 Flash (48 layers) runs 16 to 19 three times.
inline int fast_source_layer(int i, int trunk) {
    if (i == trunk) return 40;   // the draft block
    if (trunk != 48 || i < 20) return i;
    return i < 28 ? 16 + i % 4 : i - 8;
}

template<class Visit>
bool fast_layout(bool q5, Visit visit, int trunk = 40) {
    using Dims = std::initializer_list<int>;
    const auto draft = q5 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    const auto q8 = GGML_TYPE_Q8_0, fp = GGML_TYPE_F32, bf = GGML_TYPE_BF16;
    if (!visit("output.weight", q5 ? q8 : GGML_TYPE_Q6_K, Dims{2048,248320}) ||
        !visit("token_embd.weight", q5 ? GGML_TYPE_Q6_K : GGML_TYPE_IQ4_NL, Dims{2048,248320}) ||
        !visit("per_layer_token_embd.weight", q5 ? GGML_TYPE_Q5_1 : GGML_TYPE_IQ4_NL, Dims{128,160003584}) ||
        !visit("output_hc_down.weight", q8, Dims{8192,256}) ||
        !visit("output_hc_up.weight", q8, Dims{256,8192}) ||
        !visit("output_hc_norm.weight", fp, Dims{8192})) return false;
    for (int il = 0; il <= trunk; ++il) {
        const int i = fast_source_layer(il, trunk);
        const auto prefix = "blk." + std::to_string(il) + ".";
        auto check = [&](const char * name, ggml_type type, Dims dims) {
            return visit(prefix + name, type, dims);
        };
        const auto gate = q5 ? (i < 32 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K)
                             : (i < 24 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K);
        const auto down = !q5 && (i < 16 || i == 40) ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K;
        const auto proj = i == 40 ? draft : q8;
        if (!check("ffn_gate_exps.weight", gate, {2048,512,256}) ||
            !check("ffn_up_exps.weight", gate, {2048,512,256}) ||
            !check("ffn_down_exps.weight", down, {512,2048,256}) ||
            !check("ffn_gate_inp.weight", fp, {2048,256}) ||
            !check("ffn_gate_inp_shexp.weight", fp, {2048}) ||
            !check("ffn_gate_shexp.weight", proj, {2048,512}) ||
            !check("ffn_up_shexp.weight", proj, {2048,512}) ||
            !check("ffn_down_shexp.weight", proj, {512,2048}) ||
            !check("hc_attn_down_inject.weight", proj, {8192,260}) ||
            !check("hc_attn_up.weight", proj, {256,8192}) ||
            !check("hc_attn_norm.weight", fp, {8192}) ||
            !check("hc_ffn_down_inject.weight", proj, {8192,260}) ||
            !check("hc_ffn_up.weight", proj, {256,8192}) ||
            !check("hc_ffn_norm.weight", fp, {8192})) return false;
        if (i % 4 == 3 || i == 40) {
            if (!check("attn_k.weight", proj, {2048,512}) || !check("attn_v.weight", proj, {2048,512}) ||
                !check("attn_q.weight", proj, {2048,8192}) || !check("attn_output.weight", proj, {4096,2048}) ||
                !check("attn_k_norm.weight", fp, {256}) || !check("attn_q_norm.weight", fp, {256}) ||
                !check("indexer.k_norm.weight", fp, {128}) || !check("indexer.q_norm.weight", fp, {128}) ||
                !check("indexer.k_proj.weight", bf, {2048,128}) || !check("indexer.q_proj.weight", bf, {2048,512})) return false;
        } else if (!check("attn_qkv_gate.weight", q8, {2048,12288}) ||
                   !check("ssm_beta_alpha.weight", q8, {2048,64}) || !check("ssm_out.weight", q8, {4096,2048}) ||
                   !check("ssm_a", fp, {32}) || !check("ssm_dt.bias", fp, {32}) ||
                   !check("ssm_conv1d.weight", fp, {4,8192}) || !check("ssm_norm.weight", fp, {128})) return false;
        if (i == 1 && (!check("ple_conv1d.weight", GGML_TYPE_F16, {4,8192}) ||
                       !check("ple_key.weight", bf, {2048,8192}) || !check("ple_value.weight", bf, {2048,2048}) ||
                       !check("ple_norm_conv.weight", fp, {8192}) || !check("ple_norm_key.weight", fp, {8192}) ||
                       !check("ple_norm_query.weight", fp, {8192}))) return false;
        if (i == 40 && (!check("nextn.eh_proj.weight", draft, {4096,2048}) ||
                        !check("nextn.enorm.weight", fp, {2048}) || !check("nextn.hnorm.weight", fp, {8192}) ||
                        !check("nextn.hc_head_down.weight", draft, {8192,256}) ||
                        !check("nextn.hc_head_up.weight", draft, {256,8192}) ||
                        !check("nextn.hc_head_norm.weight", fp, {8192}))) return false;
    }
    return true;
}

template<class Table>
bool fast_matches(const Table & f, bool q5, int trunk = 40) {
    size_t seen = 0;
    return fast_layout(q5, [&](const std::string & name, ggml_type type, std::initializer_list<int> dims) {
        const auto * t = f.find(name);
        if (!t || t->type != type || size_t(t->n_dims) != dims.size()) return false;
        int j = 0;
        for (int d : dims) if (t->ne[j++] != d) return false;
        ++seen;
        return true;
    }, trunk) && seen == f.tensors().size();
}

// Five more UD files with the same tensors and shapes in other types, each known by one digest of its types: "type," for every tensor, in fast_layout's order.
// On 24 Dec 2026 each gave the same logits (check-n, 74 columns) and the same four replies with the switches on as off.
struct FastFile { const char * name; int file_type; const char * types; };
inline constexpr FastFile FAST_FILES[] = {
    {"UD-Q4_K_M",  15, "6e0cc7288706d0f0e5c860b06b1db42850aa82661dda740d9e8a2ce4b293eeaf"},
    {"UD-IQ4_XS",  30, "de13a6ee4e89e47bd5764bde2af284ebf0265653b81029ec7698c050d5b9ae69"},
    {"UD-Q3_K_XL", 12, "0535dfe46a801ead1f577d3402312b6562c59edceb7721db0cd9c42b63e164d2"},
    {"UD-IQ3_XXS", 23, "4b20883b05c0f2ebbdfce7247b5b15b71b9d30ab8afb37e29bfd6c8e16412b88"},
    {"UD-IQ2_M",   29, "acb8c34cbe6f9300ec12ce3dc2eca4167b8ac3cbd7a19d5c4c1b46346053f2ef"},
};
// "" when a tensor is missing, extra or of another shape
template<class Table>
std::string fast_types(const Table & f, int trunk = 40) {
    size_t seen = 0;
    std::string types;
    const bool shapes = fast_layout(false, [&](const std::string & name, ggml_type, std::initializer_list<int> dims) {
        const auto * t = f.find(name);
        if (!t || size_t(t->n_dims) != dims.size()) return false;
        int j = 0;
        for (int d : dims) if (t->ne[j++] != d) return false;
        types += std::to_string(int(t->type)) + ",";
        ++seen;
        return true;
    }, trunk);
    return shapes && seen == f.tensors().size() ? hash_sha256_hex(types.data(), types.size()) : "";
}
template<class Table>
const FastFile * fast_file(const Table & f, int file_type) {
    std::string types;
    for (auto & x : FAST_FILES) if (x.file_type == file_type && (types.empty() ? types = fast_types(f) : types) == x.types) return &x;
    return nullptr;
}

// Agnes 3.1 Flash files, the same way: a digest of the types over its 48 layers and the draft block.
inline constexpr FastFile AGNES_FILES[] = {
    {"Q4_K_M (Preyazz)", 15, "f8ec8a00fc1dd432ff8517f912c390c5da09344bc57ae92d9fd5d994baf364a0"},
    {"IQ4_XS (Preyazz)", 30, "2c7a5cd98e9534787f7627004e394d66fac3926e1802e16041459dc9e3779471"},
};
template<class Table>
const FastFile * fast_agnes_file(const Table & f, int file_type) {
    std::string types;
    for (auto & x : AGNES_FILES) if (x.file_type == file_type && (types.empty() ? types = fast_types(f, 48) : types) == x.types) return &x;
    return nullptr;
}

// The separate MTP head that `ruby pull` puts next to the model (docs/mtp-head.md), known by what is in the file, not by its name on disk.
// Any other head file: no automatic FAST.
template<class File>
bool fast_head_metadata(const File & h) {
    const std::string name = h.get_str("general.name"), from = h.get_str("ruby.mtp.source");
    const std::string qwen = "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d mtp.* (Apache-2.0)";
    if (h.arch() != "qwen4exp" || h.tensors().size() != 30 ||
        !((name == "Qwen4-35B-A3B MTP head (2026-12-07 update)" && from == qwen) ||
          (name == "Qwen4-35B-A3B MTP head (trained for Ruby, 2027-01-02)" && from == qwen + ", trained further"))) return false;
    const auto is = [&](const char * n, ggml_type type) { const auto * t = h.find(n); return t && t->type == type; };
    if (!is("blk.40.ffn_gate_shexp.weight", GGML_TYPE_Q8_0) || !is("blk.40.nextn.eh_proj.weight", GGML_TYPE_Q8_0)) return false;
    const auto experts = [&](ggml_type gate_up, ggml_type down) {
        return is("blk.40.ffn_gate_exps.weight", gate_up) && is("blk.40.ffn_up_exps.weight", gate_up) && is("blk.40.ffn_down_exps.weight", down);
    };
    return experts(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0) || (from != qwen && experts(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K));   // the trained head also with smaller experts
}
// Match models/manifest.json on the same read-only mapping used for the upload.
// Never reuse a decision by name, inode or timestamp across loads.
template<class File>
bool fast_head_matches(const File & h, size_t bytes, const char * sha256) {
    if (h.file_size() != bytes || !fast_head_metadata(h)) return false;
    const auto * data = h.single_file_data();
    return data && hash_sha256_hex(data, bytes) == sha256;
}

template<class File>
bool fast_head(const File & h) {
    return fast_head_matches(h, 915170816, "da9dd83a653cb3cc92aa60e8dee2feacc6ac3ea6204912f5480c2b093f8ae265") ||   // Qwen's of 2026-12-07
           fast_head_matches(h, 915170912, "8d79956ac7f093c942bd8523d765e0022abe9a6963b8f882de766b9423ada9a2") ||   // the same, trained further for Ruby (docs/mtp-head.md)
           fast_head_matches(h, 546072160, "93d272d225c52dcbc4b273b0b8974de0c4fb3abc58a25d66729f8cb395034c41");     // and that one with smaller experts
}
} // namespace g9
