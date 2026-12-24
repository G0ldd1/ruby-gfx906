// Tensor table for the two qualified UD layouts. Compare roles, order within
// the trunk, dimensions and GGML types. Shard boundaries and filenames vary.
#pragma once
#include "ggml.h"
#include "hash/hash.h"
#include <initializer_list>
#include <string>

namespace g9 {
template<class Visit>
bool fast_layout(bool q5, Visit visit) {
    using Dims = std::initializer_list<int>;
    const auto draft = q5 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    const auto q8 = GGML_TYPE_Q8_0, fp = GGML_TYPE_F32, bf = GGML_TYPE_BF16;
    if (!visit("output.weight", q5 ? q8 : GGML_TYPE_Q6_K, Dims{2048,248320}) ||
        !visit("token_embd.weight", q5 ? GGML_TYPE_Q6_K : GGML_TYPE_IQ4_NL, Dims{2048,248320}) ||
        !visit("per_layer_token_embd.weight", q5 ? GGML_TYPE_Q5_1 : GGML_TYPE_IQ4_NL, Dims{128,160003584}) ||
        !visit("output_hc_down.weight", q8, Dims{8192,256}) ||
        !visit("output_hc_up.weight", q8, Dims{256,8192}) ||
        !visit("output_hc_norm.weight", fp, Dims{8192})) return false;
    for (int i = 0; i <= 40; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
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
bool fast_matches(const Table & f, bool q5) {
    size_t seen = 0;
    return fast_layout(q5, [&](const std::string & name, ggml_type type, std::initializer_list<int> dims) {
        const auto * t = f.find(name);
        if (!t || t->type != type || size_t(t->n_dims) != dims.size()) return false;
        int j = 0;
        for (int d : dims) if (t->ne[j++] != d) return false;
        ++seen;
        return true;
    }) && seen == f.tensors().size();
}

// The separate MTP head that `ruby pull` puts next to the model (docs/mtp-head.md), known by what is in the file, not by its name on disk.
// Any other head file: no automatic FAST.
template<class File>
bool fast_head_metadata(const File & h) {
    if (h.arch() != "qwen4exp" || h.tensors().size() != 30 ||
        h.get_str("general.name") != "Qwen4-35B-A3B MTP head (2026-12-07 update)" ||
        h.get_str("ruby.mtp.source") != "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d mtp.* (Apache-2.0)") return false;
    for (auto n : {"blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight", "blk.40.ffn_gate_shexp.weight", "blk.40.nextn.eh_proj.weight"}) {
        const auto * t = h.find(n);
        if (!t || t->type != GGML_TYPE_Q8_0) return false;
    }
    return true;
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
    return fast_head_matches(h, 915170816, "da9dd83a653cb3cc92aa60e8dee2feacc6ac3ea6204912f5480c2b093f8ae265");
}
} // namespace g9
