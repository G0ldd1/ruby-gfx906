// Which half of each tensor a card of the dense tensor split (G9_TSPLIT=a,b) holds: used by the loader (tsplit.inc) and the VRAM fit
// check (fit.cpp), so both speak of the same bytes.
#pragma once
#include <stdexcept>
#include <string>
#include "config.h"
#include "gguf_file.h"

namespace g9 {

// the half-width config of a rank; throws when a dimension does not halve
inline QwenConfig ts_config(const QwenConfig & c0) {
    QwenConfig c = c0;
    auto half = [](int & v, const char * what) {
        if (v % 2) throw std::runtime_error(std::string("tensor split: odd ") + what + " (" + std::to_string(v) + ")");
        v /= 2;
    };
    half(c.n_head, "attention head count");
    half(c.n_head_kv, "KV head count");
    for (int & v : c.n_head_l) half(v, "attention head count");      // the counts per block, which the memory plan uses
    for (int & v : c.n_head_kv_l) half(v, "KV head count");
    half(c.ssm_k_heads, "GDN k head count");
    half(c.ssm_v_heads, "GDN v head count");
    half(c.ssm_inner, "GDN inner size");
    half(c.n_ff, "feed-forward width");
    if (c.moe) {
        half(c.expert_ff, "expert width");
        half(c.shexp_ff, "shared expert width");
        if (c.expert_ff % 256 || c.shexp_ff % 256) throw std::runtime_error("tensor split: half expert width % 256");
    } else if (c.n_ff % 256) throw std::runtime_error("tensor split: half feed-forward width % 256");
    if (c.n_head < 1 || c.n_head_kv < 1) throw std::runtime_error("tensor split: no attention head left");
    return c;
}

// the cut of tensor t (full config c): dim 1 rows, dim 0 row elements; every `chunk` of them is halved. dim -1: mirrored
inline TensorSlice ts_slice(const QwenConfig & c, const TensorInfo & t) {
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const int il = std::stoi(t.name.substr(4));
    const std::string n = t.name.substr(dot + 1);
    const int64_t hd = c.head_dim, kd = c.key_dim(), hk = c.ssm_k_heads;
    if (n == "attn_q.weight") return {1, 2 * c.n_head * hd};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, c.n_head_kv * hd};
    if (n == "attn_output.weight") return {0, c.n_head * hd};
    if (c.is_recr(il)) {
        if (n == "attn_qkv_gate.weight" || n == "attn_qkv.weight" || n == "attn_gate.weight" || n == "ssm_conv1d.weight") return {1, kd};
        if (n == "ssm_beta_alpha.weight" || n == "ssm_beta.weight" || n == "ssm_alpha.weight") return {1, hk};
        if (n == "ssm_dt.bias" || n == "ssm_a") return {0, hk};
        if (n == "ssm_out.weight") return {0, kd};
    }
    for (const char * s : {"ffn_gate.weight", "ffn_up.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight",
                           "ffn_up_shexp.weight"})
        if (n == s) return {1, t.ne[1]};
    if (n == "ffn_gate_up_exps.weight") return {1, c.expert_ff};
    for (const char * s : {"ffn_down.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"})
        if (n == s) return {0, t.ne[0]};
    return {};
}

// the row split's cut (G9_RSPLIT) of tensor t: the heads' input rows, the trunk's routed experts' and the lm head's output rows.
// The loader (rs_slice, tsplit.inc) adds only the runs of the lm head and the MTP block's experts (G9_RS_MTP_MOE)
inline TensorSlice rs_cut(const QwenConfig & c, const TensorInfo & t) {
    auto has = [&](const char * n) { return t.name.find(n) != std::string::npos; };
    if (t.name == "output.weight" || t.name == "token_embd.weight") return {1, t.ne[1]};
    if (t.name.rfind("blk.", 0) != 0) return {};
    if (has(".attn_q.weight") || has(".attn_k.weight") || has(".attn_v.weight")) return ts_slice(c, t);   // the MTP block's too
    if (!c.moe && (has(".ffn_gate.weight") || has(".ffn_up.weight") || has(".ffn_down.weight"))) return {1, t.ne[1]};   // Qwen3.8-27B, its MTP block's too
    if (std::stoi(t.name.substr(4)) >= c.n_layer || has(".attn_output.weight") || has(".ssm_out.weight")) return {};   // these two read whole rows of heads
    if (has(".ffn_gate_exps.weight") || has(".ffn_up_exps.weight") || has(".ffn_down_exps.weight")) return {1, t.ne[1]};
    if (has(".attn_") || has(".ssm_")) return ts_slice(c, t);
    return {};
}

} // namespace g9
