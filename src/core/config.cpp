#include "config.h"
#include <stdexcept>
#include <sstream>
#include <set>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <climits>

namespace g9 {

static void need(bool c, const std::string & what) {
    if (!c) throw std::runtime_error("config: " + what);
}
// a 2.1.3 check of a crafted or mismatched file (G9_LOAD_CHECK=0: skipped, as 2.1.2)
static void need2(bool c, const std::string & what) {
    if (load_checks()) need(c, what);
}

// the row split's config of a rank: half the attention and GDN heads (each with its own KV rows and state), the rest whole
QwenConfig rs_config(const QwenConfig & c0) {
    QwenConfig c = c0;
    for (int * v : {&c.n_head, &c.n_head_kv, &c.ssm_k_heads, &c.ssm_v_heads, &c.ssm_inner}) {
        if (*v % 2) throw std::runtime_error("row split: an odd head count");
        *v /= 2;
    }
    return c;
}

int QwenConfig::n_attn_layers() const {
    int n = 0;
    for (int i = 0; i < n_layer; ++i) n += is_attn(i);
    return n;
}

int QwenConfig::n_recr_layers() const {
    int n = 0;
    for (int i = 0; i < n_layer; ++i) n += is_recr(i);
    return n;
}

int QwenConfig::n_ffn_only_layers() const {
    int n = 0;
    for (int i = 0; i < n_layer; ++i) n += is_ffn_only(i);
    return n;
}

std::string QwenConfig::recr_text() const {
    // GDN: head_v_dim == state, so the shipped wording stays as it is. Mamba2 / GDP: the two differ, so say which is which.
    if (recr_form == RecurrentForm::Gdn)
        return std::to_string(n_recr_layers()) + " layers, " + std::to_string(ssm_v_heads) + " v / " +
               std::to_string(ssm_k_heads) + " k heads x " + std::to_string(ssm_state);
    return std::to_string(n_recr_layers()) + " layers, " + std::to_string(ssm_v_heads) + " heads x " +
           std::to_string(head_v_dim()) + " wide, state " + std::to_string(ssm_state);
}

size_t QwenConfig::recr_state_one() const {
    // one Recurrent layer's delta state, fp32; the same product for GDN, Mamba2 (64 x 64 x 128) and GDP (24 x 64 x 128)
    return (size_t) ssm_v_heads * head_v_dim() * ssm_state * 4;
}

size_t QwenConfig::conv_state_one() const {
    return (size_t) (ssm_conv - 1) * conv_dim() * 4;
}

int QwenConfig::kv_heads_total(int lo, int hi) const {
    int n = 0;
    for (int i = lo; i < hi; ++i) if (is_attn(i)) n += n_head_kv_at(i);
    return n;
}

bool QwenConfig::kv_heads_uniform(int lo, int hi) const {
    int v = -1;
    for (int i = lo; i < hi; ++i) {
        if (!is_attn(i)) continue;
        if (v < 0) v = n_head_kv_at(i);
        else if (n_head_kv_at(i) != v) return false;
    }
    return true;
}

size_t QwenConfig::gdn_state_bytes() const {
    return (size_t) n_recr_layers() * (recr_state_one() + conv_state_one());
}

size_t QwenConfig::kv_bytes_per_token(int kx2, int vx2) const {
    size_t per = 0;
    for (int i = 0; i < n_layer; ++i) if (is_attn(i)) per += (size_t) n_head_kv_at(i) * head_dim;
    return per * (kx2 + vx2) / 2;
}

size_t QwenConfig::moe_row_bytes() const {
    if (!moe) return 0;
    const size_t q8 = 36;   // a q8_1 block of 32
    return (size_t) n_embd / 32 * q8 + 2 * (size_t) expert_ff * 4 + (size_t) expert_ff / 32 * q8 + (size_t) n_embd * 4 + 8 * 4;
}

size_t QwenConfig::moe_token_bytes() const {
    return moe ? (size_t) n_expert * 4 + (size_t) n_expert_used * 8 + 4 + (size_t) n_embd * 4 : 0;
}

static int count_blocks(const GGUFFile & f) {
    std::set<int> b;
    for (auto & t : f.tensors())
        if (t.name.rfind("blk.", 0) == 0) {
            if (!load_checks()) { b.insert(std::stoi(t.name.substr(4))); continue; }
            const int i = blk_index(t.name);
            need(i >= 0 && i < 4096, "tensor " + t.name + ": not blk.<0 .. 4095>.<name>");
            b.insert(i);
        }
    int n = b.empty() ? 0 : *b.rbegin() + 1;
    need((int) b.size() == n, "block indices are not contiguous");
    return n;
}

// A per-block integer array, read strictly: the file's own type decides whether it is an array (a one-element array
// stays an array), the length must equal the block count the caller expects, and every entry is range-checked before
// it narrows to int. A scalar is broadcast to the block count, which is what the shipped arches store.
static std::vector<int> block_ints(const GGUFFile & f, const char * key, size_t want, const char * what,
                                   int64_t lo, int64_t hi) {
    if (!f.has(key)) throw std::runtime_error(std::string("config: missing ") + what);
    std::vector<int64_t> raw;
    if (f.is_array(key)) {
        raw = f.get_int_arr(key, want);                       // throws when the array length is not want
        if (raw.size() != want)
            throw std::runtime_error(std::string("config: ") + what + " has " + std::to_string(raw.size()) +
                                     " entries, the model has " + std::to_string(want) + " blocks");
    } else {
        raw.assign(want, f.get_int(key));
    }
    std::vector<int> out;
    out.reserve(want);
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] < lo || raw[i] > hi)
            throw std::runtime_error(std::string("config: ") + what + " entry " + std::to_string(i) + " = " +
                                     std::to_string(raw[i]) + " outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
        out.push_back((int) raw[i]);
    }
    return out;
}

static QwenConfig load_qwen(const GGUFFile & f) {
    QwenConfig c;
    c.qwen4 = f.arch() == "qwen4exp" || f.arch() == "clef2";
    c.moe = f.arch() == "qwen35moe" || c.qwen4;
    c.n_layer_all = (int) f.get_int(".block_count");
    c.n_nextn = (int) f.get_int(".nextn_predict_layers", 0);
    c.n_layer = c.n_layer_all - c.n_nextn;
    need2(c.n_layer_all >= 1 && c.n_layer_all <= 4096 && c.n_nextn >= 0 && c.n_layer >= 1, "block_count / nextn_predict_layers");
    c.n_embd = (int) f.get_int(".embedding_length");
    need2(c.n_embd > 0 && c.n_embd % 32 == 0, "embedding_length (a positive multiple of 32)");
    if (c.moe) {   // no feed_forward_length: the experts' and the shared expert's widths
        c.n_expert = (int) f.get_int(".expert_count");
        c.n_expert_used = (int) f.get_int(".expert_used_count");
        c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
        c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length");
        const double ws = f.get_f(".expert_weights_scale", 0.0);
        c.expert_weights_scale = ws != 0.0 ? (float) ws : 1.0f;   // llama.cpp applies it only when != 0 and != 1
        c.n_ff = c.shexp_ff;
        need(c.n_expert >= 1 && c.n_expert <= 256 && c.n_expert_used >= 1 && c.n_expert_used <= 32 && c.n_expert_used <= c.n_expert,
             "expert counts (the router kernel takes <= 256 experts, top <= 32)");
        need(c.expert_ff % 32 == 0 && c.shexp_ff % 32 == 0, "expert ff % 32");
    } else {
        c.n_ff = (int) f.get_int(".feed_forward_length");
    }
    c.n_ctx_train = (int) f.get_int(".context_length");
    {   // head counts: a scalar broadcast over blocks (the shipped arches) or one entry per block. The file's own
        // kind decides, so a one-element array is an array and not a scalar. The scalars carry the widest block,
        // which is what the buffer budgets consume; every arithmetic below uses the per-block values.
        c.n_head_l = block_ints(f, ".attention.head_count", (size_t) c.n_layer_all, "attention.head_count", 1, 4096);
        c.n_head_kv_l = block_ints(f, ".attention.head_count_kv", (size_t) c.n_layer_all, "attention.head_count_kv", 1, 4096);
        c.n_head = *std::max_element(c.n_head_l.begin(), c.n_head_l.end());
        c.n_head_kv = *std::max_element(c.n_head_kv_l.begin(), c.n_head_kv_l.end());
    }
    need2(c.n_head > 0 && c.n_head_kv > 0 && c.n_head % c.n_head_kv == 0, "attention head counts");
    for (int i = 0; i < c.n_layer_all; ++i)   // divisibility per block: a global maximum proves nothing about a layer
        need2(c.n_head_at(i) % c.n_head_kv_at(i) == 0, "per-block head_count % head_count_kv");
    c.head_dim = (int) f.get_int(".attention.key_length", c.n_embd / c.n_head);
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim, "key_length != value_length");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    c.rope_dims = (int) f.get_int(".rope.dimension_count", c.head_dim);
    if (f.has(".rope.dimension_sections")) {
        auto s = f.get_int_arr(".rope.dimension_sections");
        need(s.size() <= 4, "rope sections");
        for (size_t i = 0; i < s.size(); ++i) c.rope_sections[i] = (int) s[i];
    }
    const double sc = f.get_f(".attention.scale", 0.0);
    c.attn_scale = sc != 0.0 ? (float) sc : 1.0f / sqrtf((float) c.head_dim);
    c.ssm_conv = (int) f.get_int(".ssm.conv_kernel");
    c.ssm_inner = (int) f.get_int(".ssm.inner_size");
    c.ssm_state = (int) f.get_int(".ssm.state_size");
    c.ssm_v_heads = (int) f.get_int(".ssm.time_step_rank");
    c.ssm_k_heads = (int) f.get_int(".ssm.group_count");
    need2(c.ssm_v_heads > 0 && c.ssm_k_heads > 0 && c.ssm_state > 0 && c.ssm_conv >= 1, "ssm head counts / state / conv kernel");
    need(c.ssm_inner % c.ssm_v_heads == 0, "ssm inner % v heads");
    if (c.recr_form == RecurrentForm::Gdn)   // only GDN runs ggml_gated_delta_net; Mamba2 and GDP differ by design
        need(c.head_v_dim() == c.ssm_state, "head_v_dim != state size (ggml_gated_delta_net needs S_k == S_v)");
    need(c.ssm_v_heads % c.ssm_k_heads == 0, "v heads % k heads");
    c.role.assign(c.n_layer_all, LayerRole::Attention);
    if (f.has(".attention.recurrent_layers")) {
        auto r = f.get_int_arr(".attention.recurrent_layers", c.n_layer_all);
        for (int i = 0; i < c.n_layer_all; ++i) if (r[i] != 0) c.role[i] = LayerRole::Recurrent;
    } else {
        const int iv = (int) f.get_int(".full_attention_interval", 4);
        for (int i = 0; i < c.n_layer_all; ++i) if (i < c.n_layer && (i + 1) % iv != 0) c.role[i] = LayerRole::Recurrent;
    }
    const TensorInfo & emb = f.at("token_embd.weight");
    need(emb.ne[0] == c.n_embd, "token_embd width");
    c.n_vocab = (int) emb.ne[1];
    if (const TensorInfo * o = f.find("output.weight"))   // the logits are n_vocab wide
        need2(o->ne[0] == c.n_embd && o->ne[1] == c.n_vocab && o->ne[2] == 1, "output.weight shape vs token_embd");
    need(count_blocks(f) == c.n_layer_all || count_blocks(f) == c.n_layer, "block count vs tensors");
    c.has_mtp = c.n_nextn > 0 && f.find("blk." + std::to_string(c.n_layer) + ".nextn.eh_proj.weight") != nullptr;
    auto ffn_check = [&](int il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!c.moe) { need(f.at(p + "ffn_up.weight").ne[1] == c.n_ff, p + "ffn_up shape"); return; }
        const TensorInfo & r = f.at(p + "ffn_gate_inp.weight");
        need(r.ne[0] == c.n_embd && r.ne[1] == c.n_expert, p + "ffn_gate_inp shape");
        // gate / up: separate, or merged into ffn_gate_up_exps (llama.cpp convert --fuse-gate-up-exps); one form a file
        const bool merged = f.find(p + "ffn_gate_up_exps.weight") != nullptr;
        if (il == 0) c.gate_up_merged = merged;
        need(merged == c.gate_up_merged, p + "gate / up experts: merged in some blocks, separate in others");
        if (merged) {
            const TensorInfo & t = f.at(p + "ffn_gate_up_exps.weight");
            need(t.ne[0] == c.n_embd && t.ne[1] == 2 * c.expert_ff && t.ne[2] == c.n_expert, p + "ffn_gate_up_exps shape");
        } else
            for (const char * n : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
                const TensorInfo & t = f.at(p + n);
                need(t.ne[0] == c.n_embd && t.ne[1] == c.expert_ff && t.ne[2] == c.n_expert, p + n + " shape");
            }
        const TensorInfo & d = f.at(p + "ffn_down_exps.weight");
        need(d.ne[0] == c.expert_ff && d.ne[1] == c.n_embd && d.ne[2] == c.n_expert, p + "ffn_down_exps shape");
        need(f.at(p + "ffn_gate_inp_shexp.weight").ne[0] == c.n_embd, p + "ffn_gate_inp_shexp shape");
        for (const char * n : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight"}) {
            const TensorInfo & t = f.at(p + n);
            need(t.ne[0] == c.n_embd && t.ne[1] == c.shexp_ff, p + n + " shape");
        }
        const TensorInfo & ds = f.at(p + "ffn_down_shexp.weight");
        need(ds.ne[0] == c.shexp_ff && ds.ne[1] == c.n_embd, p + "ffn_down_shexp shape");
    };
    // shape checks against the tensor table
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (c.is_recr(il) && c.qwen4) {   // merged qkv | z and beta | alpha (split into row views at load)
            const TensorInfo & qz = f.at(p + "attn_qkv_gate.weight");
            need(qz.ne[0] == c.n_embd && qz.ne[1] == c.conv_dim() + c.ssm_inner, p + "attn_qkv_gate shape");
            need(c.conv_dim() % 64 == 0, "conv_dim % 64 (attn_qkv_gate split at a v4 row group)");
            need(f.at(p + "ssm_beta_alpha.weight").ne[1] == 2 * c.ssm_v_heads, p + "ssm_beta_alpha shape");
            need(f.at(p + "ssm_conv1d.weight").ne[0] == c.ssm_conv, p + "conv kernel");
            need(f.at(p + "ssm_out.weight").ne[0] == c.ssm_inner, p + "ssm_out shape");
        } else if (c.is_recr(il)) {
            const TensorInfo & qkv = f.at(p + "attn_qkv.weight");
            need(qkv.ne[0] == c.n_embd && qkv.ne[1] == c.conv_dim(), p + "attn_qkv shape");
            need(f.at(p + "attn_gate.weight").ne[1] == c.ssm_inner, p + "attn_gate shape");
            need(f.at(p + "ssm_conv1d.weight").ne[0] == c.ssm_conv, p + "conv kernel");
            need(f.at(p + "ssm_out.weight").ne[0] == c.ssm_inner, p + "ssm_out shape");
        } else {
            need(f.at(p + "attn_q.weight").ne[1] == 2 * c.n_head * c.head_dim, p + "attn_q shape (q+gate)");
            need(f.at(p + "attn_k.weight").ne[1] == c.n_head_kv * c.head_dim, p + "attn_k shape");
            need(f.at(p + "attn_output.weight").ne[0] == c.n_head * c.head_dim, p + "attn_output shape");
        }
        ffn_check(il);
    }
    if (c.moe && c.has_mtp) ffn_check(c.n_layer);   // the MTP block has the MoE FFN too
    if (c.qwen4) {
        c.hc = (int) f.get_int(".hyper_connection.count");
        c.hc_rank = (int) f.get_int(".hyper_connection.low_rank");
        need(c.hc >= 1 && c.hc <= 8, "hyper_connection.count (the mixer kernels take <= 8 streams)");
        const TensorInfo & di = f.at("blk.0.hc_attn_down_inject.weight");
        need(di.ne[0] == (int64_t) c.hc * c.n_embd && di.ne[1] == c.hc_rank + c.hc, "hc_attn_down_inject shape");
        need(f.at("output_hc_up.weight").ne[1] == (int64_t) c.hc * c.n_embd, "output_hc_up shape");
        // PLE: the block holding ple_key (ple.layers may be a scalar or an array; the tensors decide)
        for (int il = 0; il < c.n_layer; ++il)
            if (f.find("blk." + std::to_string(il) + ".ple_key.weight")) { need(c.ple_layer < 0, "PLE in more than one block"); c.ple_layer = il; }
        if (c.ple_layer >= 0) {
            c.ple_ngram = (int) f.get_int(".ple.ngram_size");
            c.ple_heads_per = (int) f.get_int(".ple.heads_per_ngram");
            c.ple_conv = (int) f.get_int(".ple.conv_kernel");
            c.ple_dim = (int) f.get_int(".embedding_length_per_layer_input");
            c.ple_eos = (int) f.get_int(".ple.eos_token_id");
            c.ple_img = (int) f.get_int(".ple.image_token_id", c.ple_eos);   // upstream: EOS when the key is absent
            for (int64_t m : f.get_int_arr(".ple.layer_multipliers")) c.ple_mult.push_back((uint64_t) m);
            c.ple_off = f.get_int_arr(".ple.head_offsets");
            c.ple_vocab = f.get_int_arr(".ple.head_vocab_sizes");
            need(c.ple_ngram >= 2 && c.ple_ngram <= 4 && (int) c.ple_mult.size() >= c.ple_ngram, "ple ngram / multipliers");
            need((int) c.ple_off.size() == c.ple_heads() && (int) c.ple_vocab.size() == c.ple_heads(), "ple heads");
            need((int64_t) c.ple_heads() * c.ple_dim == c.n_embd, "ple heads x dim != n_embd (ple_key / ple_value input)");
            need(c.ple_conv >= 1 && c.ple_conv <= 8, "ple conv kernel");
            need2(c.ple_dim > 0 && c.ple_heads() <= 64, "ple heads (the gather takes <= 64 table rows a token)");
            for (int h = 0; h < c.ple_heads(); ++h)
                need2(c.ple_vocab[h] > 0 && c.ple_off[h] >= 0, "ple head " + std::to_string(h) + ": vocab size / offset");
        }
        // QSA indexer (compress_ratios: the pool size of the attention layers, 0 for GDN layers)
        if (f.has(".attention.indexer.head_count")) {
            c.idx_heads = (int) f.get_int(".attention.indexer.head_count");
            c.idx_dim = (int) f.get_int(".attention.indexer.key_length");
            c.idx_topk = (int) f.get_int(".attention.indexer.top_k");
            for (int64_t r : f.get_int_arr(".attention.compress_ratios")) if (r) { need(!c.idx_pool || c.idx_pool == r, "compress ratios differ"); c.idx_pool = (int) r; }
            need(c.idx_pool > 0 && c.idx_topk % c.idx_pool == 0, "indexer pool / top_k");
            need(c.idx_dim == 128 && c.idx_heads <= 8, "indexer kernels built for head dim 128, <= 8 heads");
        }
        need(c.n_head / c.n_head_kv <= 8 && c.head_dim == 256, "qwen4 attention: gqa <= 8, head_dim 256");
    }
    return c;
}

void check_ple_table(const QwenConfig & c, const TensorInfo & t, const std::string & where) {
    if (t.ne[0] != c.ple_dim) throw std::runtime_error("qwen4: n-gram table " + where + ": rows of " + std::to_string(t.ne[0]) +
                                                       ", the model wants " + std::to_string(c.ple_dim));
    if (!load_checks()) return;
    int64_t rows = 0;
    for (int h = 0; h < c.ple_heads(); ++h)   // load_qwen: offsets >= 0, sizes > 0
        rows = std::max<int64_t>(rows, c.ple_off[h] > INT64_MAX - c.ple_vocab[h] ? INT64_MAX : c.ple_off[h] + c.ple_vocab[h]);
    if (t.ne[1] < rows || t.ne[2] != 1 || t.ne[3] != 1)
        throw std::runtime_error("qwen4: n-gram table " + where + " has " + std::to_string(t.ne[1]) + " rows; this model reads up to row " +
                                 std::to_string(rows) + " (a table of another model or build?)");
}

std::vector<int> InklingConfig::eval_block() const {
    std::vector<int> r;
    for (int b = 0; b < loop_start; ++b) r.push_back(b);
    for (int l = 0; l < loop_count; ++l)
        for (int b = loop_start; b < loop_end; ++b) r.push_back(b);
    for (int b = loop_end; b < n_block; ++b) r.push_back(b);
    return r;
}

int MuseConfig::n_swa_layers() const {
    int n = 0;
    for (bool b : is_swa) n += b;
    return n;
}

int MuseConfig::n_full_layers() const {
    return (int) is_swa.size() - n_swa_layers();
}

size_t MuseConfig::kv_bytes_per_token() const {
    return (size_t) 2 * n_layer * kv_dim() * 2;   // K and V, f16, every block: the all-layer equivalent
}

size_t MuseConfig::kv_growing_bytes_per_token() const {
    return (size_t) 2 * n_full_layers() * kv_dim() * 2;   // what actually grows with the prompt
}

size_t MuseConfig::ring_bytes() const {
    return (size_t) 2 * n_swa_layers() * n_swa * kv_dim() * 2;   // one window per windowed block, fixed depth
}

// Nemotron-H metadata also covers files outside the Cascade runtime contract. Without a
// hybrid_override_pattern key, the mixer of a block is decided by what its tensors are, then cross-checked against
// the per-block head arrays, before any zero count is used.
static QwenConfig load_nemotron(const GGUFFile & f) {
    QwenConfig c;
    c.n_layer_all = (int) f.get_int(".block_count");
    c.n_nextn = (int) f.get_int(".nextn_predict_layers", 0);
    need2(c.n_layer_all >= 1 && c.n_layer_all <= 4096 && c.n_nextn == 0, "nemotron_h_moe block_count / nextn_predict_layers");
    c.n_layer = c.n_layer_all;
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_vocab = (int) f.get_int(".vocab_size");
    need2(c.n_embd >= 64 && c.n_embd <= (1 << 16) && c.n_vocab >= 2 && c.n_vocab <= (1 << 21) &&
          c.n_ctx_train >= 8 && c.n_ctx_train <= (1 << 30), "embedding_length / vocab_size / context_length range");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon", 1e-5);
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);

    c.n_head_l = block_ints(f, ".attention.head_count", (size_t) c.n_layer_all, "attention.head_count", 0, 4096);
    c.n_head_kv_l = block_ints(f, ".attention.head_count_kv", (size_t) c.n_layer_all, "attention.head_count_kv", 0, 4096);
    c.head_dim = (int) f.get_int(".attention.key_length");
    need2(c.head_dim >= 8 && c.head_dim <= 4096, "attention.key_length");
    c.n_head = *std::max_element(c.n_head_l.begin(), c.n_head_l.end());
    c.n_head_kv = *std::max_element(c.n_head_kv_l.begin(), c.n_head_kv_l.end());

    // Mamba2 sizes: the files give time_step_rank as the head count (as the Qwen GDN readers do), group_count as the
    // group count, and ssm_size = heads x d_state as a cross-check rather than a second source of truth.
    c.ssm_conv = (int) f.get_int(".ssm.conv_kernel");
    c.ssm_inner = (int) f.get_int(".ssm.inner_size");
    c.ssm_state = (int) f.get_int(".ssm.state_size");
    c.ssm_v_heads = (int) f.get_int(".ssm.time_step_rank");
    c.ssm_k_heads = (int) f.get_int(".ssm.group_count");
    // These files carry no ssm.ssm_size: the head count is ssm.time_step_rank and the head width is inner / heads.
    // What the arithmetic depends on is confirmed against the tensors below, not against another metadata key.
    need2(c.ssm_conv >= 1 && c.ssm_conv <= 64 && c.ssm_state >= 1 && c.ssm_state <= 4096 &&
          c.ssm_inner >= 1 && c.ssm_inner <= (1 << 20) && c.ssm_v_heads >= 1 && c.ssm_v_heads <= (1 << 16) &&
          c.ssm_k_heads >= 1 && c.ssm_k_heads <= 4096, "ssm.* sizes");
    need2(c.ssm_inner % c.ssm_v_heads == 0, "ssm inner % heads");
    need2(c.ssm_v_heads % c.ssm_k_heads == 0, "ssm heads % group_count");

    c.moe = true;
    c.moe_routing_declared = false;   // no gating function or renormalisation key in these files
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length", 0);
    c.n_shexp = (int) f.get_int(".expert_shared_count", 0);
    c.exp_weights_norm = f.get_int(".expert_weights_norm", 0) != 0;   // get_int reads a bool metadata value
    c.exp_weights_scale = (float) f.get_f(".expert_weights_scale", 0.0);
    const int64_t rdims = f.has(".rope.dimension_count") ? f.get_int(".rope.dimension_count") : c.head_dim;
    need2(rdims >= 2 && rdims <= (1 << 20) && rdims <= (int64_t) c.head_dim && rdims % 2 == 0,
          "rope.dimension_count: 2 <= value <= attention.key_length, even, checked before narrowing");
    c.rope_dims = (int) rdims;
    c.attn_scale = 1.0f / std::sqrt(float(c.head_dim));
    need2(c.n_shexp >= 0 && c.n_shexp <= 64, "expert_shared_count");
    std::vector<int> ffl = block_ints(f, ".feed_forward_length", (size_t) c.n_layer_all, "feed_forward_length", 0, (1 << 20));
    c.n_ff = *std::max_element(ffl.begin(), ffl.end());
    need2(c.n_expert >= 1 && c.n_expert <= 65536 && c.n_expert_used >= 0 && c.n_expert_used <= c.n_expert &&
          c.expert_ff >= 1 && c.expert_ff <= (1 << 20) && c.shexp_ff >= 0 && c.shexp_ff <= (1 << 20) &&
          c.n_ff >= 0 && c.n_ff <= (1 << 20), "expert counts and widths");

    // roles from the tensors
    c.recr_form = RecurrentForm::Mamba2;
    c.role.assign(c.n_layer_all, LayerRole::FfnOnly);
    int n_attn = 0, n_recr = 0, n_ffn = 0;
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool ssm = f.find(p + "ssm_in.weight") != nullptr;
        const bool attn = f.find(p + "attn_q.weight") != nullptr;
        const bool routed = f.find(p + "ffn_gate_inp.weight") != nullptr;
        const bool ex_up = f.find(p + "ffn_up_exps.weight") != nullptr;
        const bool ex_down = f.find(p + "ffn_down_exps.weight") != nullptr;
        const bool sh_up = f.find(p + "ffn_up_shexp.weight") != nullptr;
        const bool sh_down = f.find(p + "ffn_down_shexp.weight") != nullptr;
        const bool ffn_family = routed || ex_up || ex_down || sh_up || sh_down ||
                                f.find(p + "ffn_up.weight") != nullptr || f.find(p + "ffn_gate.weight") != nullptr;
        if (ssm || attn)   // in this schema a mixer block carries no FFN tensors at all, and the reverse
            need2(!ffn_family, "a block that carries a mixer family and an FFN family: nemotron_h_moe keeps them in separate blocks");
        need2(!(ssm && attn), "a block with both ssm_in and attn_q (a mixed mixer is not supported)");
        if (ssm) { c.role[i] = LayerRole::Recurrent; ++n_recr; }
        else if (attn) { c.role[i] = LayerRole::Attention; ++n_attn; }
        else {
            need2(routed || ex_up || ex_down, "a block with neither a mixer family nor an FFN family: its role cannot be derived");
            need2(routed && ex_up && ex_down,
                  "an FFN block without the router and both expert projections: the role needs complete evidence");
            if (c.n_shexp > 0)
                need2(sh_up && sh_down,
                      "expert_shared_count promises a shared expert but this block has no shared-expert tensors");
            const TensorInfo * rb = f.find(p + "exp_probs_b.bias");
            need2(rb != nullptr, "an FFN block without its own router bias tensor (blk.N.exp_probs_b.bias)");
            need2(rb->ne[0] == (int64_t) c.n_expert, "router bias width vs expert_count");
            ++c.n_router_bias;
            c.role[i] = LayerRole::FfnOnly; ++n_ffn;
        }
        need2((ffl[i] > 0) == routed, "feed_forward_length vs the MoE tensors");
    }
    // cross-check the derived roles against the head arrays, then validate the shapes that arithmetic depends on
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        if (c.is_attn(i)) {
            need2(c.n_head_at(i) > 0 && c.n_head_kv_at(i) > 0, "an Attention block without head counts");
            need2(c.n_head_at(i) % c.n_head_kv_at(i) == 0, "per-block head_count % head_count_kv");
            const TensorInfo * q = f.find(p + "attn_q.weight"), * k = f.find(p + "attn_k.weight"), * v = f.find(p + "attn_v.weight");
            need2(q && k && v, "an Attention block missing q / k / v");
            need2(q->ne[1] == (int64_t) c.n_head_at(i) * c.head_dim, "attn_q rows vs head_count x key_length");
            need2(k->ne[1] == (int64_t) c.n_head_kv_at(i) * c.head_dim && v->ne[1] == k->ne[1], "attn_k / attn_v rows vs head_count_kv x key_length");
        } else {
            need2(c.n_head_kv_at(i) == 0, "a non-Attention block carrying kv heads");
        }
        if (c.is_recr(i)) {
            const TensorInfo * in = f.find(p + "ssm_in.weight"), * cv = f.find(p + "ssm_conv1d.weight"), * out = f.find(p + "ssm_out.weight");
            need2(in && cv && out, "a Recurrent block missing ssm_in / ssm_conv1d / ssm_out");
            need2(cv->ne[0] == c.ssm_conv && cv->ne[1] == (int64_t) c.conv_dim(), "ssm_conv1d shape vs conv_kernel and the derived conv dim");
            need2(in->ne[1] == (int64_t) c.ssm_inner + c.conv_dim() + c.ssm_v_heads, "ssm_in rows vs inner + BCx + dt rank");
            need2(out->ne[0] == (int64_t) c.ssm_inner, "ssm_out columns vs ssm.inner_size");
        }
    }
    need2(n_attn + n_recr + n_ffn == c.n_layer, "role census");
    if (const TensorInfo * e = f.find("token_embd.weight"))     // the vocabulary the weights can actually address
        need2(e->ne[1] >= c.n_vocab, "token_embd rows vs vocab_size");
    else
        need2(false, "token_embd.weight missing");
    c.kind_label = "nemotron_h_moe";
    return c;
}

static InklingConfig load_inkling(const GGUFFile & f) {
    InklingConfig c;
    c.arch_key = f.arch();
    c.n_block = count_blocks(f);
    const int bc = (int) f.get_int(".block_count");
    if (f.arch() == "inkling2_loop") {
        c.loop_start = (int) f.get_int(".loop.start");
        c.loop_end = (int) f.get_int(".loop.end");
        c.loop_count = (int) f.get_int(".loop.count");
        c.loop_varying = f.get_int(".loop.varying", 0) != 0;
        c.gate_rank = (int) f.get_int(".loop.gate_rank", 0);
        need(bc == c.n_block, "inkling2_loop block_count != stored blocks");
    } else {
        c.loop_start = (int) f.get_int(".loop.core_start");
        c.loop_end = (int) f.get_int(".loop.core_end");
        c.loop_count = (int) f.get_int(".num_loops");
        c.gate_rank = (int) f.get_int(".loop.gate_rank", 0);
    }
    need(0 <= c.loop_start && c.loop_start < c.loop_end && c.loop_end <= c.n_block && c.loop_count >= 1, "loop range");
    need(!c.loop_varying, "loop.varying = true is not supported");
    c.n_eval = c.n_block + (c.loop_count - 1) * (c.loop_end - c.loop_start);
    // inkling2 (old) writes per-evaluation arrays (block_count = n_eval); inkling2_loop per block
    const int n_arr = (f.arch() == "inkling2_loop") ? c.n_block : bc;
    need(n_arr == c.n_block || n_arr == c.n_eval, "per-layer array length");
    const auto eb = c.eval_block();
    auto per_block = [&](const std::string & key) {
        auto a = f.get_int_arr(key, n_arr);
        if (n_arr == c.n_block) return a;
        std::vector<int64_t> r(c.n_block, -1);
        for (int e = 0; e < c.n_eval; ++e) {
            if (r[eb[e]] == -1) r[eb[e]] = a[e];
            need(r[eb[e]] == a[e], key + " differs between loop iterations");
        }
        return r;
    };
    auto nh = per_block(".attention.head_count"), nkv = per_block(".attention.head_count_kv"), swa = per_block(".attention.sliding_window_pattern");
    for (int b = 0; b < c.n_block; ++b) {
        c.n_head.push_back((int) nh[b]);
        c.n_head_kv.push_back((int) nkv[b]);
        c.is_swa.push_back(swa[b] != 0);
    }
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_vocab = (int) f.get_int(".vocab_size");
    c.n_vocab_unpadded = (int) f.get_int(".vocab_size_unpadded");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.head_dim = (int) f.get_int(".attention.key_length");
    c.head_dim_swa = (int) f.get_int(".attention.key_length_swa", c.head_dim);
    need(c.head_dim == c.head_dim_swa, "swa head dim differs (unsupported)");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    c.l_cache = (int) f.get_int(".shortconv.l_cache");
    c.attn_res_block = (int) f.get_int(".attn_res.block_size");
    c.rel_length = (int) f.get_int(".attention.relative_length");
    c.rel_extent = (int) f.get_int(".attention.relative_extent");
    c.log_scale_floor = (int) f.get_int(".attention.log_scale_floor");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.expert_weights_scale = (float) f.get_f(".expert_weights_scale");
    c.situ_beta = (float) f.get_f(".activation.situ_beta");
    c.situ_linear_beta = (float) f.get_f(".activation.situ_linear_beta");
    c.softcap = (float) f.get_f(".final_logit_softcapping");
    c.qk_clip = (float) f.get_f(".attention.qk_clip");
    c.rel_clip = (float) f.get_f(".attention.relative_clip");
    c.log_scale_alpha = (float) f.get_f(".attention.log_scale_alpha");
    c.rope_dims = (int) f.get_int(".rope.dimension_count", 0);
    need(c.rope_dims == 0, "inkling with RoPE is not supported");
    const TensorInfo & emb = f.at("token_embd.weight");
    need(emb.ne[0] == c.n_embd && emb.ne[1] == c.n_vocab, "token_embd shape");
    for (int b = 0; b < c.n_block; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        need(f.at(p + "attn_q.weight").ne[1] == c.n_head[b] * c.head_dim, p + "attn_q shape");
        const TensorInfo & gu = f.at(p + "ffn_gate_up_exps.weight");
        need(gu.ne[0] == c.n_embd && gu.ne[1] == 2 * c.expert_ff && gu.ne[2] == c.n_expert, p + "gate_up_exps shape");
    }
    return c;
}

// The pinned reference (llama.cpp v1.2.0 src/models/muse-glimmer.cpp:64,69-71,134-135,154-155) applies unweighted
// embedding RMSNorm before the first residual and uses a constant epsilon for the two post-mixer norms, while the
// ordinary epsilon comes from the file. Every shape below is checked against the tensor table, not inferred.
static MuseConfig load_muse(const GGUFFile & f) {
    MuseConfig c;
    // Read as int64 and bound BEFORE any narrowing: a value that would fold into a plausible int32 dimension when cast
    // must be rejected as what it is. The same applies to doubles, which are checked for float representability rather
    // than trusted through a cast that can produce infinity.
    auto i64 = [&](const char * key, int64_t def, int64_t lo, int64_t hi) {
        const int64_t v = f.get_int(key, def);
        need(v >= lo && v <= hi, std::string("muse-glimmer ") + key + " out of range: " + std::to_string(v));
        return v;
    };
    auto num = [&](const char * key, int64_t def, int64_t lo, int64_t hi) { return (int) i64(key, def, lo, hi); };
    auto dbl = [&](const char * key, double def) {
        const double v = f.get_f(key, def);
        need(std::isfinite(v) && v >= -6.6e37 && v <= 6.6e37,
             std::string("muse-glimmer ") + key + " is not a finite number representable as float");
        return v;
    };
    // Constrain the value the runtime keeps, not only the number in the file. A double can satisfy its own bound and
    // still convert to a float that means something else: 1e-50 is above zero and is 0.0f (an epsilon of nothing, a
    // softcap that becomes the "no cap" sentinel, a scale that zeroes every logit), and 1 + 1e-10 is above one and is
    // exactly 1.0f, which leaves every rotary frequency identical.
    auto f32 = [&](const char * key, double v) {
        const float cv = (float) v;
        need(std::isfinite(cv), std::string("muse-glimmer ") + key + " is not finite as float");
        need(v == 0.0 || cv != 0.0f, std::string("muse-glimmer ") + key + " underflows to zero as float");
        return cv;
    };
    auto rope32 = [&](const char * key, double v) {
        const float cv = f32(key, v);
        need(cv != 1.0f, std::string("muse-glimmer ") + key + " rounds to exactly 1.0 as float, which leaves no rotation");
        return cv;
    };

    const int64_t nlay = i64(".block_count", 0, 1, 4096);   // the same bound count_blocks applies; it comes before any array expansion
    c.n_layer = count_blocks(f);
    need(c.n_layer > 0, "muse-glimmer: no blocks in the tensor table");
    need(nlay == c.n_layer, "muse-glimmer block_count != stored blocks");
    c.n_embd = num(".embedding_length", 0, 1, 1 << 20);
    c.n_ff = num(".feed_forward_length", 0, 1, 1 << 23);
    c.n_ctx_train = num(".context_length", 0, 8, 1 << 30);
    c.head_dim = num(".attention.key_length", 0, 1, 1 << 15);
    need(c.head_dim == num(".attention.value_length", 0, 1, 1 << 15), "muse-glimmer key_length != value_length");

    const auto nh = block_ints(f, ".attention.head_count", c.n_layer, "attention.head_count", 1, 4096);
    const auto nkv = block_ints(f, ".attention.head_count_kv", c.n_layer, "attention.head_count_kv", 1, 4096);
    for (int b = 1; b < c.n_layer; ++b) {
        need(nh[b] == nh[0], "muse-glimmer attention.head_count differs between blocks");
        need(nkv[b] == nkv[0], "muse-glimmer attention.head_count_kv differs between blocks");
    }
    c.n_head = nh[0];
    c.n_head_kv = nkv[0];
    // Integer relations and ranges, before any narrowing or multiplying.
    need(c.n_head % c.n_head_kv == 0, "muse-glimmer head_count is not a multiple of head_count_kv (grouped-query attention)");
    need(c.head_dim % 2 == 0, "muse-glimmer attention.key_length must be even (RoPE rotates pairs)");
    need(c.n_embd <= (1 << 20) && c.n_ff <= (1 << 23) && c.n_layer <= 4096, "muse-glimmer embd / ff / block count out of range");
    need((int64_t) c.n_head * c.head_dim <= (1 << 26), "muse-glimmer head_count x key_length out of range");
    need(c.kv_dim() <= c.q_dim() && c.q_dim() <= c.n_embd, "muse-glimmer head counts vs embedding length");

    // The bring-up quant publishes no vocab_size key, so the token table decides the vocabulary; when the key is there
    // it has to agree with that table, and both embedding tables have to carry that many rows.
    const int64_t ntok = f.arr_len("tokenizer.ggml.tokens");
    need(ntok > 0, "muse-glimmer: tokenizer.ggml.tokens is absent or not a string array, so the vocabulary cannot be derived");
    need(ntok <= (1 << 26), "muse-glimmer token table too large");
    c.n_vocab = num(".vocab_size", ntok, 1, 1 << 26);
    need(c.n_vocab == ntok, "muse-glimmer vocab_size != tokenizer.ggml.tokens length");
    auto two_d = [&](const std::string & n, uint64_t in_w, uint64_t out_w) {
        const TensorInfo & t = f.at(n);
        need(t.ne[0] == in_w && t.ne[1] == out_w, n + " shape vs the published dimensions");
        need(t.ne[2] == 1 && t.ne[3] == 1, n + " has extra non-singleton dimensions");
    };
    auto one_d = [&](const std::string & n, uint64_t w) {
        const TensorInfo & t = f.at(n);
        need(t.ne[0] == w && t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1, n + " must be one vector of the published width");
    };
    two_d("token_embd.weight", c.n_embd, c.n_vocab);
    const TensorInfo * out = f.find("output.weight");
    need(out != nullptr, "muse-glimmer: no output.weight (this arch publishes an untied output)");
    c.untied_output = true;
    two_d("output.weight", c.n_embd, c.n_vocab);
    one_d("output_norm.weight", c.n_embd);

    // The pattern. The reference reads one flag per block and stops: llama-model.cpp:4325-4332 returns on the array
    // path, and its array reader copies only the values a file supplies, so a short array is never tiled. Only a
    // non-array key takes the scalar interval of llama-hparams.cpp:8-22, and muse-glimmer.cpp:13 calls it with the
    // default dense_first = false (llama-hparams.h:483), where a block is windowed when b % iv < iv - 1. For the
    // default interval of 4 that puts the full blocks at 3, 7, ..., 51, which is the shape the shipped arrays carry.
    c.n_swa = num(".attention.sliding_window", 0, 1, 1 << 30);
    const char * pk = ".attention.sliding_window_pattern";
    if (f.is_array(pk)) {
        const auto pat = f.get_int_arr(pk);
        need(pat.size() == (size_t) c.n_layer, "muse-glimmer attention.sliding_window_pattern must hold one flag per block");
        for (size_t i = 0; i < pat.size(); ++i) c.is_swa.push_back(pat[i] != 0);
    } else {
        const int64_t iv = i64(pk, 4, 0, c.n_layer);
        for (int b = 0; b < c.n_layer; ++b) c.is_swa.push_back(iv == 0 || b % iv < iv - 1);
    }
    need(c.n_swa_layers() > 0 && c.n_full_layers() > 0, "muse-glimmer: the pattern makes every block the same kind");

    const double eps = dbl(".attention.layer_norm_rms_epsilon", 0.0);
    need(eps > 0.0 && eps < 1.0, "muse-glimmer attention.layer_norm_rms_epsilon must be a number in (0, 1)");
    c.eps = f32(".attention.layer_norm_rms_epsilon", eps);
    c.post_eps = 1e-8f;   // fixed by the reference (muse-glimmer.cpp:64,134,154); a key of a file's own is not honoured
    const double ls = dbl(".logit_scale", 0.0);
    need(ls > 0.0, "muse-glimmer logit_scale must be a positive number");
    c.logit_scale = f32(".logit_scale", ls);
    const double sc = dbl(".final_logit_softcapping", 0.0);
    need(sc >= 0.0, "muse-glimmer final_logit_softcapping must be a non-negative number");
    c.softcap = f32(".final_logit_softcapping", sc);   // 0: no cap, and nothing may divide by it
    const double rb = dbl(".rope.freq_base", 1e4);
    need(rb > 1.0, "muse-glimmer rope.freq_base must be a number above 1");
    c.rope_base = rope32(".rope.freq_base", rb);
    const double rbs = dbl(".rope.freq_base_swa", rb);   // llama-arch.cpp LLM_KV_ROPE_FREQ_BASE_SWA
    need(rbs > 1.0, "muse-glimmer rope.freq_base_swa must be a number above 1");
    c.rope_base_swa = rope32(".rope.freq_base_swa", rbs);
    // the reference defaults the rotary width to the head width; bound it there before any cast or narrowing
    const int rot = num(".rope.dimension_count", c.head_dim, 1, c.head_dim);
    need(rot % 2 == 0, "muse-glimmer rope.dimension_count must be an even width no larger than the head width");
    c.rope_dims = rot;
    need(num(".rope.dimension_count_swa", rot, 1, c.head_dim) == rot,
         "muse-glimmer rope.dimension_count_swa differing from rope.dimension_count is not supported");

    for (int b = 0; b < c.n_layer; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        two_d(p + "attn_q.weight", c.n_embd, c.q_dim());
        two_d(p + "attn_k.weight", c.n_embd, c.kv_dim());
        two_d(p + "attn_v.weight", c.n_embd, c.kv_dim());
        two_d(p + "attn_gate.weight", c.n_embd, c.q_dim());
        two_d(p + "attn_output.weight", c.q_dim(), c.n_embd);
        two_d(p + "ffn_up.weight", c.n_embd, c.n_ff);
        two_d(p + "ffn_gate.weight", c.n_embd, c.n_ff);
        two_d(p + "ffn_down.weight", c.n_ff, c.n_embd);
        one_d(p + "attn_q_norm.weight", c.head_dim);
        one_d(p + "attn_k_norm.weight", c.head_dim);
        for (const char * n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            one_d(p + n + ".weight", c.n_embd);
    }
    return c;
}

static FlintConfig load_flint(const GGUFFile & f) {
    FlintConfig c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    c.head_dim = (int) f.get_int(".attention.key_length");
    need(f.get_int(".attention.value_length") == c.head_dim, "flint: key_length != value_length");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    c.n_dense_lead = (int) f.get_int(".leading_dense_block_count");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length");
    c.gating = (int) f.get_int(".expert_gating_func");
    c.weights_norm = f.get_int(".expert_weights_norm", 0) != 0;
    c.weights_scale = (float) f.get_f(".expert_weights_scale", 1.0);
    if (c.weights_scale == 0.0f) c.weights_scale = 1.0f;
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    const auto sw = f.get_int_arr(".attention.sliding_window_pattern", c.n_layer), rp = f.get_int_arr(".attention.rope_pattern", c.n_layer);
    need((int) sw.size() == c.n_layer && (int) rp.size() == c.n_layer, "flint: per-layer pattern length");
    for (int i = 0; i < c.n_layer; ++i) { c.is_swa.push_back(sw[i] != 0); c.has_rope.push_back(rp[i] != 0); }
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "flint: token_embd shape");
    need(c.head_dim == 128, "flint: head_dim 128 only");
    need(c.n_head % c.n_head_kv == 0 && c.n_head / c.n_head_kv == 8, "flint: 8 q heads a kv head only");
    need(c.gating == 2, "flint: sigmoid expert gating only");
    need(c.n_expert <= 256 && c.n_expert_used <= 32, "flint: router sizes");
    need(!f.find("blk." + std::to_string(c.n_dense_lead) + ".exp_probs_b.bias"), "flint: expert bias not supported");
    for (int b = 0; b < c.n_layer; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        need(f.at(p + "attn_q.weight").ne[1] == c.n_head * c.head_dim, p + "attn_q shape");
        need(f.at(p + "attn_k.weight").ne[1] == c.n_head_kv * c.head_dim, p + "attn_k shape");
        if (b >= c.n_dense_lead) need(f.at(p + "ffn_gate_exps.weight").ne[2] == c.n_expert, p + "ffn_gate_exps shape");
    }
    return c;
}

static GlimmerConfig load_glimmer(const GGUFFile & f) {
    GlimmerConfig c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    c.head_dim = (int) f.get_int(".attention.key_length");
    need(c.n_layer > 0 && c.n_embd > 0 && c.n_ff > 0 && c.n_head > 0 && c.n_head_kv > 0, "glimmer: zero shape");
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim, "glimmer: value_length != key_length");
    need(c.head_dim == 128, "glimmer: head_dim " + std::to_string(c.head_dim) + " (the kernels are built for 128)");
    need(c.n_head % c.n_head_kv == 0, "glimmer: head_count % head_count_kv");
    need(c.n_head / c.n_head_kv <= 16, "glimmer: more than 16 q heads a kv head");
    need(c.n_embd % 256 == 0 && c.n_ff % 256 == 0, "glimmer: embd / ff not a multiple of 256");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base");
    c.rope_base_swa = (float) f.get_f(".rope.freq_base_swa", c.rope_base);   // llama.cpp: rope_freq_base_train_swa
    need((int) f.get_int(".rope.dimension_count", c.head_dim) == c.head_dim, "glimmer: partial RoPE is not supported");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    need(c.n_swa > 0, "glimmer: sliding_window");
    c.logit_scale = (float) f.get_f(".logit_scale");
    c.softcap = (float) f.get_f(".final_logit_softcapping", 0.0);
    c.attn_scale = 1.0f / sqrtf((float) c.head_dim);
    // llama.cpp load_swa_pattern(ml, 4): the array when present, else a pattern of 4 (il % 4 < 3 sliding)
    if (f.has(".attention.sliding_window_pattern")) {
        const auto v = f.get_int_arr(".attention.sliding_window_pattern", c.n_layer);
        need((int) v.size() == c.n_layer, "glimmer: sliding_window_pattern length");
        for (int i = 0; i < c.n_layer; ++i) c.is_swa.push_back(v[i] != 0);
    } else
        for (int i = 0; i < c.n_layer; ++i) c.is_swa.push_back(i % 4 < 3);
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "glimmer: token_embd shape");
    if (const TensorInfo * o = f.find("output.weight")) need(o->ne[0] == c.n_embd && o->ne[1] == c.n_vocab, "glimmer: output shape");
    const int64_t hq = (int64_t) c.n_head * c.head_dim, hk = (int64_t) c.n_head_kv * c.head_dim;
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto shp = [&](const char * n, int64_t a, int64_t b) {
            const TensorInfo & t = f.at(p + n);
            need(t.ne[0] == a && t.ne[1] == b, "glimmer: " + p + n + " shape");
        };
        shp("attn_q.weight", c.n_embd, hq); shp("attn_gate.weight", c.n_embd, hq);
        shp("attn_k.weight", c.n_embd, hk); shp("attn_v.weight", c.n_embd, hk);
        shp("attn_output.weight", hq, c.n_embd);
        shp("ffn_gate.weight", c.n_embd, c.n_ff); shp("ffn_up.weight", c.n_embd, c.n_ff); shp("ffn_down.weight", c.n_ff, c.n_embd);
        for (const char * n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"})
            need(f.at(p + n).ne[0] == c.n_embd, "glimmer: " + p + n);
        need(f.at(p + "attn_q_norm.weight").ne[0] == c.head_dim && f.at(p + "attn_k_norm.weight").ne[0] == c.head_dim, "glimmer: " + p + "q / k norm");
    }
    need(f.at("output_norm.weight").ne[0] == c.n_embd, "glimmer: output_norm");
    return c;
}

// Clef-2 is decision-only. Keep normal chat and generation entry points closed to it.
ModelConfig load_clef_config(const GGUFFile & f) {
    if (f.arch() != "clef2") throw std::runtime_error("expected Clef-2 GGUF");
    ModelConfig m;
    m.arch = Arch::QWEN35;
    m.qwen = load_qwen(f);
    if (m.qwen.n_embd != 2048 || f.get_int(".decision.routing_block_count") != 2 ||
        f.get_int(".decision.block_count") != 4 || f.get_int(".decision.head_count") != 16 ||
        float(f.get_f(".attention.layer_norm_epsilon")) != 1.e-5f)
        throw std::runtime_error("unsupported Clef decision architecture");
    return m;
}

ModelConfig load_config(const GGUFFile & f) {
    ModelConfig m;
    if (f.arch() == "qwen35" || f.arch() == "qwen35moe" || f.arch() == "qwen4exp") {   // qwen4exp: QwenConfig::qwen4
        m.arch = Arch::QWEN35;
        m.qwen = load_qwen(f);
    } else if (f.arch() == "inkling2" || f.arch() == "inkling2_loop") {
        m.arch = Arch::INKLING;
        m.ink = load_inkling(f);
    } else if (f.arch() == "nemotron_h_moe") {
        m.arch = Arch::NEMOTRON;
        m.qwen = load_nemotron(f);
    } else if (f.arch() == "nemochonk") {
        m.arch = Arch::NEMOCHONK;
        m.nemo = load_nemochonk_config(f);
    } else if (f.arch() == "flint") {
        m.arch = Arch::FLINT;
        m.flint = load_flint(f);
    } else if (f.arch() == "muse-glimmer") {
        m.arch = Arch::GLIMMER;
        m.glim = load_glimmer(f);
        m.muse = load_muse(f);
    } else {
        throw std::runtime_error("config: unsupported architecture " + f.arch() +
                                 (f.arch() == "qwen3" ? " for chat (an embedding or reranker model? give it to --embed / --rerank)" : ""));
    }
    return m;
}

// A CLI tool that handles only some architectures: an unsupported file is a clean rejection, not a crash.
ModelConfig load_config_or_exit(const GGUFFile & f, const char * who) {
    try {
        return load_config(f);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s: %s\n", who, e.what());
        fflush(stderr);
        exit(1);
    }
}
std::string ModelConfig::summary() const {
    if (arch == Arch::NEMOCHONK) return nemo.summary();
    std::ostringstream o;
    if (qwen.n_layer_all > 0) {
        const auto & c = qwen;
        o << (c.kind_label.empty() ? (c.qwen4 ? "qwen4exp: " : c.moe ? "qwen35moe: " : "qwen35: ") : c.kind_label + ": ") << c.n_layer << " layers (+" << c.n_nextn << " nextn, mtp " << (c.has_mtp ? "present" : "absent") << ")"
          << ", embd " << c.n_embd << ", ff " << c.n_ff << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train << "\n"
          << "  attention: " << c.n_attn_layers() << " layers, " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim
          << (arch == Arch::NEMOTRON ? ", no RoPE applied, GGUF rope " : ", rope ") << c.rope_dims << " dims base " << c.rope_base << " sections [" << c.rope_sections[0] << "," << c.rope_sections[1]
          << "," << c.rope_sections[2] << "," << c.rope_sections[3] << "], scale " << c.attn_scale << "\n"
          << "  " << (c.recr_form == RecurrentForm::Gdn ? "gdn" : c.recr_form == RecurrentForm::Mamba2 ? "mamba2" : "gdp")
          << ": " << c.recr_text() << ", conv " << c.ssm_conv << " x " << c.conv_dim() << "\n"
          << (c.n_ffn_only_layers() ? "  ffn-only: " + std::to_string(c.n_ffn_only_layers()) + " layers (the routed experts are the mixer)\n" : std::string())
          << (c.moe ? (!c.moe_routing_declared
                        ? "  moe: " + std::to_string(c.n_expert) + " experts, top " + std::to_string(c.n_expert_used) +
                          ", expert ff " + std::to_string(c.expert_ff) + ", " + std::to_string(c.n_shexp) +
                          " shared expert(s) ff " + std::to_string(c.shexp_ff) + ", expert weights " +
                          (c.exp_weights_norm ? "normalised" : "not normalised") + ", scale " +
                          std::to_string(c.exp_weights_scale) + ", router bias on " + std::to_string(c.n_router_bias) +
                          " of " + std::to_string(c.n_ffn_only_layers()) + " FFN blocks, " +
                          std::to_string(c.n_expert) + " wide each" +
                          " (the file states no gating function, Cascade uses sigmoid and squared ReLU)\n"
                        : "  moe: " + std::to_string(c.n_expert) + " experts, top " + std::to_string(c.n_expert_used) +
                          " (softmax, renormalised), expert ff " + std::to_string(c.expert_ff) +
                          ", shared expert ff " + std::to_string(c.shexp_ff) + " (sigmoid gate)\n")
                    : std::string())
          << (c.qwen4 ? "  qwen4: " + std::to_string(c.hc) + " hc streams (rank " + std::to_string(c.hc_rank) + "), ple at blk." +
                        std::to_string(c.ple_layer) + " (" + std::to_string(c.ple_heads()) + " heads x " + std::to_string(c.ple_dim) +
                        "), indexer " + std::to_string(c.idx_heads) + " x " + std::to_string(c.idx_dim) + " top " +
                        std::to_string(c.idx_topk) + " pool " + std::to_string(c.idx_pool) + "\n" : std::string())
          << "  state per sequence " << c.gdn_state_bytes() / 1e6 << " MB, f16 KV " << c.kv_bytes_per_token(4, 4) / 1024.0 << " KiB/token"
          << ", eps " << c.eps << "\n  attention blocks:";
        for (int i = 0; i < c.n_layer_all; ++i) if (c.is_attn(i)) o << " " << i;
    } else if (arch == Arch::FLINT) {
        const auto & c = flint;
        o << "flint: " << c.n_layer << " layers (" << c.n_dense_lead << " dense), embd " << c.n_embd << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train
          << "\n  attention: " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim << ", window " << c.n_swa << " (" << c.n_layer - c.n_full()
          << " layers, RoPE base " << c.rope_base << "), " << c.n_full() << " full layers without RoPE, sinks"
          << "\n  moe: " << c.n_expert << " experts, top " << c.n_expert_used << " (sigmoid" << (c.weights_norm ? ", renormalised" : "") << ", scale "
          << c.weights_scale << "), expert ff " << c.expert_ff << ", shared ff " << c.shexp_ff << ", dense ff " << c.n_ff << ", eps " << c.eps;
    } else if (arch == Arch::GLIMMER) {
        const auto & c = glim;
        o << "muse-glimmer: " << c.n_layer << " layers (" << c.n_swa_layers() << " sliding-window " << c.n_swa << " + RoPE base " << c.rope_base_swa
          << ", " << c.n_global() << " global NoPE), embd " << c.n_embd << ", ff " << c.n_ff << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train << "\n"
          << "  attention: " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim << ", gated (sigmoid), q / k rms norm, scale "
          << c.attn_scale << "\n  logits: x " << c.logit_scale << ", softcap " << c.softcap << "; eps " << c.eps << ", post-norm eps " << c.post_eps
          << "; f16 KV " << (double) c.n_global() * 2 * c.n_head_kv * c.head_dim * 2 / 1024.0 << " KiB/token (global layers)\n  global layers:";
        for (int i = 0; i < c.n_layer; ++i) if (!c.is_swa[i]) o << " " << i;
    } else {
        const auto & c = ink;
        o << c.arch_key << ": " << c.n_block << " blocks, " << c.n_eval << " evaluations (blocks " << c.loop_start << "-" << c.loop_end - 1
          << " x" << c.loop_count << ", gate rank " << c.gate_rank << "), embd " << c.n_embd << ", vocab " << c.n_vocab << " ("
          << c.n_vocab_unpadded << " used), ctx " << c.n_ctx_train << "\n"
          << "  moe: " << c.n_expert << " experts, top " << c.n_expert_used << ", expert ff " << c.expert_ff << ", weights scale "
          << c.expert_weights_scale << ", situ beta " << c.situ_beta << " / " << c.situ_linear_beta << "\n"
          << "  attention: heads " << c.n_head[0] << " q / " << c.n_head_kv[0] << " kv x " << c.head_dim << ", swa " << c.n_swa
          << ", rel " << c.rel_length << " x " << c.rel_extent << ", qk clip " << c.qk_clip << ", rel clip " << c.rel_clip
          << ", log scale floor " << c.log_scale_floor << " alpha " << c.log_scale_alpha << "\n"
          << "  shortconv " << c.l_cache << ", attn_res block " << c.attn_res_block << ", softcap " << c.softcap << ", eps " << c.eps
          << "\n  full-attention blocks:";
        for (int b = 0; b < c.n_block; ++b) if (!c.is_swa[b]) o << " " << b;
    }
    return o.str();
}

} // namespace g9
