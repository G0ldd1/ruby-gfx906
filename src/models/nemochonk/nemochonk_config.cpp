#include "nemochonk_config.h"
#include "mv.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace g9 {
namespace {

void require(bool condition, const std::string & what) {
    if (!condition) throw std::runtime_error("NemoChonk: " + what);
}

constexpr size_t align_weight(size_t bytes) {
    return (bytes + 255) & ~size_t(255);
}

bool matrix_type(ggml_type type, bool stacked) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return !stacked;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

} // namespace

int NemoChonkConfig::n_attention() const {
    if (draft_only) return 1;
    return std::count(kv_heads.begin(), kv_heads.begin() + layers, 1);
}

int NemoChonkConfig::max_ff() const {
    return std::max(*std::max_element(dense_ff.begin(), dense_ff.end()),
                    *std::max_element(expert_ff.begin(), expert_ff.end()));
}

int NemoChonkConfig::scratch_width() const {
    return std::max({width, latent, experts, max_ff(), 2 * head_dim + index_dim, heads * head_dim, conv_channels(), index_heads * index_dim});
}

std::string NemoChonkConfig::summary() const {
    std::ostringstream out;
    out << "nemochonk: " << layers << " trunk layers (+" << nextn << " nextn)"
        << (draft_only ? ", draft sidecar" : "") << ", embd " << width << ", vocab " << vocab << ", ctx " << max_ctx << "\n"
        << "  " << n_attention() << " indexed MQA and " << (draft_only ? 0 : layers - n_attention()) << " GDP layers"
        << ", " << streams << " residual streams, " << experts << " experts, top " << active_experts << "\n";
    return out.str();
}

NemoChonkConfig load_nemochonk_config(const GGUFFile & f) {
    require(f.arch() == "nemochonk", "expected general.architecture = nemochonk");
    require(f.n_missing() == 0, "missing GGUF shards");
    auto integer = [&](const char * key, int lo, int hi) {
        const int64_t v = f.get_int(key);
        require(v >= lo && v <= hi, std::string("unsupported ") + key);
        return int(v);
    };
    auto number = [&](const char * key, double fallback, bool optional) {
        const double v = optional ? f.get_f(key, fallback) : f.get_f(key);
        require(std::isfinite(v) && std::abs(v) <= 1e6, std::string("invalid ") + key);
        return float(v);
    };

    NemoChonkConfig c;
    const int all = integer(".block_count", 1, 256);
    c.nextn = f.has(".nextn_predict_layers") ? integer(".nextn_predict_layers", 0, 1) : 0;
    c.layers = all - c.nextn;
    require(c.layers > 0, "empty trunk");
    c.draft_only = c.nextn && !f.find("blk.0.attn_norm.weight");
    c.width = integer(".embedding_length", 32, 8192);
    c.vocab = integer(".vocab_size", 1, 524288);
    require(f.arr_len("tokenizer.ggml.tokens") == c.vocab, "tokenizer vocabulary size mismatch");
    c.max_ctx = integer(".context_length", 1, 1048576);
    c.heads = integer(".attention.head_count", 1, 64);
    c.head_dim = integer(".attention.key_length", 1, 256);
    require(integer(".attention.value_length", 1, 256) == c.head_dim, "unequal key and value widths");
    c.index_heads = integer(".attention.indexer.head_count", 1, 8);
    c.index_dim = integer(".attention.indexer.key_length", 1, 256);
    c.index_top = integer(".attention.indexer.top_k", 1, std::min(c.max_ctx, 4096));
    c.gdp_heads = integer(".ssm.group_count", 1, 64);
    require(integer(".ssm.time_step_rank", 1, 64) == c.gdp_heads, "GDP head count mismatch");
    integer(".ssm.state_size", c.state_width, c.state_width);
    integer(".ssm.conv_kernel", c.conv_width, c.conv_width);
    integer(".ssm.inner_size", c.gdp_heads * c.value_width, c.gdp_heads * c.value_width);
    integer(".hyper_connection.count", c.streams, c.streams);
    c.experts = integer(".expert_count", 1, 1024);
    c.active_experts = integer(".expert_used_count", 1, std::min(c.experts, 32));
    c.latent = integer(".moe_latent_size", 32, 4096);
    integer(".expert_shared_count", 1, 1);
    integer(".expert_gating_func", 2, 2);
    c.norm_experts = integer(".expert_weights_norm", 0, 1) != 0;
    c.rms_eps = number(".attention.layer_norm_rms_epsilon", 0, false);
    c.index_eps = number(".attention.layer_norm_epsilon", 0, false);
    c.expert_scale = number(".expert_weights_scale", 0, false);
    c.decay_min = number(".ssm.decay_min", 0, true);
    require(c.rms_eps > 0 && c.index_eps > 0 && c.expert_scale > 0 && c.decay_min <= 0,
            "invalid norm epsilon, expert scale or decay minimum");
    const std::string bias = f.get_str(".router_bias_space");
    require(bias == "score" || bias == "logit", "unsupported router bias space");
    c.bias_on_logits = bias == "logit";

    auto array = [&](const char * key, int limit) {
        const auto values = f.get_int_arr(key, all);
        require(values.size() == size_t(all), std::string("wrong array length for ") + key);
        std::vector<int> out;
        for (const auto v : values) {
            require(v >= 0 && v <= limit, std::string("unsupported value in ") + key);
            out.push_back(int(v));
        }
        return out;
    };
    c.kv_heads = array(".attention.head_count_kv", 1);
    c.dense_ff = array(".feed_forward_length", 32768);
    c.expert_ff = array(".expert_feed_forward_length", 16384);
    for (int i = 0; i < all; ++i)
        require(c.dense_ff[i] == 0 || c.expert_ff[i] == 0, "dense and expert FFN on the same block");
    if (c.nextn)
        require(c.kv_heads.back() && c.expert_ff.back(), "expected indexed MQA and MoE on the draft block");
    return c;
}

std::vector<NemoChonkWeight> plan_nemochonk_weights(const GGUFFile & f, const NemoChonkConfig & c) {
    std::vector<NemoChonkWeight> result;
    std::unordered_set<std::string> seen;
    size_t offset = 0;
    auto add = [&](const std::string & name, int k, int n = 1, int m = 1, bool matrix = false, bool host = false) {
        const TensorInfo & t = f.at(name);
        require(t.ne[0] == k && t.ne[1] == n && t.ne[2] == m && t.ne[3] == 1, "wrong shape for " + name);
        seen.insert(name);
        if (host) {
            require(t.type == GGML_TYPE_F32 || ggml_get_type_traits(t.type)->to_float, "unsupported host tensor " + name);
            return;
        }
        NemoChonkWeight w;
        w.tensor = &t;
        if (matrix) {
            require(matrix_type(t.type, m > 1), "unsupported matvec type for " + name);
            w.layout = m > 1 ? v4_layout(t.type, k, n, m) : pick_layout(t.type, k, n, m);
            // Keep the uploaded representation within the fit budget even when an IQ
            // row repack expands it. The ordinary row path supports the same type.
            if (w.layout.row && !row_possible(t.type, k, m))
                w.layout = v4_layout(t.type, k, n, m);
            if (w.layout.r4) w.layout = row_layout(t.type, k, n, m);
            w.bytes = w.layout.bytes;
        } else {
            require(t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16, "expected F32/F16 for " + name);
            w.bytes = size_t(k) * n * sizeof(float);
        }
        w.offset = offset;
        offset += align_weight(w.bytes);
        result.push_back(w);
    };

    const int e = c.width, d = c.head_dim, h = c.gdp_heads, l = c.latent;
    add("token_embd.weight", e, c.vocab, 1, false, true);
    add("output.weight", e, c.vocab, 1, true);
    if (!c.draft_only) {
        add("output_norm.weight", e);
        add("hc_head_read.weight", c.streams);
    }
    for (int i = c.draft_only ? c.layers : 0; i < c.layers + c.nextn; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto scalar = [&](const std::string & name, int k, int n = 1) { add(p + name, k, n); };
        auto matrix = [&](const std::string & name, int k, int n, int m = 1) { add(p + name, k, n, m, true); };
        auto hyper = [&](const std::string & part) {
            scalar("hc_" + part + "_read.weight", c.streams);
            scalar("hc_" + part + "_write.weight", c.streams);
            scalar("hc_" + part + "_mix.weight", c.streams, c.streams);
        };

        const bool draft = i >= c.layers;
        scalar("attn_norm.weight", e);
        if (draft) {
            matrix("nextn.eh_proj.weight", 2 * e, e);
            scalar("nextn.enorm.weight", e);
            scalar("nextn.hnorm.weight", e);
            scalar("nextn.shared_head_norm.weight", e);
        } else {
            hyper("attn");
        }
        if (c.kv_heads[i]) {
            matrix("attn_q.weight", e, c.heads * d);
            matrix("attn_k.weight", e, d);
            matrix("attn_v.weight", e, d);
            matrix("attn_output.weight", c.heads * d, e);
            matrix("indexer.attn_k.weight", e, c.index_dim);
            matrix("indexer.attn_q_b.weight", e, c.index_dim * c.index_heads);
            matrix("indexer.proj.weight", e, c.index_heads);
            scalar("indexer.k_norm.weight", c.index_dim);
            scalar("indexer.k_norm.bias", c.index_dim);
            scalar("indexer.q_norm.weight", e);
            scalar("indexer.q_norm.bias", e);
        } else {
            matrix("attn_q.weight", e, h * c.state_width);
            matrix("attn_k.weight", e, h * c.state_width * c.gdp_steps);
            matrix("attn_v.weight", e, h * c.value_width * c.gdp_steps);
            matrix("attn_gate.weight", e, h * c.value_width);
            matrix("attn_output.weight", h * c.value_width, e);
            matrix("ssm_alpha.weight", e, h);
            matrix("ssm_beta.weight", e, h * c.gdp_steps);
            scalar("ssm_a.weight", h);
            scalar("ssm_dt.bias", h);
            scalar("ssm_conv1d.weight", c.conv_width, c.conv_channels());
            scalar("ssm_norm.weight", h * c.value_width);
        }

        if (!c.dense_ff[i] && !c.expert_ff[i]) continue;
        scalar("ffn_norm.weight", e);
        if (!draft) hyper("ffn");
        if (const int ff = c.dense_ff[i]) {
            matrix("ffn_up.weight", e, ff);
            matrix("ffn_down.weight", ff, e);
        } else {
            const int hidden = c.expert_ff[i];
            if (!draft) scalar("hc_moe_read.weight", c.streams);
            if (!draft || f.find(p + "ffn_pre_exp_norm.weight"))
                scalar("ffn_pre_exp_norm.weight", e);
            matrix("ffn_gate_inp.weight", e, c.experts);
            scalar("exp_probs_b.bias", c.experts);
            matrix("ffn_latent_down.weight", e, l);
            matrix("ffn_latent_up.weight", l, e);
            scalar("ffn_routed_norm.weight", l);
            matrix("ffn_up_exps.weight", l, hidden, c.experts);
            matrix("ffn_down_exps.weight", hidden, l, c.experts);
            matrix("ffn_up_shexp.weight", e, hidden);
            matrix("ffn_down_shexp.weight", hidden, e);
        }
    }
    require(seen.size() == f.tensors().size(), "unexpected tensors in GGUF");
    return result;
}

size_t NemoChonkFit::bytes(int ctx) const {
    return weights + state + scratch + cache_per_token * size_t(ctx);
}

int NemoChonkFit::max_ctx(size_t free, int trained_ctx) const {
    const size_t fixed = bytes(0) + reserve;
    if (free <= fixed) return 0;
    return cache_per_token ? int(std::min(size_t(trained_ctx), (free - fixed) / cache_per_token)) : trained_ctx;
}

NemoChonkFit fit_nemochonk(const GGUFFile & f, const NemoChonkConfig & c, bool kv_fold) {
    NemoChonkFit fit;
    const auto weights = plan_nemochonk_weights(f, c);
    fit.weights = weights.back().offset + align_weight(weights.back().bytes);
    const int attention = c.n_attention() + (!c.draft_only ? c.nextn : 0);
    const int gdp = c.draft_only ? 0 : c.layers - c.n_attention();
    const bool use_fold = kv_fold && !c.draft_only && (c.head_dim % 128 == 0);
    if (use_fold) {
        const size_t hkv_fold = size_t(c.head_dim / 128);
        // Per attention layer: KIVI-3 cold archive (~112 B/tok per 128-dim slice, skip_radar=true) + FP16 indexer K.
        // Plus 1 shared linear FP16 scratch layer (2 * head_dim * 2 B/tok) for prefill/gather.
        fit.cache_per_token = size_t(attention) * (hkv_fold * 112 + size_t(c.index_dim) * sizeof(uint16_t))
                            + 2 * size_t(c.head_dim) * sizeof(uint16_t);
    } else {
        fit.cache_per_token = size_t(attention) * (2 * c.head_dim + c.index_dim) * sizeof(uint16_t);
    }
    fit.state = size_t(gdp) * (c.gdp_heads * c.state_width * c.value_width +
                              (c.conv_width - 1) * c.conv_channels()) * sizeof(float);
    const size_t n = c.scratch_width(), active = c.active_experts;
    // Eight work vectors, streams, logits, and two sets of expert activations.
    fit.scratch = sizeof(float) * (8 * n + c.streams * c.width + c.vocab +
                    active * (c.max_ff() + c.latent + 2) + c.index_top)
                + active * 36 * ((n + 31) / 32);
    if (use_fold) {
        // Fixed per-layer ring-hot FP16 buffer (FOLD_HOT_RING_CAP = 1536 rows).
        fit.scratch += size_t(attention) * size_t(1536) * 2 * size_t(c.head_dim) * sizeof(uint16_t);
    }
    // One FP32 score per cache position, shared between indexer and MQA.
    fit.cache_per_token += sizeof(float);
    // Decode attention partitions up to the indexed window into 32-key tiles.
    fit.scratch += sizeof(float) * size_t(c.heads) * ((c.index_top + 31) / 32) * (c.head_dim + 2);
    return fit;
}

} // namespace g9
