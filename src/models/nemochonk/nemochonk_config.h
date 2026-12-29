#pragma once
#include "gguf_file.h"
#include "repack.h"

namespace g9 {

struct NemoChonkConfig {
    static constexpr int streams = 3, state_width = 128, value_width = 64, gdp_steps = 3, conv_width = 4;
    int layers = 0, nextn = 0, width = 0, vocab = 0, max_ctx = 0;
    int heads = 0, head_dim = 0, index_heads = 0, index_dim = 0, index_top = 0;
    int gdp_heads = 0, experts = 0, active_experts = 0, latent = 0;
    float rms_eps = 0, index_eps = 0, expert_scale = 0, decay_min = 0;
    bool norm_experts = false, bias_on_logits = false, draft_only = false;
    std::vector<int> kv_heads, dense_ff, expert_ff;

    int conv_channels() const { return gdp_heads * (4 * state_width + 3 * value_width); }
    int n_attention() const;
    int max_ff() const;
    int scratch_width() const;
    std::string summary() const;
};

struct NemoChonkWeight {
    const TensorInfo * tensor = nullptr;
    V4Layout layout;   // layout.type == GGML_TYPE_COUNT for direct F32 element reads
    size_t offset = 0, bytes = 0;
};

struct NemoChonkFit {
    size_t weights = 0, state = 0, scratch = 0, cache_per_token = 0;
    static constexpr size_t reserve = 512ull << 20;
    size_t bytes(int ctx) const;
    int max_ctx(size_t free, int trained_ctx) const;
};

NemoChonkConfig load_nemochonk_config(const GGUFFile & file);
std::vector<NemoChonkWeight> plan_nemochonk_weights(const GGUFFile & file, const NemoChonkConfig & cfg);
NemoChonkFit fit_nemochonk(const GGUFFile & file, const NemoChonkConfig & cfg, bool kv_fold = false);

} // namespace g9
