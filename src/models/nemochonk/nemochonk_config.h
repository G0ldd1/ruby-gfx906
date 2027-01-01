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

enum class NemoSlice {
    NONE,
    DIM0,          // K-split: [rank * K/2, (rank+1) * K/2) of each row in every matrix
    DIM1,          // N-split: [rank * N/2, (rank+1) * N/2) of every matrix
    SCALAR_HALF,   // 1D vector [K]: [rank * K/2, (rank+1) * K/2)
    GDP_STEP_DIM1, // [K, 3 * G]: 3 contiguous GDP steps, each split in half along dim 1
    GDP_CONV1D     // [4, h*(4*128 + 3*64)]: 7 contiguous Q/K0..2/V0..2 sections, each split in half
};

struct NemoChonkWeight {
    const TensorInfo * tensor = nullptr;
    V4Layout layout;   // layout.type == GGML_TYPE_COUNT for direct F32 element reads
    size_t offset = 0, bytes = 0;
    NemoSlice slice = NemoSlice::NONE;
    int full_k = 0, full_n = 0;
};

struct NemoChonkFit {
    size_t weights = 0, state = 0, scratch = 0, cache_per_token = 0;
    static constexpr size_t reserve = 512ull << 20;
    size_t bytes(int ctx) const;
    int max_ctx(size_t free, int trained_ctx) const;
};

struct NemoArgmax {
    float value = 0.0f;
    int32_t index = -1;
};

NemoChonkConfig load_nemochonk_config(const GGUFFile & file);
NemoChonkConfig split_nemochonk_config(const NemoChonkConfig & full);
std::vector<NemoChonkWeight> plan_nemochonk_weights(const GGUFFile & file, const NemoChonkConfig & cfg, int n_cards = 1);
void slice_nemochonk_tensor(const NemoChonkWeight & weight, const uint8_t * src, int rank,
                            const NemoChonkConfig & full, std::vector<uint8_t> & out);
NemoChonkFit fit_nemochonk(const GGUFFile & file, const NemoChonkConfig & cfg, int n_cards = 1);
bool parse_nemochonk_rsplit(const char * env, int n_devices, int & dev0, int & dev1);
int32_t merge_nemochonk_argmax(NemoArgmax r0, NemoArgmax r1);

} // namespace g9
