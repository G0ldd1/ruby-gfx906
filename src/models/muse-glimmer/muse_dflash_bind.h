// The sidecar binding of a DFlash-2 drafter to a Muse Glimmer target (BL-118.3): what one drafter file must
// declare to bind at all, and what the sidecar charges to VRAM for it. CPU only: metadata and the tensor table,
// never tensor data, never a device. The check is publisher-independent: Meta's control drafter and ISTA's GSQ
// drafter bind on identical geometry, each paired with its own target, and any other file family fails.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace g9 {

class GGUFFile;

// The one binding BL-118.3 publishes for Muse Glimmer 1.5 30B. A drafter that declares anything else is not
// this drafter and the sidecar will not size or stage it.
namespace muse_dflash {
inline constexpr int NL = 5, NH = 32, NKV = 8, HD = 128, T = 16, WIN = 2048, RK = 256, TOP_K = 16;
inline constexpr int CONV_K = 2, CONV_G = 16;
inline constexpr int TAPS[NL] = {2, 14, 26, 38, 50};   // target layer taps, 1-based
// one slot's staged row rings: f16 [layer][kv head][K or V][WIN][HD]
inline constexpr int64_t ROW_RING_BYTES = (int64_t) NL * NKV * 2 * WIN * HD * 2;
}

struct MuseDflashBinding {
    struct Tensor {                  // one required tensor as the file actually carries it
        std::string name, type, dims;
        int64_t bytes = 0;           // the same row_bytes x rows the weight charge adds for it
    };
    std::string arch_drafter, arch_target;
    int64_t block_count = 0, head_count = 0, head_count_kv = 0, key_length = 0, value_length = 0;
    int64_t block_size = 0, conv_kernel = 0, conv_group = 0, selector_rank = 0, selector_top_k = 0;
    int64_t causal = -1;             // the declared dflash.attention.causal: a Muse drafter must declare it false
    std::vector<int64_t> target_layers;
    int64_t emb_drafter = 0, emb_target = 0;
    int64_t ffn_drafter = 0;
    int64_t target_block_count = 0;
    int64_t vocab_target = -1, vocab_drafter = -1, vocab_target_key = -1;   // -1: the file does not state it
    bool    lm_head_tied = false;    // the target has no output.weight and scores through its embedding
    std::string publisher;           // general.base_model.0.name / organization as the drafter names them
    std::vector<Tensor> required_tensors;
    int     extras = 0;              // tensors the file holds that the binding does not use
    std::string extras_sample;
    int64_t weight_bytes = 0, row_ring_bytes = 0, total_bytes = 0;   // the budget: this drafter, and nothing else
    std::vector<std::string> errors;
    bool ok() const { return errors.empty(); }
    std::string summary() const;     // one stable key=value line per figure
};

// Every refusal lands in errors with the value that caused it; the report describes the pair either way.
// Both files must already be open (GGUFFile::open validates the file itself: this is the pairing check).
MuseDflashBinding muse_dflash_bind(const GGUFFile & drafter, const GGUFFile & target);

} // namespace g9
