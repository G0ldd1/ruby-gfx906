#pragma once
#include "nemochonk_config.h"
#include <memory>
#include "ckpt.h"
#include "fit.h"
#include "nemochonk_mtp.h"

namespace g9 {

// The GGUF must outlive this single-sequence runtime.
class NemoChonk {
public:
    NemoChonk(const GGUFFile & file, int context, const std::string & draft = {});
    bool has_draft() const;
    NemoMtpResult verify_pair(int32_t committed, NemoMtpStats & stats);
    ~NemoChonk();
    NemoChonk(const NemoChonk &) = delete;
    NemoChonk & operator=(const NemoChonk &) = delete;
    void reset();
    // One prompt checkpoint, valid until reset or a new checkpoint.
    void save_prompt();
    const std::vector<float> & restore_prompt();
    const std::vector<float> & prefill(const std::vector<int32_t> & tokens);
    // Commit n tokens. When all_logits is non-null it holds n contiguous
    // vocabulary rows. That path uses the exact sequential decode arithmetic.
    const std::vector<float> & forward_tokens(const int32_t * ids, size_t n, float * all_logits = nullptr);
    const std::vector<float> & decode(int32_t token);
    // For the server (tools/g9-server-solo.inc). read: a run of prompt tokens, the last one's logits when asked for. The KV rows are
    // append-only and the rest is state_regions(): with those put back as they were after n tokens, resume(n) goes on from there.
    static int chunk();   // tokens a pass: G9_NEMO_UB, 64 to 1,024, less when the card is nearly full (64: the kernels up to 2.2.4)
    const std::vector<float> & read(const int32_t * ids, int n, bool logits);
    void resume(int n);
    int n_past() const;
    std::vector<StateRegion> state_regions() const;
    hipStream_t stream() const;
    // verify_pair in two halves, for a caller that picks the tokens itself: verify reads `committed` and the head's draft in one
    // pass (the draft is returned, the target's own two picks in top); then settle(kept) keeps the draft's row or takes it back.
    // Until the next call pair_logits gives the full logits of row 0 (after committed) and row 1 (after the draft).
    int32_t verify(int32_t committed, NemoMtpStats & stats, int32_t top[2]);
    void settle(bool kept, NemoMtpStats & stats);
    void pair_logits(int row, float * dst);
    // what the constructor allocates (the batched prompt reading's buffers and the MTP head included), and the card's free memory
    static FitPlan fit(const GGUFFile & file, const NemoChonkConfig & cfg, const std::string & draft, bool card = true);
    static FitPlan fit_split(const GGUFFile & file, const NemoChonkConfig & cfg, const std::string & draft, int n_cards, bool card = true);
    // the MTP head to use: `arg` when given ("none": no head), else the one mtp-*.gguf beside the model that fits it, or ""
    static std::string find_draft(const std::string & model, const NemoChonkConfig & cfg, const std::string & arg);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

void test_nemochonk_gpu_math();

} // namespace g9
