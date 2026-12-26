#pragma once
#include "nemochonk_config.h"
#include <memory>

namespace g9 {

// The GGUF must outlive this single-sequence runtime.
class NemoChonk {
public:
    NemoChonk(const GGUFFile & file, int context, const std::string & draft = {});
    int32_t verify(int32_t target);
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
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

void test_nemochonk_gpu_math();

} // namespace g9
