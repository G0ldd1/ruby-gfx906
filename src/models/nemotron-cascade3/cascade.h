#pragma once
#include "config.h"
#include "device.h"
#include <functional>
#include <memory>
namespace g9 {
class Cascade {
    struct Engine;
    std::unique_ptr<Engine> engine;
    DevBuf state, kv, work;
    std::vector<int32_t> history;
    int capacity;
    void forward(const int32_t *, int, bool);
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = 128;
    // Includes padded expert tiles, Q8 activations and the dense projection buffers.
    static constexpr size_t scratch_bytes = 56ull << 20;
    static bool matches(const ModelConfig &m) {
        return m.arch == Arch::NEMOTRON && m.qwen.n_layer == 52 && m.qwen.n_embd == 2688 && m.qwen.n_expert == 128;
    }
    static size_t validate(const GGUFFile &, const ModelConfig &, std::vector<const TensorInfo *> &);
    Cascade(const GGUFFile &, int ctx);
    ~Cascade();
    void reset();
    void rewind(size_t pos);
    void decode(int32_t token);
    bool prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled = {});
    void logits_to_host(float *);
    int n_vocab() const { return 131072; }
};
} // namespace g9
