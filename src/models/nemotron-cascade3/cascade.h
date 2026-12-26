#pragma once
#include "config.h"
#include "device.h"
#include <functional>
#include <unordered_map>
namespace g9 {
class Cascade {
    DevBuf weights, state, kv, work;
    struct Matrix {
        float *p;
        int type;
    };
    std::unordered_map<std::string, Matrix> table;
    std::vector<int32_t> history;
    int capacity;
    void forward(const int32_t *, int, bool);
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = 128;
    // One output row, three residual streams, four projection buffers,
    // and room for routing scores, token IDs and the expert tiles.
    static constexpr size_t scratch_bytes = (131072 + chunk * (3 * 2688 + 4 * 16384 + 400)) * sizeof(float);
    static bool matches(const ModelConfig &m) {
        return m.arch == Arch::NEMOTRON && m.qwen.n_layer == 52 && m.qwen.n_embd == 2688 && m.qwen.n_expert == 128;
    }
    static size_t validate(const GGUFFile &, const ModelConfig &, std::vector<const TensorInfo *> &);
    Cascade(const GGUFFile &, int ctx);
    void reset();
    void rewind(size_t pos);
    void decode(int32_t token);
    bool prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled = {});
    void logits_to_host(float *);
    int n_vocab() const { return 131072; }
};
} // namespace g9
