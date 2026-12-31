#pragma once
#include "config.h"
#include "device.h"
#include "ckpt.h"
#include "fit.h"
#include <functional>
#include <memory>
namespace g9 {
class Cascade {
    struct Engine;
    std::unique_ptr<Engine> engine;
    DevBuf state, kv, work;
    std::vector<int32_t> history;
    int capacity;
    void forward(const int32_t *, int, bool, bool all = false);
    std::vector<int32_t> checked;   // the tokens of the last check
    float *top_host = nullptr;      // pinned: a check's logits
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = 512;
    static constexpr int few = 8;   // tokens a check takes at most
    // Includes padded expert tiles, Q8 activations, the dense projection buffers, the attention's pieces, and a check's copy of the
    // state and its logits.
    static constexpr size_t scratch_bytes = 212ull << 20;
    static constexpr size_t full_bytes = (size_t)4096 * 2688 * 4;   // ssm_out in fp32 (Gemm::run_f32), beside the scratch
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
    // For the server (tools/g9-server-solo.inc). read: at most `chunk` tokens, the last one's logits when asked for. The KV rows are
    // append-only and the rest is state_regions(): with those put back as they were after `seq`, resume(seq) goes on from there.
    void read(const int32_t *tokens, int n, bool logits);
    // Speculation. check: reads n tokens (at most few) with logits for each, a token whose follower is a guess. keep: only the first
    // n of them stay read. The Mamba state cannot go back by itself: check keeps a copy of it, and keep puts it back and reads the
    // kept tokens again when some were dropped. The rows a dropped token wrote in the KV cache are written over by the next pass.
    void check(const int32_t *tokens, int n);
    void keep(int n);
    // the K (1 .. 64) largest logits of rows [0, rows) of the last check, sorted, ties to the lower id; one row's logits
    void topk(int rows, int K, int32_t *ids, float *vals);
    void check_logits_to_host(float *dest, int row);
    void resume(const int32_t *seq, size_t n) { history.assign(seq, seq + n); }
    int n_past() const { return (int)history.size(); }
    std::vector<StateRegion> state_regions() const { return {{state.p, state.n}}; }
    hipStream_t stream() const;
    static FitPlan fit(const GGUFFile &, const ModelConfig &, bool card = true);   // what the constructor allocates, and the card's free memory
    int n_vocab() const { return 131072; }
};
} // namespace g9
