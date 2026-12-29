// Muse Glimmer tensor split (G9_TSPLIT=a,b): shared by glimmer.hip (loading) and fit.cpp (VRAM fit check).
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "config.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

// G9_GL_TS_LM (default 0, opt-in): split output.weight evenly across the two cards of G9_TSPLIT
// (halves lm_head work and frees half of output.weight on card 0)
inline bool glimmer_ts_lm_on() {
    const char * v = getenv("G9_GL_TS_LM");
    return v && *v && atoi(v) != 0;
}

// rank r keeps q heads [r H / 2, (r + 1) H / 2) with their kv heads (H / Hkv q heads a kv head, so the halves line up),
// its heads' columns of attn_output, half of the FFN hidden width (gate / up rows, down columns). Norms mirrored; the lm
// head stays on rank 0 unless G9_GL_TS_LM=1 splits output.weight across both ranks (glimmer_skip).
inline GlimmerConfig glimmer_ts_config(const GlimmerConfig & c0) {
    GlimmerConfig c = c0;
    if (c.n_head_kv % 2 || c.n_head % 2) throw std::runtime_error("tensor split: odd head count (" + std::to_string(c.n_head) + " q / " +
                                                                  std::to_string(c.n_head_kv) + " kv)");
    c.n_head /= 2; c.n_head_kv /= 2;
    if (c.n_ff % 512) throw std::runtime_error("tensor split: half feed-forward width % 256");
    c.n_ff /= 2;
    return c;
}

inline TensorSlice glimmer_ts_slice(const GlimmerConfig & c, const TensorInfo & t) {
    if (t.name == "output.weight" && glimmer_ts_lm_on() && c.n_vocab % 2 == 0) return {1, c.n_vocab};
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const std::string n = t.name.substr(dot + 1);
    const int64_t hq = (int64_t) c.n_head * c.head_dim, hk = (int64_t) c.n_head_kv * c.head_dim;
    if (n == "attn_q.weight" || n == "attn_gate.weight") return {1, hq};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, hk};
    if (n == "attn_output.weight") return {0, hq};
    if (n == "ffn_gate.weight" || n == "ffn_up.weight") return {1, t.ne[1]};
    if (n == "ffn_down.weight") return {0, t.ne[0]};
    return {};
}

// a tensor a Glimmer rank does not upload: the token embedding (host lookup; tied: also the lm head, rank 0 only) and, on
// rank 1, the lm head unless G9_GL_TS_LM=1 splits output.weight. rank -1: one card
inline bool glimmer_skip(const TensorInfo & t, int rank, bool tied) {
    if (t.name == "token_embd.weight") return !tied || rank == 1;
    if (t.name == "output.weight") return rank == 1 && (!glimmer_ts_lm_on() || t.ne[1] % 2 != 0);
    return false;
}

} // namespace g9
