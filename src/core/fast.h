// G9_FAST=1: one setting for the optional kernels that were measured to pay, for the model and layout at hand. Off by default.
// It only fills in switches the user left unset, so any single one can still be turned off (G9_R9_VER=0) or on.
// A line belongs in here only with a measurement behind it: same replies, and faster, on that model and layout.
#pragma once
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace g9 {
struct FastModel {
    bool qwen4_moe = false, one_card = true, tuned = false;   // tuned: expert paths steered by hand (G9_MOE_LOOP, ...)
    int n_embd = 0, expert_ff = 0, experts_used = 0;
    ggml_type gate = GGML_TYPE_COUNT, down = GGML_TYPE_COUNT, shared = GGML_TYPE_COUNT;   // of the first layer
};
struct FastSwitch { const char * name, * value; };

// Qwen4-35B-A3B Q4_K_XL and Q5_K_XL, one card. Six-task bench at 150 W with MTP 4, 21 and 22 Dec 2026, replies the same as without:
//   Q5_K_XL 188.9 -> 200.7 tok/s with exactly these four. Q4_K_XL 223.1 -> 242.3 with these four and R5, R6.
// Left out: R5 and R6 (a Q5 rewrite stalled once with both on, cause unknown; with MTP they are reported to add almost nothing).
inline std::vector<FastSwitch> fast_switches(const FastModel & m) {
    if (!m.qwen4_moe || !m.one_card || m.tuned || m.n_embd != 2048 || m.expert_ff != 512 || m.experts_used != 8) return {};
    if ((m.gate != GGML_TYPE_Q4_K && m.gate != GGML_TYPE_Q5_K) || (m.down != GGML_TYPE_Q5_K && m.down != GGML_TYPE_Q6_K) || m.shared != GGML_TYPE_Q8_0) return {};
    return {{"G9_R3_MOE", "3"}, {"G9_R8_FUSE", "1"}, {"G9_R9_VER", "1"}, {"G9_R11_PACK", "1"}};
}

inline bool env_set(const char * n) { const char * v = getenv(n); return v && *v; }
inline bool fast_on() { const char * v = getenv("G9_FAST"); return v && !strcmp(v, "1"); }

// Call before the first kernel and before the weights are loaded: the switches are read once. Returns what was turned on.
inline std::string fast_apply(const FastModel & m) {
    std::string on, kept;
    for (const FastSwitch & s : fast_switches(m)) {
        std::string & to = env_set(s.name) ? kept : on; to += std::string(" ") + s.name + "=" + (env_set(s.name) ? getenv(s.name) : s.value);
        if (!env_set(s.name)) setenv(s.name, s.value, 1);
    }
    if (on.empty() && kept.empty()) fprintf(stderr, "G9_FAST=1: nothing measured for this model and layout, no change\n");
    else fprintf(stderr, "G9_FAST=1:%s%s%s\n", on.empty() ? " nothing new" : on.c_str(), kept.empty() ? "" : " | already set by you:", kept.c_str());
    return on;
}
} // namespace g9
