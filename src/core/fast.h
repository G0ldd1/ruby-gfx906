// G9_FAST: the faster Qwen4 kernels as one setting, chosen for the model and layout at hand. On by default, G9_FAST=0 turns it off.
// It only fills in switches the user left unset, so any single one can still be turned off (G9_R9_VER=0) or on.
// A line belongs in here only with a measurement behind it: same replies, and faster, on that model and layout.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace g9 {
struct FastModel {
    bool qwen4_moe = false, one_card = true, tuned = false;   // tuned: expert paths steered by hand (G9_MOE_LOOP, ...)
    int n_embd = 0, expert_ff = 0, experts_used = 0, n_layer = 0;
    int gate_q4 = 0, gate_q5 = 0, gate_q6 = 0, down_q5 = 0, down_q6 = 0, shared_q8 = 0;   // layers with that type; gate: gate and up alike
};
struct FastSwitch { const char * name, * value; };

// Qwen4-35B-A3B Q4_K_XL and Q5_K_XL, one card. Six-task bench at 150 W with MTP 4, 21 and 22 Dec 2026, replies the same as without:
//   Q5_K_XL 188.9 -> 200.7 tok/s with exactly these four. Q4_K_XL 223.1 -> 242.3 with these four and R5, R6.
// R11 packs the experts, so R3 and R9 only run on layers it leaves alone. The R12 to R23 paths are aberthondeleo's PRs 58, 67, 68, 70, 71 and 72.
// Left out: R5 and R6 (a Q5 rewrite stalled once with both on, cause unknown), G9_Q6_FUSE (changes replies), G9_Q6_STATIC_PAIR (needs an empty tune).
inline std::vector<FastSwitch> fast_switches(const FastModel & m) {
    if (!m.qwen4_moe || !m.one_card || m.tuned || m.n_embd != 2048 || m.expert_ff != 512 || m.experts_used != 8) return {};
    if (m.n_layer != 40 || m.shared_q8 != 40) return {};
    // the layer mix names the file: UD-Q6_K has the same first layer as UD-Q5_K_XL, but 16 / 24 layers of Q5_K / Q6_K
    const bool q4 = m.gate_q4 == 24 && m.gate_q5 == 16 && m.down_q5 == 16 && m.down_q6 == 24;
    const bool q5 = m.gate_q5 == 32 && m.gate_q6 == 8 && m.down_q6 == 40;
    if (!q4 && !q5) return {};
    return {{"G9_R3_MOE", "3"}, {"G9_R8_FUSE", "1"}, {"G9_R9_VER", "1"}, {"G9_R11_PACK", "1"}, {"G9_R12_DOWN", "1"},
            {"G9_R13_ATTN", "1"}, {"G9_R13_GDN", "1"}, {"G9_R17_COMMIT", "1"}, {"G9_R17_KV", "1"}, {"G9_R17_ATTN", "1"},
            {"G9_R19_CAP", "1"}, {"G9_R19_IC", "1"}, {"G9_R19_HEAD", "1"}, {"G9_R20_ATTN", "1"}, {"G9_R20_GDN", "1"},
            {"G9_R22_SEG", "1"}, {"G9_R23_QGRID", "1"}, {"G9_R23_TAIL4", "1"}};
}

inline bool env_set(const char * n) { const char * v = getenv(n); return v && *v; }
inline bool fast_on() { const char * v = getenv("G9_FAST"); return !v || strcmp(v, "0"); }

// Call before the first kernel and before the weights are loaded: the switches are read once. Returns what was turned on.
// A second engine in the same process (--cards) finds them set and prints nothing.
inline std::string fast_apply(const FastModel & m) {
    static std::string done;
    std::string on, kept;
    for (const FastSwitch & s : fast_switches(m)) {
        if (!env_set(s.name)) { setenv(s.name, s.value, 1); on += std::string(" ") + s.name; done += std::string(" ") + s.name + " "; }
        else if (done.find(std::string(" ") + s.name + " ") == std::string::npos) kept += std::string(" ") + s.name + "=" + getenv(s.name);
    }
    if (!on.empty()) fprintf(stderr, "g9: faster Qwen4 kernels on (G9_FAST=0 turns them off):%s%s%s\n", on.c_str(), kept.empty() ? "" : " | set by you:", kept.c_str());
    return on;
}
} // namespace g9
