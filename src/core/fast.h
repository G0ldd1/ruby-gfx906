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
inline bool fast_on() {
    const char * v = getenv("G9_FAST");
    return !v || !strcmp(v, "1");
}

inline bool fast_single(int cards) {
    if (cards != 1) return false;
    for (auto key : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT", "G9_TUNE"}) {
        const char * v = getenv(key);
        if (v && *v) return false;
    }
    // G9_MOE_LOOP is tested for presence, including an empty value.
    return !getenv("G9_MOE_LOOP") && !getenv("G9_MOE_FUSE") && !getenv("G9_MOE_MMQ");
}

// two cards, each with some of the layers (G9_SPLIT), and none of the settings above
inline bool fast_layer_split(int cards) {
    const char * v = getenv("G9_SPLIT");
    if (cards != 1 || !v || !*v) return false;
    for (auto key : {"G9_TSPLIT", "G9_RSPLIT", "G9_TUNE"}) {
        const char * w = getenv(key);
        if (w && *w) return false;
    }
    return !getenv("G9_MOE_LOOP") && !getenv("G9_MOE_FUSE") && !getenv("G9_MOE_MMQ");
}

// R19 uses the Q5 trunk output and a 98,304-row view (rounded up to 64).
// Zero can select an adaptive vocabulary. Budget for the largest applicable case.
inline bool fast_cache(bool q5, bool mtp, int vocab) {
    return q5 && mtp && (vocab <= 0 || (vocab > 98304 - 64 && vocab <= 98304));
}

inline bool fast_device(const std::string & arch, size_t available, size_t need, bool draft_cache) {
    if (arch.substr(0, 6) != "gfx906") return false;
    for (size_t i = 6; i < arch.size();) {
        if (arch.compare(i, 9, ":sramecc+") == 0 || arch.compare(i, 9, ":sramecc-") == 0) i += 9;
        else if (arch.compare(i, 7, ":xnack+") == 0 || arch.compare(i, 7, ":xnack-") == 0) i += 7;
        else return false;
    }
    // The optional R19 draft projection in mv_r19.hip is additional to FitPlan (which includes spare).
    const size_t extra = draft_cache ? 1536u * 32 * 4352 : 0;
    return need && available >= need && available - need >= extra;
}

inline bool fast_identity(const std::string & arch, const std::string & name, int experts) {
    return arch == "qwen4exp" && name == "Qwen4-35B-A3B" && experts == 256;
}

// Agnes 3.1 Flash: Qwen4-35B-A3B's layers, fine-tuned, with 16 to 19 run three times (48 in all).
// Opt-in (G9_FAST=1) until the card checks have passed on its files: see fast_agnes_on().
inline bool fast_agnes(const std::string & arch, const std::string & name, int experts) {
    return arch == "qwen4exp" && name == "Agnes-3.1-Flash" && experts == 256;
}
inline bool fast_agnes_on() {
    const char * v = getenv("G9_FAST");
    return v && !strcmp(v, "1");
}

struct FastSwitch { const char * name, * value; };

// Qwen4-35B-A3B Q4_K_XL and Q5_K_XL, one card. Six-task bench at 150 W with MTP 4, 21 and 22 Dec 2026, replies the same as without:
//   Q5_K_XL 188.9 -> 200.7 tok/s with exactly these four. Q4_K_XL 223.1 -> 242.3 with these four and R5, R6.
// R11 packs the experts, so R3 and R9 only run on layers it leaves alone. The R12 to R23 paths are aberthondeleo's PRs 58, 67, 68, 70, 71 and 72.
// The five smaller UD files in fast_layout.h: same replies too; their speed is measured in the release's final comparison.
// G9_MMQ_SWZ=0: the prompt GEMMs' blocks in (row tile, token tile) order. With the token tiles fastest the resident blocks
// write the same 128 columns at one row stride and camp on a few HBM channels: the hc up projection (N 8192, K 256) took
// 1010 us, 401 us without; pp8192 2121 -> 2295 tok/s on Q4_K_XL at 190 W. Block order only, the same bits.
// Left out: R5 and R6 (a Q5 rewrite stalled once with both on, cause unknown), G9_Q6_FUSE (changes replies), G9_Q6_STATIC_PAIR (needs an empty tune).
inline std::vector<FastSwitch> fast_switches() {
    return {{"G9_R3_MOE", "3"}, {"G9_R8_FUSE", "1"}, {"G9_R9_VER", "1"}, {"G9_R11_PACK", "1"}, {"G9_R12_DOWN", "1"},
            {"G9_R13_ATTN", "1"}, {"G9_R13_GDN", "1"}, {"G9_R17_COMMIT", "1"}, {"G9_R17_KV", "1"}, {"G9_R17_ATTN", "1"},
            {"G9_R19_CAP", "1"}, {"G9_R19_IC", "1"}, {"G9_R19_HEAD", "1"}, {"G9_R20_ATTN", "1"}, {"G9_R20_GDN", "1"},
            {"G9_R22_SEG", "1"}, {"G9_R23_QGRID", "1"}, {"G9_R23_TAIL4", "1"},
            // aberthondeleo's PRs 66, 69 and 76, one card, 25 Dec, same text: Q5 without drafts 118.2 -> 135.8 tok/s, Q4 138.4 -> 142.1, Q4 with drafts 196.0 -> 205.8
            {"G9_R27_HC", "1"}, {"G9_R25_ASM", "1"}, {"G9_Q6_EXACT", "1"},
            {"G9_MOE_DEV", "1"},    // prompts: expert rows grouped on the card, 24K tokens in one run each: Q5 1261 -> 1546, Q4 1292 -> 1488 tok/s, same text
            {"G9_MMQ_SWZ", "0"}};
}

// Call before the first kernel and before the weights are loaded: the switches are read once. Returns what was turned on.
// Replicated engines are excluded before any environment change.
inline std::string fast_apply(bool split = false) {   // split: G9_FAST_SPLIT
    // left out there: the commit fuses states that are on two cards, the draft head is a second copy in VRAM; R25, R27 and Q6_EXACT were only checked on one card
    if (!fast_on()) return {};
    static std::string done;
    std::string on, kept;
    for (const FastSwitch & s : fast_switches()) {
        bool skip = false;
        for (auto name : {"G9_R17_COMMIT", "G9_R19_HEAD", "G9_R25_ASM", "G9_R27_HC", "G9_Q6_EXACT"}) skip |= !strcmp(s.name, name);
        if (split && skip) continue;
        if (!getenv(s.name)) { if (setenv(s.name, s.value, 0)) continue; on += std::string(" ") + s.name; done += std::string(" ") + s.name + " "; }
        else if (done.find(std::string(" ") + s.name + " ") == std::string::npos) kept += std::string(" ") + s.name + "=" + getenv(s.name);
    }
    if (!on.empty()) fprintf(stderr, "g9: faster Qwen4 kernels on (G9_FAST=0 turns them off):%s%s%s\n", on.c_str(), kept.empty() ? "" : " | set by you:", kept.c_str());
    return on;
}
} // namespace g9
