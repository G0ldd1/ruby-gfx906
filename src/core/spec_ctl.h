#pragma once
// Speculative decoding controller for greedy / sampled MTP (g9-gen and g9-server): the draft depth and whether to
// take prompt-lookup drafts, chosen per request from what the verify accepted so far. On by default for Qwen4 at
// --mtp >= 2 (--mtp auto there is 2): G9_SPEC_ADAPT=0 turns it off (fixed depth, no lookup); G9_SPEC_ADAPT=1 turns it
// on for other models. It only picks drafts: the verify
// and the accept rule are unchanged, so the output is the same as without it (greedy: plain decode's text; sampled:
// the same distribution, every draft being a fixed token).
//
// Depth: starts at 1; goes to 2 while the running acceptance of the MTP head's first draft is >= G9_SPEC_UP (0.85)
// and back to 1 below G9_SPEC_DOWN (0.75); the gap between the two keeps it from flapping. Measured on Qwen4-35B-A3B
// (scratch/q4brink/spec s1): depth 2 beat depth 1 where draft 0 was accepted 93-100 % (code, tool calls, edits,
// rewrites) and lost where it was accepted 63-67 % (chat).
// Lookup: the tokens that followed the latest earlier occurrence of the last 4..k tokens (G9_NGRAM = k: 3 with the
// controller on, else 0 = off) are
// the drafts (up to nmax) when their first token is the MTP head's draft 0 (agree) and the running acceptance of
// lookup drafts is >= G9_NGRAM_GATE (0.4); below the gate, one eligible cycle in 8 still tries them so it can recover.
// G9_NGRAM_FULL=f (0.7; 0: off): while that acceptance is below f, at most 2 lookup drafts a cycle.
// Qwen4-35B-A3B UD-Q4_K_XL, greedy, B=1, 512 tokens (scratch/q4brink/spec s4), tok/s fixed depth 1 -> this at --mtp 2:
// chat 140.3 -> 140.8, chat with thinking 144.0 -> 143.5, code 165.2 -> 166.7, file edit 170.1 -> 203.4, tool calls
// 171.1 -> 183.6, proofreading 170.3 -> 216.4; every output byte-identical to plain decode.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace g9 {

struct SpecCtl {
    int dmax = 1, ngk = 0, depth = 1, probe = 0;
    bool adapt = false, agree = true;
    float up = 0.85f, down = 0.75f, gate = 0.4f, full = 0.0f, a0 = 0.8f, gng = 0.5f;
    long n_ng = 0, n_ng_dr = 0, n_ng_acc = 0, n_d2 = 0, n_cyc = 0;

    static float envf(const char * n, float d) { const char * v = getenv(n); return v ? (float) atof(v) : d; }
    static int envi(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }

    // dmax: --mtp depth; on: the controller's default for this model (Qwen4: on), G9_SPEC_ADAPT overrides
    void init(int dmax_, bool on) {
        dmax = dmax_; adapt = envi("G9_SPEC_ADAPT", on ? 1 : 0) != 0 && dmax_ >= 2;
        depth = adapt ? 1 : dmax;
        ngk = std::max(0, envi("G9_NGRAM", adapt ? 3 : 0));
        agree = envi("G9_NGRAM_AGREE", 1) != 0;
        up = envf("G9_SPEC_UP", 0.85f); down = envf("G9_SPEC_DOWN", 0.75f); gate = envf("G9_NGRAM_GATE", 0.4f);
        full = envf("G9_NGRAM_FULL", 0.7f);
    }
    // MTP drafts this cycle
    int mtp_depth() const { return depth; }
    // lookup drafts of a history h(0 .. n - 1) (its last token is the pending one) into out, at most nmax; 0: none
    template <class H> int lookup(const H & h, int n, int32_t * out, int nmax) const {
        if (ngk <= 0) return 0;
        for (int k = std::min(4, n - 1); k >= ngk; --k)
            for (int i = n - k - 1; i >= 0; --i) {
                int q = 0;
                while (q < k && h(i + q) == h(n - k + q)) ++q;
                if (q < k) continue;
                int c = 0;
                while (c < nmax && i + k + c < n) { out[c] = h(i + k + c); ++c; }
                if (c > 0) return c;
            }
        return 0;
    }
    // does the MTP head draft token 0 this cycle even when lookup drafts are on offer (agree needs it)
    bool mtp_first() const { return agree; }
    // how many of the ng lookup drafts (nd) to take given the MTP head's draft 0 (md0, -1 when it was not drafted); 0: none.
    // Below G9_NGRAM_FULL (0: off) running lookup acceptance, at most 2 (a weak lookup costs a shorter verify)
    int take(int ng, const int32_t * nd, int32_t md0) {
        if (ng <= 0) return 0;
        if (agree && md0 >= 0 && nd[0] != md0) return 0;
        if (gng < gate && ++probe % 8 != 0) return 0;
        return full > 0 && gng < full ? std::min(ng, 2) : ng;
    }
    // after the verify: MTP draft 0 (md0 >= 0) and whether the target's token was it; lookup drafts taken (ng) and accepted
    void seen(int32_t md0, bool md0_ok, int ng, int acc) {
        ++n_cyc;
        if (depth >= 2) ++n_d2;
        if (md0 >= 0) {
            a0 += ((md0_ok ? 1.0f : 0.0f) - a0) * (1.0f / 16.0f);
            if (adapt) {
                if (depth == 1 && a0 >= up) depth = 2;
                else if (depth >= 2 && a0 < down) depth = 1;
            }
        }
        if (ng > 0) { ++n_ng; n_ng_dr += ng; n_ng_acc += acc; gng += ((float) acc / ng - gng) * (1.0f / 8.0f); }
    }
};

} // namespace g9
