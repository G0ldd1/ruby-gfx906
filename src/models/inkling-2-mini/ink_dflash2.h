// DFlash2 block drafter for Inkling 2 Mini (a Q8_0 GGUF of incoai/Inkling-2-Mini-DFlash2, arch dflash with a selector): up to 7
// drafts from one pass of 5 small layers over [last token, MASK ..]. Its context is the target's own states: the inputs of layer
// visits 5, 23 and 41 and the final norm, turned into K / V rows of a 2048-row ring. The Qwen4-35B-A3B drafter's code
// (src/models/qwen4-35b-a3b/dflash2.hip) with this model's shapes (2304 wide, 32 heads on 8 K / V heads), not causal: a block's rows
// see each other. No embedding and no LM head of its own (the target's). Drafts only: every token is still verified by the target.
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include "device.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

struct InkDflState {            // a slot's ring: K / V rows of positions [lo, hi), position p at row p % 2048
    DevBuf ring;             // f16 [layer][kv head][K, V][2048][128]
    int lo = 0, hi = 0;
    void clear() { lo = hi = 0; }
};

class InkDFlash2 {
public:
    static constexpr int T = 8, P = T - 1, E = 2304, F = 6912, NL = 5, NH = 32, NKV = 8, HD = 128, WIN = 2048, RK = 256, TOP = 16, GRP = E / 16;
    static constexpr int NTAP = 4, ZMAX = 1, NSPL = 15;
    static constexpr int TW = NTAP * E;                 // floats a tap row
    // share: another instance's weights (a reader on the same card). n_vocab: the target's
    InkDFlash2(const std::string & path, int n_vocab, hipStream_t st, const InkDFlash2 * share = nullptr);
    ~InkDFlash2();
    void set_stream(hipStream_t s) { st_ = s; }
    // VRAM for a drafter of `weights` bytes: those, the ring, the tap rows of a chunk and the pass buffers
    static size_t vram_bytes(size_t weights, int n_ubatch) { return weights + ring_bytes() + (size_t) n_ubatch * TW * 4 + ((size_t) 64 << 20); }
    static size_t ring_bytes() { return (size_t) NL * NKV * 2 * WIN * HD * 2; }
    int tap_index(int il) const { for (int i = 0; i < NTAP; ++i) if (tap_[i] == il) return i; return -1; }
    int mask_token() const { return mask_; }
    // the target's rows x [nt][E] at the input of layer tap k -> rows [nt][NTAP][E] of taps
    void tap(const float * x, int nt, int k, float * taps, const float * w = nullptr);   // the last tap: rms(x) w, w the target's output norm
    const float * gate() const { return gate_h_; }
    // n committed rows of taps at positions pos .. of one sequence / one row each of n (<= 8) sequences
    void feed(InkDflState & s, const float * taps, int n, int pos);
    void feed_rows(InkDflState * const * s, const int * pos, const float * taps, int n);
    // queue the draft pass: rows 0 .. nr - 1 of the block (2 .. 8), row 0 the last token's normed embedding `anchor`, the rest `mask`
    // (device, E floats), at pos = the slot's n_past (its ring must end there). Leaves the normed rows in h() / hq8().
    void body(InkDflState & s, int pos, const float * anchor, const float * mask, int nr);
    const float * h() const { return xn_.as<float>(); }        // [Z * T][E]
    const void * hq8() const { return qa_.p; }                  // the same as q8_1
    // host, after the stream is idle: the walk over the top-TOP candidates of rows 1 .. n (ids / vals [n][TOP]); out [n] tokens,
    // conf [n] the probability the selector gives each among its candidates
    void walk(int32_t last, int n, const int32_t * ids, const float * vals, int32_t * out, float * conf);
private:
    void mvn(const std::string & n, const void * q, int K, float * out, int nt);
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }
    hipStream_t st_;
    int tap_[NTAP] = {}, mask_ = -1, nv_ = 0;
    float eps_ = 1e-6f, base_ = 1e4f, cap_ = 30.0f;
    Weights w_;
    std::shared_ptr<std::vector<uint8_t>> sel_;             // host: selector_predecessor, then selector_successor (q8_0 rows)
    DevBuf x_, xn_, qa_, qb_, dyn_, q_, k_, v_, junk_, part_, o_, g_, u_, fx_, fq_, fk_, fv_;
    std::shared_ptr<DevBuf> cb_;                            // conv bases [layer][attention, FFN][side][tap][E]
    float * gate_h_ = nullptr;         // pinned
    DevBuf gate_;
};

// How many of the drafter's tokens to check, and when to leave it alone. choose: the n with the most expected tokens a ms,
// (1 + q1 + .. + qn) / (draft ms + ms[n]), qi = the chance that drafts 1 .. i all come true by the drafter's own confidence. A reply
// whose drafted steps make fewer tokens a ms than plain ones decodes plainly for a while (48 tokens, twice as many each time).
struct InkPace {
    double draft = 2.7, tok = 0, t = 0;   // ms a draft; tokens and ms of the drafted steps (older ones count less)
    int n = 0, off = 0, wait = 48;
    void begin() { tok = t = 0; n = off = 0; wait = 48; }
    bool on() { if (off > 0) { --off; return false; } return true; }
    int choose(const float * conf, int c, const double * ms) const {
        double e = 1.0, q = 1.0, br = 1.0 / (draft + ms[0]); int best = 0;
        for (int k = 1; k <= c; ++k) { q *= conf[k - 1]; e += q; if (e / (draft + ms[k]) > br) { br = e / (draft + ms[k]); best = k; } }
        return best;
    }
    void drafted(double d) { draft += (d - draft) * 0.1; }
    void step(int got, double ms_, double plain) {   // a drafted step: its tokens, its whole time; plain: a plain step's ms
        tok = tok * 0.95 + got; t = t * 0.95 + ms_;
        if (++n >= 16 && tok * plain < t) { off = wait; wait = std::min(wait * 2, 768); tok = t = 0; n = 0; }
    }
};

} // namespace g9
