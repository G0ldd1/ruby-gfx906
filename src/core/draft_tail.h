#pragma once
// A cut draft vocabulary (ids 0 .. cut - 1) and the special tokens past it (G9_DRAFT_SPECIAL): the draft lm_head writes the cut's
// logits, then those of the 64-row groups that hold the special tokens. This maps a logit's place to its id and back.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace g9 {

struct DraftTail {
    int cut = 0;         // logits 0 .. cut - 1 are ids 0 .. cut - 1
    int r0 = 0, n = 0;   // logits cut .. cut + n - 1 are ids r0 .. r0 + n - 1; n 0: no tail, place = id
    int32_t id(int32_t i) const { return n > 0 && i >= cut ? i - cut + r0 : i; }
    // where id t's logit is, among nlog logits; -1: not scored
    int index(int32_t t, int nlog) const {
        if (t < 0) return -1;
        if (n <= 0) return t < nlog ? t : -1;
        if (t < cut) return t;
        return t >= r0 && t < r0 + n ? t - r0 + cut : -1;
    }
};

// the 64-row groups with a control or user-defined token (tokenizer.ggml.token_type 3 or 4), ascending
inline std::vector<int> special_groups(const std::vector<int64_t> & type) {
    std::vector<int> g;
    for (size_t i = 0; i < type.size(); ++i)
        if ((type[i] == 3 || type[i] == 4) && (g.empty() || g.back() != (int) (i / 64))) g.push_back((int) (i / 64));
    return g;
}

// the tail of a cut at `cut` of `rows` rows: one run of groups from the first to the last special token past the cut. No tail
// when that run is over 4 groups (a vocabulary with its special tokens far apart): it would no longer be cheap
inline DraftTail draft_tail(const std::vector<int> & groups, int64_t cut, int64_t rows) {
    DraftTail t;
    t.cut = (int) cut;
    int a = -1, b = -1;
    for (int g : groups) if ((int64_t) g * 64 >= cut && (int64_t) g * 64 < rows) { if (a < 0) a = g; b = g; }
    if (a < 0 || b - a >= 4) return t;
    t.r0 = a * 64;
    t.n = (int) (std::min<int64_t>((int64_t) (b + 1) * 64, rows) - t.r0);
    return t;
}

} // namespace g9
