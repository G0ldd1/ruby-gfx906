// Where the passes that wrote a state ended, so that a rewind goes back to such a place.
// A prompt is read in passes of up to `chunk` tokens. A row's bits depend on where its pass started: the rows of its own pass
// and the ones before it reach the attention in different forms. A state cut inside a pass and read on from there has its pass
// starts moved against a fresh read of the same prompt, so the numbers differ in the last places (Muse Glimmer: 41 shared
// template tokens after a change of chat, other log-probabilities from the first token on). Read again from the start of the
// pass that holds the cut, the rest falls into the passes a fresh read makes.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace g9 {

class ReadCuts {
public:
    // tokens [size, n) were read in one pass
    void pass(size_t n) {
        if (n <= inner_.size()) { inner_.resize(n); return; }
        inner_.resize(n, 1);
        inner_[n - 1] = 0;
    }
    // the state holds n tokens: tokens past the ones noted were decoded, each a place to go back to
    void sync(size_t n) { inner_.resize(n, 0); }
    void clear() { inner_.clear(); }
    // Where to go back to for a shared prefix of `want` tokens, at most want: the last pass end there. It is `want` itself when
    // that costs more than one pass (a state whose passes are not known) or goes below `lowest`, the shortest prefix the state
    // can go back to: a long prefix is worth more than equal last places.
    size_t back(size_t want, size_t lowest, size_t chunk) const {
        if (want > inner_.size()) return want;
        size_t b = want;
        while (b > 0 && inner_[b - 1]) if (want - --b > chunk) return want;
        return b == 0 || b >= lowest ? b : want;
    }

private:
    std::vector<uint8_t> inner_;   // a token: 1 when its pass went on after it
};

} // namespace g9
