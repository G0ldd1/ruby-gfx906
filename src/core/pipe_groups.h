// Two groups of chats on a two-card layer split, with MTP drafts (G9_PIPE_MTP). Card "far" runs the first layers, card
// "home" the rest, the output head and the MTP head. While the far card runs one group's check (its pending token and its
// drafts, a few rows a chat), the home card finishes the other group's, keeps what holds and drafts again for it.
// Host code only: the order of the work and the shape of a check. What is kept is up to the caller's verify.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace g9 {

constexpr int PIPE_ROWS = 8;     // rows a group's check at most (Qwen35::BMAX)
constexpr int PIPE_DRAFTS = 2;   // drafts a chat at most
constexpr int PIPE_LANES = 4;    // chats a group at most: each has its pending token and one draft

// drafts a chat in a group of `lanes` chats
inline int pipe_drafts(int lanes) { return std::max(1, std::min(PIPE_DRAFTS, PIPE_ROWS / std::max(1, lanes) - 1)); }

// the active chats in two groups, the first the larger by at most one
inline void pipe_split(const std::vector<int> & act, std::vector<int> out[2]) {
    const size_t h = (act.size() + 1) / 2;
    out[0].assign(act.begin(), act.begin() + h);
    out[1].assign(act.begin() + h, act.end());
}

// a group's rows, the same count (width) for each chat: its pending token, its drafts, then its last draft again where another
// chat has more (those rows are never kept)
struct PipeRows {
    int lanes = 0, width = 0;
    std::vector<int32_t> toks;
    void clear() { lanes = width = 0; toks.clear(); }
    // depth(i), draft(i, k), pending(i) of lane i
    template <class Depth, class Draft, class Pending> void lay(int n, Depth depth, Draft draft, Pending pending) {
        clear();
        for (int i = 0; i < n; ++i) width = std::max(width, depth(i) + 1);
        if (n < 1 || n > PIPE_LANES || width < 2 || n * width > PIPE_ROWS) throw std::invalid_argument("pipe: a group's shape");
        lanes = n;
        for (int i = 0; i < n; ++i) {
            const int d = depth(i);
            if (d < 1) throw std::invalid_argument("pipe: a chat without a draft");
            toks.push_back(pending(i));
            for (int k = 0; k + 1 < width; ++k) toks.push_back(draft(i, std::min(k, d - 1)));
        }
    }
    int first(int lane) const { return lane * width; }
};

// How long one call of pipe_groups goes on: `most` checks a group, fewer when a chat of it has ended or is out of room (over), or when a
// waiting request could take a slot now (wanted). That last one never stops a group's first check, so every call gets the chats on:
// a call that did nothing would be made again at once, for ever (#166)
struct PipeTurns {
    int most, n[2] = {0, 0};
    bool stop = false;
    explicit PipeTurns(int m) : most(std::max(1, m)) {}
    bool next(int g, bool over, bool wanted) {
        stop = stop || over || (wanted && n[g] > 0);
        return !stop && n[g]++ < most;
    }
};

// The order of the calls:
//   draft(g)   the group's drafts, on the home card; false: the group stops here
//   far(g)     its check's first layers, queued on the far card
//   home(g)    the rest, queued on the home card
//   settle(g)  waits for it, keeps what holds, commits on both cards
// Kept by it: the home card's buffers belong to one group from home(g) to the end of its settle(g) and draft(g); the hand-off
// buffer between the cards is read by home(g) before the next far(); far(g) comes after settle(g). A group's far rows wait
// for its settle while the other group's far() runs: they need a place each. On return nothing is in flight.
template <class Draft, class Far, class Home, class Settle>
void pipe_groups(Draft draft, Far far, Home home, Settle settle) {
    bool in[2] = {false, false};
    if ((in[0] = draft(0))) far(0);
    in[1] = draft(1);
    if (in[0]) home(0);
    if (in[1]) far(1);
    for (int g = 0; in[0] || in[1]; g ^= 1) {
        bool more = false;
        if (in[g]) { settle(g); more = draft(g); }
        if (in[g ^ 1]) home(g ^ 1);
        if (more) far(g);
        in[g] = more;
    }
}

} // namespace g9
