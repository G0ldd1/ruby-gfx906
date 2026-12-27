// What the kernels of a two-card split wrote down when a wait took 30 s. TS_ERR ints a rank, so that the message names the card:
//   [0] an exchange with the other card: its sequence number (-1: a wait between the groups of the recurrent kernel)
//   [1] the row split's feed-forward kernels (k_ffn ..): how many groups gave up, at the grid's barrier or at an exchange
#pragma once
#include <string>
constexpr int TS_ERR = 8;
inline std::string ts_wait_error(const int * e, const int * dev) {   // empty: none
    std::string s;
    for (int r = 0; r < 2; ++r) {
        const int seq = e[r * TS_ERR], n = e[r * TS_ERR + 1];
        const std::string card = "card " + std::to_string(dev[r]);
        if (seq) s += (s.empty() ? "" : "; ") + card + (seq < 0 ? ": a group of the recurrent kernel waited 30 s for the others"
                                                                 : ": exchange " + std::to_string(seq) + " waited 30 s for the other card: the two ranks diverged");
        if (n) s += (s.empty() ? "" : "; ") + card + ": " + std::to_string(n) + " group waits in a feed-forward kernel took 30 s: a group did not start, or the other card was late";
    }
    return s;
}
