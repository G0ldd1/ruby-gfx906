#pragma once
// Several slots, prompts read in turns with decode: between two chunks of a prompt a shorter one may go first. Without a bound
// a long prompt waited as long as shorter ones kept coming (Qwen4 Q5_K_XL with 4 slots: 50K tokens in 10 to 18 minutes, 3
// alone). Now they may read as many tokens as the long one has read itself, and READ_AHEAD more; past that only a prompt of
// one chunk goes first. One goes first at a chunk's end, so the long prompt keeps at least about half of the reading.
#include <algorithm>
#include <cstddef>

namespace g9 {

constexpr size_t READ_AHEAD = 8192;

// how short a waiting prompt must be to go before one that has `left` of its `need` tokens to read: under the returned count.
// over: the tokens read ahead of it since it began
inline size_t read_first_under(size_t left, size_t need, size_t over, size_t chunk) {
    const size_t done = need > left ? need - left : 0;
    return over < done + READ_AHEAD ? left : std::min(left, chunk + 1);
}

} // namespace g9
