// Greedy verify of drafts: how many of in[1 .. nd] equal the model's own picks ids[0 ..]. An end token is never counted as an
// accepted draft: the caller takes it as the next token, so nothing after the end of a reply is committed.
#pragma once
#include <cstdint>
template <class End> inline int greedy_accepted(const int32_t * ids, const int32_t * in, int nd, End end) {
    int a = 0;
    while (a < nd && ids[a] == in[1 + a] && !end(ids[a])) ++a;
    return a;
}
