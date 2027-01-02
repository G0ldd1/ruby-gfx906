// Nemotron-Labs-Dory 2.0 4B: a looped hybrid. 52 layers of one mixer each: 23 GDP (linear attention with three delta writes a
// token), 6 full attention, 23 squared-ReLU feed-forward. Layers 14 .. 37 run once per loop, each loop with states of its own.
// Everything the loop conditioning adds depends on the loop alone, so it is worked out once at load.
//
// Several chats: a step takes rows, each with its chat, position, and the recurrent state it reads and writes. A chat has a ring of
// states, one a token of a step, so keeping the first n tokens of a check only moves an index.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include "gguf_file.h"

namespace g9 {

struct Dory2Plan {
    std::string no;         // why this file does not fit the engine, or empty
    int loops = 2;
    size_t weights = 0;     // bytes on the card
    size_t fixed = 0;       // work buffers
    size_t per_chat = 0;    // recurrent states
    size_t per_token = 0;   // attention rows of one chat
};

class Dory2 {
public:
    static constexpr int width = 3072, vocab = 131072, max_ctx = 262144;
    static constexpr int chunk = 1024;    // tokens of a prompt pass
    static constexpr int run_rows = 8;    // tokens of one chat in a step
    static constexpr int max_rows = 8;    // rows of a step

    static constexpr int top_max = 128;   // top()
    static constexpr int guesses = 5;     // words the guesser gives

    // guesser: the file engines/dory2/guesser.py makes, or null
    static Dory2Plan plan(const GGUFFile & f, const GGUFFile * guesser, int loops);
    Dory2(const GGUFFile & f, const GGUFFile * guesser, int loops, int n_ctx, int slots);
    ~Dory2();

    struct Run { int slot; const int32_t * tok; int n; };
    void read(int slot, const int32_t * tok, int n, bool last);   // the next n <= chunk tokens; last: logits of the final one in row 0
    void read_rows(int slot, const float * rows, int n, bool last);   // the same with n >= 16 rows of `width` floats in place of tokens (a picture)
    void step(const Run * runs, int n_runs);                      // the states move on with keep()
    void keep(int slot, int n);
    void logits(int row, float * out);
    void top(int row, int k, int32_t * ids, float * vals);        // the k largest, of equals the lower id first
    // the same, and the sum of exp(logit - the largest) over the whole row
    float top_weight(int row, int k, int32_t * ids, float * vals);
    // what may follow `last`, the chat's next word, and how sure the guesser is of each; returns how many (0 without a guesser)
    int guess(int slot, int32_t last, int32_t * out, float * conf);
    int length(int slot) const;
    void reset(int slot);
    size_t state_bytes() const;
    void save(int slot, void * dst);
    void load(int slot, const void * src, int n);

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

} // namespace g9
