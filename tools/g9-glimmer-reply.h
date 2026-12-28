// One Muse Glimmer reply while it is written: which token each logits row gives, under the request's sampler, its grammar
// and its thinking budget. No GPU call and no engine state in here: the engine runs the pass and hands over the rows, so a
// loop with one sequence and a loop that decodes several at once call the same code, one GlReply a reply.
//
// Grammar (glimmer_chat's tool_grammar / json_grammar, from the reply's first token): each token is drawn as
// without one (argmax, the top k or full logits); for one the grammar refuses the row's full logits are read, and the sampler
// picks again among the tokens the grammar allows. The grammar advances only by tokens
// drawn, never by drafts, so nothing is rolled back and the reply is the same with and without drafts.
// Thinking budget: the token that reaches it is the last one drawn from its pass (verify), and the pending token, the
// closing sentence and the next message's header are then read as one prefill (close), the same one whatever the drafts.
//
// Txt: piece(token, special), is_eog(token). Smp: g9::Sampler's sample, sample_topk, topk_needed, accept, set_tool_grammar,
// allowed, sample_allowed. Templates, so tests/test_glimmer_api.cpp runs this code without a model file.
#pragma once
#include "glimmer_chat.h"
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// The logits rows of one reply in the last pass, as K = GlReply::topk() asks for them; row 0 is the pending token's.
struct GlRows {
    const int32_t * ids = nullptr;            // K == 1: the argmax of every row
    const int32_t * ki = nullptr;             // K > 1: every row's K largest, ids and values
    const float * kv = nullptr;
    std::function<const float *(int)> full;   // row i on the host: with K == 0, and with any K for a token the grammar refuses
};

template <class Txt, class Smp>
class GlReply {
public:
    // logprobs: every token from full logits, and no thinking budget
    GlReply(const Txt & tx, Smp & smp, bool logprobs) : tx_(tx), smp_(smp), lp_(logprobs) { set_k(); }

    // the reply's grammar (common_chat_params), before the first draw
    template <class Params>
    void grammar(const Params & p) {
        has_gmr_ = true;
        gmr_ = smp_.set_tool_grammar(tx_, p);
        set_k();
    }
    // Close the reasoning in time (think_budget of max_new and the client's own number, 0: none) with the tokens `wrap`:
    // the sentence and the next message's header. recipient: Rendered::prefilled_recipient
    void budget(int max_new, int client, const std::string & recipient, std::vector<int32_t> wrap) {
        if (lp_ || wrap.empty()) return;
        const int b = g9::glimmer::think_budget(max_new, client);
        if (b <= 0) return;
        wrap_ = std::move(wrap);
        tb_ = g9::glimmer::ThinkBudget(b, recipient);
    }

    // additional stop tokens (e.g. FIM delimiters), before detokenization
    void extra_stop(std::function<bool(int32_t)> fn) { extra_stop_ = std::move(fn); }
    int topk() const { return k_; }                       // what GlRows needs: 1 argmax, 2 .. 64 the top k, 0 full logits
    bool released() const { return has_gmr_ && !gmr_; }   // the grammar was given up (grammar_release) or did not parse
    // a stop token; with a grammar also the vocabulary's other ones, which it allows where the reply may end
    bool ends(int32_t y) const {
        return y == g9::glimmer::tok::kEot || y == g9::glimmer::tok::kEos || (has_gmr_ && tx_.is_eog(y)) || (extra_stop_ && extra_stop_(y));
    }
    // the reply goes on with y, drawn or put there by close(): the sampler, the grammar and the budget know it
    void note(int32_t y) {
        smp_.accept(y);
        if (!gmr_ && wrap_.empty()) return;
        const std::string pc = tx_.piece(y, true);
        if (gmr_) said_ += pc;
        if (!wrap_.empty()) tb_.feed(y, pc);
    }
    // the token row i gives, noted. seen(lg, y): full logits only, before y is noted (logprobs)
    template <class Seen>
    int32_t draw(const GlRows & r, int i, Seen && seen) {
        int32_t y;
        if (k_ == 1) y = r.ids[i];
        else if (k_ > 1) y = smp_.sample_topk(r.ki + (size_t) i * k_, r.kv + (size_t) i * k_, k_);
        else {
            const float * lg = r.full(i);
            y = smp_.sample(lg);
            if (gmr_ && !smp_.allowed(y)) y = again(lg, y);
            seen(lg, y);
        }
        if (gmr_ && k_ > 0 && !smp_.allowed(y)) y = again(r.full(i), y);
        note(y);
        return y;
    }
    int32_t draw(const GlRows & r, int i) { return draw(r, i, [](const float *, int32_t) {}); }
    // Drafts 0 .. a - 1 equal the tokens drawn from the rows before them, row a gives `next`; returns a. A stop token is
    // never one of the drafts kept, greedy or sampled: it is `next`, which ends the reply outside the state, as in a plain
    // decode. So is the token that reaches the budget.
    int verify(const GlRows & r, const int32_t * drafts, int nd, int32_t & next) {
        return g9::glimmer::verify_drafts(drafts, nd, [&](int i) { return draw(r, i); }, [&](int32_t y) { return ends(y) || due(); }, next);
    }

    // The reasoning reached its budget at the pending token: call close() before the next pass.
    bool due() const { return tb_.due(); }
    int think_tokens() const { return tb_.tokens(); }
    // The tokens to read into the state now, `pend` first; left: tokens the reply may still have. Empty: no room to close and
    // answer, the reply goes on as it is. The caller notes and sends all but the first, then draws from the last one's row.
    std::vector<int32_t> close(int32_t pend, int left) {
        tb_.clear();   // at most one closing a reply
        std::vector<int32_t> v;
        if (left <= (int) wrap_.size()) return v;
        v.push_back(pend);
        v.insert(v.end(), wrap_.begin(), wrap_.end());
        return v;
    }

private:
    void set_k() { k_ = lp_ ? 0 : smp_.topk_needed(); }
    // the grammar refuses y: the sampler's pick among the tokens it allows, or y after all with the grammar given up
    int32_t again(const float * lg, int32_t y) {
        if (g9::glimmer::grammar_release(said_, tx_.piece(y, true))) {
            gmr_ = false;
            fprintf(stderr, "g9-server: Muse Glimmer: a parameter value holds the format's own markup: grammar off for this reply\n");
            return y;
        }
        return smp_.sample_allowed(lg, y);
    }
    const Txt & tx_;
    Smp & smp_;
    bool lp_ = false, has_gmr_ = false, gmr_ = false;   // gmr_: the grammar holds
    int k_ = 0;
    std::string said_;              // the reply's text so far (with a grammar only)
    std::vector<int32_t> wrap_;     // empty: no budget
    g9::glimmer::ThinkBudget tb_;   // counts the tokens drawn, so inside a pass it is ahead of what was sent
    std::function<bool(int32_t)> extra_stop_;
};
