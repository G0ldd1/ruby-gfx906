// One policy for text and mtmd. Only the consumer decides how to add BOS.
// A media boundary ends a BPE run. Template part boundaries normally do not.
#pragma once
#include "chat.h"
#include "common.h"
#include <cstdlib>

namespace g9 {
inline bool whole_prompt() {
    static const bool whole = !getenv("G9_PROMPT_WHOLE") || atoi(getenv("G9_PROMPT_WHOLE")) != 0;
    return whole;
}

// When supplied, plain holds the already computed literal tokens, without BOS.
// The callback consumes them immediately. A null marker denotes a text-only request.
template<class TextFn, class MediaFn>
void prompt_runs(const llama_vocab * vocab, const common_chat_params & p, const std::string * marker,
                 TextFn text, MediaFn media) {
    std::string run;
    auto flush = [&]() {
        if (run.empty()) return;
        text(run, true, nullptr);
        run.clear();
    };
    auto add = [&](const std::string & s, bool input) {
        if (marker && s.empty()) return;
        if (!whole_prompt()) { text(s, !input, nullptr); return; }
        if (!input) { run += s; return; }
        // A literal special token in user input must not be interpreted as template syntax.
        const auto plain = common_tokenize(vocab, s, false, false);
        if (plain == common_tokenize(vocab, s, false, true)) { run += s; return; }
        flush();
        text(s, false, &plain);
    };
    for (const auto & part : p.prompt.parts) {
        size_t pos = 0;
        if (marker && !marker->empty()) {
            for (;;) {
                const size_t m = part.text.find(*marker, pos);
                if (m == std::string::npos) break;
                add(part.text.substr(pos, m - pos), part.is_input);
                flush();
                media();
                pos = m + marker->size();
            }
        }
        if (pos) add(part.text.substr(pos), part.is_input);
        else add(part.text, part.is_input);
    }
    flush();
}
} // namespace g9
