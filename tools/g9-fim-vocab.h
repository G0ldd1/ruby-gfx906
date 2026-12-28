#pragma once

#include "g9-fim.h"
#include "llama.h"

namespace g9fim {

inline Controls vocab_controls(const llama_vocab * v) {
    Controls c{llama_vocab_fim_pre(v), llama_vocab_fim_suf(v), llama_vocab_fim_mid(v), llama_vocab_fim_pad(v)};
    const auto special = [&](int32_t id) {
        return (llama_vocab_get_attr(v, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
    };
    const int size = llama_vocab_n_tokens(v);
    if (!supported(c, size, [&](int32_t id) { return special(id) && !llama_vocab_is_eog(v, id); },
                   [&](int32_t id) { return llama_vocab_get_text(v, id); })) return {};
    if (c.pad < 0 || c.pad >= size || !special(c.pad)) c.pad = -1;
    return c;
}

} // namespace g9fim
