#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace g9cache {
using json = nlohmann::ordered_json;

// Only an opaque generation reaches the scheduler. Its identity is local to one
// loaded engine/configuration. No hash, request id or cache key authorizes reuse.
struct Generation { size_t card; bool keyed; };
using Scope = std::shared_ptr<const Generation>;

struct Request {
    std::string session, key;
    bool reset = false;
};

inline Request validate(const json & b, size_t headers, const std::string & session, bool authenticated) {
    auto has = [&](const char * k) { return b.contains(k) && !b.at(k).is_null(); };
    // Without a session these are the plain OpenAI fields: clients such as Codex send a key with every request, and it stays
    // a hint that changes nothing. Only a caller that names its session asks for a scoped cache.
    if (!headers) {
        if (has("prompt_cache_reset")) throw std::invalid_argument("prompt_cache_reset requires X-Ruby-Session");
        return {};
    }
    const bool keyed = has("prompt_cache_key");
    if (has("prompt_cache_reset") && (!keyed || !b.at("prompt_cache_reset").is_boolean()))
        throw std::invalid_argument("prompt_cache_reset requires a boolean and prompt_cache_key");
    if (has("prompt_cache_retention") && (!keyed || b.at("prompt_cache_retention") != "in_memory"))
        throw std::invalid_argument("only in_memory retention with prompt_cache_key is supported");
    if (!authenticated || headers != 1 || session.size() != 64 ||
        session.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("prompt caching requires server API authentication and one 64 lowercase hex X-Ruby-Session");
    if (!keyed) return {session, {}, false};
    const auto & k = b.at("prompt_cache_key");
    if (!k.is_string()) throw std::invalid_argument("prompt_cache_key must be a string");
    const auto & key = k.get_ref<const std::string &>();
    if (key.empty() || key.size() > 128 || std::any_of(key.begin(), key.end(), [](unsigned char c){ return c < 32 || c == 127; }))
        throw std::invalid_argument("prompt_cache_key must be 1-128 bytes without control characters");
    return {session, key, has("prompt_cache_reset") && b.at("prompt_cache_reset") == true};
}

class Registry {
    struct Entry { std::string session, key; Scope scope; };
    std::list<Entry> lru_;
    std::mutex mu_;
    size_t next_ = 0;
    uint64_t invalidations_ = 0, evictions_ = 0;
    static bool same(const std::string & a, const std::string & b) {
        if (a.size() != 64 || b.size() != 64) return false;
        volatile unsigned diff = 0;
        for (size_t i = 0; i < 64; ++i) diff = diff | (a[i] ^ b[i]);
        return !diff;
    }
public:
    static constexpr size_t limit = 128;
    Scope bind(const Request & r) {
        if (r.session.empty()) return {};
        std::lock_guard<std::mutex> lock(mu_);
        for (auto i = lru_.begin(); i != lru_.end(); ++i) {
            if (!same(i->session, r.session) || i->key != r.key) continue;
            // In-flight work retains the old generation and can never republish it.
            if (r.reset) i->scope = std::make_shared<Generation>(Generation{i->scope->card, true});
            if (r.reset) ++invalidations_;
            lru_.splice(lru_.begin(), lru_, i);
            return lru_.front().scope;
        }
        auto s = std::make_shared<Generation>(Generation{next_++, !r.key.empty()});
        lru_.push_front({r.session, r.key, s});
        if (lru_.size() > limit) { lru_.pop_back(); ++evictions_; }
        return s;
    }
    json snapshot() {
        std::lock_guard<std::mutex> lock(mu_);
        return {{"namespace_limit", limit}, {"namespaces", lru_.size()},
                {"invalidations", invalidations_}, {"evictions", evictions_}};
    }
};

// Admission estimate only. The reader still verifies n_past, MTP freshness
// and the actual restore length before publishing any usage.
template<class Slot, class Tokens> size_t reusable(const Slot & s, const Scope & scope, const Tokens & t) {
    if (s.scope != scope || t.empty()) return 0;
    size_t n = 0;
    while (n < s.cur.size() && n < t.size() && s.cur[n] == t[n]) ++n;
    if (n < s.cur.size() || n >= t.size())
        return s.ck->longest({t.begin(), t.begin() + std::min(n, t.size() - 1)});
    return n;
}

// The idle slot for a request: the one it can reuse most of. With nothing to tell slots apart by, an empty slot or one that
// holds a completion goes before one that holds a chat (an editor sends a completion at every pause, and it shares nothing
// with a chat: so completions cost at most one chat its slot), then the one used longest ago. -1: all busy.
template<class Slots, class Tokens, class Busy> int pick(const Slots & slots, const Scope & scope, const Tokens & t, Busy busy, size_t & reuse) {
    int best = -1;
    reuse = 0;
    const auto chat = [&](int i) { return !slots[i].aside && !slots[i].cur.empty(); };
    for (int i = 0; i < (int) slots.size(); ++i) {
        if (busy(slots[i])) continue;
        const size_t n = reusable(slots[i], scope, t);
        if (best < 0 || n > reuse || (n == reuse && (chat(i) != chat(best) ? chat(best) : slots[i].used < slots[best].used))) { best = i; reuse = n; }
    }
    return best;
}

// Called when a request starts to read into the slot. Empty cur enforces m.reset() on the next read.
template<class Slot> void assign(Slot & s, const Scope & scope) {
    if (s.scope == scope) return;
    s.ck->clear();
    s.cur.clear();
    s.pt.clear();
    s.kept = s.mtp_n = 0;
    s.bl_ok = s.in_model = false;
    s.dirty = true;
    s.scope = scope;
}
// The engines without such slots: true when the state is another session's, which shares nothing with this request (the
// caller then starts from a cleared state). The state is this request's from here on.
template<class Store> bool moved(Scope & held, const Scope & scope, Store & ck) {
    if (held == scope) return false;
    ck.clear();
    held = scope;
    return true;
}
} // namespace g9cache
