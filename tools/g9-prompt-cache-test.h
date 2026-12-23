// Included by the regular g9-api-test CPU suite. No HIP, model or network.
#pragma once
#include "g9-prompt-cache.h"
#include <vector>

static void cache_checks() {
    using namespace g9cache;
    Registry r;
    const std::string a(64, 'a'), b(64, 'b');
    const json body{{"prompt_cache_key", "private-key"}};
    auto req = validate(body, 1, a, true);
    auto first = r.bind(req);
    CHECK(first && first == r.bind(req), "same session/key pins a generation");
    CHECK(!r.bind(validate(json::object(), 0, "", false)), "legacy unscoped");
    CHECK(first != r.bind(validate(json::object(), 1, a, true)), "session-only namespace");
    CHECK(first != r.bind(validate(body, 1, b, true)), "same key across tenants isolated");
    CHECK(first != r.bind({a, "other"}), "same tenant distinct keys isolated");
    CHECK(first != Registry().bind(req), "engine restart invalidates all identities");
    CHECK(throws([&]{ validate(body, 1, a, false); }), "API key required");
    for (bool authenticated : {false, true})
        CHECK(!r.bind(validate({{"prompt_cache_key", json::array()}, {"prompt_cache_retention", "24h"}}, 0, "", authenticated)),
              "without a session the OpenAI cache fields change nothing");
    CHECK(throws([&]{ validate({{"prompt_cache_key", "k"}, {"prompt_cache_reset", true}}, 0, "", true); }), "a reset needs a session");
    CHECK(throws([&]{ validate(body, 2, a, true); }), "duplicate header rejected");
    CHECK(throws([&]{ validate(body, 1, std::string(64, 'Z'), true); }), "session format");
    for (json k : {json(""), json(false), json(std::string(129, 'z')), json("a\nb")})
        CHECK(throws([&]{ validate({{"prompt_cache_key", k}}, 1, a, true); }), "invalid key");
    CHECK(throws([&]{ validate({{"prompt_cache_reset", true}}, 1, a, true); }), "reset needs key");
    auto bad = body;
    bad["prompt_cache_retention"] = "24h";
    CHECK(throws([&]{ validate(bad, 1, a, true); }), "disk retention refused");
    auto fresh = r.bind({a, req.key, true});
    CHECK(fresh != first && r.bind(req) == fresh, "in-flight old generation fenced after reset");
    struct Store {
        size_t cut = 2;
        void clear() { cut = 0; }
        size_t longest(const std::vector<int> & t) const { return cut <= t.size() ? cut : 0; }
    } store;
    struct Fake {
        Scope scope;
        Store * ck;
        std::vector<int> cur{1,2,3}, pt{4};
        size_t kept = 3, mtp_n = 3;
        bool bl_ok = true, in_model = true, dirty = false;
    } s{first, &store};
    const std::vector<int> next{1,2,3,4}, moved{2,1,3}, edit{1,2,5};
    CHECK(reusable(s, first, next) == 3 && reusable(s, first, s.cur) == 2, "extension vs repeat retains final logit row");
    CHECK(reusable(s, first, edit) == 2 && !reusable(s, first, moved), "exact token and position");
    CHECK(!reusable(s, fresh, next) && !reusable(s, {}, next), "cross-generation and anonymous miss");
    g9cache::assign(s, first);
    CHECK(store.cut == 2 && s.cur.size() == 3, "same generation keeps slot");
    g9cache::assign(s, fresh);
    CHECK(s.dirty && s.cur.empty() && !store.cut && !s.mtp_n && !s.kept && s.pt.empty() && !s.bl_ok && !s.in_model,
          "scope change invalidates checkpoint, live and pending MTP state before cancellation");
    {   // which slot a request takes
        struct S { Scope scope; std::vector<int> cur; std::shared_ptr<Store> ck = std::make_shared<Store>(); uint64_t used = 0; bool aside = false, busy = false; };
        std::vector<S> s(3);
        auto took = [&](std::vector<int> t, const Scope & who = {}) { size_t n = 0; return pick(s, who, t, [](const S & x) { return x.busy; }, n); };
        s[0].cur = {1, 2, 3}; s[0].used = 1; s[1].cur = {4, 5}; s[1].used = 2; s[2].cur = {6}; s[2].used = 3;
        CHECK(took({9}) == 0, "slots: nothing to tell them apart: the one used longest ago");
        CHECK(took({4, 5, 7}) == 1, "slots: the one that can be reused");
        CHECK(took({4, 5, 7}, fresh) == 0, "slots: another session's is never reused");
        s[2].aside = true;
        CHECK(took({9}) == 2, "slots: a completion's before a chat's, whoever asks");
        CHECK(took({1, 2, 3, 4}) == 0, "slots: reuse comes first");
        s[1].cur.clear(); s[1].used = 9; s[2].aside = false;
        CHECK(took({9}) == 1, "slots: an empty one before a chat's");
        for (auto & x : s) x.busy = true;
        CHECK(took({9}) == -1, "slots: all busy");
    }
    store.cut = 2;
    Scope owner = fresh;
    CHECK(!g9cache::moved(owner, fresh, store) && store.cut == 2, "one-conversation engine: the same session keeps its state");
    CHECK(g9cache::moved(owner, {}, store) && !store.cut && !owner, "one-conversation engine: another session, or none, starts over");
    for (size_t i = 0; i < Registry::limit; ++i) r.bind({a, std::to_string(i)});
    auto j = r.snapshot();
    CHECK(j.at("namespaces") == Registry::limit && j.at("evictions") > 0 && j.at("invalidations") == 1 &&
          r.bind(req) != fresh, "bounded eviction never revives old slot");
    CHECK(j.dump().find(a) == std::string::npos && j.dump().find(req.key) == std::string::npos, "no secrets in snapshot");
    {
        const json b{{"input", "hi"}, {"prompt_cache_key", "turn"}, {"prompt_cache_reset", true}, {"prompt_cache_retention", "in_memory"}};
        auto o = g9api::responses_to_oai(b);
        CHECK(o.at("prompt_cache_key") == "turn" && o.at("prompt_cache_reset") == true &&
              o.at("prompt_cache_retention") == "in_memory", "cache controls survive Responses conversion");
        CHECK(g9api::resp_object(b, "id", "m").at("prompt_cache_key") == "turn", "cache key in Responses envelope");
        CHECK(!g9api::resp_object(json::object(), "id", "m").contains("prompt_cache_key"), "legacy envelope unchanged");
    }
}
