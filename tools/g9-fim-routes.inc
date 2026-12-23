// #8 FIM: in main after the shared raw preparation and context checks.
const llama_vocab * fim_vocab = llama_model_get_vocab(tx.model());
const g9fim::Controls fim = g9fim::vocab_controls(fim_vocab);
const auto prepare_fim = [&](const std::string & prefix, const std::string & suffix, const json & options) {
    if (fim.prefix < 0) throw g9fim::Unsupported();
    const int32_t bos = llama_vocab_get_add_bos(fim_vocab) ? llama_vocab_bos(fim_vocab) : -1;
    Prep p;
    p.toks = g9fim::prompt_tokens(fim, bos, prefix, suffix, [&](const std::string & text, bool add, bool parse) {
        return tx.tokenize(text, add, parse);
    });
    p.stream = options.value("stream", false);
    sampler_from(options, p.g);
    p.g.fim = fim;
    p.g.plain_completion = true;
    p.parse = parse_plain;
    return p;
};

svr.Post("/v1/completions", [&](const httplib::Request & rq, httplib::Response & res) {
    json body;
    if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
    Prep p;
    bool include_usage = false;
    try {
        include_usage = g9fim::openai_options(body);
        const auto cache = cache_request(rq, body);
        const auto prompt = g9api::str_of(g9api::need(body, "prompt", "/v1/completions"), "prompt");
        const auto suffix = g9fim::suffix_from(body);
        p = suffix ? prepare_fim(prompt, *suffix, body) : prepare_raw(prompt, body);
        p.g.plain_completion = true;
        cache_bind(cache, p);
    } catch (const g9fim::Unsupported & e) {
        res.status = 400;
        res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}, {"param", "suffix"},
                                        {"code", "unsupported_fim"}}}}.dump(), "application/json");
        return;
    } catch (const std::exception & e) { oai_err(res, 400, e.what()); return; }
    if (too_long(p)) { oai_too_long(res, p, "prompt"); return; }

    const json base = {{"id", rand_id("cmpl-")}, {"object", "text_completion"}, {"created", time(nullptr)}, {"model", alias}};
    auto choice = [](const std::string & text, const json & finish) {
        return json::array({json{{"text", text}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", finish}}});
    };
    auto usage = [scoped = bool(p.g.scope)](const GenOut & o) {
        json u{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
        if (scoped) u["prompt_tokens_details"] = {{"cached_tokens", o.n_reused}};
        return u;
    };
    p.g.gone = std::make_shared<std::atomic<bool>>(false);
    if (!p.stream) {
        Reply r;
        try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { oai_err(res, 500, e.what(), "server_error"); return; }
        if (p.g.gone->load()) return;
        if (r.o.finish == "cancelled") { oai_err(res, 503, "generation cancelled", "server_error"); return; }
        json j = base;
        j["choices"] = choice(r.msg.content, r.o.finish);
        j["usage"] = usage(r.o);
        res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        return;
    }

    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider("text/event-stream", [&eng, p, base, choice, usage, include_usage](size_t, httplib::DataSink & sink) {
        const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
        KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping), ":\n\n",
                     p.g.gone, [&sink]() { return sink.is_writable(); });
        auto send = [&](const json & j) { return ka.write("data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
        auto chunk = [&](const std::string & text, const json & finish) {
            json j = base;
            j["choices"] = choice(text, finish);
            if (include_usage) j["usage"] = nullptr;
            return send(j);
        };
        StreamGuard guard;
        bool ok = false;
        try {
            const GenOut o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
                return d.content_delta.empty() || chunk(d.content_delta, nullptr);
            });
            if (o.finish != "cancelled" && !p.g.gone->load() && chunk("", o.finish)) {
                ok = true;
                if (include_usage) {
                    json last = base;
                    last["choices"] = json::array();
                    last["usage"] = usage(o);
                    ok = send(last);
                }
                if (ok) ok = ka.write("data: [DONE]\n\n");
            }
        } catch (const std::exception & e) {
            send(json{{"error", {{"message", e.what()}, {"type", "server_error"}, {"code", 500}}}});
        }
        ka.stop();
        sink.done();
        return ok;
    });
});
