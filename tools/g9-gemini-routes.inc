// Included in main after the shared auth, preparation and context checks.
// No secondary server, outbound client, session store or tool executor.
    svr.Get("/v1beta/models", [&](const httplib::Request & rq, httplib::Response & res) {
        if (rq.has_param("pageToken") && !rq.get_param_value("pageToken").empty()) {
            gemini_error(res, 400, "no further pages");
            return;
        }
        res.set_content(g9gemini::dump(json{{"models",json::array({g9gemini::model(alias,n_ctx)})}}), "application/json");
    });
    svr.Get(R"(/v1beta/models/([^/]{1,256}))", [&](const httplib::Request & rq, httplib::Response & res) {
        if (rq.matches[1].str() != alias) { gemini_error(res, 404, "unknown model"); return; }
        res.set_content(g9gemini::dump(g9gemini::model(alias,n_ctx)), "application/json");
    });
    svr.Post(R"(/v1(?:beta)?/models/([^/]{1,256}):(generateContent|streamGenerateContent|countTokens))",
             [&](const httplib::Request & rq, httplib::Response & res) {
        if (rq.matches[1].str() != alias) { gemini_error(res, 404, "unknown model"); return; }
        const auto method = rq.matches[2].str();
        const bool stream = method == "streamGenerateContent", count = method == "countTokens";
        if (rq.has_param("alt") && rq.get_param_value("alt") != (stream ? "sse" : "json")) {
            gemini_error(res, 400, stream ? "use alt=sse" : "use alt=json");
            return;
        }
        json body;
        if (!parse_body(rq, body).empty()) { gemini_error(res, 400, "invalid JSON"); return; }
        Prep p;
        json chat;
        g9cache::Request cache;
        try {
            if (!count) cache = cache_request(rq, body);
            chat = g9gemini::request(std::move(body), alias, count, stream);
            g9api::ParallelCalls::order_results(chat);
        } catch (const json::exception &) {
            gemini_error(res, 400, "missing field or invalid field type");
            return;
        } catch (const std::exception & e) {
            gemini_error(res, 400, e.what());
            return;
        }
        const g9gemini::CallPolicy policy(chat);
        if (glim && policy.required) {
            gemini_error(res, 400, "this model cannot enforce ANY function calling");
            return;
        }
        // Template diagnostics may contain rendered input or local paths.
        try {
            p = prepare(std::move(chat));
        } catch (const std::exception & e) {
            std::string why = e.what();
            if (why.find("image input needs") == 0)
                gemini_error(res, 400, "inline images require a compatible projector");
            else if (why.find("tool_choice required") == 0)
                gemini_error(res, 400, "the template cannot enforce ANY function calling");
            else
                gemini_error(res, 400, "invalid history, schema or media for this model template");
            return;
        }
        if (count) {
            res.set_content(json{{"totalTokens",p.toks.size()}}.dump(), "application/json");
            return;
        }
        if (too_long(p)) { gemini_error(res, 400, too_long_msg(p)); return; }
        cache_bind(cache, p);
        warn(res, p);
        const std::string id = rand_id("gem_");
        p.g.gone = std::make_shared<std::atomic<bool>>(false);
        if (!stream) {
            try {
                auto r = run_whole(eng, p, &rq);
                auto result = g9gemini::final(alias, id, oai_message(r.msg), false, r.o.finish, r.o.n_prompt, r.o.n_gen, policy);
                res.set_content(g9gemini::dump(result), "application/json");
            } catch (const std::exception &) {
                gemini_error(res, 500, "generation failed or invalid function arguments");
            }
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, alias, id, policy](size_t, httplib::DataSink & sink) {
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); },
                         std::chrono::seconds(ping), ": keepalive\n\n", p.g.gone, [&sink] { return sink.is_writable(); });
            auto send = [&](const json & obj) {
                return ka.write("data: " + g9gemini::dump(obj) + "\n\n");
            };
            StreamGuard guard;
            bool ok = false;
            try {
                auto o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
                    // Gemini function arguments are whole objects. Never stream fragments as calls.
                    return d.content_delta.empty() || send(g9gemini::delta(alias, id, d.content_delta));
                });
                if (o.finish == "stop" && guard.unfinished_call()) throw std::runtime_error("invalid tool call");
                if (o.finish != "cancelled" && !p.g.gone->load()) {
                    guard.prev.role = "assistant";
                    ok = send(g9gemini::final(alias, id, oai_message(guard.prev), true, o.finish, o.n_prompt, o.n_gen, policy));
                }
            } catch (const std::exception &) {
                if (!p.g.gone->load()) ok = send(g9gemini::error(500, "generation failed or invalid function arguments"));
            }
            ka.stop();
            if (ok) sink.done();
            return ok;
        });
    });
