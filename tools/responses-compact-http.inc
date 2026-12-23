    // ======================================================== Responses compaction (G9_RESPONSES_COMPACT=1; Qwen text, OpenSSL, an API key)
    // Runs on the expanded history (response_state.begin) and before tools, rendering and the cache scope. Off: context_management
    // is ignored and compaction items are refused, as before.
    namespace compact = g9api::compact;
    const char * compact_env = getenv("G9_RESPONSES_COMPACT");
    const bool compact_asked = compact_env && std::string(compact_env) == "1";
    const compact::Codec compact_codec(compact_asked && !api_key.empty() && arch == Arch::QWEN35);
    if (compact_asked && !compact_codec.ready())
        fprintf(stderr, "g9-server: G9_RESPONSES_COMPACT=1 has no effect: it needs an API key, a Qwen text model and a build with OpenSSL\n");

    auto compact_error = [&](httplib::Response & res, const compact::Error & error) {
        res.status = error.status;
        res.set_content(json{{"error", {{"message", error.what()}, {"code", error.code},
            {"type", error.status >= 500 ? "server_error" : "invalid_request_error"}}}}.dump(), "application/json");
    };
    auto compact_binding = [&](const httplib::Request & rq) {
        compact_codec.require();
        const auto count = rq.get_header_value_count("X-Ruby-Session");
        const auto session = count == 1 ? rq.get_header_value("X-Ruby-Session") : std::string();
        if (count && (session.size() != 64 || session.find_first_not_of("0123456789abcdef") != std::string::npos))
            throw compact::invalid("X-Ruby-Session must be a single 64-character lowercase hexadecimal secret.");
        return alias + '\n' + session;
    };
    auto compact_render = [&](ResponsesTurn & t, const json & window, const std::string & binding) {
        const json seen = compact::model_window(window, compact_codec, binding);
        Prep p = render_responses(t, &seen);
        if (!p.g.imgs.empty()) throw compact::Error(501, "unsupported_feature", "Responses compaction currently supports text input only.");
        return p;
    };
    auto compact_window = [&](const json & window, const std::vector<compact::Range> & ranges, const std::string & binding) {
        json out = json::array();
        size_t pos = 0;
        for (const auto & range : ranges) {
            if (!range.safe) continue;
            const auto excerpts = compact::summary(window, range);
            const auto first = window.begin() + range.begin;
            const auto last = window.begin() + range.end;
            const json original(first, last);
            if (compact::summary_message(excerpts).dump().size() >= original.dump().size()) continue;
            out.insert(out.end(), window.begin() + pos, first);
            out.push_back(compact_codec.item({{"excerpts", excerpts}}, rand_id("cmp_"), binding));
            pos = range.end;
        }
        out.insert(out.end(), window.begin() + pos, window.end());
        return out;
    };
    auto compact_usage = [](size_t input_tokens) {
        return json{{"input_tokens", input_tokens}, {"input_tokens_details", {{"cached_tokens", 0}}},
                    {"output_tokens", 0}, {"output_tokens_details", {{"reasoning_tokens", 0}}}, {"total_tokens", input_tokens}};
    };
    // Prepares t.p. `generate` false (token counts, warm-ups) replays earlier compaction items and compacts nothing.
    auto compact_turn = [&](const httplib::Request & rq, ResponsesTurn & t, bool generate) {
        const auto options = compact::options(t.body, n_ctx);
        if (options.trigger && !generate) throw compact::invalid("compaction_trigger only works on a Responses request that is run.");
        if (!options.active()) { t.p = render_responses(t); return; }
        // What this turn's own history starts from: the compacted window instead of the items it stands for.
        auto replaces = [&](json input) {
            if (t.state.store) t.state.input = input;
            t.body["input"] = std::move(input);
        };
        const std::string binding = compact_binding(rq);
        json raw = compact::history(t.body);
        if (options.trigger) raw.erase(raw.end() - 1);
        const json window = options.replay ? compact::replay_window(raw, compact_codec, binding) : raw;
        const json seen = compact::model_window(window, compact_codec, binding);
        t.p = render_responses(t, &seen);
        const size_t limit = std::max(0, int(n_ctx) - reply_room(t.p));
        const size_t threshold = options.threshold ? std::min(limit, size_t(options.threshold)) : limit;
        t.compact_before = t.p.toks.size();
        if (generate && (options.trigger || (options.threshold && t.compact_before > threshold))) try {
            if (raw.dump().size() > compact::max_bytes) throw compact::budget();
            if (!t.p.g.imgs.empty()) throw compact::Error(501, "unsupported_feature", "Responses compaction currently supports text input only.");
            const auto compacted = compact_window(window, compact::ranges(window), binding);
            Prep after = compact_render(t, compacted, binding);
            compact::require_reduction(t.compact_before, after.toks.size(), threshold);
            t.compaction = compact_codec.item({{"window", compacted}, {"count", raw.size()},
                                               {"prefix", compact_codec.prefix_digest(raw, raw.size())}}, rand_id("cmp_"), binding);
            t.p = std::move(after);
            t.compact_only = options.trigger;
            replaces(json::array());   // the item in the output carries the whole window
            return;
        } catch (const compact::Error &) {
            // Automatic compaction is a help, never a reason to refuse: the turn runs with the prompt it has, and one that
            // does not fit gets the usual context error. An explicit trigger is told.
            if (options.trigger) throw;
        }
        if (options.replay) replaces(window);
    };

    svr.Post("/v1/responses/compact", [&](const httplib::Request & rq, httplib::Response & res) {
        res.set_header("Cache-Control", "private, no-store");
        json body;
        try {
            compact_codec.require();
            // Avoid echoing transcript fragments in parser errors.
            if (auto e = parse_body(rq, body); !e.empty()) throw compact::invalid("Invalid JSON request body.");
            compact::validate_standalone(body, alias);
            const auto given = [&](const char * k) { return body.contains(k) && !body.at(k).is_null(); };
            if (given("previous_response_id") && !given("input")) body["input"] = json::array();
            response_state.begin(body, g9api::response_session(rq));   // reads a saved history; stores nothing
            ResponsesTurn t;
            t.body = body;
            const auto raw = compact::history(body);
            if (raw.dump().size() > compact::max_bytes) throw compact::budget();
            const auto binding = compact_binding(rq);
            const auto window = compact::replay_window(raw, compact_codec, binding);
            const auto ranges = compact::ranges(window);
            const auto before = compact_render(t, window, binding).toks.size();
            if (before > size_t(n_ctx)) throw compact::budget();
            const auto output = compact_window(window, ranges, binding);
            const auto after = compact_render(t, output, binding).toks.size();
            compact::require_reduction(before, after, std::max(0, int(n_ctx) - 8));
            if (rq.is_connection_closed()) return;
            res.set_content(json{{"id", rand_id("resp_")}, {"object", "response.compaction"}, {"created_at", (int64_t) time(nullptr)},
                                 {"output", output}, {"usage", compact_usage(before)}}.dump(), "application/json");
        } catch (const compact::Error & e) { compact_error(res, e); }
          catch (const g9api::StateError & e) { compact_error(res, {e.status, e.status == 404 ? "response_not_found" : "invalid_request", e.what()}); }
          catch (const std::exception &) { compact_error(res, compact::invalid("Invalid or unsupported Responses compaction input.")); }
    });
