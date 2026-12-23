// API #7 seam: included in main after prepare, reply_room and parse_body.
// #1: expand request-local state before these helpers, and bind #3 only to the final Prep.
    namespace compact = g9api::compact;
    const char * compact_env = getenv("G9_RESPONSES_COMPACT");
    const compact::Codec compact_codec(compact_env && std::string(compact_env) == "1" && !api_key.empty() && arch == Arch::QWEN35);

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
    auto compact_render = [&](const json & body, const json & window, const std::string & binding, json * names) {
        json rendered = body;
        rendered["input"] = compact::model_window(window, compact_codec, binding);
        json chat = g9api::responses_to_oai(std::move(rendered), names);
        for (const auto & message : chat.at("messages"))
            if (message.at("content").is_array())
                throw compact::Error(501, "unsupported_feature", "Responses compaction currently supports text input only.");
        return prepare(std::move(chat));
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
    struct CompactTurn {
        json item;
        json stored_input;   // null uses the original; a snapshot in output replaces the stored input
        bool trigger = false;
        size_t before = 0;
    };
    auto prepare_responses = [&](const httplib::Request & rq, const json & body, json * names, CompactTurn & turn) {
        const auto options = compact::options(body, n_ctx);
        turn.trigger = options.trigger;
        if (!options.active()) return prepare(g9api::responses_to_oai(body, names));
        const std::string binding = compact_binding(rq);
        if ((body.contains("multi_agent") && !body.at("multi_agent").is_null()) ||
            (body.contains("truncation") && !body.at("truncation").is_null() && body.at("truncation") != "disabled"))
            throw compact::invalid("Multi-agent and automatic truncation are unsupported with Responses compaction.");
        json raw = compact::history(body);
        if (turn.trigger) raw.erase(raw.end() - 1);
        if (raw.dump().size() > compact::max_bytes) throw compact::budget();
        const json window = compact::replay_window(raw, compact_codec, binding);
        if (options.replay && names) turn.stored_input = window;
        const auto ranges = compact::ranges(window);
        Prep p = compact_render(body, window, binding, names);
        if (!names) {
            if (turn.trigger) throw compact::invalid("compaction_trigger is unsupported on input_tokens.");
            return p;
        }
        const size_t limit = std::max(0, int(n_ctx) - reply_room(p));
        const size_t threshold = options.threshold ? std::min(limit, size_t(options.threshold)) : limit;
        turn.before = p.toks.size();
        if (!turn.trigger && (!options.threshold || turn.before <= threshold)) return p;
        const auto compacted = compact_window(window, ranges, binding);
        Prep after = compact_render(body, compacted, binding, names);
        compact::require_reduction(turn.before, after.toks.size(), threshold);
        if (rq.is_connection_closed()) throw compact::Error(400, "request_cancelled", "Compaction request cancelled.");
        turn.item = compact_codec.item({{"window", compacted}, {"count", raw.size()},
                                        {"prefix", compact_codec.prefix_digest(raw, raw.size())}}, rand_id("cmp_"), binding);
        turn.stored_input = json::array();
        return after;
    };

    svr.Post("/v1/responses/compact", [&](const httplib::Request & rq, httplib::Response & res) {
        res.set_header("Cache-Control", "private, no-store");
        json body;
        try {
            compact_codec.require();
            // Avoid echoing transcript fragments in parser errors.
            if (auto e = parse_body(rq, body); !e.empty()) throw compact::invalid("Invalid JSON request body.");
            compact::validate_standalone(body, alias);
            // #6: state.begin(body, response_session(rq)) goes here, with no decorate/finish.
            const auto raw = compact::history(body);
            if (raw.dump().size() > compact::max_bytes) throw compact::budget();
            const auto binding = compact_binding(rq);
            const auto window = compact::replay_window(raw, compact_codec, binding);
            const auto ranges = compact::ranges(window);
            const auto before = compact_render(body, window, binding, nullptr).toks.size();
            if (before > size_t(n_ctx)) throw compact::budget();
            const auto output = compact_window(window, ranges, binding);
            const auto after = compact_render(body, output, binding, nullptr).toks.size();
            compact::require_reduction(before, after, std::max(0, int(n_ctx) - 8));
            if (rq.is_connection_closed()) return;
            res.set_content(json{{"id", rand_id("resp_")}, {"object", "response.compaction"}, {"created_at", (int64_t) time(nullptr)},
                                 {"output", output}, {"usage", compact_usage(before)}}.dump(), "application/json");
        } catch (const compact::Error & e) { compact_error(res, e); }
          catch (const std::exception &) { compact_error(res, compact::invalid("Invalid or unsupported Responses compaction input.")); }
    });
