// Shared Responses lifecycle for the HTTP SSE and WebSocket transports.
static json response_usage(const GenOut & o) {
    return json{{"input_tokens", o.n_prompt}, {"input_tokens_details", {{"cached_tokens", o.n_reused}}},
                {"output_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
}

using ResponseTerminal = std::function<bool(g9api::RespItems &, const char *, json)>;

static bool stream_responses(GenEngine & eng, const Prep & p, const json & base, g9api::RespItems & it,
                             const ResponseTerminal & terminal) {
    if (!it.emit("response.created", json{{"response", base}}) ||
        !it.emit("response.in_progress", json{{"response", base}})) {
        // An explicitly cancelled WebSocket can still deliver its terminal error.
        return terminal(it, "response.failed",
                        g9api::resp_done(base, it.output, "failed", nullptr, "Responses stream closed"));
    }

    StreamGuard guard;
    GenOut o;
    auto fail = [&](const std::string & msg) {
        it.close(false);
        return terminal(it, "response.failed", g9api::resp_done(base, it.output, "failed", nullptr, msg));
    };
    try { o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) { return it.feed(d); }); }
    catch (const std::exception & e) { fail(e.what()); return false; }
    if (o.finish == "cancelled" || (p.g.gone && p.g.gone->load())) {
        it.close(false);
        return terminal(it, "response.failed",
                        g9api::resp_done(base, it.output, "failed", response_usage(o), "Responses request cancelled"));
    }
    if (o.finish == "stop" && guard.unfinished_call()) {
        fprintf(stderr, "g9-server: the model's tool call cannot be read to its end: stream ended with an error\n");
        return fail("server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request");
    }
    // A length cut with whole calls is still usable, as in the SSE API.
    const bool cut = o.finish == "length" && (!it.any_tool || cut_in_call(guard, o.finish));
    if (!it.close(!cut)) return fail("Responses stream closed");
    if (it.invalid_call) return fail("invalid tool arguments");
    return terminal(it, cut ? "response.incomplete" : "response.completed",
                    g9api::resp_done(base, it.output, cut ? "incomplete" : "completed", response_usage(o)));
}
