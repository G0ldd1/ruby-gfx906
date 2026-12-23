// One Responses reply as events: the same for SSE and WebSockets. Only how an event is written differs (RespItems::send).
#pragma once
#include "g9-api.h"
#include "g9-codex.h"
#include "g9-stream.h"
#include "response_turn.h"
#include <atomic>

namespace g9api {

// The last event of a reply. Whole replies are stored first when the turn asks for it (finish_turn).
template<class Alive>
bool end_response(ResponseState & state, const ResponseState::Turn & turn, RespItems & it, const char * type, const json & final, Alive alive) {
    return finish_turn(state, turn, final, alive, [&](const json & f) { return it.emit(type, json{{"response", f}}); });
}

// the reply of a turn its client interrupted: the items that were whole by then
inline json resp_interrupted(const json & base, const json & output, const json & usage) {
    json whole = json::array();
    for (const auto & item : output) if (item.value("status", std::string("completed")) == "completed") whole.push_back(item);
    json r = resp_done(base, whole, "incomplete", usage);
    r["incomplete_details"]["reason"] = "interrupted";
    return r;
}

// run(guard, on_diff) generates and returns the engine's GenOut. end(type, final) is called exactly once with the terminal
// object, also when the client left or cancelled: the transport decides whether it can still be told.
// first: a whole item that opens the reply (compaction); with its usage in `only` it is all of the reply and nothing is generated.
template<class Run, class End>
bool stream_responses(Run run, const std::atomic<bool> & gone, const json & base, RespItems & it, End end,
                      const json & first = nullptr, const json & only = nullptr) {
    auto fail = [&](const std::string & msg, const json & usage) {   // the open item ends as incomplete (a call: never done)
        it.close(false);
        return end("response.failed", resp_done(base, it.output, "failed", usage, msg));
    };
    // The reply broke after a whole call went out. Clients run each call as its done event comes (Codex), and would run it
    // again after a failed reply: end it as completed with the calls that are whole. The model sees their results and goes on.
    auto broken = [&](const std::string & msg, const json & usage) {
        it.close(false);
        json kept = json::array();
        bool call = false;
        for (const auto & item : it.output) {
            const auto type = resp_str(item, "type");
            const bool is_call = type == "function_call" || type == "custom_tool_call", whole = resp_str(item, "status") == "completed";
            if (is_call && !whole) continue;
            call = call || is_call;
            kept.push_back(item);
        }
        if (!call || it.disconnected || gone.load()) return fail(msg, usage);
        fprintf(stderr, "g9-server: the reply broke after a whole tool call (%s): it ends with the calls before that\n", msg.c_str());
        return end("response.completed", resp_done(base, kept, "completed", usage));
    };
    if (!it.emit("response.created", json{{"response", base}}) || !it.emit("response.in_progress", json{{"response", base}}))
        return fail("the client closed the stream", nullptr);
    if (!first.is_null()) {
        it.output.push_back(first);
        const json at = {{"output_index", it.output.size() - 1}, {"item", first}};
        if (!it.emit("response.output_item.added", at) || !it.emit("response.output_item.done", at)) return fail("the client closed the stream", nullptr);
        if (!only.is_null()) {
            if (gone.load()) return fail("the client closed the stream", nullptr);
            return end("response.completed", resp_done(base, it.output, "completed", only));
        }
    }
    StreamGuard guard;
    auto feed = [&](const common_chat_msg_diff & d) { return it.feed(d); };
    decltype(run(guard, feed)) o;
    try { o = run(guard, feed); } catch (const std::exception & e) { return broken(e.what(), nullptr); }
    auto usage = [&] { return responses_usage(o.n_prompt, o.n_reused, o.n_gen, it.output); };
    if (gone.load() || it.disconnected || o.finish == "cancelled") return fail("generation cancelled", usage());
    if (o.finish == "stop" && guard.unfinished_call()) {
        fprintf(stderr, "g9-server: the model's tool call cannot be read to its end: stream ended with an error\n");
        return broken("server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request", usage());
    }
    // cut by the token limit: response.incomplete, unless whole calls were written (as finish_reason "tool_calls")
    const bool cut = o.finish == "length" && (!it.any_tool || cut_in_call(guard, o.finish));
    if (cut && it.any_tool) {   // cut inside a call: the whole calls before it count, else it is only cut
        for (const auto & item : it.output)
            if (resp_str(item, "status") == "completed" && resp_str(item, "type").find("_call") != std::string::npos) return broken("max_output_tokens", usage());
    }
    if (!it.close(!cut)) return fail("the client closed the stream", nullptr);
    if (it.invalid_call) return broken("invalid tool arguments", usage());
    return end(cut ? "response.incomplete" : "response.completed",
               resp_done(base, it.output, cut ? "incomplete" : "completed", usage()));
}
} // namespace g9api
