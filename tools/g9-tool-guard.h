// Checked tool calls: the one final parse and the one publish shared by strict schemas (g9-strict.h) and checked batches
// (g9-parallel.h). Text and reasoning go out while the model writes. Calls are held until the reply has ended, then the
// whole batch goes out or none of it. Requests that ask for neither do not come here: their calls stream as they are written.
#pragma once
#include "g9-parallel.h"
#include "g9-stream.h"
#include "g9-strict.h"

namespace g9api {

// G9_TOOL_BATCH=1: an OpenAI request's tool history is checked (400) and new calls go out as one checked batch. Default 0.
inline bool tool_batch() { const char * e = getenv("G9_TOOL_BATCH"); return e && std::string(e) == "1"; }

struct ToolGuard {
    g9schema::Policy strict;
    ParallelCalls calls;
    bool active = false;

    // An OpenAI chat body before a named tool_choice narrows its tools. For Responses also the body it came from (history
    // already expanded) and the tools that are not plain functions.
    void read(json & body, const json * responses = nullptr, const json * names = nullptr) {
        if (strict_tools()) strict = g9schema::Policy::read(body);
        const bool batch = tool_batch();
        active = batch || strict.active();
        if (active) calls.policy(body, names);
        if (batch) calls.check_history(body, responses);
        else ParallelCalls::order_results(body);
    }

    // text while the reply is being written: the step's deltas without their calls
    template<class Parse, class Send>
    static bool live(StreamGuard & guard, const std::string & text, const Parse & parse, const Send & send) {
        for (auto & d : guard.step(text, false, parse)) {
            d.tool_call_index = std::string::npos;
            d.tool_call_delta = {};
            if (!(d.content_delta.empty() && d.reasoning_content_delta.empty()) && !send(d)) return false;
        }
        return true;
    }

    // The reply has ended: guard.prev becomes the checked message, and the deltas the client does not have yet come back.
    // Throws when the batch may not be run; the client then gets an error and no call.
    template<class Parse, class MakeId>
    std::vector<common_chat_msg_diff> final(StreamGuard & guard, const std::string & text, const std::string & finish,
                                            const Parse & parse, const MakeId & make_id) const {
        common_chat_msg sent = guard.prev, msg;
        const bool had_call = !sent.tool_calls.empty();
        sent.tool_calls.clear();
        bool read = false;
        if (finish == "stop") {
            try { msg = parse(text, false); read = true; } catch (const std::exception &) {}
            if (!read && (had_call || strict.active())) throw std::runtime_error("incomplete tool call batch");
        } else if (finish == "length") {
            try { msg = parse(text, true); } catch (const std::exception &) {}
            msg.tool_calls.clear();   // a batch the token limit cut is not run, not even its whole calls
        }
        if (finish == "stop") strict.verify(msg.tool_calls);
        calls.finish(msg, finish, make_id);
        msg.role = "assistant";
        // text is never taken back: where the last parse reads less, the client keeps what it has
        if (!StreamGuard::extends(sent.content, msg.content)) msg.content = sent.content;
        if (!StreamGuard::extends(sent.reasoning_content, msg.reasoning_content)) msg.reasoning_content = sent.reasoning_content;
        auto diffs = common_chat_msg_diff::compute_diffs(sent, msg);
        guard.prev = std::move(msg);
        if (finish == "stop" && guard.prev.tool_calls.empty()) guard.send_unused(text, diffs, read);   // e.g. a malformed call: as text
        return diffs;
    }
};
} // namespace g9api
