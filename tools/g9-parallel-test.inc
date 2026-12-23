// Included in g9-api-test main. No inference or client tool execution.
{
    using g9api::ParallelCalls;
    auto request = json::parse(R"({
      "parallel_tool_calls":true,
      "tools":[{"type":"namespace","name":"files","tools":[{"type":"function","name":"read"},{"type":"custom","name":"note"}]}],
      "input":[{"role":"user","content":"read and note"},
       {"type":"function_call","namespace":"files","name":"read","call_id":"old","arguments":"{}"},
       {"type":"custom_tool_call","namespace":"files","name":"note","call_id":"old2","input":"hi"},
       {"type":"custom_tool_call_output","call_id":"old2","output":"second"},
       {"type":"function_call_output","call_id":"old","output":"first"}]})");
    json names;
    auto chat = g9api::responses_to_oai(request, &names);
    const auto reversed = chat;
    ParallelCalls policy;
    policy.prepare(chat, &request, &names);
    const auto & msgs = chat.at("messages");
    CHECK(msgs[1]["tool_calls"][0]["function"]["name"] == "files__read" &&
          msgs[2]["tool_call_id"] == "old" && msgs[2]["content"] == "first" &&
          msgs[3]["tool_call_id"] == "old2" && msgs[3]["content"] == "second",
          "parallel: out-of-order results follow original calls, including custom namespace");
    auto invalid = [](json b) { return throws([&] { ParallelCalls{}.prepare(b); }); };
    auto bad = reversed;
    bad["parallel_tool_calls"] = "false";
    CHECK(invalid(bad), "parallel: flags are booleans");
    bad = reversed;
    bad["messages"][3]["tool_call_id"] = "old2";
    CHECK(invalid(bad), "parallel: repeated output");
    bad = reversed;
    bad["messages"][1]["tool_calls"][1]["id"] = "old";
    CHECK(invalid(bad), "parallel: duplicate call");
    bad = reversed;
    bad["messages"].erase(3);
    CHECK(invalid(bad), "parallel: missing output");
    bad = reversed;
    bad["messages"].erase(1);
    CHECK(invalid(bad), "parallel: orphan output");
    bad = reversed;
    bad["messages"][1]["tool_calls"][0]["function"]["arguments"] = "{";
    CHECK(invalid(bad), "parallel: truncated history");
    bad = request;
    bad["input"][3]["type"] = "function_call_output";
    CHECK(throws([&] { ParallelCalls{}.response_kinds(bad); }), "parallel: wrong output kind");
    bad = request;
    bad["input"][1]["status"] = "incomplete";
    CHECK(throws([&] { ParallelCalls{}.response_kinds(bad); }), "parallel: incomplete input call");

    common_chat_msg reply;
    reply.tool_calls = {{"files__read", "{}", ""}, {"files__note", R"({"input":"ok"})", "fixed"}};
    int gen = 0;
    auto id = [&]() -> std::string { return ++gen == 1 ? "old" : gen == 2 ? "fixed" : "fresh"; };
    auto unnamed = reply;
    unnamed.tool_calls.back().name = "other__note";
    CHECK(throws([&] { policy.finish(unnamed, "stop", id); }), "parallel: namespace cannot change");
    auto serial = reversed;
    serial["parallel_tool_calls"] = false;
    ParallelCalls one;
    one.prepare(serial);
    CHECK(serial["messages"] == msgs && throws([&] { one.finish(reply, "stop", id); }),
          "parallel: false allows parallel history but forbids multiple new calls");
    policy.finish(reply, "stop", id);
    CHECK(gen == 3 && reply.tool_calls[0].id == "fresh" && reply.tool_calls[1].id == "fixed",
          "parallel: generated IDs avoid historical and later supplied IDs");
    auto single = reply;
    single.tool_calls.resize(1);
    one.finish(single, "stop", id);
    CHECK(single.tool_calls.size() == 1, "parallel: false allows a single new call");
    auto broken = reply;
    broken.tool_calls[1].id = "fresh";
    CHECK(throws([&] { policy.finish(broken, "stop", id); }), "parallel: duplicate generated batch ID");
    for (const char * args : {"{", "[]", "{}", R"({"input":4})"}) {
        broken = reply;
        broken.tool_calls[1].arguments = args;
        CHECK(throws([&] { policy.finish(broken, "stop", id); }), "parallel: invalid final custom call fails batch");
    }
    for (const char * reason : {"length", "cancelled"}) {
        broken = reply;
        policy.finish(broken, reason, id);
        CHECK(broken.tool_calls.empty(), "parallel: limit or cancellation discards every call");
    }
    g9api::RespItems items;
    items.names = names;
    int seq = 0, done = 0;
    items.new_id = [&](const char * pre) { return std::string(pre) + std::to_string(++seq); };
    items.send = [&](const char * ev, const json & data) {
        if (std::string(ev) == "response.output_item.done") {
            CHECK(data["output_index"] == done && data["item"]["call_id"] == reply.tool_calls.at(done).id,
                  "parallel: done matches call ID and index");
            ++done;
        }
        return true;
    };
    size_t idx = 0;
    auto publish = [](const common_chat_msg & msg, const std::function<bool(const common_chat_msg_diff &)> & send) {
        for (auto & d : common_chat_msg_diff::compute_diffs(common_chat_msg{}, msg)) if (!send(d)) return false;
        return true;
    };
    bool sent = publish(reply, [&](const common_chat_msg_diff & d) {
        CHECK(d.tool_call_index == idx && d.tool_call_delta == reply.tool_calls.at(idx),
              "parallel: exactly one complete Chat delta per index");
        ++idx;
        return items.feed(d);
    });
    CHECK(sent && items.close() && done == 2 && idx == 2 &&
          items.output[0]["namespace"] == "files" && items.output[0]["name"] == "read" &&
          items.output[1]["namespace"] == "files" && items.output[1]["name"] == "note" &&
          items.output[1]["input"] == "ok", "parallel: ordered namespace stream");
    int attempts = 0;
    CHECK(!publish(reply, [&](const common_chat_msg_diff &) { ++attempts; return false; }) &&
          attempts == 1, "parallel: stop publishing on disconnect");
    auto next = request;
    for (const auto & item : items.output) next["input"].push_back(item);
    next["input"].push_back(json{{"type","custom_tool_call_output"},{"call_id","fixed"},{"output","B"}});
    next["input"].push_back(json{{"type","function_call_output"},{"call_id","fresh"},{"output","A"}});
    auto round = g9api::responses_to_oai(next);
    ParallelCalls{}.prepare(round, &next);
    CHECK(round["messages"][5]["content"] == "A" && round["messages"][6]["content"] == "B",
          "parallel: stream items replay with reversed results on second round");

    // ---- the shared guard (tools/g9-tool-guard.h)
    using g9api::ToolGuard;
    unsetenv("G9_TOOL_BATCH");
    auto loose = reversed;
    ToolGuard off;
    off.read(loose);
    CHECK(!off.active && loose["messages"] == msgs, "tool guard: by default only results are put in call order");
    for (auto edit : std::vector<std::function<void(json &)>>{
             [](json & m) { m.erase(3); }, [](json & m) { m.erase(1); }, [](json & m) { m[3]["tool_call_id"] = "old2"; },
             [](json & m) { m[1]["tool_calls"][1]["id"] = "old"; }, [](json & m) { m[1]["tool_calls"][0]["function"]["arguments"] = ""; m.erase(2); },
             [](json & m) { m.insert(m.begin() + 3, json{{"role", "system"}, {"content", "x"}}); }}) {
        auto b = reversed;
        edit(b["messages"]);
        const auto before = b;
        ToolGuard{}.read(b);
        CHECK(b == before, "tool guard: an odd history is passed on as sent by default");
        setenv("G9_TOOL_BATCH", "1", 1);
        CHECK(throws([&] { ToolGuard{}.read(b); }), "tool guard: and refused with G9_TOOL_BATCH=1");
        unsetenv("G9_TOOL_BATCH");
    }
    setenv("G9_TOOL_BATCH", "1", 1);
    auto body = reversed;
    ToolGuard on;
    on.read(body, &request, &names);
    unsetenv("G9_TOOL_BATCH");
    CHECK(on.active && body["messages"] == msgs, "tool guard: batch mode");
    int parses = 0, made = 0;
    auto next_id = [&] { return "call_new" + std::to_string(++made); };
    // "text|N": content before the bar, N whole calls after it; "!" cannot be read to its end
    auto parse = [&](const std::string & t, bool partial) {
        ++parses;
        common_chat_msg m;
        const size_t bar = t.find('|');
        m.content = t.substr(0, bar);
        if (bar == std::string::npos) return m;
        if (!partial && t.back() == '!') throw std::runtime_error("cut");
        for (size_t i = bar + 1; i < t.size(); ++i) if (t[i] == 'c') m.tool_calls.push_back(common_chat_tool_call{"files__read", "{}", ""});
        return m;
    };
    auto run = [&](std::vector<std::string> steps, const char * reason, std::string & text, size_t & calls) {
        StreamGuard g;
        text.clear(); calls = 0;
        auto take = [&](const common_chat_msg_diff & d) { text += d.content_delta; calls += d.tool_call_index != std::string::npos; return true; };
        for (auto & t : steps) {
            ToolGuard::live(g, t, parse, take);
            CHECK(calls == 0, "tool guard: no call before the end of the reply");
        }
        parses = 0;
        for (auto & d : on.final(g, steps.back(), reason, parse, next_id)) take(d);
        CHECK(parses == 1, "tool guard: one final parse");
        return g.prev;
    };
    std::string text; size_t calls = 0;
    auto end = run({"he", "hello", "hello|c", "hello|cc"}, "stop", text, calls);
    CHECK(text == "hello" && calls == 2 && end.tool_calls.size() == 2 && !end.tool_calls[0].id.empty() && end.tool_calls[0].id != end.tool_calls[1].id,
          "tool guard: live text, then the whole batch with ids");
    end = run({"hello|c", "hello|cc"}, "length", text, calls);
    CHECK(text == "hello" && calls == 0 && end.tool_calls.empty(), "tool guard: the token limit gives text and no call");
    CHECK(throws([&] { run({"hello|c", "hello|c!"}, "stop", text, calls); }) && calls == 0, "tool guard: a batch that cannot be read is an error");
    end = run({"he", "hello"}, "stop", text, calls);
    CHECK(text == "hello" && end.content == "hello", "tool guard: a plain reply is unchanged");
}
