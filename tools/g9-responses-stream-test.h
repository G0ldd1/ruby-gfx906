// The shared Responses stream with a made-up engine: how SSE and a WebSocket end a turn. Included by g9-api-test.
#pragma once
#include "g9-responses-stream.h"

static void responses_stream_checks() {
    using namespace g9api;
    struct Out { std::string finish = "stop"; int n_prompt = 5, n_reused = 2, n_gen = 3; };
    struct Turn { std::vector<json> sent; json final; std::string type; int ends = 0; };
    auto text = [](const char * s) { common_chat_msg_diff d; d.content_delta = s; return d; };
    // stop_at: the event number the transport refuses (-1 none)
    auto drive = [&](auto run, int stop_at = -1, bool gone_now = false) {
        Turn t;
        RespItems it;
        int id = 0;
        it.new_id = [&](const char * p) { return p + std::to_string(++id); };
        it.send = [&](const char *, const json & e) { if ((int) t.sent.size() == stop_at) return false; t.sent.push_back(e); return true; };
        std::atomic<bool> gone{gone_now};
        const json base = {{"id", "resp_1"}, {"incomplete_details", nullptr}, {"error", nullptr}};
        stream_responses(run, gone, base, it, [&](const char * type, const json & f) { ++t.ends; t.type = type; t.final = f; return true; });
        return t;
    };
    auto hello = [&](const char * finish) { return [&text, finish](StreamGuard &, const auto & feed) { Out o; o.finish = finish; if (!feed(text("Hel")) || !feed(text("lo"))) o.finish = "cancelled"; return o; }; };

    auto t = drive(hello("stop"));
    CHECK(t.ends == 1 && t.type == "response.completed" && t.final["output"][0]["content"][0]["text"] == "Hello" && t.final["usage"]["input_tokens_details"]["cached_tokens"] == 2,
          "stream: a whole reply ends once, with its usage");
    bool counted = true;
    for (size_t i = 0; i < t.sent.size(); ++i) counted = counted && t.sent[i]["sequence_number"] == i;
    CHECK(counted, "stream: events count from 0 without a gap");
    t = drive(hello("length"));
    CHECK(t.type == "response.incomplete" && t.final["incomplete_details"]["reason"] == "max_output_tokens", "stream: cut by the token limit");
    t = drive(hello("cancelled"));
    CHECK(t.ends == 1 && t.type == "response.failed" && t.final["usage"]["output_tokens"] == 3, "stream: a cancelled turn is never completed");
    t = drive(hello("stop"), -1, true);
    CHECK(t.ends == 1 && t.type == "response.failed", "stream: client gone at the end is never completed");
    for (int at = 0; at < 8; ++at) {
        t = drive(hello("stop"), at);
        CHECK(t.ends == 1 && t.type == "response.failed", "stream: a refused event ends the turn as failed, at any event");
    }
    t = drive([](StreamGuard &, const auto &) -> Out { throw std::runtime_error("engine broke"); });
    CHECK(t.ends == 1 && t.type == "response.failed" && t.final["error"]["message"] == "engine broke", "stream: an engine error is told");

    // a reply that breaks after a whole call
    auto call = [](size_t i, const char * args) { common_chat_msg_diff d; d.tool_call_index = i; d.tool_call_delta.name = "f"; d.tool_call_delta.arguments = args; return d; };
    auto calls = [&](const char * second, const char * finish, bool boom) {
        return [&call, second, finish, boom](StreamGuard & g, const auto & feed) {
            feed(call(0, "{}"));
            feed(call(1, second));
            g.prev.tool_calls = {{"f", "{}", ""}, {"f", second, ""}};
            if (boom) throw std::runtime_error("engine broke");
            Out o; o.finish = finish; return o;
        };
    };
    auto done_calls = [](const Turn & t) { int n = 0; for (auto & e : t.sent) n += e["type"] == "response.output_item.done"; return n; };
    for (auto & run : {calls("{\"a", "stop", false), calls("{\"a", "length", false), calls("[]", "stop", false), calls("{\"a", "stop", true)}) {
        t = drive(run);
        CHECK(t.ends == 1 && t.type == "response.completed" && done_calls(t) == 1 && t.final["output"].size() == 1 && t.final["output"][0]["arguments"] == "{}",
              "stream: a call that went out whole is never followed by a failed reply");
    }
    t = drive(calls("{}", "stop", false));
    CHECK(t.type == "response.completed" && done_calls(t) == 2 && t.final["output"].size() == 2, "stream: two whole calls");
    t = drive([&](StreamGuard & g, const auto & feed) { feed(call(0, "{\"a")); g.prev.tool_calls = {{"f", "{\"a", ""}}; return Out{}; });
    CHECK(t.type == "response.failed" && done_calls(t) == 0, "stream: only a broken call: the reply failed");

    // compaction: the item opens the reply, or is all of it
    {
        const json item = {{"type", "compaction"}, {"id", "cmp_1"}, {"encrypted_content", "x"}}, base = {{"id", "resp_1"}}, usage = {{"input_tokens", 9}};
        for (bool only : {false, true}) {
            RespItems i;
            std::vector<std::string> types;
            json final;
            bool ran = false;
            i.new_id = [](const char * p) { return std::string(p) + "1"; };
            i.send = [&](const char * type, const json &) { types.push_back(type); return true; };
            std::atomic<bool> gone{false};
            stream_responses([&](StreamGuard &, const auto & feed) { ran = true; feed(text("Hi")); return Out{}; }, gone, base, i,
                             [&](const char *, const json & f) { final = f; return true; }, item, only ? usage : json());
            CHECK(final["status"] == "completed" && final["output"][0] == item && final["output"].size() == (only ? 1u : 2u) && ran == !only &&
                  types[2] == "response.output_item.added" && types[3] == "response.output_item.done" && (!only || final["usage"] == usage),
                  only ? "compaction alone: no generation" : "compaction first, then the reply");
        }
    }

    // the end of a turn a client interrupted: the event the interrupt held back leaves no gap, whole items stay
    RespItems it;
    std::vector<int> seq;
    bool held = false;
    it.new_id = [](const char * p) { return std::string(p) + "1"; };
    it.send = [&](const char *, const json & e) { if (held) return false; seq.push_back(e["sequence_number"]); return true; };
    it.emit("response.created", json::object());
    held = true;
    CHECK(!it.emit("response.in_progress", json::object()) && it.disconnected, "interrupt: later events are held back");
    held = it.disconnected = false;
    const json out = json::parse(R"([{"type":"compaction"},{"type":"message","status":"completed"},{"type":"function_call","status":"in_progress"}])");
    const json cut = resp_interrupted(json{{"id", "resp_1"}, {"incomplete_details", nullptr}}, out, nullptr);
    CHECK(it.emit("response.incomplete", json{{"response", cut}}) && seq == std::vector<int>({0, 1}), "interrupt: the terminal event follows without a gap");
    CHECK(cut["output"].size() == 2 && cut["incomplete_details"]["reason"] == "interrupted", "interrupt: only whole items are kept");

    // what ends up in the store
    const std::string own(64, 'a');
    ResponseState state(true);
    json body = {{"input", "hi"}, {"store", true}};
    const auto turn = state.begin(body, own);
    auto kept = [&](const char * id) { try { state.get(own, id); return true; } catch (const StateError &) { return false; } };
    auto finish = [&](const char * id, const json & f, bool alive, bool deliver) {
        RespItems i;
        i.send = [&](const char *, const json &) { return deliver; };
        json x = f;
        x["id"] = id;
        return end_response(state, turn, i, "response.completed", x, [&] { return alive; });
    };
    const json whole = drive(hello("stop")).final, failed = drive(hello("cancelled")).final;
    CHECK(finish("resp_a", whole, true, true) && kept("resp_a"), "store: a delivered reply");
    CHECK(!finish("resp_b", whole, false, true) && !kept("resp_b"), "store: nothing for a lost client");
    CHECK(!finish("resp_c", whole, true, false) && !kept("resp_c"), "store: nothing when the last event was not delivered");
    CHECK(finish("resp_d", failed, true, true) && !kept("resp_d"), "store: nothing for a failed turn");
    CHECK(finish("resp_e", cut, true, true) && !kept("resp_e"), "store: nothing for an interrupted turn");
}
