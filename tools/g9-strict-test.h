// CPU-only cases for the existing g9-api-test target.
#pragma once
#include "g9-tool-guard.h"

static void test_strict_functions() {
    using g9schema::Policy;
    const auto req = json::parse(R"({
      "input":"plan","tools":[{"type":"function","name":"plan","strict":true,
      "parameters":{"type":"object","properties":{
        "steps":{"type":"array","items":{"type":"object","properties":{
          "n":{"type":"integer"},"label":{"type":["string","null"],"enum":["go",null]},
          "ok":{"type":"boolean"}},"additionalProperties":false,"required":["n","label","ok"]}},
        "cost":{"anyOf":[{"type":"number"},{"type":"null"}]}},
        "required":["steps","cost"],"additionalProperties":false}}],
      "tool_choice":{"type":"function","name":"plan"}})");
    unsetenv("G9_STRICT_TOOLS");
    auto loose = req;
    loose["tools"][0]["parameters"]["properties"]["cost"] = json{{"$ref", "#/$defs/x"}};
    loose["tools"][0]["strict"] = 1;
    CHECK(!g9api::responses_to_oai(loose)["tools"][0]["function"].contains("strict"), "strict: ignored without G9_STRICT_TOOLS=1");
    struct On { On() { setenv("G9_STRICT_TOOLS", "1", 1); } ~On() { unsetenv("G9_STRICT_TOOLS"); } } on;
    auto chat = g9api::responses_to_oai(req);
    const auto policy = Policy::read(chat);
    CHECK(policy.active() && policy.required && policy.named == "plan", "strict Responses named tool");
    auto & f = chat["tools"][0]["function"];
    const json good = f["parameters"];
    CHECK(!json_schema_to_grammar(common_json::parse(good.dump())).empty(), "strict nested grammar compiles");
    const std::string raw = R"({"steps":[{"n":1,"label":null,"ok":false}],"cost":1.25})";
    CHECK(g9schema::arguments(good, raw), "strict nested nullable argument");
    for (const auto * bad : {
        R"({"steps":[{"n":"1","label":"go","ok":true}],"cost":1})",
        R"({"steps":[{"n":1,"label":"bad","ok":true}],"cost":1})",
        R"({"steps":[{"n":1,"label":"go","ok":0}],"cost":1})",
        R"({"steps":[{"n":1,"label":"go","ok":true,"x":1}],"cost":1})",
        R"({"steps":[{"n":1,"label":"go"}],"cost":1})",
        R"({"steps":[],"cost":1,"cost":2})", R"({"steps":[],"cost":"1"})",
        R"({"steps":[],"cost":)", "null", "[]", "", "{} trailing"})
        CHECK(!g9schema::arguments(good, bad), "strict refuses malformed or mismatched arguments");
    for (const char * k : {"$ref", "pattern", "oneOf", "allOf", "default"}) {
        f["parameters"] = good;
        f["parameters"]["properties"]["steps"]["items"][k] = true;
        std::string why;
        unsigned budget = 512;
        try { g9schema::schema(f["parameters"], "parameters", 1, budget); } catch (const g9schema::Unsupported & e) { why = e.what(); }
        CHECK(!Policy::read(chat).active(), "strict: a schema that cannot be enforced runs as an ordinary tool");
        CHECK(why.find("steps.items") != std::string::npos && why.find(k) != std::string::npos,
              "strict unsupported keyword locates nested schema");
    }
    f["parameters"] = good;
    f["parameters"]["additionalProperties"] = true;
    CHECK(!Policy::read(chat).active(), "strict closed objects only");
    f["parameters"] = good;
    f["parameters"]["required"] = json::array({"steps","steps"});
    CHECK(!Policy::read(chat).active(), "strict required exactly once");
    {   // one tool of two can be enforced
        auto two = chat;
        two["tools"].push_back(two["tools"][0]);
        two["tools"][1]["function"]["name"] = "other";
        two["tools"][1]["function"]["parameters"] = good;
        const auto mixed = Policy::read(two);
        CHECK(mixed.active() && mixed.tools.at("plan").is_null() && mixed.tools.at("other") == good, "strict: enforced for the tools it can be");
    }
    f["strict"] = false;
    CHECK(!Policy::read(chat).active(), "non-strict ignores strict subset");
    f.erase("strict");
    CHECK(!Policy::read(chat).active(), "omitted strict unchanged");
    f["strict"] = "true";
    CHECK(throws([&] { Policy::read(chat); }), "strict Chat flag must be boolean");
    auto malformed = req;
    malformed["tools"][0]["strict"] = 1;
    CHECK(throws([&] { g9api::responses_to_oai(malformed); }), "strict Responses flag must be boolean");
    malformed = req;
    malformed["tools"][0]["parameters"] = "not a schema";
    CHECK(throws([&] { g9api::responses_to_oai(malformed); }), "strict invalid parameters never default to empty");
    f["parameters"] = good;
    f["strict"] = true;
    common_chat_msg m;
    common_chat_tool_call call;
    call.name = "plan";
    call.arguments = raw;
    m.tool_calls.push_back(call);
    auto parser = [&](const std::string &, bool partial) {
        if (partial) throw std::runtime_error("partial parser");
        return m;
    };
    g9api::ToolGuard guard;
    guard.read(chat);
    CHECK(guard.active && guard.calls.active, "strict schemas also hold and check the batch");
    int ids = 0;
    auto call_id = [&] { return "call_" + std::to_string(++ids); };
    auto finish = [&](const char * reason) { StreamGuard g; guard.final(g, "", reason, parser, call_id); return g.prev; };
    CHECK(finish("stop").tool_calls.at(0).arguments == raw, "strict exact argument bytes");
    CHECK(finish("length").tool_calls.empty(), "strict no calls at token limit");
    m.tool_calls.push_back(call);
    CHECK(finish("stop").tool_calls.size() == 2, "strict preserves valid parallel batch for count policy");
    m.tool_calls.back().arguments = "{";
    CHECK(throws([&] { finish("stop"); }), "strict malformed sibling blocks whole batch before SSE");
    g9api::RespItems items;
    int id = 0, done = 0;
    items.new_id = [&](const char * prefix) { return std::string(prefix) + std::to_string(++id); };
    items.send = [&](const char * ev, const json & event) {
        if (std::string(ev) == "response.function_call_arguments.done" && event.at("arguments") == raw) ++done;
        return true;
    };
    auto publish = [&](const char * reason) {
        StreamGuard g;
        for (auto & d : guard.final(g, "", reason, parser, call_id)) if (!items.feed(d)) break;
    };
    CHECK(throws([&] { publish("stop"); }) && items.seq == 0, "strict bad second call emits no SSE");
    publish("length");
    CHECK(items.seq == 0, "strict length emits no tool events");
    m.tool_calls.back() = call;
    publish("stop");
    CHECK(items.close() && done == 2 && !items.invalid_call, "strict SSE completes two validated calls");
    m.tool_calls.back().name = "other";
    CHECK(throws([&] { finish("stop"); }), "strict unknown function rejected");
    m.tool_calls.clear();
    CHECK(throws([&] { finish("stop"); }), "strict named function required");
    chat["tool_choice"] = "auto";
    Policy::read(chat).verify(m.tool_calls);
    chat["tool_choice"] = "required";
    CHECK(throws([&] { Policy::read(chat).verify(m.tool_calls); }), "strict required rejects no call");
    chat["tool_choice"] = "none";
    m.tool_calls.push_back(call);
    CHECK(throws([&] { Policy::read(chat).verify(m.tool_calls); }), "strict none rejects call");
}
