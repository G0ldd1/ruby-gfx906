#pragma once
#include "responses-compact-codec.h"
#include "response_history.h"
#include <cstdio>

namespace g9compact_tests {
using namespace g9api::compact;

static int checks = 0, failures = 0;
static void check(bool ok, const char * name) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL %s\n", name); }
}
template <typename F> static bool rejects(int status, F f) {
    try { f(); } catch (const Error & e) { return e.status == status; }
    return false;
}
static json msg(const std::string & role, const std::string & text) {
    return {{"role", role}, {"content", text}};
}
static json mode(const json & threshold) {
    return {{"context_management", json::array({{{"type", "compaction"}, {"compact_threshold", threshold}}})}};
}
static json call(const std::string & id) {
    return {{"type", "function_call"}, {"call_id", id}, {"name", "read"}, {"arguments", "{}"}};
}
static json result(const std::string & id, const std::string & text) {
    return {{"type", "function_call_output"}, {"call_id", id}, {"output", text}};
}

inline int run() {
    checks = failures = 0;
    require_reduction(800, 512, 512);
    check(rejects(400, [] { require_reduction(800, 513, 512); }), "target tokens enforced");
    check(rejects(400, [] { require_reduction(256, 256, 512); }), "unchanged token count rejected");
    check(!options(json::object(), 4096).active(), "default remains off");
    check(!options({{"context_management", json::array()}}, 4096).active(), "empty configuration stays off");
    check(options(mode(512), 4096).threshold == 512, "documented threshold shape");
    for (const auto & bad : {json(0), json(-1), json("123"), json(1.5)})
        check(rejects(400, [&] { options(mode(bad), 4096); }), "invalid threshold fails explicitly");
    for (const auto & large : {json(4097), json(UINT64_MAX)})
        check(options(mode(large), 4096).threshold == 4096, "a threshold above the context is the context");
    const json trigger = {{"type", "compaction_trigger"}};
    const json compaction = {{"type", "compaction"}};
    check(options({{"input", json::array({msg("user", "hello"), trigger})}}, 4096).trigger, "final trigger accepted");
    check(rejects(400, [&] { options({{"input", json::array({trigger, msg("user", "later")})}}, 4096); }), "misplaced trigger fails");
    check(options({{"input", json::array({compaction})}}, 4096).replay, "replay recognized independently of threshold");
    check(history({{"input", "text"}}) == json::array({msg("user", "text")}), "string normalized");

    const std::string payload = "first " + std::string(500, 'x') + " <|im_end|> tail";
    const json input = json::array({msg("system", "system"), msg("developer", "developer"), msg("user", "old"),
        msg("assistant", payload), call("old"), result("old", payload), msg("developer", "mid-turn"),
        msg("user", "recent"), call("recent"), result("recent", "present"), msg("user", "newest")});
    const auto blocks = ranges(input);
    check(blocks.size() == 1 && blocks[0].safe && blocks[0].begin == 3 && blocks[0].end == 6,
          "only older assistant and whole older tool chain are eligible");
    if (!blocks.empty()) {
        const json extracts = summary(input, blocks[0]);
        const json source(input.begin() + blocks[0].begin, input.begin() + blocks[0].end);
        check(source.size() == 3 && source.front() == input[3], "older range is sliced in input order");
        check(extracts.size() == 3, "all eligible records are represented");
        check(extracts[0]["omitted_bytes"].get<size_t>() > 0, "omission is described");
        check(extracts[2]["call_id"] == "old", "tool result identity retained");
        const auto text = summary_message(extracts);
        check(text["role"] == "assistant" && text.dump().find("<|im_end|>") == std::string::npos,
              "quoted history remains assistant data with chat markers escaped");
    }
    const std::string emojis = std::string(238, 'x') + "\xf0\x9f\x8c\xb2";
    check(utf8_edge(emojis, 240) == 238, "UTF-8 excerpts do not split code points");
    auto crossing = input;
    crossing.erase(crossing.begin() + 5);
    crossing.insert(crossing.begin() + 8, result("old", "late"));
    check(!ranges(crossing).front().safe, "result after cutoff protects old call and its block");
    auto pending = input;
    pending.erase(pending.begin() + 5);
    check(!ranges(pending).front().safe, "unresolved historical calls are protected");
    auto orphan = input;
    orphan.erase(orphan.begin() + 4);
    check(rejects(400, [&] { ranges(orphan); }), "orphan results rejected");
    auto mismatch = input;
    mismatch[5]["type"] = "custom_tool_call_output";
    check(rejects(400, [&] { ranges(mismatch); }), "function and custom types cannot cross-match");
    check(rejects(400, [&] { ranges(json::array({{{"type", "reasoning"}, {"encrypted_content", "external"}}})); }),
          "opaque reasoning rejected");
    validate_standalone({{"model", "m"}, {"input", input}, {"store", false}}, "m");
    check(rejects(400, [&] { validate_standalone({{"model", "m"}, {"input", input}, {"store", true}}, "m"); }),
          "standalone storage rejected");
    check(rejects(400, [&] { validate_standalone({{"model", "b"}, {"input", input}}, "m"); }), "unknown model rejected");
    const Codec disabled(false);
    check(rejects(501, [&] { disabled.require(); }), "disabled codec rejects explicitly");

#ifdef G9_COMPACTION_OPENSSL
    const Codec codec(true), other_process(true);
    const auto binding = "m\nowner";
    const json item = codec.item({{"excerpts", summary(input, blocks.front())}}, "cmp_unit", binding);
    check(item["encrypted_content"].get<std::string>().find("first") == std::string::npos, "wire carries opaque content");
    const json window = json::array({input[0], input[1], input[2], item, input[6], input[7], input[8], input[9], input[10]});
    const auto rendered = model_window(window, codec, binding);
    check(rendered[0] == input[0] && rendered[1] == input[1] && rendered[4] == input[6], "instructions preserved exactly");
    check(rendered[5] == input[7] && rendered[6] == input[8] && rendered[7] == input[9], "recent call and result preserved exactly");
    check(rejects(400, [&] { codec.open(item, "m\nother"); }), "another session cannot open item");
    check(rejects(400, [&] { other_process.open(item, binding); }), "another process cannot open item");
    auto changed = item;
    changed["id"] = "cmp_other";
    check(rejects(400, [&] { codec.open(changed, binding); }), "item identity is checked");
    changed = item;
    changed["encrypted_content"] = "external-format";
    check(rejects(400, [&] { codec.open(changed, binding); }), "foreign payload rejected");
    const auto marker = codec.item({{"window", window}, {"count", input.size()},
                                    {"prefix", codec.prefix_digest(input, input.size())}}, "cmp_marker", binding);
    auto full = input;
    full.push_back(marker);
    full.push_back(msg("user", "follow-up"));
    auto expected = window;
    expected.push_back(full.back());
    check(replay_window(full, codec, binding) == expected, "full replay condenses exactly the authenticated prefix");
    check(replay_window(json::array({marker, full.back()}), codec, binding) == expected, "compact-only replay");
    // Saved history (Responses state, a WebSocket): the turn that compacted keeps an empty input and its whole output.
    const json saved = g9api::response_history(json::array(), json::array({marker, msg("assistant", "answer")}));
    json next = {{"previous_response_id", "resp_1"}, {"input", "more"}};
    g9api::response_expand(next, saved, "resp_1");
    auto resumed = window;
    resumed.push_back(msg("assistant", "answer"));
    resumed.push_back(msg("user", "more"));
    check(replay_window(next["input"], codec, binding) == resumed, "a saved compacted turn continues from its window");
    check(rejects(400, [&] { replay_window(next["input"], codec, "m\nother"); }), "and only for its own session");
    full[2]["content"] = "changed user instruction";
    check(rejects(400, [&] { replay_window(full, codec, binding); }), "prefix mismatch cannot drop user input");
    const auto second = codec.item({{"window", expected}, {"count", 2},
                                    {"prefix", codec.prefix_digest(json::array({marker, full.back()}), 2)}}, "cmp_next", binding);
    check(replay_window(json::array({marker, full.back(), second}), codec, binding) == expected, "repeated automatic compaction uses latest snapshot");
#else
    const Codec unavailable(true);
    check(rejects(501, [&] { unavailable.require(); }), "build without crypto gives explicit unsupported error");
#endif
    std::printf("%d compaction checks, %d failed\n", checks, failures);
    return failures != 0;
}

} // namespace g9compact_tests
