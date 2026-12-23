// No weights, GPU or network. Feed Ruby's actual events to the installed JS client.
#include "g9-api.h"
#include "g9-api-routes.h"
#include <iostream>
#include <stdexcept>
using namespace g9api;
static void check(bool v, const char * why) { if (!v) throw std::runtime_error(why); }

struct Router {
    std::set<std::string> paths;
    void Post(std::string path, void (*)()) { check(paths.insert(path).second, "duplicate route"); }
};

int main() {
    Router http;
    ApiRoutes<Router> routes{http};
    routes.input_tokens(+[] {});
    routes.responses(+[] {});
    check(http.paths.count("/v1/responses") && http.paths.count("/v1/responses/input_tokens"), "routes");
    json body = json::parse(R"({
        "model":"ruby","instructions":"base","store":false,"stream":true,
        "input":[{"role":"developer","content":[{"type":"input_text","text":"early"}]},
                 {"role":"user","content":"first"},{"role":"developer","content":"later"},
                 {"role":"user","content":"next"}],
        "tools":[{"type":"custom","name":"apply_patch","format":{"type":"grammar","syntax":"lark",
                  "definition":"start: \"*** Begin Patch\" BODY \"*** End Patch\""}}]})");
    const std::string patch = "*** Begin Patch\n*** Add File: sample.txt\n+hello\n*** End Patch\n";
    json names;
    auto messages = responses_to_oai(body, &names).at("messages");
    check(messages.size() == 4 && messages[0]["content"] == "base\n\nearly", "prefix");
    check(messages[1]["role"]=="user" && messages[2]["role"]=="system" && messages[2]["content"]=="later"
          && messages[3]["role"]=="user", "wrong instruction order");
    check(names["apply_patch"]["patch"] == true, "patch grammar");
    check(patch_envelope("*** Begin Patch\r\n*** Delete File: x\r\n*** End Patch"), "CRLF");
    auto id = [](const char * p) { return std::string(p) + "fixture"; };
    auto call = [](std::string input) {
        common_chat_msg_diff d;
        d.tool_call_index = 0;
        d.tool_call_delta.name = "apply_patch";
        d.tool_call_delta.id = "call_fixture";
        d.tool_call_delta.arguments = json{{"input",input}}.dump();
        return d;
    };
    for (const auto & bad : {std::string(""),patch.substr(0,26),patch+"surplus",patch+patch}) {
        RespItems x;
        x.names=names; x.new_id=id;
        x.send=[](const char * type, const json &) {
            check(std::string(type)=="response.output_item.added", "published malformed patch");
            return true;
        };
        check(x.feed(call(bad)) && x.close() && x.invalid_call, "bad patch accepted");
    }
    RespItems lost;
    lost.names=names; lost.new_id=id;
    int writes=0;
    lost.send=[&](const char *, const json &) { return ++writes < 2; };
    check(lost.feed(call(patch)) && !lost.close() && !lost.close() && !lost.emit("response.completed", json::object())
          && writes==2, "write after disconnect");
    RespItems x;
    x.new_id=id; x.names=names;
    const auto base=resp_object(body,"resp_fixture","ruby");
    x.send=[](const char * type, const json & event) {
        std::cout << "event: " << type << "\ndata: " << event.dump() << "\n\n";
        return true;
    };
    x.emit("response.created",json{{"response",base}});
    x.emit("response.in_progress",json{{"response",base}});
    auto d=call(patch);
    const auto tail=d.tool_call_delta.arguments.substr(9);
    d.tool_call_delta.arguments.resize(9);
    check(x.feed(d),"first delta");
    d.tool_call_delta.arguments=tail;
    check(x.feed(d) && x.close() && !x.invalid_call, "call not closed");
    check(x.output[0]["input"]==patch, "lossy input");
    body["input"].push_back(x.output[0]);
    body["input"].push_back(json{{"type","custom_tool_call_output"},{"call_id","call_fixture"},{"output","ok"}});
    const auto history=responses_to_oai(body).at("messages");
    check(history[5]["tool_call_id"]=="call_fixture" && history[5]["content"]=="ok" &&
          json::parse(history[4]["tool_calls"][0]["function"]["arguments"].get<std::string>())["input"]==patch, "round trip");
    const auto u=responses_usage(80,32,20,x.output);
    check(u["total_tokens"]==100 && u["input_tokens_details"]["cached_tokens"]==32, "usage");
    check(!responses_usage(5,0,3,json::array({json{{"type","reasoning"}}})).contains("output_tokens_details"), "invented count");
    x.emit("response.completed",json{{"response",resp_done(base,x.output,"completed",u)}});
}
