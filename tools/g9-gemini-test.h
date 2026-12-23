// Shared by g9-api-test and its model-free standalone subset.
#pragma once
#include "g9-gemini.h"
#include <cstdio>

namespace g9gemini {
template<class Check>
inline void test(Check check) {
    auto bad = [&](auto fn, const char * name) {
        try { fn(); } catch (const std::exception &) { check(true, name); return; }
        check(false, name);
    };
    auto base = json::parse(R"({"contents":[{"parts":[{"text":"hi"}]}]})");
    auto translate = [](json b){return request(std::move(b),"ruby",false,false);};
    auto plain = translate(base);
    check(plain["messages"].size()==1 && plain["messages"][0]["role"]=="user" &&
          plain["messages"][0]["content"]=="hi" && !plain.contains("temperature"),"gemini.default template and sampling");
    check(path("/v1beta/models") && path("/v1beta/models/ruby:countTokens") && !path("/v1/models") &&
          !path("/v1beta/modelsx") && !path("/v1/responses"), "gemini.auth scope");
    check(model("ruby",4096)["name"]=="models/ruby" && model("ruby",4096)["inputTokenLimit"]==4096, "gemini.discovery");
    check(error(401,"denied")["error"]["status"]=="UNAUTHENTICATED" &&
          error(404,"missing")["error"]["code"]==404,"gemini.error format");
    json b = base;
    b["system_instruction"] = json::parse(R"({"parts":[{"text":"one"},{"text":"two"}]})");
    b["generationConfig"] = json::parse(R"({"temperature":0,"topP":0.8,"topK":30,"maxOutputTokens":12,
        "stopSequences":["end"],"thinkingConfig":{"thinkingBudget":0}})");
    auto chat = request(b,"ruby",false,true);
    check(chat["stream"] && chat["messages"][0]["content"]=="one\ntwo" && chat["messages"].size()==2 &&
          chat["top_k"]==30 && chat["max_tokens"]==12 && chat["stop"][0]=="end" && chat["enable_thinking"]==false,
          "gemini.system, stop, stream and budget");
    auto nested = request({{"generateContentRequest",b}},"ruby",true,false);
    check(nested==translate(b), "gemini.count and generation share template");
    bad([&]{request({{"generateContentRequest",b},{"contents",base["contents"]}},"ruby",true,false);},"gemini.ambiguous count");
    b["generationConfig"] = json::parse(R"({"responseMimeType":"application/json","responseSchema":{
        "type":"OBJECT","properties":{"user_name":{"type":"STRING"}},"required":["user_name"]}})");
    check(translate(b)["response_format"]["json_schema"]["schema"]["properties"]["user_name"]["type"]=="string",
          "gemini.schema types preserve names");
    b = base;
    b["tools"] = json::parse(R"([{"function_declarations":[{"name":"city","parameters":{"type":"OBJECT",
        "properties":{"zip_code":{"type":"INTEGER"}}}},{"name":"time"}]}])");
    b["toolConfig"] = json::parse(R"({"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["time"]}})");
    auto history = json::parse(R"([{"role":"model","parts":[{"text":"Checking"},{"functionCall":{"id":"a","name":"city","args":{"zip_code":123}}},
        {"functionCall":{"id":"b","name":"time"}}]},{"role":"user","parts":[{"functionResponse":{"id":"b","name":"time","response":{"when":"now"}}},
        {"functionResponse":{"id":"a","name":"city","response":{"result":false}}}]}])");
    for (auto & item : history) b["contents"].push_back(item);
    auto t = translate(b);
    check(t["tools"].size()==1 && t["tools"][0]["function"]["name"]=="time" && t["tool_choice"]=="required",
          "gemini.ANY filters declarations");
    check(t["messages"][1]["tool_calls"][0]["function"]["arguments"]==R"({"zip_code":123})" &&
          t["messages"][2]["tool_call_id"]=="b" && t["messages"][3]["content"]==R"({"result":false})",
          "gemini.parallel history and typed args");
    b["contents"][2]["parts"][0]["functionResponse"]["id"]="bad";
    bad([&]{translate(b);},"gemini.unmatched result");
    b = base;
    b["contents"][0]["parts"].push_back(json::parse(R"({"inline_data":{"mime_type":"image/png","data":"YWJj"}})"));
    check(translate(b)["messages"][0]["content"][1]["image_url"]["url"]=="data:image/png;base64,YWJj","gemini.inline data only");
    for (const char * part : {R"({"fileData":{"fileUri":"https://invalid.example/"}})", R"({"text":"a","inlineData":{}})",
           R"({"inlineData":{"mimeType":"image/png","data":"http://host/"}})", R"({"inlineData":{"mimeType":"audio/wav","data":"YQ=="}})",
           R"({"functionResponse":{"name":"f","response":{}}})", R"({"text":42})"}) {
        b["contents"][0]["parts"][1]=json::parse(part);
        bad([&]{translate(b);},"gemini.invalid, mixed or remote part");
    }
    for (const char * ext : {R"({"tools":[{"googleSearch":{}}]})",R"({"safetySettings":[]})",R"({"cachedContent":"x"})",
             R"({"model":"other"})",R"({"generationConfig":{"candidateCount":2}})",R"({"generationConfig":{"temperature":-1}})",
             R"({"generationConfig":{"maxOutputTokens":4294967297}})",R"({"generationConfig":{"maxOutputTokens":1,"max_output_tokens":2}})",
             R"({"toolConfig":{"functionCallingConfig":{"mode":"ANY"}}})"}) {
        b=base;
        b.update(json::parse(ext));
        bad([&]{translate(b);},"gemini.unsupported setting");
    }
    json m = {{"content","ok"},{"reasoning_content","private"},{"tool_calls",t["messages"][1]["tool_calls"]}};
    CallPolicy filtered(t);
    bad([&]{final("ruby","r",m,false,"stop",7,5,filtered);},"gemini.undeclared call");
    bad([&]{final("ruby","r",plain,true,"stop",7,5,filtered);},"gemini.missing required call");
    b=base;
    b["generationConfig"]={{"responseModalities",json::array({"TEXT"})}};
    check(translate(b)==plain,"gemini.TEXT accepted");
    b["generationConfig"]["responseModalities"][0]="IMAGE";
    bad([&]{translate(b);},"gemini.no image output");
    t["tools"].push_back(json::parse(R"({"function":{"name":"city"}})"));
    t["tool_choice"]="none";
    bad([&]{final("ruby","r",m,true,"stop",7,5,CallPolicy(t));},"gemini.NONE denies calls");
    t["tool_choice"]="auto";
    CallPolicy policy(t);
    auto whole = final("ruby","r",m,false,"stop",7,5,policy);
    auto stream = final("ruby","r",m,true,"stop",7,5,policy);
    auto truncated = final("ruby","r",m,true,"length",7,5,policy);
    check(whole["candidates"][0]["content"]["parts"][1]["functionCall"]["args"]["zip_code"]==123 &&
          stream["candidates"][0]["content"]["parts"].size()==2 && dump(whole).find("private")==string::npos,
          "gemini.whole calls once, no reasoning leak");
    check(whole["usageMetadata"]["totalTokenCount"]==12 && stream["candidates"][0]["finishReason"]=="STOP" &&
          truncated["candidates"][0]["finishReason"]=="MAX_TOKENS" && dump(truncated).find("functionCall")==string::npos,
          "gemini.usage and interruption");
    check(delta("ruby","r","hi")["candidates"][0]["content"]["parts"][0]["text"]=="hi","gemini.text delta");
    m["tool_calls"][0]["function"]["arguments"]="{";
    bad([&]{final("ruby","r",m,true,"stop",7,5,policy);},"gemini.no broken JSON call");
}
} // namespace g9gemini
#ifdef G9_GEMINI_STANDALONE
int main() {
    int n=0, failed=0;
    g9gemini::test([&](bool ok, const char * label) { ++n; if (!ok) { ++failed; std::fprintf(stderr,"FAIL %s\n",label); } });
    std::printf("Gemini: %d checks, %d failed\n",n,failed);
    return failed ? 1 : 0;
}
#endif
