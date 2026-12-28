// Included by g9-api-test. Also runnable without a server, model or linker dependencies.
#pragma once
#include "g9-api.h"
#include "response_state.h"
#include <atomic>
#include <vector>

inline void test_response_state() {
    using namespace g9api;
    using Clock = std::chrono::steady_clock;
    auto now = Clock::time_point{};
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("response state regression"); };
    auto rejects = [&](int status, auto fn) {
        try { fn(); } catch (const StateError &e) { check(e.status == status); return; }
        throw std::runtime_error("state error expected");
    };
    const std::string a(64, 'a'), b(64, 'b');
    ResponseState::Limits limits;
    limits.entries = 3;
    limits.session_entries = 2;
    limits.session_bytes = 8192;
    ResponseState state(true, limits, [&] { return now; });
    ResponseState off(false);
    json root = {{"input","hello"},{"instructions","old"},{"store",true}};
    check(!off.begin(root,"").store && root.at("input") == "hello");
    json plain = {{"input","x"}};
    check(!state.begin(plain,"").store);
    check(!state.begin(root,"").store);   // no session: answered, not stored
    rejects(400,[&]{ json chain={{"input","x"},{"previous_response_id","resp_first"}}; state.begin(chain,""); });
    rejects(400,[&]{ state.begin(root,"short"); });
    for (auto bad : {json{{"store",1}}, json{{"store",true},{"input","x"},{"background",true}},
                     json{{"input","x"},{"previous_response_id",12}}, json{{"store",true},{"input","x"},{"conversation","id"}}})
        rejects(400,[&]{ state.begin(bad,a); });
    auto t = state.begin(root,a);
    auto base = resp_object(root,"resp_first","m");
    state.decorate(t,base);
    check(base.at("store")==true && base.at("previous_response_id").is_null());
    const auto output = json::parse(R"([
        {"type":"reasoning","content":[{"type":"reasoning_text","text":"r"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]},
        {"type":"function_call","call_id":"c1","namespace":"ns","name":"lookup","arguments":"{ \"x\": 1 }"},
        {"type":"custom_tool_call","call_id":"c2","name":"patch","input":"raw"}])");
    auto final = resp_done(base,output,"completed",json{{"input_tokens",7}});
    rejects(500,[&]{state.finish(t,resp_done(base,output,"failed",nullptr));});
    rejects(404,[&]{state.get(a,"resp_first");});
    state.finish(t,final);
    check(state.get(a,"resp_first")==final);
    rejects(409,[&]{state.finish(t,final);});
    rejects(404,[&]{state.get(b,"resp_first");});
    rejects(404,[&]{state.erase(b,"resp_first");});
    json child = json::parse(R"({"previous_response_id":"resp_first","instructions":"new","input":[
        {"type":"function_call_output","call_id":"c1","output":"yes"},
        {"type":"custom_tool_call_output","call_id":"c2","output":"ok"}]})");
    rejects(404,[&]{state.begin(child,b);});
    auto ws = child;
    auto history = response_history("hello",output);
    rejects(404,[&]{response_expand(ws,history,"resp_other");});
    response_expand(ws,history,"resp_first");
    auto next = state.begin(child,a);
    check(ws==child && !next.store && !child.contains("previous_response_id"));
    auto msg = responses_to_oai(child).at("messages");
    check(msg.size()==5 && msg[0]["content"]=="new" && msg[1]["content"]=="hello");
    check(msg[2]["reasoning_content"]=="r" && msg[2]["content"]=="answer");
    check(msg[2]["tool_calls"][0]["function"]["name"]=="ns__lookup");
    check(msg[2]["tool_calls"][0]["function"]["arguments"]==output[2]["arguments"]);
    check(msg[2]["tool_calls"][1]["id"]=="c2" && msg[3]["tool_call_id"]=="c1" && msg[4]["content"]=="ok");
    auto no_save=resp_object(child,"resp_child","m");
    state.decorate(next,no_save);
    check(no_save["previous_response_id"]=="resp_first" && no_save["store"]==false);
    state.finish(next,resp_done(no_save,json::array(),"completed",nullptr));
    rejects(404,[&]{state.get(a,"resp_child");});
    json cont={{"input","more"},{"previous_response_id","resp_first"},{"store",true}};
    auto after=state.begin(cont,a);
    auto saved=resp_object(cont,"resp_second","m");
    state.decorate(after,saved);
    auto done=resp_done(saved,json::array(),"completed",nullptr);
    state.finish(after,done);
    json third={{"input","again"},{"previous_response_id","resp_second"}};
    state.begin(third,a);
    check(third["input"].size()==7 && third["input"][5]["content"]=="more" && third["input"][6]["content"]=="again");
    check(third["input"][3]["arguments"]==output[2]["arguments"]);
    check(responses_to_oai(cont)["messages"][0]["role"]=="user");
    check(state.erase(a,"resp_first")["deleted"]==true);
    check(state.get(a,"resp_second")==done);
    rejects(404,[&]{state.finish(after,final);});
    rejects(404,[&]{state.erase(a,"resp_first");});
    auto save=[&](const std::string &owner,const std::string &id) {
        auto request=root;
        auto turn=state.begin(request,owner);
        auto obj=resp_object(request,id,"m");
        state.decorate(turn,obj);
        state.finish(turn,resp_done(obj,json::array(),"incomplete",nullptr));
    };
    save(a,"resp_1"); save(a,"resp_0"); state.get(a,"resp_0"); state.get(a,"resp_1"); save(a,"resp_2");
    rejects(404,[&]{state.get(a,"resp_0");});   // the one used longest ago goes
    save(a,"resp_3");
    rejects(404,[&]{state.get(a,"resp_1");});
    check(state.get(a,"resp_2")["status"]=="incomplete" && state.get(a,"resp_3")["id"]=="resp_3");
    save(b,"resp_4"); save(b,"resp_5");
    rejects(404,[&]{state.get(a,"resp_2");});
    auto huge=final; huge["metadata"]=std::string(9000,'x');
    rejects(413,[&]{state.finish(t,huge);});
    check(state.get(a,"resp_3")["id"]=="resp_3");
    now += limits.ttl / 2;
    state.get(a,"resp_3");
    now += limits.ttl / 2;
    check(state.get(a,"resp_3")["id"]=="resp_3");   // reading renews it
    now += limits.ttl;
    rejects(404,[&]{state.get(a,"resp_3");});
    std::atomic<int> winners{0}, conflicts{0};
    std::vector<std::thread> threads;
    for(int i=0;i<8;i++) threads.emplace_back([&]{
        try { state.finish(t,final); ++winners; }
        catch(const StateError &e) { if(e.status==409) ++conflicts; }
    });
    for(auto &thread:threads) thread.join();
    check(winners==1 && conflicts==7 && state.get(a,"resp_first")==final);
    limits.bytes=final.dump().size()+t.input.dump().size()+a.size()+std::string("resp_first").size();
    ResponseState bounded(true,limits,[&]{return now;});
    bounded.finish(t,final);
    auto other=t;
    other.session=b;
    bounded.finish(other,final);
    rejects(404,[&]{bounded.get(a,"resp_first");});
    check(bounded.get(b,"resp_first")==final);
    json over={{"input",std::string(9000,'x')},{"store",true}};
    rejects(413,[&]{state.begin(over,a);});
    over={{"input",std::string(3000,'x')},{"instructions",std::string(3000,'x')},{"tools",json::array({std::string(3000,'x')})},{"store",true}};
    rejects(413,[&]{state.begin(over,a);});   // before the reply is generated
    ResponseState live(true);
    live.finish(t,final);
    check(live.get(a,"resp_first")==final);
}
