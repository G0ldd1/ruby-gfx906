#include "clef-options.h"
#include <iostream>
using namespace g9::clef;

static void check_options() {
    auto options=[](std::initializer_list<const char *> extra) {
        std::vector<const char *> args{"g9-server","--clef","test.gguf"};
        args.insert(args.end(),extra);
        return ServerOptions(int(args.size()),args.data());
    };
    const auto defaults=options({});
    require(defaults.host=="127.0.0.1" && defaults.port==8080 && defaults.ctx==32768, "Clef defaults");
    const auto custom=options({"--port","8086","--host","0.0.0.0","--ctx","4096","--mmproj","p","--stdin"});
    require(custom.host=="0.0.0.0" && custom.port==8086 && custom.ctx==4096 &&
            custom.projector=="p" && custom.batch, "Clef flags");
    auto invalid=[&](std::initializer_list<const char *> args) {
        try { (void)options(args); } catch (const std::invalid_argument &) { return; }
        throw std::runtime_error("accepted invalid Clef flags");
    };
    invalid({"--host"});
    invalid({"--host",""});
    invalid({"--host","--stdin"});
    invalid({"--host","bad host"});
    invalid({"--port","65536"});
    invalid({"--ctx","0"});
}

static void check_limits() {
    auto tok=[](const std::string & s){ return std::vector<int32_t>(s.begin(),s.end()); };
    Json req={{"model","clef-2"},{"state","x"},{"questions",Json::object()}};
    auto & q=req["questions"];
    auto reject=[&](const char * reason) {
        try { (void)encode(req,32768,tok); }
        catch (const std::invalid_argument & e) {
            require(std::string(e.what())==reason,"unexpected rejection");
            return;
        }
        throw std::runtime_error("accepted invalid schema");
    };
    reject("expected 1..128 questions");
    q["pick"]={{"type","choice"},{"criteria",Json::object()}};
    reject("expected choice criteria object");
    auto & choices=q["pick"]["criteria"];
    for (int i=0;i<256;++i) {
        choices[std::to_string(i)]=nullptr;
        if (i==209 || i==255) {
            auto r=encode(req,32768,tok);
            require(r.fields.at(0).spans.size()==size_t(i+1),"choice boundary");
            auto a=response(req,r,std::vector<float>(i+1,0));
            require(a.at("answers").at("pick").at("probabilities").size()==size_t(i+1),"lost option");
        }
    }
    choices["extra"]=nullptr;
    reject("maximum 256 total options");
    q.clear();
    for (int i=0;i<128;++i)
        q[std::to_string(i)]={{"type","noul"},{"criteria",{{"true","y"},{"false","n"}}}};
    auto r=encode(req,32768,tok);
    require(r.fields.size()==128 && response(req,r,std::vector<float>(256,0)).at("answers").size()==128,
            "noul boundary");
    q["0"]={{"type","score"},{"criteria",Json::array({"a","b","c"})}};
    reject("maximum 256 total options");
    q["extra"]={{"type","noul"}};
    reject("expected 1..128 questions");
}

int main() {
    check_options();
    check_limits();
    auto tok=[](const std::string & s){ return std::vector<int32_t>(s.begin(),s.end()); };
    auto req=Json::parse(R"({"model":"clef-2","state":{"z":3,"a":1},"questions":{"z":{"type":"noul"},"a":{"type":"choice","criteria":{"z":"last","b":"first"}},"s":{"type":"score","criteria":["bad","ok","good"]}}})");
    auto r=encode(req,4096,tok);
    auto text=std::string(r.ids.begin(),r.ids.end());
    require(text.find("{\"a\":1,\"z\":3}")!=std::string::npos, "state key order");
    require(r.fields.at(0).id=="z" && r.fields.at(1).keys[0]=="b", "field/option order");
    auto sp=r.fields[1].spans[0];
    require(text.substr(sp.begin,sp.end-sp.begin)==R"({"description":"first","option_id":"b"})","span");
    auto answer=response(req,r,{0,0,1,2,0,0,0}).at("answers");
    require(answer["z"]["noul"]==0.5 && answer["a"]["choice"]=="z" && answer["s"]["score"]==1,"answers");
    req["max_length"]=r.ids.size()-4;
    auto short_r=encode(req,4096,tok);
    require(short_r.kept==r.state-4 && short_r.fields[1].spans[0].begin==sp.begin-4,"truncation");
    for (auto invalid: {Json(0),Json(2),Json(-1),Json(65536),Json("16")}) {
        req["max_length"]=invalid;
        try { encode(req,4096,tok); return 1; } catch (const std::invalid_argument &) {}
    }
    const auto normal = parse_request(R"({"state":{"array":[{"label":"[[[ ]]]"}]}})");
    require(normal["state"]["array"][0]["label"] == "[[[ ]]]", "quoted brackets and regular nested records");
    for (const char * field : {"state", "instructions", "criteria"}) {
        const auto body = std::string("{\"") + field + "\":" + std::string(130, '[') + "0" +
                          std::string(130, ']') + "}";
        bool rejected = false;
        try { (void) parse_request(body); } catch (const std::invalid_argument &) { rejected = true; }
        if (!rejected) { std::cerr << "FAIL Clef parser accepted over-depth " << field << '\n'; return 1; }
    }
    std::cout << "PASS Clef parser depth limit\n";
    std::cout<<"PASS Clef-2 SystemOne schema, spans, truncation and probabilities\n";
}
