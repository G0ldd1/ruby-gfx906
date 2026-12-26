// SystemOne text/JSON records. Preserve input field order; sort keys within rendered JSON.
#pragma once
#include "../src/models/clef/clef.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace g9::clef {
using Json = nlohmann::ordered_json;
inline void require(bool ok, const char * why) {
    if (!ok) throw std::invalid_argument(why);
}
inline Json parse_request(const std::string & body) {
    constexpr int max_depth = 128;
    return Json::parse(body, [max_depth](int depth, Json::parse_event_t event, Json &) {
        if ((event == Json::parse_event_t::array_start || event == Json::parse_event_t::object_start) &&
            depth >= max_depth) {
            throw std::invalid_argument("SystemOne request is too deeply nested");
        }
        return true;
    });
}

inline std::string render(const Json & v) {
    return v.is_string() ? v.get<std::string>() : nlohmann::json(v).dump();
}
template<typename Tokenize>
Record encode(const Json & req, int capacity, Tokenize tokens, Record media={}) {
    require(req.is_object() && req.contains("state") && req.at("model").is_string(), "model and state required");
    require((!req.contains("images") && !req.contains("videos")) || !media.images.empty(), "empty media");
    const auto & questions = req.at("questions");
    require(questions.is_object() && !questions.empty() && questions.size() <= 128, "expected 1..128 questions");
    auto limit = req.value("max_length", Json(capacity));
    require(limit.is_number_integer() && limit > 0 && limit <= capacity, "invalid max_length");
    Record r{};
    r.limit = limit.get<int>();
    std::vector<int32_t> schema;
    auto add = [&](const std::string & s) {
        int start = (int)schema.size();
        auto ids = tokens(s);
        require(schema.size()+ids.size() <= (size_t)r.limit, "schema exceeds max_length");
        schema.insert(schema.end(), ids.begin(), ids.end());
        return Span{start, (int)schema.size()};
    };
    add("\n\nSCHEMA FIELDS:\n");
    int count = 0;
    for (auto it = questions.begin(); it != questions.end(); ++it) {
        auto & q = it.value();
        Field f{};
        f.id = it.key();
        f.kind = q.at("type").get<std::string>();
        require(!f.id.empty() && (f.kind=="noul" || f.kind=="choice" || f.kind=="score"), "invalid question");
        f.type = f.kind=="noul" ? 0 : f.kind=="choice" ? 1 : 2;
        add("\nFIELD " + std::to_string(r.fields.size()+1) + "\nID: " + f.id + "\nTYPE: " + f.kind + "\nINSTRUCTION: ");
        auto instructions = q.value("instructions", Json(nullptr));
        f.instruction = add(instructions.is_null() || instructions=="" ? f.id : render(instructions));
        require(f.instruction.end>f.instruction.begin, "empty instruction");
        add("\nALLOWED OPTIONS:\n");
        auto option = [&](std::string key, const Json & desc) {
            require(++count <= 256, "maximum 256 total options");
            add("OPTION " + std::to_string(f.keys.size()+1) + ": ");
            Json sem = {{"option_id",key}};
            if (!desc.is_null()) sem["description"] = desc;
            f.keys.push_back(key);
            f.spans.push_back(add(render(sem)));
            add("\n");
        };
        auto c = q.value("criteria", Json(nullptr));
        if (f.type==0) {
            if (c.is_null()) c = Json::object();
            require(c.is_object(), "expected noul criteria object");
            option("true", c.value("true",Json("The proposition is true or the answer is yes.")));
            option("false", c.value("false",Json("The proposition is false or the answer is no.")));
        } else if (f.type==1) {
            require(c.is_object() && !c.empty(), "expected choice criteria object");
            std::vector<std::string> keys;
            for (auto i=c.begin();i!=c.end();++i) keys.push_back(i.key());
            std::sort(keys.begin(),keys.end());
            for (const auto & k:keys) option(k,c.at(k));
        } else {
            require(c.is_array() && !c.empty(), "expected score criteria array");
            for (size_t i=0;i<c.size();++i) option(std::to_string(i),c.at(i));
        }
        add("END FIELD\n");
        r.fields.push_back(std::move(f));
    }
    r.ids = tokens("<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n");
    auto suffix = tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:");
    for (auto & im:media.images) im.at+=int(r.ids.size());
    r.images=std::move(media.images);
    r.ids.insert(r.ids.end(),media.ids.begin(),media.ids.end());
    int room = r.limit - int(r.ids.size()+suffix.size()+schema.size());
    require(room>=0, "schema exceeds max_length");
    auto state = tokens(render(req.at("state")));
    r.state = (int)state.size();
    r.kept = std::min(room,r.state);
    r.ids.insert(r.ids.end(), state.begin(), state.begin()+r.kept);
    int offset = (int)r.ids.size();
    auto shift = [offset](Span & s) { s.begin+=offset; s.end+=offset; };
    for (auto & f:r.fields) {
        shift(f.instruction);
        for (auto & s:f.spans) shift(s);
    }
    r.ids.insert(r.ids.end(),schema.begin(),schema.end());
    r.ids.insert(r.ids.end(),suffix.begin(),suffix.end());
    return r;
}

inline Json response(const Json & req, const Record & r, const std::vector<float> & logits) {
    Json answers = Json::object();
    size_t offset=0;
    auto rounded=[](double v){ return std::nearbyint(v*10000)/10000; };
    for (auto & f:r.fields) {
        size_t n=f.keys.size();
        if (offset+n>logits.size()) throw std::runtime_error("missing decision scores");
        auto v=logits.data()+offset;
        size_t best=std::max_element(v,v+n)-v;
        double sum=0,score=0;
        for (size_t i=0;i<n;++i) sum+=std::exp(double(v[i])-v[best]);
        if (!std::isfinite(sum)) throw std::runtime_error("invalid decision scores");
        Json a={{"type",f.kind}};
        if (f.type==0) a["noul"]=rounded(std::exp(double(v[0])-v[best])/sum);
        else {
            a["confidence"]=rounded(1/sum);
            for (size_t i=0;i<n;++i) {
                double p=std::exp(double(v[i])-v[best])/sum;
                a["probabilities"][f.keys[i]]=rounded(p);
                score+=i*p;
                if (f.type==2) a["legend"][f.keys[i]]=req.at("questions").at(f.id).at("criteria").at(i);
            }
            if (f.type==1) a["choice"]=f.keys[best];
            else a["score"]=rounded(score);
        }
        answers[f.id]=a;
        offset+=n;
    }
    if (offset!=logits.size()) throw std::runtime_error("unexpected decision scores");
    return {{"model",req.at("model")},{"answers",answers},{"usage",{
        {"input_tokens",r.ids.size()},{"output_tokens",0},{"state_tokens",r.state},{"state_tokens_kept",r.kept},
        {"dropped_state_tokens",r.state-r.kept},{"truncated",r.kept<r.state},{"max_length",r.limit}}}};
}
}
