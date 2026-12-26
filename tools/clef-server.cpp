// g9-server --clef MODEL.gguf [--host H] [--ctx N] [--port N]. Experimental service (loopback by default).
#include "clef-options.h"
#include "qwen35.h"
#include "text.h"
#include "vision.h"
#include "chat.h"
std::string b64_decode(const std::string &);
#include "httplib.h"
#include <iostream>
#include <mutex>
namespace g9::clef {
// Media are inline base64 only. Never open a path or fetch a user-supplied URL.
static Record media_rows(const Json & req, Vision * vision, int ctx) {
    Record out{};
    std::vector<VisionMedia> media;
    std::string markers;
    for (std::string key: {"images","videos"}) {
        if (!req.contains(key)) continue;
        require(vision && req.at(key).is_array(), "media arrays require --mmproj");
        for (const auto & item:req.at(key)) {
            require(item.is_string() && media.size()<8,"expected up to eight inline media items");
            auto data=item.get<std::string>();
            bool video=key=="videos";
            auto pos=data.find(";base64,");
            if (data.rfind("data:",0)==0) {
                require(pos!=std::string::npos && data.rfind(video?"data:video/":"data:image/",0)==0,"bad media data URL");
                data.erase(0,pos+8);
            }
            require(!data.empty() && data.size()<=4*1024*1024, "invalid media size");
            VisionMedia m{};
            m.bytes=b64_decode(data);
            m.video=video;
            media.push_back(std::move(m));
            markers+=vision->marker();
        }
    }
    if (media.empty()) return out;
    common_chat_params prompt{};
    prompt.prompt=common_chat_prompt(markers+"\n");
    vision->video_budget=std::max(1,ctx-512);
    auto segments=vision->segments(prompt,media,2048);
    for (auto & seg:segments) {
        if (seg.image) {
            const int64_t n=int64_t(seg.nx)*seg.ny;
            require(!seg.seq && n>0 && n<=ctx-int(out.ids.size()),"unsupported grid or image exceeds context");
            out.images.push_back({int(out.ids.size()),seg.nx,seg.ny,std::move(seg.embd)});
            out.ids.insert(out.ids.end(),size_t(n),-1);
        } else out.ids.insert(out.ids.end(),seg.toks.begin(),seg.toks.end());
    }
    return out;
}
static int run(int argc,char ** argv) {
    const ServerOptions opts(argc,argv);
    const auto & ctx=opts.ctx;
    const auto & projector=opts.projector;
    if (opts.batch) micro();
    for (const char * key: {"G9_RSPLIT","G9_SPLIT","G9_TSPLIT","G9_LAYERS"})
        if (getenv(key) && *getenv(key)) throw std::invalid_argument("single complete Clef trunk required");
    GGUFFile file;
    file.open(argv[2]);
    auto mc=load_clef_config(file);
    Text text(argv[2]);
    std::unique_ptr<Vision> vision;
    if (!projector.empty()) {
        vision=std::make_unique<Vision>(projector,text);
        std::cerr<<"Clef vision backend "<<vision->encoder_backend()<<", video "<<vision->video()<<std::endl;
    }
    QwenOptions o;
    o.n_ctx=ctx;
    o.load_mtp=false;
    Qwen35 trunk(file,mc.qwen,o);
    Head head(file);
    std::mutex mutex;
    auto handle=[&](const std::string & line) {
        std::lock_guard<std::mutex> lock(mutex);
        auto req = parse_request(line);
        Record media{};
        try { media=media_rows(req,vision.get(),ctx); }
        catch(const std::runtime_error & e) { throw std::invalid_argument(e.what()); }
        auto record=encode(req,ctx,[&](const std::string & s){return text.tokenize(s,false,true);},std::move(media));
        return response(req,record,head.score(trunk,record)).dump();
    };
    if(opts.batch) {
        std::string line;
        try {
            while(std::getline(std::cin,line)) std::cout<<handle(line)<<std::endl;
        } catch (const std::exception &) {
            std::cerr<<"Clef: SystemOne record failed\n";
            return 1;
        }
        return 0;
    }
    httplib::Server http;
    http.set_payload_max_length(4*1024*1024);
    http.Get("/health",[](const auto &,auto & res){res.set_content("{\"status\":\"ok\"}","application/json");});
    http.Post("/v1/systemone",[&](const httplib::Request & req,httplib::Response & res) {
        try { res.set_content(handle(req.body),"application/json"); return; }
        catch (const Json::exception &) {
            std::cerr<<"Clef reject: invalid JSON record\n";
            res.status=400;
        }
        catch (const std::invalid_argument & e) {
            std::cerr<<"Clef reject: invalid SystemOne request\n";
            res.status=400;
            res.set_content(Json{{"error",e.what()}}.dump(),"application/json");
            return;
        }
        catch (const std::exception &) {
            std::cerr<<"Clef: decision failed\n";
            res.status=500;
            res.set_content("{\"error\":\"decision failed\"}","application/json");
            return;
        }
        res.set_content("{\"error\":\"invalid SystemOne request\"}","application/json");
    });
    return http.listen(opts.host,opts.port) ? 0 : 1;
}
}
int clef_main(int argc,char ** argv) {
    try { return g9::clef::run(argc,argv); }
    catch(const std::exception & e) { std::cerr<<"Clef: "<<e.what()<<std::endl; return 1; }
}
