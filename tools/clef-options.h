#pragma once
#include "clef-api.h"
#include <charconv>

namespace g9::clef {
struct ServerOptions {
    int ctx=32768, port=8080;
    std::string host="127.0.0.1";
    std::string projector;
    bool batch=false;

    ServerOptions(int argc, const char * const * argv) {
        require(argc>=3,"usage: g9-server --clef MODEL.gguf [--host H] [--ctx N] [--port N] [--stdin]");
        for (int i=3;i<argc;++i) {
            std::string flag=argv[i];
            if (flag=="--stdin") batch=true;
            else if (flag=="--mmproj" && i+1<argc) projector=argv[++i];
            else if (flag=="--ctx" && i+1<argc) ctx=number(argv[++i],32768);
            else if (flag=="--port" && i+1<argc) port=number(argv[++i],65535);
            else if (flag=="--host" && i+1<argc) {
                host=argv[++i];
                require(!host.empty() && host.front()!='-' && host.find_first_of(" \t\r\n")==std::string::npos, "invalid host");
            }
            else throw std::invalid_argument("unknown or incomplete option: "+flag);
        }
    }

private:
    static int number(const std::string & s, int maximum) {
        int value=0;
        auto p=std::from_chars(s.data(),s.data()+s.size(),value);
        require(p.ec==std::errc{} && p.ptr==s.data()+s.size() && value>0 && value<=maximum,"invalid numeric flag");
        return value;
    }
};
}
