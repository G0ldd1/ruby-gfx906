#pragma once
#include <string>
#include <vector>
#include <cstdint>
namespace g9 {
class Qwen35;
class GGUFFile;
namespace clef {
struct Span { int begin, end; };
struct Field {
    std::string id, kind;
    int type;
    Span instruction;
    std::vector<Span> spans;
    std::vector<std::string> keys;
};
struct Image {
    int at,nx,ny;
    std::vector<float> rows;
};
struct Record {
    std::vector<Image> images;
    std::vector<int32_t> ids;
    std::vector<Field> fields;
    int state, kept, limit;
};
void micro();
class Head {
    struct Impl;
    Impl * impl;
public:
    explicit Head(const GGUFFile &);
    ~Head();
    Head(const Head &) = delete;
    Head & operator=(const Head &) = delete;
    std::vector<float> score(Qwen35 &, const Record &);
};
}
}
