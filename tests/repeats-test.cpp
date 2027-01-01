// CPU test of GGUFFile::repeats(): which tensors of a model that runs layers more than once share one copy.
#include "gguf_file.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
using namespace g9;
static int bad = 0, n = 0;
static void ok(bool v, const char * what) { ++n; if (!v) { ++bad; printf("FAIL %s\n", what); } }

// blocks of two tensors: seeds[i] decides block i's bytes; flip: one byte at the very end of block `flip`'s matrix differs
static std::string write_model(const char * arch, const std::vector<int> & seeds, int flip, int other_type) {
    char path[] = "/tmp/g9-repeats-XXXXXX";
    const int fd = mkstemp(path); if (fd < 0) { perror("mkstemp"); exit(2); } close(fd);
    ggml_init_params ip{(size_t) 64 << 20, nullptr, false};
    ggml_context * c = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), (uint32_t) seeds.size());
    for (int i = 0; i < (int) seeds.size(); ++i) {
        ggml_tensor * t = ggml_new_tensor_2d(c, i == other_type ? GGML_TYPE_F16 : GGML_TYPE_F32, i == other_type ? 256 : 128, 130);   // above 64 KiB
        ggml_tensor * s = ggml_new_tensor_1d(c, GGML_TYPE_F32, 32);                  // below it: never shared
        ggml_set_name(t, ("blk." + std::to_string(i) + ".w.weight").c_str());
        ggml_set_name(s, ("blk." + std::to_string(i) + ".norm.weight").c_str());
        uint8_t * p = (uint8_t *) t->data;
        for (size_t k = 0; k < ggml_nbytes(t); ++k) p[k] = (uint8_t) (k * 7 + k / 251 + seeds[i] * 31);
        if (i == flip) p[ggml_nbytes(t) - 1] ^= 1;
        memset(s->data, 0, ggml_nbytes(s));
        gguf_add_tensor(g, t); gguf_add_tensor(g, s);
    }
    if (!gguf_write_to_file(g, path, false)) { printf("cannot write %s\n", path); exit(2); }
    gguf_free(g); ggml_free(c);
    return path;
}

int main(int argc, char ** argv) {
    unsetenv("G9_SHARE_LAYERS");
    if (argc == 2) {   // a real file: what would be shared
        GGUFFile f; f.open(argv[1]);
        size_t b = 0; for (auto & r : f.repeats()) b += f.at(r.first).nbytes;
        printf("%zu tensors share a copy, %.2f GB\n", f.repeats().size(), b / 1e9);
        return 0;
    }
    std::vector<int> seeds;   // Agnes's order, with the draft block
    for (int i = 0; i < 48; ++i) seeds.push_back(i < 20 ? i : i < 28 ? 16 + i % 4 : i - 8);
    seeds.push_back(100);
    {
        const auto p = write_model("qwen4exp", seeds, -1, -1); GGUFFile f; f.open(p);
        const auto & r = f.repeats();
        bool right = r.size() == 8;
        for (int i = 20; i < 28; ++i) { auto it = r.find("blk." + std::to_string(i) + ".w.weight"); right &= it != r.end() && it->second == "blk." + std::to_string(16 + i % 4) + ".w.weight"; }
        ok(right, "the eight repeats, each to its first run"); ok(&f.repeats() == &r, "found once");
        setenv("G9_SHARE_LAYERS", "0", 1); ok(f.repeats().empty(), "G9_SHARE_LAYERS=0"); unsetenv("G9_SHARE_LAYERS");
        f.stacked_adapters = true; ok(f.repeats().empty(), "not with an adapter"); f.stacked_adapters = false;
        f.planned_type["blk.20.w.weight"] = GGML_TYPE_Q8_0; ok(f.repeats().empty(), "not with a planned adapter");
        remove(p.c_str());
    }
    { const auto p = write_model("qwen4exp", seeds, 21, -1); GGUFFile f; f.open(p); ok(f.repeats().size() == 7 && !f.repeats().count("blk.21.w.weight"), "one byte apart is another tensor"); remove(p.c_str()); }
    { const auto p = write_model("qwen4exp", seeds, -1, 24); GGUFFile f; f.open(p); ok(f.repeats().size() == 7 && !f.repeats().count("blk.24.w.weight"), "another type or shape is another tensor"); remove(p.c_str()); }
    { const auto p = write_model("qwen35", seeds, -1, -1); GGUFFile f; f.open(p); ok(f.repeats().empty(), "other models are left alone"); remove(p.c_str()); }
    { const auto p = write_model("qwen4exp", std::vector<int>(41, 3), -1, -1); GGUFFile f; f.open(p); ok(f.repeats().empty(), "Qwen4-35B-A3B is left alone"); remove(p.c_str()); }
    printf("%s repeats-test: %d checks, %d failed\n", bad ? "FAIL" : "PASS", n, bad);
    return bad != 0;
}
