// g9-testbed MODEL.gguf --control-port N [g9-server's own arguments]: g9-server with a scripted engine, on the CPU.
// This is the shipped server's source, included whole: its routes, request preparation, chat templates, tokenizer, reply
// parsers and streaming. Only the engine behind GenEngine::generate is replaced (fake_engine.h). Of MODEL the header is
// read (vocabulary, chat template, sizes), never the weights. Never part of the shipped server or image.
namespace g9 { void launch_vram_default() {} }   // launch_vram.cpp is not in this program: no card, nothing to set up
#include <memory>
#include <signal.h>
#include <sys/prctl.h>
struct GenEngine;
std::unique_ptr<GenEngine> g9_test_engine(const char * gguf, int n_ctx, int n_slots);
#define G9_TEST_ENGINE 1
#define main g9_server_main
#ifndef TB_SERVER   // breaks.py: a copy with a fault in it
#define TB_SERVER "../../tools/g9-server.cpp"
#endif
#include TB_SERVER
#undef main
#include "fake_engine.h"
#include "fake_plug.h"   // a made-up engine behind the plug-in point, off without G9_TOY
#include "repack.h"

// What the context fit (src/core/fit.cpp) asks of the GPU sources, for a card with 64 GB free: the estimate's exact size
// does not matter there. Model files the engine cannot load are still refused by the GGUF and config code.
namespace g9 {
V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) { return row_layout(t, K, N, n_mat); }
bool flint_is_mat(const TensorInfo & t) { return t.name.find("exps.weight") != std::string::npos || t.name.find("output.weight") != std::string::npos; }
size_t device_free_bytes() { size_t f, t; hipMemGetInfo(&f, &t); return f; }
size_t device_total_bytes() { size_t f, t; hipMemGetInfo(&f, &t); return t; }
static FitPlan some_plan() { FitPlan p{}; p.weights = p.fixed = (size_t) 1 << 30; p.per_token = 1024; hipMemGetInfo(&p.free, &p.total); return p; }
GlimmerKvMode parse_glimmer_kv(const std::string &) { return GlimmerKvMode::F16; }   // glimmer.hip's names, for a Glimmer file's start
GlimmerKvMode glimmer_kv_of(int t) { if (t == 2) throw std::runtime_error("Muse Glimmer has no tq4 cache"); return t == 1 ? GlimmerKvMode::Q8_0 : t == 3 ? GlimmerKvMode::F16_Q8 : GlimmerKvMode::F16; }
GlimmerKvMode glimmer_kv_env(int t) { return glimmer_kv_of(t); }
FitPlan Cascade::fit(const GGUFFile &, const ModelConfig &, bool) { return some_plan(); }   // the one-chat models' estimates
FitPlan NemoChonk::fit(const GGUFFile &, const NemoChonkConfig &, const std::string &, bool) { return some_plan(); }
std::string NemoChonk::find_draft(const std::string &, const NemoChonkConfig &, const std::string &) { return ""; }
FitPlan Gemma4::fit(const GGUFFile &, const Gemma4Config &, bool, const GGUFFile *) { return some_plan(); }
std::string Gemma4::find_draft(const std::string &, const Gemma4Config &, const std::string &) { return ""; }
const char * glimmer_kv_name(GlimmerKvMode) { return "f16"; }
bool BaseCache::any() { return false; }   // base_cache.cpp is not in this program: nothing to write when it stops
void BaseCache::flush_all() {}
bool kernels_match_device(int, std::string &) { return true; }   // fit.cpp asks before it plans: the stand-in card is one the build fits
}

std::unique_ptr<GenEngine> g9_test_engine(const char * gguf, int n_ctx, int n_slots) { return std::make_unique<testbed::FakeEngine>(gguf, n_ctx, n_slots); }

int main(int argc, char ** argv) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);   // a test script that is killed takes its server along
    std::vector<char *> a;
    int cport = 0;
    for (int i = 0; i < argc; ++i) {
        if (std::string(argv[i]) == "--control-port" && i + 1 < argc) cport = atoi(argv[++i]);
        else a.push_back(argv[i]);
    }
    if (cport <= 0) { fprintf(stderr, "g9-testbed: --control-port N is required\n"); return 1; }
    std::thread(testbed::control, cport).detach();
    a.push_back(nullptr);
    return g9_server_main((int) a.size() - 1, a.data());
}
