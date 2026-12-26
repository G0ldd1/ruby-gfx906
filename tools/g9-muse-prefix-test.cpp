#include "muse_diag.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

using namespace g9;

static void expect(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
static void parity(const MuseRun & a, const MuseRun & b) {
    expect(a.ids == b.ids && a.pending == b.pending && !a.ids.empty(), "greedy token mismatch");
}
static MuseKvPlanes planes(const char * name) {
    MuseKvPlanes p;
    std::string why;
    if (!muse_kv_planes_parse(name,&p,&why)) throw std::runtime_error(why);
    return p;
}
static MuseRun run(MuseModel & model, const MuseRunReq & req, const char * label, bool cache, int reuse) {
    setenv("G9_MUSE_PREFIX_CACHE",cache ? "1" : "0",1);
    auto result = model.run(req);
    printf("%s ctx=%d prompt=%zu reused_tokens=%d suffix_tokens=%zu prefill_s=%.6f kv_bytes=%lld free_at_head=%lld IDs",
           label,result.kv_capacity,req.ids.size(),result.reused_tokens,req.ids.size()-result.reused_tokens,
           result.prefill_s,result.kv_bytes,result.free_at_head);
    for (int id : result.ids) printf(" %d",id);
    printf(" pending=%d margin=%.17g\n",result.pending,result.pending_margin);
    expect(result.reused_tokens == reuse,"incorrect reuse boundary");
    expect(result.ids.size() == (size_t)req.max_steps,"short generation");
    return result;
}

static void capacity(MuseModel & model) {
    MuseRunReq req;
    req.ids = {1, 42, 123, 456, 789, 11, 29, 35};
    req.max_steps = 8;
    for (const char * name : {"k=f16,v=q8_0","q8_0","f16"}) {
        req.kv = planes(name);
        req.seq_cap = 8192;
        auto base = run(model,req,name,false,0);
        req.seq_cap = 524288;
        auto big = run(model,req,name,false,0);
        parity(base,big);
        expect(!memcmp(&base.pending_margin,&big.pending_margin,sizeof(double)),"pending margin mismatch");
        const long long width = req.kv.k == MuseKvKind::q8_0 ? 544 : req.kv.quantized() ? 784 : 1024;
        const long long rows = 13LL*524288 + 39LL*2048 + 2047 + 512;
        expect(big.kv_capacity == 524288 && big.kv_bytes == rows*width && big.free_at_head > 0,
               "full capacity or room mismatch");
    }
    puts("PASS full 512K allocation, IDs and pending margin");
}

static void prefix(MuseModel & model) {
    MuseRunReq req;
    req.seq_cap = 8192;
    req.max_steps = 4;
    std::mt19937 rng(125);
    for (int i = 0; i < 1040; ++i) req.ids.push_back(100 + rng()%20000);
    req.kv = planes("k=f16,v=q8_0");
    run(model,req,"cold-A",true,0);
    ++req.ids[1024];
    auto warm = run(model,req,"warm-B",true,1024);
    auto fresh = run(model,req,"fresh-B",false,0);
    parity(warm,fresh);
    printf("prefix_tokens=1024 suffix_tokens=16 fresh_prefill_s=%.6f cached_prefill_s=%.6f speedup=%.3f\n",
           fresh.prefill_s,warm.prefill_s,fresh.prefill_s/warm.prefill_s);
    auto prior = run(model,req,"seed",true,0);
    auto append = req;
    append.ids.insert(append.ids.end(),prior.ids.begin(),prior.ids.end());
    append.ids.push_back(123);
    auto continued = run(model,append,"continuation",true,1044);
    ++req.ids[0];
    auto miss = run(model,req,"different-first-token",true,0);
    parity(miss,run(model,req,"miss-control",false,0));
    parity(continued,run(model,append,"continuation-control",false,0));
    req.kv = planes("q8_0");
    while (req.ids.size() < 2096) req.ids.push_back(100 + rng()%20000);
    run(model,req,"ring-A",true,0);
    ++req.ids[2048];
    auto restored = run(model,req,"ring-B",true,2048);
    parity(restored,run(model,req,"ring-control",false,0));
    // Even a byte-identical prefix must miss after a configuration change.
    run(model,req,"config-seed",true,0);
    req.seq_cap = 4096;
    run(model,req,"bound-miss",true,0);
    req.kv = planes("f16");
    run(model,req,"plane-miss",true,0);
    setenv("G9_MUSE_FUSED_ATTN","0",1);
    run(model,req,"mode-miss",true,0);
    req.on_token = [](int32_t) { return false; };
    auto cancelled = model.run(req);
    expect(cancelled.stop == "cancelled" && cancelled.ids.empty(),"cancelled request");
    req.on_token = {};
    run(model,req,"cancel-evicted",true,0);
    puts("PASS checkpoint, continuation, miss, overwritten SWA restore and greedy controls");
}

int main(int argc, char ** argv) try {
    if (argc != 3) throw std::runtime_error("usage: g9-muse-prefix-test MODEL prefix|capacity");
    setvbuf(stdout,nullptr,_IOLBF,0);
    MuseModel model(argv[1]);
    if (!strcmp(argv[2],"prefix")) prefix(model);
    else if (!strcmp(argv[2],"capacity")) capacity(model);
    else throw std::runtime_error("unknown mode");
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
