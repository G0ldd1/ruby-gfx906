#include "muse_attn_fused.h"
#include "muse_diag.h"
#include "gemm.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace g9;

template<class T> static void upload(DevBuf & dst, const std::vector<T> & v) {
    dst.alloc(v.size()*sizeof(T));
    G9_CK(hipMemcpy(dst.p,v.data(),dst.n,hipMemcpyHostToDevice));
}

struct Plane {
    DevBuf half, codes, scales;
    void init(std::mt19937 & rng, int n, bool quant) {
        std::vector<__half> data(n), scale(n/32);
        std::vector<signed char> code(n);
        for (int i = 0; i < n; ++i) {
            if (!(i%32)) scale[i/32] = __float2half(float(rng()%43)/4096);
            code[i] = int(rng()%255)-127;
            data[i] = __float2half(quant ? __half2float(scale[i/32])*code[i] : float(int(rng()%2001)-1000)/1000);
        }
        upload(half,data);
        if (quant) { upload(codes,code); upload(scales,scale); }
    }
    MusePlane view() { return {codes.p ? codes.p : half.p,scales.p}; }
};

// Uniform scores with markers either side of the exact sliding boundary.
// Use independent expectations, including the maximum kernel key extent.
static void edges(hipStream_t st, float * scratch) {
    for (int nk : {2050,524288}) {
        DevBuf q(3*4096*4), out(q.n), k(size_t(nk)*256*2), v(k.n);
        G9_CK(hipMemsetAsync(q.p,0,q.n,st));
        G9_CK(hipMemsetAsync(k.p,0,k.n,st));
        G9_CK(hipMemsetAsync(v.p,0,v.n,st));
        __half marker = __float2half(1024.f);
        int pos[] = {nk-2050,nk-2049,nk-1};
        for (int d = 0; d < 3; ++d)
            G9_CK(hipMemcpyAsync(v.as<__half>()+pos[d]*256+d,&marker,2,hipMemcpyHostToDevice,st));
        for (int win : {0,2048}) {
            muse_attn_fused(st,q.as<float>(),{k.p,nullptr},{v.p,nullptr},nullptr,
                            out.as<float>(),3,nk-3,win,scratch);
            G9_CK(hipStreamSynchronize(st));
            std::vector<float> result(3*4096);
            G9_CK(hipMemcpy(result.data(),out.p,out.n,hipMemcpyDeviceToHost));
            for (int r = 0; r < 3; ++r)
            for (int h = 0; h < 32; ++h)
            for (int d = 0; d < 128; ++d) {
                int hi = nk-2+r, lo = win ? hi-win : 0;
                float want = h<16 && d<3 && pos[d]>=lo && pos[d]<hi ? 1024.f/(hi-lo) : 0;
                float got = result[(r*32+h)*128+d];
                if (!(fabsf(got-want) <= 1e-6f*want)) throw std::runtime_error("window marker");
            }
        }
    }
    puts("PASS fused marker masks, KV head isolation, 2050 and 524288 keys");
}

static int sweep() {
    hipStream_t st;
    G9_CK(hipStreamCreateWithFlags(&st,hipStreamNonBlocking));
    int fails = 0, count = 0;
    double worst = 0, rel = 0;
    {
        Gemm gemm(st);
        std::mt19937 rng(121);
        std::vector<float> a(512*4096), b(a.size());
        for (auto & x : a) x = float(int(rng()%2001)-1000)/1000;
        for (auto & x : b) x = float(int(rng()%8001)-4000)/1000;
        DevBuf q, gate, ref(a.size()*4), out(a.size()*4), scratch(muse_attn_workspace);
        edges(st,scratch.as<float>());
        upload(q,a); upload(gate,b);
        for (int layout : {0,1,2}) {
            Plane k,v;
            k.init(rng,32768*256,layout == 2);
            v.init(rng,32768*256,layout != 0);
            for (int nk : {1,17,2047,2048,2049,2050,4096,8192,32768})
            for (int m : {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,64,512})
            for (int win : {0,2048}) {
                if (nk < m) continue;
                gemm.attn(q.as<float>(),k.half.p,v.half.p,gate.as<float>(),ref.as<float>(),
                          m,nk-m,32,2,128,1.f/sqrtf(128.f),win);
                muse_attn_fused(st,q.as<float>(),k.view(),v.view(),gate.as<float>(),out.as<float>(),
                                m,nk-m,win,scratch.as<float>());
                G9_CK(hipStreamSynchronize(st));
                int n = m*4096;
                G9_CK(hipMemcpy(a.data(),ref.p,n*4,hipMemcpyDeviceToHost));
                G9_CK(hipMemcpy(b.data(),out.p,n*4,hipMemcpyDeviceToHost));
                double err = 0, mag = 0;
                for (int i = 0; i < n; ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite");
                    err = std::max(err,std::abs(double(a[i])-b[i]));
                    mag = std::max(mag,std::abs(double(a[i])));
                }
                double r = err/std::max(1e-12,mag);
                worst = std::max(worst,err);
                rel = std::max(rel,r);
                ++count;
                if (err > 0.0006 || r > 0.002) ++fails;
                printf("layout=%d M=%d nk=%d win=%d abs=%.9g rel_inf=%.9g\n",layout,m,nk,win,err,r);
            }
        }
    }
    G9_CK(hipStreamDestroy(st));
    printf("cases=%d fails=%d max_abs=%.9g max_rel_inf=%.9g\n",count,fails,worst,rel);
    return fails != 0;
}

static int model_test(const char * path, int length) {
    MuseModel model(path);
    MuseRunReq req;
    req.max_steps = 8;
    req.seq_cap = 8192;
    std::mt19937 rng(122);
    for (int i = 0; i < length; ++i) req.ids.push_back(100 + rng()%20000);
    int fails = 0;
    if (length == 32) {
        // Prime rocBLAS and the device before the short timing comparison.
        auto warm = req;
        warm.max_steps = 1;
        setenv("G9_MUSE_FUSED_ATTN","0",1);
        model.run(warm);
        unsetenv("G9_MUSE_FUSED_ATTN");
        auto def = model.run(warm);
        if (def.note.find("fused online GQA") == std::string::npos)
            throw std::runtime_error("default dispatch");
    }
    setenv("G9_MUSE_KV_BOUNDED","1",1);
    for (const char * layout : {"f16","k=f16,v=q8_0"}) {
        std::string why;
        if (!muse_kv_planes_parse(layout,&req.kv,&why)) throw std::runtime_error(why);
        MuseRun base;
        for (int fused : {0,1}) {
            setenv("G9_MUSE_FUSED_ATTN",fused ? "1" : "0",1);
            auto run = model.run(req);
            if (fused != int(run.note.find("fused online GQA") != std::string::npos))
                throw std::runtime_error("dispatch mismatch");
            printf("prompt=%d ctx=8192 kv=%s fused=%d prefill_s=%.6f decode_tps=%.6f IDs",length,layout,
                   fused,run.prefill_s,run.ids.size()/run.decode_s);
            for (auto id : run.ids) printf(" %d",id);
            printf(" pending=%d\n",run.pending);
            if (!fused) base = run;
            else if (run.ids != base.ids || run.pending != base.pending || run.ids.size() != 8) ++fails;
        }
    }
    printf("parity failures=%d\n",fails);
    return fails != 0;
}

int main(int argc, char ** argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    return argc == 1 ? sweep() : model_test(argv[1],argc > 2 ? std::stoi(argv[2]) : 32);
} catch (const std::exception & e) {
    fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
