"""Compile the Qwen fit/admission functions with fake HIP memory and pre-sized tensors."""
from pathlib import Path
import argparse
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path)
parser.add_argument('--dry-run', action='store_true')
args = parser.parse_args()
core = root/'src/core'
src = (core/'fit.cpp').read_text()
# Keep fit_qwen_est, both split branches, FitPlan and fit_ctx verbatim.
src = src[src.index('namespace g9 {'):src.index('FitPlan fit_flint(')] + src[src.index('int fit_ctx('):src.index('void vram_limit_from_env(')]
src = src[:src.index('static size_t mat_bytes(')] + src[src.index('FitPlan fit_qwen('):]
shim = r"""
#include "fit.h"
#include "split_plan.h"
#include "tsplit_cut.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace g9 {
GGUFFile::~GGUFFile() = default;
void GGUFFile::open(const std::string &, bool) { std::abort(); }
const TensorInfo *GGUFFile::find(const std::string &s) const {
    for (auto &t : tensors()) if (t.name==s) return &t;
    return nullptr;
}
// nbytes is the whole matrix; a cut one has fewer elements in ne
static size_t mat_bytes(const TensorInfo &t) {
    const int64_t whole = 512 * 2048 * (t.n_dims == 3 ? 256 : 1), n = t.ne[0] * t.ne[1] * (t.n_dims == 3 ? t.ne[2] : 1);
    return t.n_dims ? (size_t) ((double) t.nbytes * n / whole) : t.nbytes;
}
static bool kernels_match_device(int, std::string &) { return true; }
static size_t q8_bytes(int64_t k) { return k/32*36; }
static int dev=0;
static int ndev=2;
static size_t avail[4];
static void hipGetDevice(int *d) { *d=dev; }
static void hipSetDevice(int d) { dev=d; }
static void hipGetDeviceCount(int *n) { *n=ndev; }
static size_t device_free_bytes() { return avail[dev]; }
static size_t device_total_bytes() { return avail[dev]; }
#define G9_CK(x) x
}
"""
cases = r"""
}
using namespace g9;
int main() {
    for(auto k:{"G9_SPLIT","G9_TSPLIT","G9_RSPLIT","G9_KV_HOST","G9_FIT_QSA","G9_QSA_QG"}) unsetenv(k);
    QwenConfig c;
    c.qwen4=c.moe=true; c.n_layer=40; c.n_layer_all=41; c.n_embd=2048;
    c.n_head=16; c.n_head_kv=2; c.head_dim=256; c.n_ff=c.expert_ff=512;
    c.ssm_v_heads=32; c.ssm_k_heads=16; c.ssm_state=128; c.ssm_inner=4096; c.ssm_conv=4;
    c.n_expert=256; c.n_expert_used=8; c.idx_pool=4; c.idx_dim=128;
    for(int i=0;i<41;++i) c.role.push_back(i<40 && i%4!=3 ? LayerRole::Recurrent : LayerRole::Attention);
    GGUFFile f;
    auto &ts=const_cast<std::vector<TensorInfo>&>(f.tensors());
    TensorInfo t{}; t.name="blk.0.ffn_down_exps.weight"; t.nbytes=24000000000ULL; t.n_dims=3; t.ne[0]=512; t.ne[1]=2048; t.ne[2]=256; ts.push_back(t);
    t.name="blk.0.ffn_down_shexp.weight"; t.nbytes=1600000000; t.n_dims=2; t.ne[2]=1; ts.push_back(t);
    int fail=0;
    auto check=[&](const char *name,bool ok){ printf("%s %s\n",ok?"PASS":"FAIL",name); fail+=!ok; };
    auto run=[&](int slots,int ctx,bool explicit_ctx=true,bool mtp=true,bool q8=true){
        try {return fit_qwen_ctx(f,c,mtp,q8,1,"",ctx,explicit_ctx,slots,"fixture");}
        catch (const std::runtime_error&) {return -1;}
    };
    const size_t big=34100000000ULL, small=16ULL<<30;
    avail[0]=avail[1]=big;
    auto single=fit_qwen_est(f,c,true,true,1,"",0,40,true);
    check("single full dimensions",single.per_token==15552 && single.per_slot==137625600 && run(6,262144)==-1);
    setenv("G9_SPLIT","0,1:20",1);
    check("layer split unchanged",run(1,65536)==65536 && run(6,262144)==-1);
    {   // no K: the K of the loop fit_qwen_ctx ran before split_plan.h, on layers of several sizes
        auto &tv=const_cast<std::vector<TensorInfo>&>(f.tensors());
        const size_t keep=tv.size();
        for(int i=1;i<40;++i){ TensorInfo u{}; u.name="blk."+std::to_string(i)+".w.weight"; u.nbytes=(200+37*(i%7))*1000000ULL; tv.push_back(u); }
        tv[0].nbytes=300000000ULL; tv[1].nbytes=100000000ULL;
        TensorInfo o{}; o.name="output.weight"; o.nbytes=900000000ULL; tv.push_back(o);
        bool same=true;
        for(size_t fa:{small,big,(size_t)12<<30}) for(size_t fb:{small,big,(size_t)9<<30}) for(int slots:{1,4}) {
            avail[0]=fa; avail[1]=fb;
            int best=-1,best_ctx=-1; double best_diff=0;
            for(int kk=1;kk<=39;++kk){
                auto a=fit_qwen_est(f,c,true,true,0,"",0,kk,false), b=fit_qwen_est(f,c,true,true,0,"",kk,40,true);
                a.free=fa; b.free=fb;
                const int mx=std::min(a.max_ctx(slots),b.max_ctx(slots));
                const double diff=std::abs((double)a.weights-(double)b.weights);
                if(mx>best_ctx||(mx==best_ctx&&diff<best_diff)){best=kk;best_ctx=mx;best_diff=diff;}
            }
            setenv("G9_SPLIT","0,1",1);
            const int got=run(slots,4096,false);
            const std::string want="0,1:"+std::to_string(best);
            if(best_ctx>=4096 ? getenv("G9_SPLIT")!=want || got!=4096 : got!=-1) { same=false; printf("  K %s, the old loop %s (ctx %d)\n",getenv("G9_SPLIT"),want.c_str(),best_ctx); }
        }
        check("layer split: the K picked is the old loop's",same);
        ndev=4; avail[0]=avail[1]=avail[2]=avail[3]=small;
        setenv("G9_SPLIT","0,1,2",1);
        int got=run(1,8192);
        SplitPlan p3=split_parse(getenv("G9_SPLIT"));
        check("three cards: cuts picked",got==8192 && p3.n==3 && p3.ncut==2 && p3.cut[0]>=1 && p3.cut[0]<p3.cut[1] && p3.cut[1]<=39);
        setenv("G9_SPLIT","3,2,1,0",1);
        got=run(1,8192);
        SplitPlan p4=split_parse(getenv("G9_SPLIT"));
        check("four cards: cuts picked",got==8192 && p4.n==4 && p4.ncut==3 && p4.cut[0]>=1 && p4.cut[0]<p4.cut[1] && p4.cut[1]<p4.cut[2] && p4.cut[2]<=39 && dev==0);
        setenv("G9_SPLIT","3,2,1,0:10,20,30",1);
        check("four cards: cuts given",run(1,8192)==8192 && run(1,8192,true,true,true)==8192 && std::string(getenv("G9_SPLIT"))=="3,2,1,0:10,20,30");
        avail[2]=1ULL<<30;
        check("four cards: one card too small",run(1,8192)==-1);
        avail[2]=small;
        setenv("G9_SPLIT","3,2,1,0:10,30,20",1);
        check("cuts out of order refused",run(1,8192)==-1);
        setenv("G9_SPLIT","3,2,1,0:10,20",1);
        check("wrong count of cuts refused",run(1,8192)==-1);
        setenv("G9_SPLIT","0,1,0",1);
        check("a card twice refused",run(1,8192)==-1);
        ndev=2;
        setenv("G9_SPLIT","0,1,2",1);
        check("a card that is not visible refused",run(1,8192)==-1);
        tv.resize(keep); tv[0].nbytes=24000000000ULL; tv[1].nbytes=1600000000;
        avail[0]=avail[1]=big;
    }
    unsetenv("G9_SPLIT");
    setenv("G9_RSPLIT","0,1",1);
    check("issue79 six slots",run(6,262144)==262144);
    check("four slots",run(4,262144)==262144);
    check("MTP off",run(6,262144,true,false)==262144);
    check("f16 KV OOM",run(6,262144,true,true,false)==-1);
    check("real OOM",run(8,524288)==-1);
    avail[0]=avail[1]=small;
    check("16 GiB small context",run(4,8192)==8192);
    check("16 GiB excessive context",run(4,65536)==-1);
    avail[0]=big;
    check("peer OOM",run(4,65536)==-1);
    check("implicit clamp",run(4,65536,false)==39936);
    setenv("G9_RSPLIT","1,0",1);
    check("reversed peer OOM",run(4,65536)==-1 && dev==0);
    avail[1]=30000000000ULL;
    check("replicated QSA protects 30 GB",run(6,262144)==-1);
    avail[1]=big;
    check("rank state and QSA slope",run(6,524288,false)==319488);
    c.n_head_kv=1;
    check("odd KV refused",run(1,4096)==-1);
    c.n_head_kv=2;
    setenv("G9_RSPLIT","0,0",1);
    check("duplicate device refused",run(1,4096)==-1);
    return fail!=0;
}
"""
cmd = ['g++','-std=c++17','-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
       '-I'+str(core),*('-I'+str(d) for d in sorted((root/'src/models').iterdir()) if d.is_dir()),
       '-I'+str(root/'third_party/llama.cpp/ggml/include'),
       str(core/'config.cpp'),'-x','c++','-','-o',str(args.out)]
if args.dry_run:
    print(*cmd)
else:
    subprocess.run(cmd, input=shim+src+cases, text=True, check=True)
    raise SystemExit(subprocess.call([str(args.out.resolve())]))
