// Standalone white-box tests for Fold selection and bounded prefill.
#include "fold_kv.hip"
#include <numeric>
#include <set>

using namespace g9;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Failed line %d: %s\n",__LINE__,#x); exit(1); } } while (0)
#define HIP(x) CHECK((x)==hipSuccess)

template<class T> struct Buffer {
    T *p;
    explicit Buffer(size_t n) { HIP(hipMalloc(&p,n*sizeof(T))); }
    ~Buffer() { HIP(hipFree(p)); }
    void put(const std::vector<T> &a, size_t off=0) {
        HIP(hipMemcpy(p+off,a.data(),a.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) {
        std::vector<T> a(n);
        HIP(hipMemcpy(a.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));
        return a;
    }
};

static void selection(int M,int G,int k,bool mapped=false) {
    constexpr int N=FOLD_MAX_PF_K;
    std::vector<float> scores((G+1)*M);
    for (int g=0;g<G;++g)
        for (int i=0;i<M;++i)
            scores[g*M+i]=g==0 ? 1.f : ((i*17+g*123)%997)*float(g*g)+float(i%3)*0.125f;
    Buffer<float> planes(scores.size());
    Buffer<int> ranks((G+1)*N), out(N);
    Buffer<int> map(M);
    std::vector<int> ids(M);
    for (int i=0;i<M;++i) ids[i]=mapped ? (M-i)*7 : i;
    map.put(ids);
    planes.put(scores);
    fold_standardize<<<dim3(G,1),256>>>(planes.p,M,G,M);
    fold_pool<<<(M+255)/256,256>>>(planes.p,M,G,M);
    fold_rank_heads<<<G+1,256>>>(planes.p,M,M,k,mapped ? map.p : nullptr,ranks.p);
    fold_quota<<<1,256>>>(ranks.p,G,k,out.p,N,nullptr);
    HIP(hipDeviceSynchronize());
    auto result=out.get(k), lists=ranks.get((G+1)*N);
    auto z=planes.get(scores.size());
    std::vector<int> order(M);
    for (int g=0;g<=G;++g) {
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return z[g*M+a]==z[g*M+b] ? ids[a]<ids[b] : z[g*M+a]>z[g*M+b];});
        for (int i=0;i<k;++i) CHECK(ids[order[i]]==lists[g*N+i]);
        if (g==G) break;
        double mu=0,ms=0;
        for (int i=0;i<M;++i) { mu+=z[g*M+i]; ms+=z[g*M+i]*z[g*M+i]; }
        CHECK(std::abs(mu/M)<1e-4 && std::abs(ms/M-(g ? 1 : 0))<1e-4);
    }
    std::set<int> expected;
    int shared=(k+1)/2;
    for (int i=0;i<shared;++i) expected.insert(lists[G*N+i]);
    for (int i=shared;i<k;++i)
        for (int j=0;j<k;++j)
            if (expected.insert(lists[((i-shared)%G)*N+j]).second) break;
    CHECK(expected.size()==size_t(k) && std::equal(expected.begin(),expected.end(),result.begin()));
    printf("exact ranks and quota M=%d G=%d k=%d passed\n",M,G,k);
}

static void prefill(int D, int rope, bool indexed) {
    const int HK=indexed ? 1 : 2, H=HK*3, width=D*HK, sub=indexed ? 128 : D;
    const int T=25, top=35;
    FoldKvCache cache;
    CHECK(cache.init(indexed ? D/sub : H,width/sub,sub,4096,rope,1e7f,indexed));
    Buffer<__half> hk(1028*width),hv(1028*width),k(2048*width),v(2048*width);
    Buffer<__half> allk(4096*width),allv(4096*width);
    int past=0;
    for (int n : {811,797,449}) {
        auto view=cache.begin_prefill(k.p,v.p,hk.p,hv.p,past,nullptr);
        std::vector<__half> x(n*width),y(n*width);
        for (int i=0;i<n*width;++i) {
            x[i]=__float2half(sinf((past*width+i)*0.017f));
            y[i]=__float2half(cosf((past*width+i)*0.0027f));
        }
        k.put(x,view.prefix*width);
        v.put(y,view.prefix*width);
        cache.ingest_prefill(k.p,v.p,hk.p,hv.p,past,n,nullptr,{},{},view.prefix);
        past+=n;
    }
    auto tile=cache.begin_prefill(k.p,v.p,hk.p,hv.p,past,nullptr);
    CHECK(tile.prefix<=260);
    cache.materialize_prefill(allk.p,allv.p,hk.p,hv.p,past,nullptr);
    auto keys=allk.get(past*width), values=allv.get(past*width);
    std::vector<__half> x(T*width),y(T*width);
    for (int i=0;i<T*width;++i) {
        x[i]=__float2half(sinf(i*0.11f));
        y[i]=__float2half((i/width)*0.1f);
    }
    k.put(x,tile.prefix*width); v.put(y,tile.prefix*width);
    keys.insert(keys.end(),x.begin(),x.end()); values.insert(values.end(),y.begin(),y.end());
    std::vector<float> q(T*H*D);
    for (size_t i=0;i<q.size();++i) q[i]=cosf(i*0.037f);
    std::vector<int> ids(T*top);
    for (int t=0;t<T;++t)
        for (int i=0;i<top;++i) ids[t*top+i]=(i==top-1 ? past+t : i*51+t);
    Buffer<int> positions(ids.size()); positions.put(ids);
    Buffer<float> query(q.size()), output(q.size()); query.put(q);
    const float scale=1.f/sqrtf(D);
    // Test learned sinks, sigmoid gating and Inkling-style distance bias.
    const int extent=indexed ? 0 : 17;
    Buffer<float> sink(H),gate(q.size()),rel(T*H*17);
    if (!indexed) {
        sink.put(std::vector<float>(H,4.f));
        gate.put(std::vector<float>(q.size(),0.25f));
        rel.put(std::vector<float>(T*H*17,1.5f));
    }
    tile.attend(query.p,output.p,T,H,HK,D,scale,nullptr,indexed ? nullptr : gate.p,indexed ? nullptr : sink.p,
                indexed ? nullptr : rel.p,extent,0,indexed ? positions.p : nullptr,top);
    HIP(hipDeviceSynchronize());
    auto actual=output.get(q.size());
    float worst=0;
    for (int t=0;t<T;++t) for (int h=0;h<H;++h) {
        const int off=(t*H+h)*D;
        double mass=indexed ? 0 : exp(4.);
        std::vector<double> acc(D);
        for (int i=0;i<(indexed ? top : past+t+1);++i) {
            int row=(indexed ? ids[t*top+i] : i)*width+(h/3)*D;
            double dot=0;
            for (int j=0;j<D;++j) dot+=q[off+j]*__half2float(keys[row+j]);
            const double w=exp(dot*scale+(!indexed && past+t-i<extent ? 1.5 : 0.));
            mass+=w;
            for (int j=0;j<D;++j) acc[j]+=w*__half2float(values[row+j]);
        }
        for (int j=0;j<D;++j) {
            if (!indexed) acc[j]/=1.+exp(-0.25);
            CHECK(std::isfinite(actual[off+j]));
            worst=std::max(worst,float(std::abs(actual[off+j]-acc[j]/mass)));
        }
    }
    printf("prefill D=%d rope=%d indexed=%d max error %.8g\n",D,rope,indexed,worst);
    CHECK(worst<0.001);
    // Rewind beyond the ring, including a partial page. Every visible
    // token must agree with the pre-rewind decoded archive.
    for (int back : {1129,511,73}) {
        auto rewind=cache.begin_prefill(k.p,v.p,hk.p,hv.p,back,nullptr);
        auto hot=k.get(rewind.prefix*width);
        for (int i=0;i<rewind.prefix;++i) {
            const int row=i<4 ? i : i+back-rewind.prefix;
            for (int j=0;j<width;++j)
                CHECK(__half2float(hot[i*width+j])==__half2float(keys[row*width+j]));
        }
    }
}

// With zero queries, every original token has unit mass. Alternating
// value regions make either omission or double counting observable.
static void mass(int total) {
    constexpr int D=128, G=16, batch=4096;
    FoldKvCache cache;
    CHECK(cache.init(G,1,D,total));
    Buffer<__half> hk(1028*D), hv(1028*D), k((1028+batch)*D), v((1028+batch)*D);
    Buffer<float> q(G*D),o(G*D);
    HIP(hipMemset(q.p,0,D*G*sizeof(float)));
    double reference=0;
    for (int past=0;past<total;past+=batch) {
        const int n=std::min(batch,total-past);
        auto view=cache.begin_prefill(k.p,v.p,hk.p,hv.p,past,nullptr);
        std::vector<__half> x(n*D),y(n*D);
        for (int i=0;i<n;++i) {
            const float value=(past+i)<total/3 ? 2.f : -0.5f;
            reference+=value;
            std::fill_n(y.begin()+i*D,D,__float2half(value));
        }
        k.put(x,view.prefix*D); v.put(y,view.prefix*D);
        cache.ingest_prefill(k.p,v.p,hk.p,hv.p,past,n,nullptr,{},{},view.prefix);
    }
    CHECK(cache.decode_attn(q.p,hk.p,hv.p,nullptr,o.p,total,1.f,nullptr,true));
    HIP(hipDeviceSynchronize());
    auto got=o.get(G*D);
    printf("mass n=%d expected %.6f got %.6f\n",total,reference/total,got[0]);
    for (float x:got) CHECK(std::abs(x-reference/total)<0.001);
}

static void qsa() {
    constexpr int D=256, P=16, n=256;
    FoldKvCache cache;
    CHECK(cache.init(8,1,D,n,64,1e7f,true));
    Buffer<__half> k(n*D),v(n*D),outk(n*D),outv(n*D),refk(n*D),refv(n*D);
    std::vector<__half> input(n*D);
    for (int i=0;i<n*D;++i) input[i]=__float2half(sinf(i*0.037f));
    k.put(input); v.put(input);
    Buffer<int> st(4),miss(4);
    st.put({0,2,0,0}); miss.put({7,14,1,0});
    auto side=cache.qsa_start(nullptr);
    cache.pack_pages_range(k.p,v.p,0,n,0,side);
    cache.qsa_finish(side);
    cache.qsa_wait(nullptr);
    side=cache.qsa_start(nullptr);
    cache.unpack_qsa_blocks(outk.p,outv.p,st.p,miss.p,2,1,P,2,side);
    cache.qsa_finish(side);
    cache.qsa_wait(nullptr);
    cache.unpack_pages_range(refk.p,refv.p,0,n,nullptr);
    auto a=outk.get(n*D),b=outv.get(n*D),c=refk.get(n*D),d=refv.get(n*D);
    for (int i=0;i<2*P*D;++i) {
        int j=(i<P*D ? 14 : 7)*P*D+i%(P*D);
        CHECK(std::abs(__half2float(a[P*D+i])-__half2float(c[j]))<0.002);
        CHECK(__half2float(b[P*D+i])==__half2float(d[j]));
    }
    puts("QSA gather, side-stream fences and rewind passed");
}

namespace g9 {
struct FoldRegression {
    static auto &state(FoldKvCache &cache) { return *cache.impl_; }
};
}

template<class T> static std::vector<T> read_gpu(T *p,size_t count) {
    std::vector<T> data(count);
    HIP(hipMemcpy(data.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));
    return data;
}

static void midpoint_radar() {
    constexpr int D=128,n=1024;
    FoldKvCache c;
    CHECK(c.init(1,1,D,n,64,1e7f));
    auto &a=FoldRegression::state(c);
    Buffer<__half> k(n*D),v(n*D);
    std::vector<__half> data(n*D,__float2half(0.f));
    // Page zero calibrates to zero. Rotate the same content vector at each row.
    const double freq=pow(1e7,-5./32);
    for (int r=68;r<n;++r) {
        data[r*D+5]=__float2half(cos(freq*r));
        data[r*D+37]=__float2half(sin(freq*r));
        data[r*D+2]=__float2half(100.f); // must be masked
    }
    k.put(data); v.put(data);
    c.ingest(k.p,v.p,n,nullptr);
    const int blocks=c.packed_chunks()*4;
    auto code=read_gpu(a.d_c_cent_i8,blocks*D);
    auto scale=read_gpu(a.d_c_scale,blocks);
    for (int b=4;b<blocks;++b) {
        double angle=(4+b*16+7.5)*freq;
        CHECK(code[b*D+2]==0 && code[b*D+34]==0);
        CHECK(std::abs(code[b*D+5]*scale[b]-cos(angle))<0.005);
        CHECK(std::abs(code[b*D+37]*scale[b]-sin(angle))<0.005);
    }
}

static void causal_archive() {
    constexpr int D=128, rows=4096, keep=1024;
    Buffer<__half> k(rows*D),v(rows*D),hk(1028*D),hv(1028*D);
    Buffer<float> q(D),out(D);
    q.put(std::vector<float>(D,0.02f));
    std::vector<int8_t> radar;
    std::vector<int> chosen;
    std::vector<float> output;
    for (int mode=0;mode<3;++mode) {
        FoldKvCache c;
        CHECK(c.init(1,1,D,rows,64,1e7f));
        auto &a=FoldRegression::state(c);
        a.sel_stride=8;
        std::vector<__half> x(rows*D),y(rows*D);
        for (int i=0;i<rows*D;++i) {
            x[i]=__float2half(sinf(i*0.007f)+(i>=keep*D && mode==1 ? 5.f : 0.f));
            y[i]=__float2half(cosf(i*0.011f));
        }
        k.put(x); v.put(y);
        if (mode==2) {
            for (int n=1;n<=keep;++n) c.ingest(k.p,v.p,n,nullptr);
        } else {
            c.ingest_prefill(k.p,v.p,hk.p,hv.p,0,rows,nullptr);
            c.prepare_ring(hk.p,hv.p,keep,nullptr);
        }
        CHECK(c.packed_chunks()==12);
        auto bytes=read_gpu(a.d_c_cent_i8,12*4*D);
        if (!mode) radar=bytes;
        CHECK(bytes==radar);
        auto mask=read_gpu(a.d_ir_mask,D);
        for (int j=0;j<64;++j)
            CHECK(mask[j]==float(15*pow(1e7,-double(j%32)/32)<M_PI/2));
        // Supply identical original hot rows to isolate retained archive state.
        CHECK(c.decode_attn(q.p,k.p,v.p,nullptr,out.p,keep,0.1f,nullptr));
        auto ids=read_gpu(a.d_sel_pages,12);
        auto now=out.get(D);
        if (!mode) { chosen=ids; output=now; }
        CHECK(ids==chosen && now==output);
        c.prepare_ring(hk.p,hv.p,keep-2,nullptr);
        CHECK(a.sel_valid_M==-1 && a.sel_stride_step==0);
        CHECK(!c.decode_attn(q.p,k.p,v.p,nullptr,out.p,512,0.1f,nullptr));
    }
    puts("prefix calibration, mask, stride invalidation and short bypass passed");
}

// Compute the sparse result independently from dense reconstructed rows,
// including the exact selected set and a learned sink of value zero.
static void residual_reference() {
    constexpr int D=128, M=261, n=M*64+260;
    FoldKvCache c;
    CHECK(c.init(1,1,D,n,64,1e7f));
    auto &a=FoldRegression::state(c);
    Buffer<__half> k(n*D),v(n*D),hk(1028*D),hv(1028*D);
    std::vector<__half> keys(n*D),values(n*D);
    for (int i=0;i<n*D;++i) {
        keys[i]=__float2half(0.4f*sinf(i*0.002f)+0.1f*cosf(i*0.07f));
        values[i]=__float2half(0.5f*cosf(i*0.001f)+0.3f*sinf(i*0.091f));
    }
    k.put(keys); v.put(values);
    c.ingest_prefill(k.p,v.p,hk.p,hv.p,0,n,nullptr);
    FoldKvCache::wait_prefill_ingest(nullptr);
    c.materialize_prefill(k.p,v.p,hk.p,hv.p,n,nullptr);
    keys=k.get(n*D); values=v.get(n*D);
    Buffer<float> q(D),out(D),sink(1);
    std::vector<float> query(D);
    for (int j=0;j<D;++j) query[j]=cosf(j*0.011f);
    q.put(query); sink.put({8.f});
    CHECK(c.decode_attn(q.p,hk.p,hv.p,nullptr,out.p,n,0.1f,nullptr,true,{},sink.p));
    auto result=out.get(D);
    // Independent all-page oracle through direct prefill, beyond the 192-page decode cap.
    Buffer<__half> tail_k(1028*D),tail_v(1028*D);
    auto view=c.begin_prefill(tail_k.p,tail_v.p,hk.p,hv.p,n,nullptr);
    Buffer<float> full(D);
    view.attend(q.p,full.p,1,1,1,D,0.1f,nullptr,nullptr,sink.p,nullptr,0,0,nullptr,0,-1);
    auto dense=full.get(D);
    double full_mass=exp(8.), full_acc[D]={};
    for (int r=0;r<n;++r) {
        double dot=0;
        for (int j=0;j<D;++j) dot+=query[j]*__half2float(keys[r*D+j]);
        double w=exp(dot*0.1);
        full_mass+=w;
        for (int j=0;j<D;++j) full_acc[j]+=w*__half2float(values[r*D+j]);
    }
    for (int j=0;j<D;++j) CHECK(std::abs(dense[j]-full_acc[j]/full_mass)<0.0002);
    auto selected=read_gpu(a.d_sel_pages,read_gpu(a.d_k_eff,1)[0]);
    CHECK(std::is_sorted(selected.begin(),selected.end()));
    std::vector<int> visits(n);
    std::vector<double> acc(D);
    double mass=exp(8.);
    auto bin=[&](int lo,int hi,bool residual) {
        double x[D]={},y[D]={};
        int count=0;
        for (int p=lo;p<hi;++p) {
            if (residual && std::binary_search(selected.begin(),selected.end(),(p-4)/64)) continue;
            CHECK(++visits[p]==1);
            ++count;
            for (int j=0;j<D;++j) {
                x[j]+=__half2float(keys[p*D+j]);
                y[j]+=__half2float(values[p*D+j]);
            }
        }
        if (!count) return;
        double dot=0;
        for (int j=0;j<D;++j) dot+=query[j]*x[j];
        double w=exp(0.1*dot/count);
        mass+=w*count;
        for (int j=0;j<D;++j) acc[j]+=w*y[j];
    };
    for (int i=0;i<4;++i) bin(i,i+1,false);
    for (int i=4+M*64;i<n;++i) bin(i,i+1,false);
    for (int page:selected) for (int r=0;r<64;++r) bin(4+64*page+r,5+64*page+r,false);
    for (int age=1;age<=M;age*=2) {
        int begin=std::max(0,M-2*age+1), len=M-age+1-begin;
        for (int w=0;w<16;++w)
            bin(4+64*(begin+len*w/16),4+64*(begin+len*(w+1)/16),true);
    }
    for (int count:visits) CHECK(count==1);
    double worst=0;
    for (int j=0;j<D;++j) {
        CHECK(std::isfinite(result[j]));
        worst=std::max(worst,std::abs(acc[j]/mass-result[j]));
    }
    printf("nonuniform residual CPU max error %.8g\n",worst);
    CHECK(worst<0.0002);
}

int main(int argc,char **) {
    midpoint_radar();
    causal_archive();
    residual_reference();
    qsa();
    mass(17019);
    if (argc>1) mass(1048576);
    for (int k : {0,1,32,33,192,256}) selection(256,6,k,true);
    selection(60,6,24);
    selection(257,3,192);
    selection(16384,16,256);
    prefill(128,0,false);
    prefill(256,64,false);
    prefill(256,0,true);
}
