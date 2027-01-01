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

static void selection(int M,int G,int k) {
    constexpr int N=FOLD_MAX_PF_K;
    std::vector<float> scores((G+1)*M);
    for (int g=0;g<G;++g)
        for (int i=0;i<M;++i)
            scores[g*M+i]=g==0 ? 1.f : ((i*17+g*123)%997)*float(g*g)+float(i%3)*0.125f;
    Buffer<float> planes(scores.size());
    Buffer<int> ranks((G+1)*N), out(N);
    planes.put(scores);
    fold_standardize<<<dim3(G,1),256>>>(planes.p,M,G,M);
    fold_pool<<<(M+255)/256,256>>>(planes.p,M,G,M);
    fold_rank_heads<<<G+1,256>>>(planes.p,M,M,k,nullptr,ranks.p);
    fold_quota<<<1,256>>>(ranks.p,G,k,out.p,N,nullptr);
    HIP(hipDeviceSynchronize());
    auto result=out.get(k), lists=ranks.get((G+1)*N);
    auto z=planes.get(scores.size());
    std::vector<int> order(M);
    for (int g=0;g<=G;++g) {
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return z[g*M+a]>z[g*M+b];});
        CHECK(std::equal(order.begin(),order.begin()+k,lists.begin()+g*N));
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

int main(int argc,char **) {
    qsa();
    mass(17019);
    if (argc>1) mass(1048576);
    selection(60,6,24);
    selection(257,3,192);
    selection(16384,16,256);
    prefill(128,0,false);
    prefill(256,64,false);
    prefill(256,0,true);
}
