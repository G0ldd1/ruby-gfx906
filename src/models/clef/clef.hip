// Clef-2 JointSchemaHead, ggml-org layout. Each matrix stores contiguous feature rows.
// FP32 score path, including attention and the reductions over allowed options.
#include "clef.h"
#include "qwen35.h"
#include <rocblas/rocblas.h>
#include <cmath>
#include <map>
#include <algorithm>

namespace g9::clef {
using Vec = std::vector<float>;
using Str = std::string;
constexpr int E=2048, D=1024, H=16, K=D/H;
struct Mat {
    int n,d;
    DevBuf buf;
    Mat(int rows,int width):n(rows),d(width),buf(size_t(rows)*width*4) {}
    float * ptr() const { return buf.as<float>(); }
    void upload(const Vec & v) {
        if (v.size()*4!=buf.n) throw std::runtime_error("Clef upload shape");
        G9_CK(hipMemcpy(ptr(),v.data(),buf.n,hipMemcpyHostToDevice));
    }
    Vec host() const {
        Vec v(buf.n/4);
        G9_CK(hipMemcpy(v.data(),ptr(),buf.n,hipMemcpyDeviceToHost));
        return v;
    }
};
static void check(rocblas_status rc) {
    if (rc!=rocblas_status_success) throw std::runtime_error("Clef rocBLAS error "+std::to_string(int(rc)));
}
struct Handle {
    rocblas_handle h{};
    Handle(){ check(rocblas_create_handle(&h)); }
    ~Handle(){ rocblas_destroy_handle(h); }
};
template<bool maximum=false>
static __device__ float reduce(float x) {
    __shared__ float a[256];
    int t=threadIdx.x;
    a[t]=x;
    __syncthreads();
    for (int i=128;i;i/=2) {
        if (t<i) a[t]=maximum ? fmaxf(a[t],a[t+i]) : a[t]+a[t+i];
        __syncthreads();
    }
    float y=a[0];
    __syncthreads();
    return y;
}
static __global__ void norm_rows(const float * x,float * y,const float * w,const float * b,int d) {
    x+=blockIdx.x*d; y+=blockIdx.x*d;
    float s=0;
    for (int i=threadIdx.x;i<d;i+=256) s+=x[i];
    float m=reduce(s)/d;
    s=0;
    for (int i=threadIdx.x;i<d;i+=256) s+=(x[i]-m)*(x[i]-m);
    float r=rsqrtf(reduce(s)/d+1.e-5f);
    for (int i=threadIdx.x;i<d;i+=256) y[i]=(x[i]-m)*r*w[i]+b[i];
}
static __global__ void softmax(float * x,int d) {
    x+=blockIdx.x*d;
    float a=-INFINITY;
    for(int i=threadIdx.x;i<d;i+=256) a=fmaxf(a,x[i]);
    float m=reduce<true>(a),s=0;
    for(int i=threadIdx.x;i<d;i+=256) { x[i]=expf(x[i]-m); s+=x[i]; }
    float z=reduce(s);
    for(int i=threadIdx.x;i<d;i+=256) x[i]/=z;
}
static __global__ void plus(float * x,const float * y,int total,int stride,bool gelu) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=total) return;
    float v=x[i]+y[i%stride];
    x[i]=gelu ? (v < -5.5f ? 0.5f*v*erfcf(-v*0.7071067811865475f) : v*0.5f*(1.0f+erff(v*0.7071067811865475f))) : v;
}
static __global__ void means(const float * x,const Span * spans,float * y) {
    int r=blockIdx.x;
    Span s=spans[r];
    for(int i=threadIdx.x;i<E;i+=256) {
        float a=0;
        for(int j=s.begin;j<s.end;++j) a+=x[j*E+i];
        y[r*E+i]=a/(s.end-s.begin);
    }
}
static void add(Mat & a,const Mat & b,bool gelu=false) {
    if (a.d!=b.d || (b.n!=1 && a.n!=b.n)) throw std::runtime_error("Clef add shape");
    plus<<<(a.n*a.d+255)/256,256>>>(a.ptr(),b.ptr(),a.n*a.d,b.n*b.d,gelu);
}
static Mat pool(const Mat & x,const std::vector<Span> & spans) {
    DevBuf b(spans.size()*sizeof(Span));
    G9_CK(hipMemcpy(b.p,spans.data(),b.n,hipMemcpyHostToDevice));
    Mat y(spans.size(),E);
    means<<<y.n,256>>>(x.ptr(),b.as<Span>(),y.ptr());
    return y;
}

// The decision kernels are new to Ruby. Exercise them independently of the trunk.
void micro() {
    constexpr int n=259;
    auto close=[](const Vec & v,const Vec & ref){
        if(v.size()!=ref.size()) throw std::runtime_error("Clef micro shape");
        for(size_t i=0;i<v.size();++i)
            if(!std::isfinite(v[i]) || std::abs(v[i]-ref[i])>2.e-5f)
                throw std::runtime_error("Clef micro mismatch at "+std::to_string(i));
    };
    Mat x(2,n),w(1,n),b(1,n),y(2,n);
    Vec v(2*n),z(n,0.25f),a(n,1.5f),ref(2*n);
    for(int j=0;j<2*n;++j) v[j]=float((j%17)-8)/8;
    x.upload(v); w.upload(a); b.upload(z);
    norm_rows<<<2,256>>>(x.ptr(),y.ptr(),w.ptr(),b.ptr(),n);
    for(int i=0;i<2;++i) {
        double mean=0,var=0;
        for(int j=0;j<n;++j) mean+=v[i*n+j]/double(n);
        for(int j=0;j<n;++j) var+=std::pow(v[i*n+j]-mean,2)/n;
        for(int j=0;j<n;++j) ref[i*n+j]=(v[i*n+j]-mean)*1.5/std::sqrt(var+1.e-5)+0.25;
    }
    close(y.host(),ref);
    add(x,b,true);
    for(int j=0;j<2*n;++j) {
        double t=v[j]+0.25;
        ref[j]=t*0.5*(1+std::erf(t/std::sqrt(2.)));
    }
    close(x.host(),ref);
    x.upload(v);
    softmax<<<2,256>>>(x.ptr(),n);
    for(int i=0;i<2;++i) {
        double sum=0;
        for(int j=0;j<n;++j) sum+=std::exp(double(v[i*n+j]));
        for(int j=0;j<n;++j) ref[i*n+j]=std::exp(double(v[i*n+j]))/sum;
    }
    close(x.host(),ref);
    Mat rows(4,E);
    Vec src(4*E);
    for(int j=0;j<4*E;++j) src[j]=j/E;
    rows.upload(src);
    Vec want(2*E,2.5f);
    std::fill_n(want.begin(),E,1.f);
    close(pool(rows,{{0,3},{2,4}}).host(),want);
    fprintf(stderr,"PASS Clef LayerNorm, bias/GELU, softmax and span means\n");
}

struct Head::Impl {
    const GGUFFile & f;
    Handle blas;
    std::map<Str,Mat> weights;
    explicit Impl(const GGUFFile & file):f(file) {
        const auto & out=f.at("output.weight");
        if (out.ne[0]!=E || out.type!=GGML_TYPE_Q8_0) throw std::runtime_error("expected Q8_0 lexical rows");
    }
    const Mat & weight(const Str & key,int n,int d) {
        auto it=weights.find(key);
        if(it!=weights.end()) {
            if (it->second.n!=n || it->second.d!=d) throw std::runtime_error("inconsistent Clef weight: "+key);
            return it->second;
        }
        auto & t=f.at(key);
        if(t.ne[0]!=d || t.nrows()!=n || (t.type!=GGML_TYPE_F32 && t.type!=GGML_TYPE_Q8_0 && t.type!=GGML_TYPE_BF16 && t.type!=GGML_TYPE_F16))
            throw std::runtime_error("unsupported Clef weight: "+key);
        Vec v(n*d);
        for(int i=0;i<n;++i) embed_row(f,t,i,v.data()+i*d);
        Mat a(n,d);
        a.upload(v);
        return weights.emplace(key,std::move(a)).first->second;
    }
    Mat norm(const Mat & x,const Str & name) {
        Mat y(x.n,x.d);
        auto & w=weight(name+".weight",1,x.d);
        auto & b=weight(name+".bias",1,x.d);
        norm_rows<<<x.n,256>>>(x.ptr(),y.ptr(),w.ptr(),b.ptr(),x.d);
        return y;
    }
    Mat linear(const Mat & x,const Str & name,int width=D,bool bias=true,bool gelu=false) {
        Mat y(x.n,width);
        float one=1,zero=0;
        auto & w=weight(name+".weight",width,x.d);
        check(rocblas_sgemm(blas.h,rocblas_operation_transpose,rocblas_operation_none,width,x.n,x.d,
                            &one,w.ptr(),x.d,x.ptr(),x.d,&zero,y.ptr(),width));
        if(bias) add(y,weight(name+".bias",1,width),gelu);
        return y;
    }
    Mat project(const Mat & x,const Str & name) { return linear(x,"decision.proj_"+name,D,false); }
    Mat attention(const Mat & query,const Mat & memory,const Str & p) {
        auto q=linear(query,p+"q"), k=linear(memory,p+"k"), v=linear(memory,p+"v");
        Mat scores(H*q.n,k.n), y(q.n,D);
        float scale=1.f/std::sqrt(float(K)),zero=0,one=1;
        // Adjacent heads begin K floats apart; adjacent tokens are D floats apart.
        check(rocblas_sgemm_strided_batched(blas.h,rocblas_operation_transpose,rocblas_operation_none,
            k.n,q.n,K,&scale,k.ptr(),D,K,q.ptr(),D,K,&zero,scores.ptr(),k.n,k.n*q.n,H));
        softmax<<<scores.n,256>>>(scores.ptr(),scores.d);
        check(rocblas_sgemm_strided_batched(blas.h,rocblas_operation_none,rocblas_operation_none,
            K,q.n,k.n,&one,v.ptr(),D,K,scores.ptr(),k.n,k.n*q.n,&zero,y.ptr(),D,K,H));
        return linear(y,p+"o");
    }
    void layer(Mat & x,const Mat & memory,int i) {
        Str p="dec.blk."+std::to_string(i)+".";
        if(i>=2) {
            auto z=norm(x,p+"attn_norm");
            add(x,attention(z,z,p+"attn_"));
        }
        auto q=norm(x,p+"cross_attn_norm");
        if(i<2) add(x,attention(q,norm(memory,p+"cross_attn_norm_kv"),p+"cross_attn_"));
        else add(x,attention(q,memory,p+"cross_attn_"));
        auto up=linear(norm(x,p+"ffn_norm"),p+"ffn_up",4096,true,true);
        add(x,linear(up,p+"ffn_down"));
    }
    Vec score(Qwen35 & model,const Record & r);
};

static float cosine(const float * a,const float * b,int d) {
    float ab=0,aa=0,bb=0;
    for(int j=0;j<d;++j) { ab+=a[j]*b[j]; aa+=a[j]*a[j]; bb+=b[j]*b[j]; }
    return ab/(std::max(std::sqrt(aa),1.e-12f)*std::max(std::sqrt(bb),1.e-12f));
}
Vec Head::Impl::score(Qwen35 & model,const Record & r) {
    std::vector<Span> instructions,spans;
    std::vector<int> owner;
    for(auto & q:r.fields) {
        for(auto s:q.spans) {
            owner.push_back(instructions.size());
            spans.push_back(s);
        }
        instructions.push_back(q.instruction);
    }
    const int n=r.ids.size(), nf=instructions.size(), no=spans.size();
    auto hidden=[&]() {
        Mat raw(n,E);
        model.clef_rows(r,raw.ptr());
        return norm(raw,"decision.hidden_norm");
    }();
    auto memory=project(hidden,"memory");
    auto questions=pool(hidden,instructions);
    auto options=project(pool(hidden,spans),"option_context");
    Mat global(1,E);
    G9_CK(hipMemcpy(global.ptr(),hidden.ptr()+(n-1)*E,E*4,hipMemcpyDeviceToDevice));
    hidden.buf.release();

    // Only lexical rows belonging to allowed options are needed from the host mmap.
    Vec lexical(no*E),row(E);
    auto & table=f.at("output.weight");
    for(int i=0;i<no;++i) {
        auto s=spans[i];
        for(int j=s.begin;j<s.end;++j) {
            embed_row(f,table,r.ids.at(j),row.data());
            for(int k=0;k<E;++k) lexical[i*E+k]+=row[k];
        }
        for(int k=0;k<E;++k) lexical[i*E+k]/=s.end-s.begin;
    }
    Mat lex(no,E);
    lex.upload(lexical);
    add(options,project(lex,"option_lexical"));
    auto qp=project(questions,"option_question").host();
    Vec expanded(no*D);
    for(int i=0;i<no;++i) std::copy_n(qp.data()+owner[i]*D,D,expanded.data()+i*D);
    Mat repeated(no,D);
    repeated.upload(expanded);
    add(options,repeated);
    for(int i=0;i<2;++i) layer(options,memory,i);

    // Each field attends only to its own allowed options.
    auto fields=project(questions,"question");
    auto base=fields.host(), routed=options.host(), types=weight("token_types.weight",3,D).host();
    Vec summaries(nf*D),type_rows(nf*D);
    int start=0;
    for(int i=0;i<nf;++i) {
        auto & field=r.fields[i];
        std::copy_n(types.data()+field.type*D,D,type_rows.data()+i*D);
        Vec a(field.spans.size());
        for(int j=0;j<int(a.size());++j) {
            for(int k=0;k<D;++k) a[j]+=base[i*D+k]*routed[(start+j)*D+k];
            a[j]/=std::sqrt(float(D));
        }
        float mx=*std::max_element(a.begin(),a.end()),total=0;
        for(float & v:a) { v=std::exp(v-mx); total+=v; }
        for(float v:a) {
            for(int k=0;k<D;++k) summaries[i*D+k]+=v/total*routed[start*D+k];
            ++start;
        }
    }
    Mat temp(nf,D);
    temp.upload(summaries);
    add(fields,norm(temp,"decision.option_summary_norm"));
    add(fields,project(global,"global"));
    temp.upload(type_rows);
    add(fields,temp);
    for(int i=2;i<6;++i) layer(fields,memory,i);

    auto fv=norm(fields,"decision.field_norm").host();
    auto ov=norm(options,"decision.option_norm").host();
    auto qv=questions.host(),gv=global.host();
    Vec features(no*4*D);
    for(int i=0;i<no;++i) {
        auto z=features.data()+i*4*D;
        for(int j=0;j<D;++j) {
            float a=fv[owner[i]*D+j],b=ov[i*D+j];
            z[j]=a; z[D+j]=b; z[2*D+j]=a*b; z[3*D+j]=std::abs(a-b);
        }
    }
    Mat x(no,4*D);
    x.upload(features);
    auto logits=linear(linear(x,"decision.scorer",D,true,true),"decision.scorer_out",1).host();
    // GGUF stores the already transformed prior, joint scale and residual gate.
    auto scales=weight("decision.scales",1,3).host();
    for(int i=0;i<nf;++i) for(int k=0;k<E;++k) qv[i*E+k]+=gv[k];
    for(int i=0;i<no;++i) {
        float prior=cosine(qv.data()+owner[i]*E,lexical.data()+i*E,E);
        float joint=cosine(fv.data()+owner[i]*D,ov.data()+i*D,D);
        logits[i]=scales[0]*prior+scales[2]*(scales[1]*joint+logits[i]);
    }
    return logits;
}
Head::Head(const GGUFFile & f):impl(new Impl(f)) {}
Head::~Head(){delete impl;}
Vec Head::score(Qwen35 & model,const Record & r){return impl->score(model,r);}
}
