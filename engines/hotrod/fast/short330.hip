// Greedy verification without the full vocabulary read. Every row gets a one-bit score (signs table of draft_short.h, 4-bit
// input), the rows at or above the 256th best group maximum are kept (never fewer than the 256 best rows), and the kept rows and
// all special tokens are scored in full. Overflow of the list is reported to the host, which then does the full read.
#include "common.cuh"
#include "vecdotq.cuh"
#include "draft_short.h"
#include "short330.h"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
namespace g9 { namespace short330 {
#define GAS3 __attribute__((address_space(1)))
#define CAS3 __attribute__((address_space(4)))
typedef uint32_t u4a __attribute__((ext_vector_type(4)));
typedef uint32_t u4b __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u16a __attribute__((ext_vector_type(16)));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#define ORDER3 __builtin_amdgcn_sched_barrier(0)
#else
#define ORDER3
#endif
typedef float f4a __attribute__((ext_vector_type(4)));
constexpr int V=248320,K=2048,G=970,NW=64,SP=248044,NSP=V-SP,LOW=1024,ALWAYS=NSP+LOW,CAP=8192,PST=320,TOP=3880,BIG=16,NWD=40;   // NWD: sign words the drafter reads
static_assert(CAP%16==0 && V/256==G);
struct Work { float score[8][V]; float top[8][4096]; int ids[8][CAP]; float out[8][CAP]; uint32_t planes[8][PST]; int count[8]; int dim[8][BIG]; float val[8][BIG]; };
// every weight of the lm head in 8 bits, a column a run, rows in the sign table's order: the columns of an input's largest values
struct Cols { int8_t w[K][V]; float scale[V]; float ones[V]; float onesd[V]; };   // ones: 7 x the row's weights >= 0; onesd: of the first 32 NWD
static __device__ __forceinline__ int id_at(const int* __restrict__ m,int slot){return ((const GAS3 int*)m)[slot];}
struct Host { float v[16]; int id[16]; int len[8]; };

// The BIG largest inputs go to dim / val and are scored in 8 bits. The rest: u = floor(3.5 x / min(max|x|, 2.1 rms)) + 4 in 0..7,
// standing for u - 3.5, three bit planes. slot 256: the sum of u - 3.5, 257: the step
__global__ void __launch_bounds__(256) k330_planes(const float* __restrict__ x,Work* __restrict__ o){
    __shared__ float q0[4],q1[4];__shared__ int n0[4];
    const int n=blockIdx.x,t=threadIdx.x,wave=t>>6,lane=t&63;const float* X=x+(size_t)n*K;uint32_t* pl=o->planes[n];
    float v[8],m=0;
#pragma unroll
    for(int i=0;i<8;++i){v[i]=X[t*8+i];m=fmaxf(m,fabsf(v[i]));}
#pragma unroll
    for(int k=32;k;k>>=1)m=fmaxf(m,__shfl_xor(m,k,64));
    if(!lane)q0[wave]=m;
    __syncthreads();
    m=fmaxf(fmaxf(q0[0],q0[1]),fmaxf(q0[2],q0[3]));
    float lo=0,hi=m*1.001f;   // at most BIG values lie at or above hi
#pragma nounroll
    for(int it=0;it<12;++it){
        const float mid=0.5f*(lo+hi);int c=0;
#pragma unroll
        for(int i=0;i<8;++i)c+=(int)__builtin_popcountll(__ballot(fabsf(v[i])>=mid));
        __syncthreads();
        if(!lane)n0[wave]=c;
        __syncthreads();
        c=n0[0]+n0[1]+n0[2]+n0[3];
        if(c<=BIG)hi=mid;else lo=mid;
    }
    int used=0;
#pragma unroll
    for(int i=0;i<8;++i)used+=(int)__builtin_popcountll(__ballot(fabsf(v[i])>=hi));
    __syncthreads();
    if(!lane)n0[wave]=used;
    if(t<BIG){o->dim[n][t]=0;o->val[n][t]=0.0f;}
    __syncthreads();
    used=0;
    for(int w=0;w<wave;++w)used+=n0[w];
    m=0;float s=0;
#pragma unroll
    for(int i=0;i<8;++i){
        const bool big=fabsf(v[i])>=hi;const unsigned long long k=__ballot(big);
        const int at=used+(int)__builtin_popcountll(k&((1ull<<lane)-1));
        if(big&&at<BIG){o->dim[n][at]=t*8+i;o->val[n][at]=v[i];}
        v[i]=big?0.0f:v[i];used+=(int)__builtin_popcountll(k);
        m=fmaxf(m,fabsf(v[i]));s+=v[i]*v[i];
    }
#pragma unroll
    for(int k=32;k;k>>=1){m=fmaxf(m,__shfl_xor(m,k,64));s+=__shfl_xor(s,k,64);}
    if(!lane){q0[wave]=m;q1[wave]=s;}
    __syncthreads();
    m=fminf(fmaxf(fmaxf(q0[0],q0[1]),fmaxf(q0[2],q0[3])),2.1f*sqrtf((q1[0]+q1[1]+q1[2]+q1[3])/(float)K));
    const float f=m>0?3.5f/m:0.0f;int sum=0,sumd=0;uint32_t p[3]={};
#pragma unroll
    for(int i=0;i<8;++i){
        const int u=min(max((int)floorf(v[i]*f)+4,0),7);sum+=u;if(t*8<32*NWD)sumd+=u;
#pragma unroll
        for(int b=0;b<3;++b)p[b]|=(uint32_t)(u>>b&1)<<i;
    }
#pragma unroll
    for(int b=0;b<3;++b){uint32_t w=p[b]<<(t%4*8);w|=__shfl_xor(w,1,64);w|=__shfl_xor(w,2,64);if(t%4==0)pl[t/4*4+b]=w;}
#pragma unroll
    for(int k=32;k;k>>=1){sum+=__shfl_xor(sum,k,64);sumd+=__shfl_xor(sumd,k,64);}
    __syncthreads();
    if(!lane){n0[wave]=sum;q0[wave]=(float)sumd;}
    __syncthreads();
    if(!t){pl[256]=__float_as_uint((float)(n0[0]+n0[1]+n0[2]+n0[3])-3.5f*(float)K);pl[257]=__float_as_uint(f>0?1.0f/f:0.0f);pl[258]=__float_as_uint(q0[0]+q0[1]+q0[2]+q0[3]-3.5f*(float)(32*NWD));}
}

__global__ void __launch_bounds__(64) k330_cols(const uint8_t* __restrict__ W,Cols* __restrict__ o,const int* __restrict__ sid){
    const int slot=blockIdx.x,lane=threadIdx.x,r=sid[slot];float v[32],m=0;int pos=0,posd=0;
#pragma unroll
    for(int i=0;i<32;++i){
        const int k=lane*32+i,in=k%256,h=in/128,t=in%128;const uint8_t* b=W+(size_t)r*1680+(k/256)*210;
        const int lo=b[64*h+t%64]>>(t/64*4)&15,hi=b[128+32*h+t%32]>>(t/32*2)&3;
        const int8_t sc=(int8_t)b[192+in/16];__half d;memcpy(&d,b+208,2);
        v[i]=__half2float(d)*(float)sc*(float)((lo|hi<<4)-32);m=fmaxf(m,fabsf(v[i]));pos+=v[i]>=0;posd+=k<32*NWD&&v[i]>=0;
    }
#pragma unroll
    for(int k=32;k;k>>=1){m=fmaxf(m,__shfl_xor(m,k,64));pos+=__shfl_xor(pos,k,64);posd+=__shfl_xor(posd,k,64);}
    const float f=m>0?127.0f/m:0.0f;
#pragma unroll
    for(int i=0;i<32;++i)o->w[lane*32+i][slot]=(int8_t)rintf(v[i]*f);
    if(!lane){o->scale[slot]=m/127.0f;o->ones[slot]=7.0f*(float)pos;o->onesd[slot]=7.0f*(float)posd;}
}

// a wave 64 R rows of the table, R rows a lane, N inputs at once over one read; L words are read ahead of the L being counted
template<int N,int R,int L> __global__ void __launch_bounds__(64) k330_signs(const uint32_t* __restrict__ tab,const Cols* __restrict__ cols,Work* __restrict__ o,const int* __restrict__ sid){
    typedef uint32_t uR __attribute__((ext_vector_type(R)));typedef float fR __attribute__((ext_vector_type(R)));
    static_assert((R==2||R==4)&&(L==4||L==8));
    const int lane=threadIdx.x,g=blockIdx.x,slot=g*64*R+lane*R;
    const GAS3 uR* t=(const GAS3 uR*)(tab+slot);
    constexpr size_t st=V/R;
    int c[N][R]={};float ex[N][R]={};uint32_t e[N][2*L/4];
    uR a[L],b[L];
    auto load=[&](uR (&d)[L],int w){
#pragma unroll
        for(int i=0;i<L;++i)d[i]=__builtin_nontemporal_load(t+(size_t)(w+i)*st);
    };
    auto add=[&](const uR (&d)[L],int w){
#pragma unroll
        for(int n=0;n<N;++n){
            ORDER3;const CAS3 u16a* pp=(const CAS3 u16a*)o->planes[n];
#pragma unroll
            for(int h=0;h<L/4;++h){
                const u16a p=pp[w/4+h];
#pragma unroll
                for(int r=0;r<R;++r){   // one running total a row: 4 x plane 2 + 2 x plane 1 + plane 0
                    int q=0;
#pragma unroll
                    for(int k=2;k>=0;--k){
                        q=q*2;
#pragma unroll
                        for(int i=0;i<4;++i)q+=__builtin_popcount(d[4*h+i][r]&p[4*i+k]);
                    }
                    c[n][r]+=q;asm volatile("":"+v"(c[n][r]));
                }
            }
        }
    };
    auto column=[&](int n,int j)->uint32_t{   // the R rows' 8-bit weights of the input's j-th large value
        const int8_t* q=cols->w[((const CAS3 int*)o->dim[n])[j]]+slot;
        if constexpr(R==4)return *(const GAS3 uint32_t*)q;else return *(const GAS3 uint16_t*)q;
    };
    load(a,0);
    for(int w=0;;w+=2*L){
#pragma unroll
        for(int n=0;n<N;++n)
#pragma unroll
            for(int j=0;j<2*L/4;++j)e[n][j]=column(n,w/4+j);
        load(b,w+L);ORDER3;add(a,w);ORDER3;
        if(w+2*L<NW)load(a,w+2*L);
        ORDER3;add(b,w+L);ORDER3;
#pragma unroll
        for(int n=0;n<N;++n)
#pragma unroll
            for(int j=0;j<2*L/4;++j){const float x=((const CAS3 float*)o->val[n])[w/4+j];
#pragma unroll
                for(int r=0;r<R;++r)ex[n][r]+=x*(float)(int8_t)(e[n][j]>>(8*r));}
        if(w+2*L>=NW)break;
    }
    const fR sc=*(const GAS3 fR*)(t+(size_t)NW*st),es=*(const GAS3 fR*)(cols->scale+slot),on=*(const GAS3 fR*)(cols->ones+slot);
    bool special[R];
#pragma unroll
    for(int r=0;r<R;++r){const int id=id_at(sid,slot+r);special[r]=id>=SP||id<LOW;}
#pragma unroll
    for(int n=0;n<N;++n){
        const float sum=((const CAS3 float*)o->planes[n])[256],unit=((const CAS3 float*)o->planes[n])[257];
        fR v;
#pragma unroll
        for(int r=0;r<R;++r)v[r]=special[r]?-INFINITY:sc[r]*unit*((float)(2*c[n][r])-on[r]-sum)+es[r]*ex[n][r];
        *(GAS3 fR*)(o->score[n]+slot)=v;
#pragma unroll
        for(int r=0;r<R;++r){float m=v[r];
#pragma unroll
            for(int k=32;k;k>>=1)m=fmaxf(m,__shfl_xor(m,k,64));
            if(!lane)o->top[n][g*R+r]=m;}
    }
}

// the drafter's rough score: a wave a group of 256 rows, 4 a lane; the BIG largest inputs in 8 bits, NWD words of signs with 3-bit inputs.
// The two best rows of each group, in the order and with the ties of k_ds_signs
__global__ void __launch_bounds__(64) k330_dsigns(const uint32_t* __restrict__ tab,const Cols* __restrict__ cols,const Work* __restrict__ o,int* __restrict__ ids,const int* __restrict__ sid){
    const int lane=threadIdx.x,g=blockIdx.x,slot=g*256+lane*4;
    const GAS3 u4a* t=(const GAS3 u4a*)(tab+slot);constexpr size_t st=V/4;
    static_assert(NWD==40&&BIG==16);
    int c[4]={};float ex[4]={};uint32_t e[4];u4a a[8],b[8];
    const CAS3 u16a* pp=(const CAS3 u16a*)o->planes[0];const CAS3 int* dim=(const CAS3 int*)o->dim[0];const CAS3 float* val=(const CAS3 float*)o->val[0];
    auto load=[&](u4a (&d)[8],int w){
#pragma unroll
        for(int i=0;i<8;++i)d[i]=__builtin_nontemporal_load(t+(size_t)(w+i)*st);
    };
    auto cols4=[&](int j0){
#pragma unroll
        for(int j=0;j<4;++j)e[j]=*(const GAS3 uint32_t*)(cols->w[dim[j0+j]]+slot);
    };
    auto add=[&](const u4a (&d)[8],int w){
#pragma unroll
        for(int h=0;h<2;++h){const u16a p=pp[w/4+h];
#pragma unroll
            for(int r=0;r<4;++r){int q=0;
#pragma unroll
                for(int k=2;k>=0;--k){q=q*2;
#pragma unroll
                    for(int i=0;i<4;++i)q+=__builtin_popcount(d[4*h+i][r]&p[4*i+k]);}
                c[r]+=q;asm volatile("":"+v"(c[r]));}
        }
    };
    auto big=[&](int j0){
#pragma unroll
        for(int j=0;j<4;++j){const float x=val[j0+j];
#pragma unroll
            for(int r=0;r<4;++r)ex[r]+=x*(float)(int8_t)(e[j]>>(8*r));}
    };
    load(a,0);cols4(0);load(b,8);ORDER3;
    add(a,0);big(0);ORDER3;load(a,16);cols4(4);ORDER3;
    add(b,8);big(4);ORDER3;load(b,24);cols4(8);ORDER3;
    add(a,16);big(8);ORDER3;load(a,32);cols4(12);ORDER3;
    add(b,24);big(12);ORDER3;add(a,32);
    const f4a sc=*(const GAS3 f4a*)(t+(size_t)NW*st),es=*(const GAS3 f4a*)(cols->scale+slot),on=*(const GAS3 f4a*)(cols->onesd+slot);
    const float unit=((const CAS3 float*)o->planes[0])[257],sum=((const CAS3 float*)o->planes[0])[258];
    float v[4];int id[4];
#pragma unroll
    for(int r=0;r<4;++r){id[r]=id_at(sid,slot+r);v[r]=sc[r]*unit*((float)(2*c[r])-on[r]-sum)+es[r]*ex[r];}
#pragma unroll
    for(int k=0;k<2;++k){
        float bv=v[0];int bi=id[0];
#pragma unroll
        for(int r=1;r<4;++r)if(v[r]>bv){bv=v[r];bi=id[r];}
#pragma unroll
        for(int q=32;q;q>>=1){const float ov=__shfl_xor(bv,q,64);const int oi=__shfl_xor(bi,q,64);if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;}}
        if(!lane)ids[g*2+k]=bi;
#pragma unroll
        for(int r=0;r<4;++r)if(id[r]==bi)v[r]=-INFINITY;
    }
}

// slot 4095 of top: a value with at least `keep` of the maxima (one a 64 rows) at or above it. The special tokens open the list
__global__ void __launch_bounds__(256) k330_cut(Work* __restrict__ o,int keep){
    __shared__ float q0[4],q1[4];__shared__ int n0[4];
    const int t=threadIdx.x,wave=t>>6,lane=t&63,n=blockIdx.x;float v[16],lo=INFINITY,hi=-INFINITY;
#pragma unroll
    for(int i=0;i<16;++i){const int j=i*256+t;v[i]=j<TOP?o->top[n][j]:-INFINITY;if(v[i]>-INFINITY){lo=fminf(lo,v[i]);hi=fmaxf(hi,v[i]);}}
#pragma unroll
    for(int k=32;k;k>>=1){lo=fminf(lo,__shfl_xor(lo,k,64));hi=fmaxf(hi,__shfl_xor(hi,k,64));}
    if(!lane){q0[wave]=lo;q1[wave]=hi;}
    __syncthreads();
    lo=fminf(fminf(q0[0],q0[1]),fminf(q0[2],q0[3]));hi=fmaxf(fmaxf(q1[0],q1[1]),fmaxf(q1[2],q1[3]));
#pragma nounroll
    for(int it=0;it<10;++it){
        const float m=0.5f*(lo+hi);int c=0;
#pragma unroll
        for(int i=0;i<16;++i)c+=(int)__builtin_popcountll(__ballot(v[i]>=m));
        __syncthreads();
        if(!lane)n0[wave]=c;
        __syncthreads();
        c=n0[0]+n0[1]+n0[2]+n0[3];
        if(c>=keep)lo=m;else hi=m;
    }
    for(int j=t;j<ALWAYS;j+=256)o->ids[n][j]=j<NSP?SP+j:j-NSP;
    if(!t){o->top[n][4095]=lo;o->count[n]=ALWAYS;}
}

__global__ void __launch_bounds__(64) k330_scan(Work* __restrict__ o,const int* __restrict__ sid){
    const int lane=threadIdx.x,g=blockIdx.x,n=blockIdx.y;const float cut=o->top[n][4095];
    f4a v[4];
#pragma unroll
    for(int i=0;i<4;++i){const int q=g*4+i;v[i]=q<G?*(const GAS3 f4a*)(o->score[n]+q*256+lane*4):f4a{-INFINITY,-INFINITY,-INFINITY,-INFINITY};}
#pragma unroll
    for(int i=0;i<4;++i)
#pragma unroll
        for(int r=0;r<4;++r){
            const bool hit=v[i][r]>=cut;const unsigned long long m=__ballot(hit);
            if(!m)continue;
            int base=0;
            if(!lane)base=atomicAdd(&o->count[n],(int)__builtin_popcountll(m));
            base=__shfl(base,0,64);
            const int at=base+(int)__builtin_popcountll(m&((1ull<<lane)-1));
            if(hit&&at<CAP)o->ids[n][at]=id_at(sid,(g*4+i)*256+lane*4+r);
        }
}

static __device__ __forceinline__ float mul(float x,float y){float z;asm("v_mul_f32_e32 %0,%1,%2":"=v"(z):"v"(x),"v"(y));return z;}
// sixteen rows a group, four lanes a row: the full product with the sums of the one-row scorer
__global__ void __launch_bounds__(64) k330_rows(const uint8_t* __restrict__ W,const block_q8_1* __restrict__ yy,Work* __restrict__ o){
    const int n=blockIdx.y,have=min(o->count[n],CAP),first=blockIdx.x*16;
    if(first>=have)return;
    __shared__ uint32_t dest[4*17*9];
    const uint32_t* yp=reinterpret_cast<const uint32_t*>(yy+n*64);
    const block_q8_1* tile=reinterpret_cast<const block_q8_1*>(dest);
#pragma unroll
    for(int t=0;t<9;++t){const int i=64*t+(int)threadIdx.x;dest[i+9*(i/144)]=yp[i];}
    __syncthreads();
    const int j=threadIdx.x&3,i=first+(int)(threadIdx.x>>2),r=o->ids[n][i<have?i:first];
    const uint8_t* sb=W+(size_t)r*1680+j*420;uint32_t w[105];
#pragma unroll
    for(int q=0;q<26;++q){const u4b v=*(const GAS3 u4b*)(sb+q*16);w[4*q]=v.x;w[4*q+1]=v.y;w[4*q+2]=v.z;w[4*q+3]=v.w;}
    w[104]=*(const GAS3 uint32_t*)(sb+416);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    // sixteen parts a lane (2 blocks x 2 halves x 4 runs of 16 + 16 weights), added in the full read's order: 32, 16, 8, 4, 2, 1
    float p[2][2][4];
    auto part=[&](const uint32_t* d,const block_q8_1* y,float (&f)[2][4]){
        __half h;*(uint16_t*)&h=(uint16_t)d[52];const float m=__half2float(h);
#pragma unroll
        for(int c=0;c<8;++c){
            const int gr=c>>2,q=c&3;const block_q8_1* ya=y+4*gr+(q>>1);const block_q8_1* yb=ya+2;
            const uint32_t *xa=(const uint32_t*)ya->qs+4*(q&1),*xb=(const uint32_t*)yb->qs+4*(q&1);
            int ia=0,ib=0,sa=0,sb2=0;
#pragma unroll
            for(int k=0;k<4;++k){
                const uint32_t lo=d[16*gr+4*q+k],hi=d[32+8*gr+4*(q&1)+k]>>(2*(q>>1));
                const uint32_t va=xa[k],vb=xb[k];
                ia=__builtin_amdgcn_sdot4((lo&0x0f0f0f0fu)|((hi&0x03030303u)<<4),va,ia,false);
                ib=__builtin_amdgcn_sdot4((lo>>4&0x0f0f0f0fu)|(hi&0x30303030u),vb,ib,false);
                sa=__builtin_amdgcn_sdot4(0x01010101,va,sa,false);sb2=__builtin_amdgcn_sdot4(0x01010101,vb,sb2,false);
            }
            const float fa=mul(m,(float)(int8_t)(d[48+2*gr]>>(8*q))),fb=mul(m,(float)(int8_t)(d[49+2*gr]>>(8*q)));
            f[gr][q]=0.f+(mul(mul(__half2float(ya->ds.x),fa),(float)(ia-32*sa))+mul(mul(__half2float(yb->ds.x),fb),(float)(ib-32*sb2)));
        }
    };
    part(w,tile+j*17,p[0]);
    uint32_t u[53];
#pragma unroll
    for(int q=0;q<52;++q)u[q]=w[52+q]>>16|w[53+q]<<16;
    u[52]=w[104]>>16;
    part(u,tile+j*17+8,p[1]);
    float e[2][2];
#pragma unroll
    for(int B=0;B<2;++B)
#pragma unroll
        for(int gr=0;gr<2;++gr){
            float t2[2];
#pragma unroll
            for(int q=0;q<2;++q){const float keep=j&2?p[B][gr][2+q]:p[B][gr][q],give=j&2?p[B][gr][q]:p[B][gr][2+q];t2[q]=keep+__shfl_xor(give,2,4);}
            const float keep=j&1?t2[1]:t2[0],give=j&1?t2[0]:t2[1];e[B][gr]=keep+__shfl_xor(give,1,4);
        }
    float s=(e[0][0]+e[1][0])+(e[0][1]+e[1][1]);   // 8, then 4
    s+=__shfl_xor(s,2,4);s+=__shfl_xor(s,1,4);
    s=0.f+s;
    if(!j&&i<have)o->out[n][i]=s;
}

// the two largest of each input (the lower id on ties) straight to the host's buffer, and the list's length
__global__ void __launch_bounds__(256) k330_best(const Work* __restrict__ o,Host* __restrict__ out){
    __shared__ float sv[8];__shared__ int si[8];
    const int n=blockIdx.x,t=threadIdx.x,lane=t&63,wave=t>>6,have=min(o->count[n],CAP);
    float v[2]={-INFINITY,-INFINITY};int id[2]={0x7fffffff,0x7fffffff};
    auto put=[&](float x,int i){
        if(x>v[0]||(x==v[0]&&i<id[0])){v[1]=v[0];id[1]=id[0];v[0]=x;id[0]=i;}
        else if(x>v[1]||(x==v[1]&&i<id[1])){v[1]=x;id[1]=i;}
    };
    for(int i=t;i<have;i+=256)put(o->out[n][i],o->ids[n][i]);
#pragma unroll
    for(int k=32;k;k>>=1){const float a=__shfl_xor(v[0],k,64),b=__shfl_xor(v[1],k,64);const int c=__shfl_xor(id[0],k,64),d=__shfl_xor(id[1],k,64);put(a,c);put(b,d);}
    if(!lane){sv[2*wave]=v[0];sv[2*wave+1]=v[1];si[2*wave]=id[0];si[2*wave+1]=id[1];}
    __syncthreads();
    if(t==0){
        for(int q=2;q<8;++q)put(sv[q],si[q]);
        out->v[2*n]=v[0];out->v[2*n+1]=v[1];out->id[2*n]=id[0];out->id[2*n+1]=id[1];out->len[n]=o->count[n];
    }
}

static Work* work=nullptr;static Cols* cols=nullptr;static Host* host=nullptr;
int mode(){static const int m=[]{const char*e=getenv("G9_SHORT330");return !e?0:!strcmp(e,"1")?1:!strcmp(e,"proof")?2:throw std::runtime_error("G9_SHORT330");}();return m;}
int cap(){return CAP;}
int keep(){static const int k=[]{const char* e=getenv("G9_SHORT330_KEEP");return e?atoi(e):1024;}();return k;}
static std::vector<int> place;static std::vector<char> everyday;static int* sid=nullptr;static int near_groups=G,wide=0;
static void place_default(){if(place.empty()){place.resize(V);for(int i=0;i<V;++i)place[i]=DraftShort::id(V,i/256,i%256);}}
static void place_up(hipStream_t s){
    if(!sid&&hipMalloc((void**)&sid,V*4))throw std::runtime_error("short330 order memory");
    if(hipMemcpyAsync(sid,place.data(),V*4,hipMemcpyHostToDevice,s)||hipStreamSynchronize(s))throw std::runtime_error("short330 order");
}
bool near_on(){return !everyday.empty();}
int draft_groups(){return wide>0?G:near_groups;}
void near_seen(const int32_t* t,int n){if(everyday.empty()||!t)return;for(int i=0;i<n;++i)wide=t[i]>=0&&t[i]<V&&!everyday[t[i]]?32:wide>0?wide-1:0;}
// byte-level vocabulary: the letters stand for bytes (GPT-2's table); a word counts as everyday when none of its characters is of another script
static bool plain_word(const std::string& w){
    static const std::vector<int> back=[]{std::vector<int> b(512,-1);int n=0;for(int c=0;c<256;++c){const bool own=(c>=33&&c<127)||(c>=161&&c<173)||c>=174;b[own?c:256+n++]=c;}return b;}();
    auto next=[](const std::string& s,size_t& i)->int{   // one code point; -1: not whole
        const unsigned char c=s[i];const int k=c<0x80?0:(c>>5)==6?1:(c>>4)==14?2:(c>>3)==30?3:-1;if(k<0||i+k>=s.size()){++i;return -1;}
        int v=k==0?c:c&(0x3f>>k);for(int j=1;j<=k;++j){if((s[i+j]&0xc0)!=0x80){++i;return -1;}v=v<<6|(s[i+j]&0x3f);}i+=k+1;return v;};
    std::string b;for(size_t i=0;i<w.size();){const int v=next(w,i);if(v<0||v>=512||back[v]<0)return true;b+=(char)back[v];}
    for(size_t i=0;i<b.size();){const int v=next(b,i);if(!(v<0x400||(v>=0x1e00&&v<0x2c00)||(v>=0xfe00&&v<0xfe10)||v==0xfffd||v>=0x1f000))return false;}
    return true;
}
__global__ void k330_move(const uint32_t* __restrict__ a,uint32_t* __restrict__ b,const int* __restrict__ from){const int s=blockIdx.x*256+threadIdx.x;if(s<V)b[blockIdx.y*(size_t)V+s]=a[blockIdx.y*(size_t)V+from[s]];}
void near_build(const std::vector<std::string>& words,uint32_t* tab,hipStream_t s){
    if(cols||(int)words.size()>V)throw std::runtime_error("short330 order: too late");
    std::vector<char> e(V,0);for(int i=0;i<V;++i)e[i]=i>=(int)words.size()||i>=SP||plain_word(words[i]);
    std::vector<int> in,out;for(int i=0;i<V;++i)(e[i]?in:out).push_back(i);
    const int fill=(256-(int)in.size()%256)%256;if((int)out.size()<fill)return;
    for(int i=0;i<fill;++i){e[out[i]]=1;in.push_back(out[i]);}
    out.erase(out.begin(),out.begin()+fill);std::sort(in.begin(),in.end());
    const int ge=(int)in.size()/256,a=std::min(ge,(int)DraftShort::CUT/256);place.assign(V,0);   // each group spread evenly over its stretch of ids, as before
    auto lay=[&](const std::vector<int>& v,int at,int g0,int n){for(int g=0;g<n;++g)for(int i=0;i<256;++i)place[(g0+g)*256+i]=v[at+i*n+g];};
    lay(in,0,0,a);lay(in,a*256,a,ge-a);lay(out,0,ge,G-ge);
    std::vector<int> was(V),from(V);for(int i=0;i<V;++i)was[DraftShort::id(V,i/256,i%256)]=i;for(int i=0;i<V;++i)from[i]=was[place[i]];
    place_up(s);int* f=nullptr;uint32_t* t=nullptr;const size_t n=(size_t)V*65*4;
    if(hipMalloc((void**)&f,V*4)||hipMalloc((void**)&t,n)||hipMemcpyAsync(f,from.data(),V*4,hipMemcpyHostToDevice,s))throw std::runtime_error("short330 order memory");
    k330_move<<<dim3(V/256,65),256,0,s>>>(tab,t,f);
    if(hipMemcpyAsync(tab,t,n,hipMemcpyDeviceToDevice,s)||hipStreamSynchronize(s)||hipGetLastError())throw std::runtime_error("short330 order move");
    hipFree(f);hipFree(t);everyday=e;near_groups=ge;wide=0;
    fprintf(stderr,"DRAFT NEAR %d of %d groups hold everyday scripts\n",ge,G);
}
void explain(int n,int id,float exact,hipStream_t s){   // proof only: where a missed id stood in the short score
    static Work* h=(Work*)malloc(sizeof(Work));
    if(hipMemcpyAsync(h,work,sizeof(Work),hipMemcpyDeviceToHost,s)||hipStreamSynchronize(s))return;
    int slot=-1;for(int i=0;i<V;++i)if(place[i]==id)slot=i;
    int rank=0,maxima=0;for(int i=0;i<V;++i)rank+=h->score[n][i]>h->score[n][slot];
    for(int i=0;i<TOP;++i)maxima+=h->top[n][i]>=h->top[n][4095];
    int in=0;for(int i=0;i<std::min(h->count[n],(int)CAP);++i)in+=h->ids[n][i]==id;
    float best=-INFINITY;for(int i=0;i<V;++i)best=std::max(best,h->score[n][i]);
    fprintf(stderr,"SHORT330 miss row %d id %d exact %.4f short %.4f rank %d best %.4f cut %.4f maxima %d count %d listed %d big",n,id,exact,h->score[n][slot],rank,best,h->top[n][4095],maxima,h->count[n],in);
    for(int j=0;j<BIG;++j)fprintf(stderr," %d:%.2f",h->dim[n][j],h->val[n][j]);
    fprintf(stderr,"\n");
}
#define CK3() do{const hipError_t e=hipGetLastError();if(e)throw std::runtime_error(std::string("short330: ")+hipGetErrorString(e));}while(0)
void step(int k,const uint32_t* tab,const uint8_t* W,const float* x,const void* y,int n,hipStream_t s){
    switch(k){
    case 0:k330_planes<<<n,256,0,s>>>(x,work);break;
    case 1:switch(n){
#define W3(Q) case Q:k330_signs<Q,2,4><<<V/128,64,0,s>>>(tab,cols,work,sid);break
        W3(2);W3(3);W3(4);W3(5);W3(6);W3(8);
        default:throw std::runtime_error("short330 width");
        }break;
    case 2:k330_cut<<<n,256,0,s>>>(work,keep());break;
    case 3:k330_scan<<<dim3((G+3)/4,n),64,0,s>>>(work,sid);break;
    case 4:k330_rows<<<dim3(CAP/16,n),64,0,s>>>(W,(const block_q8_1*)y,work);break;
    case 5:k330_best<<<n,256,0,s>>>(work,host);break;
    }
    CK3();
}
size_t room(){return sizeof(Work)+sizeof(Cols);}
bool reserve(){   // room.h; the columns are filled by the first pass
    if(!mode()||(work&&cols))return true;
    if(hipMalloc((void**)&work,sizeof(Work))==hipSuccess&&hipMalloc((void**)&cols,sizeof(Cols))==hipSuccess)return true;
    (void)hipGetLastError();if(work)hipFree(work);work=nullptr;cols=nullptr;return false;
}
static void ready(const uint8_t* W,hipStream_t s){
    static bool filled=false;
    if(!work&&hipMalloc((void**)&work,sizeof(Work)))throw std::runtime_error("short330 memory");
    if(!sid){place_default();place_up(s);}
    if(!cols&&hipMalloc((void**)&cols,sizeof(Cols)))throw std::runtime_error("short330 columns memory");
    if(!filled){k330_cols<<<V,64,0,s>>>(W,cols,sid);CK3();filled=true;}
}
void draft(const uint32_t* tab,const uint8_t* W,const float* x,int* ids,hipStream_t s){   // the candidates of one drafted token
    ready(W,s);k330_planes<<<1,256,0,s>>>(x,work);k330_dsigns<<<draft_groups(),64,0,s>>>(tab,cols,work,ids,sid);CK3();
}
static int last330=0;
bool landed(){return filled330(host->v,2*last330)&&filled330(host->id,2*last330)&&filled330(host->len,last330);}
void run(const uint32_t* tab,const uint8_t* W,const float* x,const void* y,int n,hipStream_t s){
    ready(W,s);
    if(!host&&hipHostMalloc((void**)&host,sizeof(Host),0))throw std::runtime_error("short330 host memory");
    if(poll330()&2){last330=n;for(int i=0;i<2*n;++i){((uint32_t*)host->v)[i]=EMPTY330;((uint32_t*)host->id)[i]=EMPTY330;}
        for(int i=0;i<n;++i)((uint32_t*)host->len)[i]=EMPTY330;std::atomic_thread_fence(std::memory_order_seq_cst);}
    for(int k=0;k<6;++k)step(k,tab,W,x,y,n,s);
}
void collect(int n,float* hv,int* hi,int* len){memcpy(hv,host->v,8*n);memcpy(hi,host->id,8*n);memcpy(len,host->len,4*n);
}
}}
