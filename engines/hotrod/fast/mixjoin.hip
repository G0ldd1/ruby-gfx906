#include <chrono>
#include <stdexcept>
// G9_R27_HC: two stream-ordered stages for the Qwen4 inject mixer.
// Only inject launches come here. No cross-TU device references or RDC.
#include "device.h"
#include "mv.h"
#include <hip/hip_fp16.h>
#include <cmath>

namespace g9 {
struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36 && Q8_BYTES == 36 && QK8 == 32);
#define Q4_HC_Q8_ONLY
#include "qwen4_dec.inc"
#undef Q4_HC_Q8_ONLY
#include "qwen4_r27_asm.inc"


// Scheduling boundary only. The compiler tracks the C++ loads and drains
// them at actual workgroup barriers, as required on gfx906.
static __device__ __forceinline__ void r27_issue() {
    __asm__ volatile("" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

static __device__ __forceinline__ void r27_read8(const float * p, float (&v)[8]) {
    const float4 * f = (const float4 *) p;
    const float4 a = f[0], b = f[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Match roundf(y/d), including negative ties. z is the original binary32
// quotient. Doubling is exact in this range. Odd trunc(2*z) rounds away
// from zero. The zero block uses divisor 1, avoiding eight EXEC toggles.
static __device__ __forceinline__ int r27_q(float y, float divisor) {
    const float z = y / divisor;
    const int n = (int) (z + z);
    return (n + 1 + (n >> 31)) >> 1;
}

// These two LDS rows only feed q8v4_dot. It reads d and qs, never d*sum.
// The external qo still gets both halfwords from the original q8_1_store_f.
static __device__ __forceinline__ void r27_store8(const float (&y)[8], block_q8_1 * row, unsigned tid) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(y[k]));
    m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));
    m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));
    const float d = m / 127.0f, divisor = m == 0.0f ? 1.0f : d;
    block_q8_1 & q = row[tid / 4];
    uint32_t * dst = (uint32_t *) q.qs + 2 * (tid % 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t pk = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) pk |= (uint32_t)(uint8_t)r27_q(y[4*j+k], divisor) << (8*k);
        dst[j] = pk;
    }
    if (tid % 4 == 0) q.ds = make_half2(d, 0.0f);
}

static __device__ __forceinline__ void r27_store1(float y, block_q8_1 * row, unsigned tid) {
    const float m = q4_max32(fabsf(y)), d = m / 127.0f;
    block_q8_1 & q = row[tid / 32];
    q.qs[tid % 32] = (int8_t) r27_q(y, m == 0.0f ? 1.0f : d);
    if (tid % 32 == 0) q.ds = make_half2(d, 0.0f);
}

// Retire a superblock across all columns before reusing its weight registers.
// Keep each column's two dot4s per FMA and its exact original j,h order.
template <int NT, int NB>
static __device__ __forceinline__ void r27_dot(const uint32_t (&words)[17], const block_q8_1 (&y)[NT][NB],
        unsigned js, float (&acc)[NT]) {
    // every column's 72 bytes in one go, then the arithmetic without a stop
    typedef uint32_t u2 __attribute__((ext_vector_type(2)));
    int yy[NT][18];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const u2 * p = (const u2 *) (y[t] + 2 * js);
#pragma unroll
        for (int i = 0; i < 9; ++i) { const u2 v = p[i]; yy[t][2*i] = v.x; yy[t][2*i+1] = v.y; }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        q8v4_dot(words, yy[t], acc[t]);
        __asm__ volatile("" : "+v"(acc[t]));
    }
}

static __device__ __forceinline__ void r27_sums(const float (&x)[4][8], unsigned peer, float (&ss)[4]) {
#pragma unroll
    for(int j=0;j<2;j++){
        float p[2][8],z[2];
#pragma unroll
        for(int i=0;i<2;i++){
#pragma unroll
            for(int k=0;k<8;k++)p[i][k]=x[2*j+i][k];
        }
        r27_sums(p,peer,z);ss[2*j]=z[0];ss[2*j+1]=z[1];
    }
}
static __device__ __forceinline__ void r27_partials(const float* part,unsigned tid,float (&lo)[4]){
#pragma unroll
    for(int t=0;t<4;t++){
        float v[12],a=0.f;
#pragma unroll
        for(int k=0;k<12;k++)v[k]=part[(k*4+t)*260+tid];
#pragma unroll
        for(int k=0;k<12;k++)a+=v[k];
        lo[t]=a*.25f;
    }
}
template <int NT>
static __device__ __forceinline__ void up21(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    static_assert(NT >= 1 && NT <= 4 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    
    const unsigned halfid=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256, wave=__builtin_amdgcn_readfirstlane(tid/64), lane=tid%64, b=blockIdx.x;
    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;

    __shared__ alignas(8) block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
    uint32_t wu[4][17];
    if(!halfid){

    q8v4_load(base, lane, wu[0]);
    q8v4_load(base + 4352, lane, wu[1]);
    const float wc = w[off];
    float x[NT], bias[NT], z[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();



#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    q8v4_load(base + 2*4352, lane, wu[2]);
    r27_issue();
    } else {
    r27_partials(part, tid, lo);

    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    }
    __syncthreads();
    if(!halfid) {
    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    q8v4_load(base + 3*4352, lane, wu[3]);
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    }
    __syncthreads();
    if(halfid)return;
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    }
    if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}
static __device__ __forceinline__ void wait_all(uint32_t*flag,uint32_t need){if(threadIdx.x==0)while((int)(atomicAdd(flag,0u)-need)<0)__asm__ volatile("s_sleep 1");__syncthreads();__atomic_thread_fence(__ATOMIC_ACQUIRE);}
template<int W,int NT>
static __device__ __forceinline__ void duo_panel(const uint8_t * __restrict__ Wd,
        const float * __restrict__ R,const float * __restrict__ bo,
        const float * __restrict__ inj,const float * __restrict__ w,
        float * __restrict__ part,float * __restrict__ scb,float eps){
    static_assert(W==4 || W==5 || W==6 || W==8);
    static_assert(NT>=2 && NT<=4);
    constexpr unsigned H=(NT+1)/2;
    constexpr bool canonical=W==4 || W==8;
    constexpr unsigned PS=260*(canonical?W:NT);
    const unsigned first=blockIdx.y*((W+1)/2);
    const unsigned s=blockIdx.x/7,local=blockIdx.x%7;
    const unsigned team=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256,lane=tid%64;
    const unsigned wave=__builtin_amdgcn_readfirstlane(tid/64);
    const bool tail=local==6,live=!tail || (team==0 && lane<12);
    const unsigned split=local/2,rg=tail?4:(2*local+team)%4;
    const unsigned p=tail?lane/4:split,r=tail?lane%4:lane;
    const unsigned js=p*4+wave;
    __shared__ float sh[NT][4],red[2][NT][4][64];
    __shared__ alignas(8) block_q8_1 yq[NT][64];

    float x[H][8],wv[8],bias[H][8],z[H],ss[H];
    r27_read8(w+s*2048+8*tid,wv);
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT)r27_read8(R+((first+t)*4+s)*2048+8*tid,x[a]);
    }
    if(bo){
#pragma unroll
        for(unsigned a=0;a<H;a++){
            const unsigned t=2*a+team;
            if(t<NT){
                z[a]=inj[(first+t)*4+s];
                r27_read8(bo+(first+t)*2048+8*tid,bias[a]);
            }
        }
        r27_issue();
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT){
            const float wi=2.0f*(1.0f/(1.0f+expf(-z[a])));
#pragma unroll
            for(int k=0;k<8;k++)x[a][k]=fmaf(wi,bias[a][k],x[a][k]);
        }
    }
    if constexpr(NT==3){
        if(!team)r27_sums(x,(lane^32u)*4,ss);
        else{
            float v[1][8],a[1];
#pragma unroll
            for(int k=0;k<8;k++)v[0][k]=x[0][k];
            r27_sums(v,(lane^32u)*4,a);ss[0]=a[0];
        }
    }else r27_sums(x,(lane^32u)*4,ss);
    if(!lane){
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT)sh[2*a+team][wave]=ss[a];
    }
    __syncthreads();
    const uint8_t *base=Wd+(rg*128+s*32+js)*4352;
    uint32_t wd[3][17];
    if(live){
        q8v4_load(base,r,wd[0]);
        if constexpr(H==1)q8v4_load(base+12*4352,r,wd[1]);
    }
    r27_issue();
    const bool needed=tail || split!=(2*wave+2)%3;
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT){
            float sum=0.0f;
#pragma unroll
            for(int k=0;k<4;k++)sum+=sh[t][k];
            const float sc=rsqrtf(fmaf(sum,1.0f/2048,eps));
            if(!local && !tid)scb[(first+t)*4+s]=sc;
            if(needed){
                float y[8];
#pragma unroll
                for(int k=0;k<8;k++)y[k]=sc*x[a][k]*wv[k];
                r27_store8(y,yq[t],tid);
            }
        }
        if constexpr(H==2){
            if(!a){
                r27_issue();
                if(live)q8v4_load(base+12*4352,r,wd[1]);
                r27_issue();
            }
        }
    }
    __syncthreads();
    if(live){
        if(p<2)q8v4_load(base+24*4352,r,wd[2]);
        r27_issue();
        float acc[NT]={};
        r27_dot(wd[0],yq,js,acc);
        r27_dot(wd[1],yq,js+12,acc);
        if(p<2)r27_dot(wd[2],yq,js+24,acc);
#pragma unroll
        for(int t=0;t<NT;t++)red[team][t][wave][lane]=acc[t];
    }
    __syncthreads();
    if(!wave && live){
        const unsigned row=64*rg+r;
        const unsigned origin=first*(canonical?260:3120);
#pragma unroll
        for(int t=0;t<NT;t++){
            const float a=((red[team][t][0][lane]+red[team][t][1][lane])+red[team][t][2][lane])+red[team][t][3][lane];
            part[origin+(3*s+p)*PS+t*260+row]=a;
        }
    }
}

template<int W,int NT>
static __device__ __forceinline__ void duo_one(const uint8_t * __restrict__ Wd,
        const float * __restrict__ R,const float * __restrict__ bo,
        const float * __restrict__ inj,const float * __restrict__ w,
        float * __restrict__ part,float * __restrict__ scb,float eps){
    static_assert(W==4 || W==5 || W==6 || W==8);
    static_assert(NT>=2 && NT<=4);
    constexpr unsigned H=(NT+1)/2;
    constexpr bool canonical=W==4 || W==8;
    constexpr unsigned PS=260*NT;
    const unsigned first=blockIdx.y*((W+1)/2);
    const unsigned s=blockIdx.x/7,local=blockIdx.x%7;
    const unsigned team=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256,lane=tid%64;
    const unsigned wave=__builtin_amdgcn_readfirstlane(tid/64);
    const bool tail=local==6,live=!tail || (team==0 && lane<12);
    const unsigned split=local/2,rg=tail?4:(2*local+team)%4;
    const unsigned p=tail?lane/4:split,r=tail?lane%4:lane;
    const unsigned js=p*4+wave;
    __shared__ float sh[NT][4],red[2][NT][4][64];
    __shared__ alignas(8) block_q8_1 yq[NT][64];

    float x[H][8],wv[8],bias[H][8],z[H],ss[H];
    r27_read8(w+s*2048+8*tid,wv);
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT)r27_read8(R+((first+t)*4+s)*2048+8*tid,x[a]);
    }
    if(bo){
#pragma unroll
        for(unsigned a=0;a<H;a++){
            const unsigned t=2*a+team;
            if(t<NT){
                z[a]=inj[(first+t)*4+s];
                r27_read8(bo+(first+t)*2048+8*tid,bias[a]);
            }
        }
        r27_issue();
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT){
            const float wi=2.0f*(1.0f/(1.0f+expf(-z[a])));
#pragma unroll
            for(int k=0;k<8;k++)x[a][k]=fmaf(wi,bias[a][k],x[a][k]);
        }
    }
    if constexpr(NT==3){
        if(!team)r27_sums(x,(lane^32u)*4,ss);
        else{
            float v[1][8],a[1];
#pragma unroll
            for(int k=0;k<8;k++)v[0][k]=x[0][k];
            r27_sums(v,(lane^32u)*4,a);ss[0]=a[0];
        }
    }else r27_sums(x,(lane^32u)*4,ss);
    if(!lane){
#pragma unroll
        for(unsigned a=0;a<H;a++)if(2*a+team<NT)sh[2*a+team][wave]=ss[a];
    }
    __syncthreads();
    const uint8_t *base=Wd+(rg*128+s*32+js)*4352;
    uint32_t wd[3][17];
    if(live){
        q8v4_load(base,r,wd[0]);
        if constexpr(H==1)q8v4_load(base+12*4352,r,wd[1]);
    }
    r27_issue();
    const bool needed=tail || split!=(2*wave+2)%3;
#pragma unroll
    for(unsigned a=0;a<H;a++){
        const unsigned t=2*a+team;
        if(t<NT){
            float sum=0.0f;
#pragma unroll
            for(int k=0;k<4;k++)sum+=sh[t][k];
            const float sc=rsqrtf(fmaf(sum,1.0f/2048,eps));
            if(!local && !tid)scb[(first+t)*4+s]=sc;
            if(needed){
                float y[8];
#pragma unroll
                for(int k=0;k<8;k++)y[k]=sc*x[a][k]*wv[k];
                r27_store8(y,yq[t],tid);
            }
        }
        if constexpr(H==2){
            if(!a){
                r27_issue();
                if(live)q8v4_load(base+12*4352,r,wd[1]);
                r27_issue();
            }
        }
    }
    __syncthreads();
    if(live){
        if(p<2)q8v4_load(base+24*4352,r,wd[2]);
        r27_issue();
        float acc[NT]={};
        r27_dot(wd[0],yq,js,acc);
        r27_dot(wd[1],yq,js+12,acc);
        if(p<2)r27_dot(wd[2],yq,js+24,acc);
#pragma unroll
        for(int t=0;t<NT;t++)red[team][t][wave][lane]=acc[t];
    }
    __syncthreads();
    if(!wave && live){
        const unsigned row=64*rg+r;
        const unsigned origin=first*(canonical?260:3120);
#pragma unroll
        for(int t=0;t<NT;t++){
            const float a=((red[team][t][0][lane]+red[team][t][1][lane])+red[team][t][2][lane])+red[team][t][3][lane];
            part[origin+(3*s+p)*PS+t*260+row]=a;
        }
    }
}

template <int NT>
static __device__ __forceinline__ void up21j(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        float * __restrict__ part, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo,unsigned k330,uint32_t*flag,uint32_t need) {
    static_assert(NT >= 1 && NT <= 4 && Q4_E == 2048 && Q4_HC == 4 && Q4_RK == 256);
    constexpr unsigned NL = 260, PS = NT * NL;
    
    const unsigned halfid=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
    const unsigned tid=threadIdx.x%256, wave=__builtin_amdgcn_readfirstlane(tid/64), lane=tid%64, b=k330;
    const unsigned tile = b, c = tile * 64 + lane, off = wave * Q4_E + c;
    const uint8_t * base = Wu + (size_t) (wave * 32 + tile) * rgu_bytes;

    __shared__ alignas(8) block_q8_1 yl[NT][Q4_RK / 32];
    __shared__ float gs[NT][Q4_HC][64];
    float xn[NT], lo[NT];
    uint32_t wu[4][17];
    if(!halfid){

    q8v4_load(base, lane, wu[0]);
    q8v4_load(base + 4352, lane, wu[1]);
    const float wc = w[off];
    float x[NT], bias[NT], z[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) x[t] = R[t * 4 * Q4_E + off];
    if (bo) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            bias[t] = bo[t * Q4_E + c];
            z[t] = inj[t * 4 + wave];
        }
        r27_issue();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = fmaf(2.0f * (1.0f / (1.0f + expf(-z[t]))), bias[t], x[t]);
    }
    r27_issue();



    q8v4_load(base + 2*4352, lane, wu[2]);r27_issue();wait_all(flag,need);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (bo) R[t * 4 * Q4_E + off] = x[t];
        xn[t] = scb[t * 4 + wave] * x[t] * wc;
    }
    } else {
    wait_all(flag,need);
    r27_partials(part, tid, lo);

    r27_issue();
#pragma unroll
    for (int t = 0; t < NT; ++t) r27_store1(lo[t] / (1.0f + expf(-lo[t])), yl[t], tid);
    }
    __syncthreads();
    if(!halfid) {
    float g[NT] = {};
    r27_dot(wu[0], yl, 0, g);
    r27_issue();
    q8v4_load(base + 3*4352, lane, wu[3]);
    r27_issue();
#pragma unroll
    for (int j = 1; j < 4; ++j) r27_dot(wu[j], yl, j, g);
#pragma unroll
    for (int t = 0; t < NT; ++t) gs[t][wave][lane] = xn[t] * (1.0f / (1.0f + expf(-g[t])));
    }
    __syncthreads();
    if(halfid)return;
    if (wave < NT) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[wave][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[wave * Q4_E + c] = a;
        q8_1_store_f(a, qo + wave * (Q4_E / 32), c);
    }
    if (wave == 3 && tile < NT && lane < Q4_HC) {
        float pv[12], a = 0.0f;
#pragma unroll
        for (int q = 0; q < 12; ++q)
            pv[q] = part[q*PS + tile*NL + Q4_RK + lane];
#pragma unroll
        for (int q = 0; q < 12; ++q) a += pv[q];
        inj_new[tile * Q4_HC + lane] = a * 0.25f;
    }
}
#define UPARGS const uint8_t*Wd,const uint8_t*Wu,float*R,const float*bo,const float*inj,float*inn,const float*nw,float*hl,float*sc,float eps,float*xo,block_q8_1*qo
// where the first half leaves token t's twelve partial sums, and the step between them
template<int N> static __device__ __forceinline__ const float*sums_at(const float*hl,unsigned t,unsigned&step){
  if(N==4||N==8){step=260*N;return hl+t*260;}
  const unsigned p=t/3;step=260*((N==5&&p)?2:3);return hl+p*9360+(t%3)*260;}
// second half, two tiles a group: all eight waves work on weights, which load before the wait for the first half
template<int N,int NT> static __device__ __forceinline__ void up_pair(const uint8_t*__restrict__ Wu,float*__restrict__ R,const float*__restrict__ bo,const float*__restrict__ inj,float*__restrict__ inn,
    const float*__restrict__ w,const float*__restrict__ hl,const float*__restrict__ scb,float*__restrict__ xo,block_q8_1*__restrict__ qo,unsigned pair,unsigned first,uint32_t*flag,uint32_t need){
  const unsigned half=__builtin_amdgcn_readfirstlane(threadIdx.x/256),tid=threadIdx.x%256,wave=__builtin_amdgcn_readfirstlane(tid/64),lane=tid%64;
  const unsigned tile=2*pair+half,c=tile*64+lane,off=wave*2048+c;const uint8_t*base=Wu+(size_t)(wave*32+tile)*4*4352;
  __shared__ alignas(8) block_q8_1 yl[NT][8];__shared__ float gs[2][NT][4][64];
  uint32_t wu[4][17];q8v4_load(base,lane,wu[0]);q8v4_load(base+4352,lane,wu[1]);
  const float wc=w[off];float x[NT],xn[NT];
#pragma unroll
  for(int t=0;t<NT;t++)x[t]=R[(first+t)*8192+off];
  if(bo){float bias[NT],z[NT];
#pragma unroll
    for(int t=0;t<NT;t++){bias[t]=bo[(first+t)*2048+c];z[t]=inj[(first+t)*4+wave];}
    r27_issue();
#pragma unroll
    for(int t=0;t<NT;t++)x[t]=fmaf(2.0f*(1.0f/(1.0f+expf(-z[t]))),bias[t],x[t]);
  }
  q8v4_load(base+2*4352,lane,wu[2]);r27_issue();
  wait_all(flag,need);
#pragma unroll
  for(int t=0;t<NT;t++){if(bo)R[(first+t)*8192+off]=x[t];xn[t]=scb[(first+t)*4+wave]*x[t]*wc;}
  {constexpr int M=(NT+1)/2;float pv[M][12];
#pragma unroll
  for(int a=0;a<M;a++){const unsigned t=2*a+half;if(t<NT){unsigned s;const float*p=sums_at<N>(hl,first+t,s);
#pragma unroll
    for(int q=0;q<12;q++)pv[a][q]=p[q*s+tid];}}
  r27_issue();
#pragma unroll
  for(int a=0;a<M;a++){const unsigned t=2*a+half;if(t<NT){float v=0.f;
#pragma unroll
    for(int q=0;q<12;q++)v+=pv[a][q];
    v*=.25f;r27_store1(v/(1.0f+expf(-v)),yl[t],tid);}}}
  __syncthreads();
  float g[NT]={};r27_dot(wu[0],yl,0,g);r27_issue();q8v4_load(base+3*4352,lane,wu[3]);r27_issue();
#pragma unroll
  for(int j=1;j<4;j++)r27_dot(wu[j],yl,j,g);
#pragma unroll
  for(int t=0;t<NT;t++)gs[half][t][wave][lane]=xn[t]*(1.0f/(1.0f+expf(-g[t])));
  __syncthreads();
  if(wave<NT){float a=0.f;
#pragma unroll
    for(int k=0;k<4;k++)a+=gs[half][wave][k][lane];
    a*=.25f;xo[(first+wave)*2048+c]=a;q8_1_store_f(a,qo+(first+wave)*64,c);}
  if(wave==3&&tile<NT&&lane<4){unsigned s;const float*p=sums_at<N>(hl,first+tile,s);float v[12],a=0.f;
#pragma unroll
    for(int q=0;q<12;q++)v[q]=p[q*s+256+lane];
#pragma unroll
    for(int q=0;q<12;q++)a+=v[q];
    inn[(first+tile)*4+lane]=a*.25f;}
}
// tokens a group of the second half, by width and layout; P: groups of the first half (28: one panel, with groups of their own for the second half)
template<int N,int V> struct Plan;
#define PLAN(N,V,PP,ONE,A,B,C) template<> struct Plan<N,V>{static constexpr int P=PP,one=ONE,a=A,b=B,c=C,g=(ONE?32:16)+(B?16:0)+(C?16:0),total=PP==28?28+g:56;};
PLAN(3,0,28,1,3,0,0) PLAN(3,1,28,0,2,1,0) PLAN(3,2,28,0,3,0,0)
PLAN(4,0,56,0,2,2,0) PLAN(4,1,28,0,2,2,0) PLAN(4,2,28,0,4,0,0)
PLAN(5,0,56,1,3,2,0) PLAN(5,1,56,0,3,2,0)
PLAN(6,0,56,0,2,2,2) PLAN(6,1,56,0,3,3,0)
PLAN(8,0,56,0,3,3,2) PLAN(8,1,56,0,4,4,0)
template<int N,int V> __global__ void __launch_bounds__(512,1) mix_g(UPARGS,uint32_t*flag,uint32_t need){
  using L=Plan<N,V>;unsigned k=blockIdx.x+28*blockIdx.y;
  if(L::P==56||k<28){
    if constexpr(N==3)duo_panel<6,3>(Wd,R,bo,inj,nw,hl,sc,eps);
    else if constexpr(L::P==28)duo_one<8,4>(Wd,R,bo,inj,nw,hl,sc,eps);
    else if constexpr(N==5){if(blockIdx.y)duo_panel<5,2>(Wd,R,bo,inj,nw,hl,sc,eps);else duo_panel<5,3>(Wd,R,bo,inj,nw,hl,sc,eps);}
    else duo_panel<N,N/2>(Wd,R,bo,inj,nw,hl,sc,eps);
    __threadfence();if(!(threadIdx.x&255))atomicAdd(flag,1u);
    if(L::P==28)return;
  }else k-=28;
  if(k>=L::g)return;
  if constexpr(L::one){if(k<32){up21j<3>(Wd,128*4352,Wu,4*4352,R,bo,inj,inn,nw,hl,sc,eps,xo,qo,k,flag,need);return;}k-=32;}
  else{if(k<16){up_pair<N,L::a>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k,0,flag,need);return;}k-=16;}
  if constexpr(L::b){if(k<16){up_pair<N,L::b>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k,L::a,flag,need);return;}k-=16;}
  if constexpr(L::c)up_pair<N,L::c>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k,L::a+L::b,flag,need);
}

// Eight tokens (G9_MIX8=1): the same halves and sums; columns two at a time in the multiply, divisions as estimate + correction (the full ones
// outside the range tested on every float), barriers that let weight reads go on, one scalar reader at the counter, extra rows with the sums.
namespace m8 {
#define BAR3 {r27_issue();asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier":::"memory");r27_issue();}
static __device__ __forceinline__ float inv3(float d){const float y=__builtin_amdgcn_rcpf(d);return fmaf(fmaf(-d,y,1.0f),y,y);}
static __device__ __forceinline__ float over3(float x,float d,float i){const float z=x*i;return fmaf(fmaf(-z,d,x),i,z);}
static __device__ __forceinline__ uint32_t near3(float z){return (uint32_t)(int)(z+copysignf(0.49999997f,z))&255u;}   // half away from zero
static __device__ __forceinline__ bool any3(bool b){return __ballot(b)!=0;}
// 1 / (1 + e^-z), n at once
template<int n> static __device__ __forceinline__ void gate3(const float(&z)[n],float(&o)[n],int live=n){
  float d[n];bool bad=false;
#pragma unroll
  for(int i=0;i<n;i++){d[i]=1.0f+expf(-z[i]);if(i<live)bad|=!(d[i]<1e37f);}
  if(any3(bad)){
#pragma unroll
    for(int i=0;i<n;i++)o[i]=1.0f/d[i];
  }else{
#pragma unroll
    for(int i=0;i<n;i++)o[i]=inv3(d[i]);}}
static __device__ __forceinline__ bool odd3(float m){return !((m>1e-28f&&m<1e37f)||m==0.0f);}
// 32 values (eight a thread, four threads) of each live column to 8 bits
template<int H,int NT> static __device__ __forceinline__ void eight3(const float(&y)[H][8],block_q8_1(*yq)[64],unsigned team,unsigned tid){
  {
    float m[H];bool bad=false;
#pragma unroll
    for(int a=0;a<H;a++){m[a]=0.0f;
#pragma unroll
      for(int k=0;k<8;k++)m[a]=fmaxf(m[a],fabsf(y[a][k]));
      m[a]=fmaxf(m[a],__int_as_float(q4_dppi<0xB1>(__float_as_int(m[a]))));m[a]=fmaxf(m[a],__int_as_float(q4_dppi<0x4E>(__float_as_int(m[a]))));
      if(2*a+team<NT)bad|=odd3(m[a]);}
    if(!any3(bad)){
#pragma unroll
      for(int a=0;a<H;a++)if(2*a+team<NT){
        const float d=over3(m[a],127.0f,1.0f/127.0f),dv=m[a]==0.0f?1.0f:d,i=inv3(dv);block_q8_1&q=yq[2*a+team][tid/4];uint32_t*dst=(uint32_t*)q.qs+2*(tid%4);
#pragma unroll
        for(int j=0;j<2;j++){uint32_t pk=0;
#pragma unroll
          for(int k=0;k<4;k++)pk|=near3(over3(y[a][4*j+k],dv,i))<<(8*k);
          dst[j]=pk;}
        if(tid%4==0)q.ds=make_half2(d,0.0f);}
      return;}}
#pragma unroll
  for(int a=0;a<H;a++)if(2*a+team<NT)r27_store8(y[a],yq[2*a+team],tid);}
// SiLU and 8 bits of a full row, n columns
template<int n> static __device__ __forceinline__ void silu3(const float(&v)[n],block_q8_1*const(&row)[n],unsigned tid,int live){
  float e[n],y[n],m[n];bool bad=false;
#pragma unroll
  for(int i=0;i<n;i++){e[i]=1.0f+expf(-v[i]);if(i<live)bad|=!(e[i]<5e34f)||odd3(fabsf(v[i]));}
  if(any3(bad)){
#pragma unroll
    for(int i=0;i<n;i++)if(i<live)r27_store1(v[i]/e[i],row[i],tid);
    return;}
  bad=false;
#pragma unroll
  for(int i=0;i<n;i++){y[i]=over3(v[i],e[i],inv3(e[i]));m[i]=q4_max32(fabsf(y[i]));if(i<live)bad|=odd3(m[i]);}
  if(any3(bad)){
#pragma unroll
    for(int i=0;i<n;i++)if(i<live)r27_store1(y[i],row[i],tid);
    return;}
#pragma unroll
  for(int i=0;i<n;i++)if(i<live){const float d=over3(m[i],127.0f,1.0f/127.0f),dv=m[i]==0.0f?1.0f:d;block_q8_1&q=row[i][tid/32];
    q.qs[tid%32]=(int8_t)near3(over3(y[i],dv,inv3(dv)));if(tid%32==0)q.ds=make_half2(d,0.0f);}}
static __device__ __forceinline__ void out3(float v,block_q8_1*__restrict__ o,unsigned k){
  {const float m=q4_max32(fabsf(v));
    if(!any3(!(m>1e-28f&&m<1e37f))){const float d=over3(m,127.0f,1.0f/127.0f);const int q=(int8_t)near3(over3(v,d,inv3(d))),sum=q4_sum32(q);block_q8_1*b=o+k/32;b->qs[k%32]=(int8_t)q;if(k%32==0)b->ds=make_half2(d,d*sum);return;}}
  q8_1_store_f(v,o,k);}
// one block of weights with every column, two columns' inputs in registers at a time
template<int A,int B,int NT,int NB> static __device__ __forceinline__ void dotp(const uint32_t(&w)[17],const block_q8_1(&y)[NT][NB],unsigned js,float(&acc)[NT]){
  typedef uint32_t u2 __attribute__((ext_vector_type(2)));int yy[B-A][18];
#pragma unroll
  for(int t=A;t<B;t++){const u2*p=(const u2*)(y[t]+2*js);
#pragma unroll
    for(int i=0;i<9;i++){const u2 v=p[i];yy[t-A][2*i]=v.x;yy[t-A][2*i+1]=v.y;}}
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for(int t=A;t<B;t++){q8v4_dot(w,yy[t-A],acc[t]);__asm__ volatile("":"+v"(acc[t]));}}
template<int NT,int NB> static __device__ __forceinline__ void dot3(const uint32_t(&w)[17],const block_q8_1(&y)[NT][NB],unsigned js,float(&acc)[NT]){
  if constexpr(NT<=2)dotp<0,NT>(w,y,js,acc);else{dotp<0,2>(w,y,js,acc);r27_issue();dotp<2,NT>(w,y,js,acc);}}
static __device__ __forceinline__ void wake3(const uint32_t*flag,uint32_t need,bool me){
  if(me){uint32_t v;
#pragma unroll 1
    do asm volatile("s_load_dword %0, %1, 0x0 glc\ns_waitcnt lgkmcnt(0)":"=&s"(v):"s"(flag):"memory");while((int)(v-need)<0);}
  BAR3
  asm volatile("buffer_wbinvl1_vol":::"memory");r27_issue();}   // results of other units are read from here on; weights under way may still come
// first half of NT of the N columns, from column first on
template<int N,int NT> static __device__ __forceinline__ void down3(const uint8_t*__restrict__ Wd,const float*__restrict__ R,const float*__restrict__ bo,const float*__restrict__ inj,const float*__restrict__ w,
    float*__restrict__ part,float*__restrict__ scb,float eps,unsigned first){
  constexpr unsigned H=(NT+1)/2;constexpr bool canonical=N==4||N==8;constexpr unsigned PS=260*(canonical?N:NT);
  const unsigned s=blockIdx.x/7,local=blockIdx.x%7;const unsigned team=__builtin_amdgcn_readfirstlane(threadIdx.x/256);
  const unsigned tid=threadIdx.x%256,lane=tid%64;const unsigned wave=__builtin_amdgcn_readfirstlane(tid/64);
  const bool tail=local==6,live=!tail||(team==0&&lane<12);const unsigned split=local/2,rg=tail?4:(2*local+team)%4,p=tail?lane/4:split,r=tail?lane%4:lane,js=p*4+wave;
  __shared__ float sh[NT][4],red[2][NT][4][64];__shared__ alignas(8) block_q8_1 yq[NT][64];
  const uint8_t*base=Wd+(rg*128+s*32+js)*4352;uint32_t wd[3][17];
  float x[H][8],wv[8],bias[H][8],z[H]={},ss[H]={};
  r27_read8(w+s*2048+8*tid,wv);
#pragma unroll
  for(unsigned a=0;a<H;a++){const unsigned t=2*a+team;if(t<NT){r27_read8(R+((first+t)*4+s)*2048+8*tid,x[a]);if(bo){z[a]=inj[(first+t)*4+s];r27_read8(bo+(first+t)*2048+8*tid,bias[a]);}}}
  r27_issue();
  const unsigned mine=team?NT/2:(NT+1)/2;   // live columns of this half of the group
  if(bo){float g[H];gate3<H>(z,g,mine);
#pragma unroll
    for(unsigned a=0;a<H;a++)if(2*a+team<NT){const float wi=2.0f*g[a];
#pragma unroll
      for(int k=0;k<8;k++)x[a][k]=fmaf(wi,bias[a][k],x[a][k]);}}
  if constexpr(NT==3){if(!team)r27_sums(x,(lane^32u)*4,ss);
    else{float v[1][8],a[1];
#pragma unroll
      for(int k=0;k<8;k++)v[0][k]=x[0][k];
      r27_sums(v,(lane^32u)*4,a);ss[0]=a[0];}
  }else r27_sums(x,(lane^32u)*4,ss);
  if(!lane)
#pragma unroll
    for(unsigned a=0;a<H;a++)if(2*a+team<NT)sh[2*a+team][wave]=ss[a];
  BAR3
  if(live){q8v4_load(base,r,wd[0]);q8v4_load(base+12*4352,r,wd[1]);}
  r27_issue();
  const bool needed=tail||split!=(2*wave+2)%3;
#pragma unroll
  for(unsigned a=0;a<H;a++){const unsigned t=2*a+team;if(t<NT){float sum=0.0f;
#pragma unroll
      for(int k=0;k<4;k++)sum+=sh[t][k];
      const float sc=rsqrtf(fmaf(sum,1.0f/2048,eps));if(!local&&!tid)scb[(first+t)*4+s]=sc;
#pragma unroll
      for(int k=0;k<8;k++)x[a][k]=sc*x[a][k]*wv[k];}}
  if(needed)eight3<H,NT>(x,yq,team,tid);
  BAR3
  if(live){
    if(p<2)q8v4_load(base+24*4352,r,wd[2]);r27_issue();
    float acc[NT]={};dot3(wd[0],yq,js,acc);r27_issue();dot3(wd[1],yq,js+12,acc);r27_issue();if(p<2)dot3(wd[2],yq,js+24,acc);
#pragma unroll
    for(int t=0;t<NT;t++)red[team][t][wave][lane]=acc[t];}
  BAR3
  if(!wave&&live){const unsigned row=64*rg+r,origin=first*(canonical?260:3120);
#pragma unroll
    for(int t=0;t<NT;t++)part[origin+(3*s+p)*PS+t*260+row]=((red[team][t][0][lane]+red[team][t][1][lane])+red[team][t][2][lane])+red[team][t][3][lane];}
}
// past every cache but the card-wide one: the first half of this launch wrote it
static __device__ __forceinline__ float scale3(const float*p){return __uint_as_float(__atomic_load_n((const uint32_t*)p,__ATOMIC_RELAXED));}
static __device__ __forceinline__ float twelve(const float(&v)[12]){float a=0.f;
#pragma unroll
  for(int q=0;q<12;q++)a+=v[q];
  return a*.25f;}
// second half, two tiles a group (16 groups): all eight waves on weights and sums; columns first..first+NT-1
template<int N,int NT> static __device__ __forceinline__ void pair3(const uint8_t*__restrict__ Wu,float*__restrict__ R,const float*__restrict__ bo,const float*__restrict__ inj,float*__restrict__ inn,const float*__restrict__ w,
    const float*__restrict__ hl,const float*__restrict__ scb,float*__restrict__ xo,block_q8_1*__restrict__ qo,unsigned pair,unsigned first,const uint32_t*flag,uint32_t need){
  const unsigned half=__builtin_amdgcn_readfirstlane(threadIdx.x/256),tid=threadIdx.x%256,wave=__builtin_amdgcn_readfirstlane(tid/64),lane=tid%64,tile=2*pair+half,c=tile*64+lane,off=wave*2048+c;
  const uint8_t*base=Wu+(size_t)(wave*32+tile)*4*4352;__shared__ alignas(8) block_q8_1 yl[NT][8];__shared__ float gs[2][NT][4][64];
  uint32_t wu[4][17];const float wc=w[off];float x[NT],bias[NT],z[NT]={},g[NT]={},xn[NT];
#pragma unroll
  for(int t=0;t<NT;t++){x[t]=R[(first+t)*8192+off];if(bo){bias[t]=bo[(first+t)*2048+c];z[t]=inj[(first+t)*4+wave];}}
  r27_issue();
#pragma unroll
  for(int j=0;j<4;j++)q8v4_load(base+j*4352,lane,wu[j]);
  r27_issue();
  if(bo){float y[NT];gate3<NT>(z,y);
#pragma unroll
    for(int t=0;t<NT;t++)x[t]=fmaf(2.0f*y[t],bias[t],x[t]);}
  wake3(flag,need,threadIdx.x<64);
#pragma unroll
  for(int t=0;t<NT;t++){if(bo)R[(first+t)*8192+off]=x[t];xn[t]=scale3(scb+(first+t)*4+wave)*x[t]*wc;}
  {constexpr int M=(NT+1)/2;float pv[M][12],ex[12]={},v[M]={};const bool extra=wave==3&&tile<NT&&lane<4;const int mine=half?NT/2:M;
#pragma unroll
  for(int a=0;a<M;a++){const unsigned t=2*a+half;if(t<NT){unsigned s;const float*p=sums_at<N>(hl,first+t,s);
#pragma unroll
    for(int q=0;q<12;q++)pv[a][q]=p[q*s+tid];}}
  if(extra){unsigned s;const float*p=sums_at<N>(hl,first+tile,s);
#pragma unroll
    for(int q=0;q<12;q++)ex[q]=p[q*s+256+lane];}
  r27_issue();
  block_q8_1*row[M];
#pragma unroll
  for(int a=0;a<M;a++){const unsigned t=2*a+half;if(t<NT)v[a]=twelve(pv[a]);row[a]=yl[t<NT?t:0];}
  if(mine)silu3<M>(v,row,tid,mine);
  if(extra)inn[(first+tile)*4+lane]=twelve(ex);}
  BAR3
#pragma unroll
  for(int j=0;j<4;j++){dot3(wu[j],yl,j,g);r27_issue();}
  {float y[NT];gate3<NT>(g,y);
#pragma unroll
    for(int t=0;t<NT;t++)gs[half][t][wave][lane]=xn[t]*y[t];}
  BAR3
  if(wave<NT){float a=0.f;
#pragma unroll
    for(int k=0;k<4;k++)a+=gs[half][wave][k][lane];
    a*=.25f;xo[(first+wave)*2048+c]=a;out3(a,qo+(first+wave)*64,c);}
}
__global__ void __launch_bounds__(512,1) mix8(UPARGS,uint32_t*flag,uint32_t need){
  const unsigned k=blockIdx.x+28*blockIdx.y;down3<8,4>(Wd,R,bo,inj,nw,hl,sc,eps,blockIdx.y*4);
  __threadfence();if(!(threadIdx.x&255))atomicAdd(flag,1u);
  if(k<16)pair3<8,3>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k,0,flag,need);
  else if(k<32)pair3<8,3>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k-16,3,flag,need);
  else if(k<48)pair3<8,2>(Wu,R,bo,inj,inn,nw,hl,sc,xo,qo,k-32,6,flag,need);
}
}

#include <cstdlib>
// G9_MIX_JOIN=1: both halves of the mixer in one launch at 3, 4, 5, 6 and 8 tokens
bool mix_join_on(int nt){static const bool on=getenv("G9_MIX_JOIN")&&atoi(getenv("G9_MIX_JOIN"));return on&&(nt==3||nt==4||nt==5||nt==6||nt==8);}
void mix_join(int nt,UPARGS,hipStream_t st){
  static thread_local uint32_t*flag=nullptr;static thread_local uint32_t asked=0;
  if(!inn)throw std::runtime_error("mix_join: inject mixers only");
  if(!flag){G9_CK(hipMalloc((void**)&flag,64));G9_CK(hipMemsetAsync(flag,0,64,st));}
#define GO(N,V) case N: asked+=2*Plan<N,V>::P;mix_g<N,V><<<(Plan<N,V>::P==28?dim3(Plan<N,V>::total):dim3(28,2)),512,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo,flag,asked);break;
  static const bool eight=getenv("G9_MIX8")&&atoi(getenv("G9_MIX8"));
  if(nt==8&&eight){asked+=112;m8::mix8<<<dim3(28,2),512,0,st>>>(Wd,Wu,R,bo,inj,inn,nw,hl,sc,eps,xo,qo,flag,asked);G9_CK(hipGetLastError());return;}
  switch(nt){GO(3,1) GO(4,0) GO(5,0) GO(6,0) GO(8,0) default:throw std::runtime_error("mix_join width");}
  G9_CK(hipGetLastError());}
}
