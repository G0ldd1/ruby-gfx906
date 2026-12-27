// Inkling's grouped expert matvecs (mv.h: ink_plan_groups, ink_mv_grouped), kernels and launches.
#include "mv_fast.cuh"
#include "ink_group_options.h"

namespace g9 {

// Groups of 3/4 can have irregular column distances. One destination per
// original selection, in the same split-K order as the pair kernel.
template<ggml_type T, int Count>
static __device__ __forceinline__ void ink_columns(const uint8_t * mat, size_t group, int code,
        const block_q8_1 * y, int pitch, int shift, float * out, int N, int full, int rem, int tail) {
    constexpr int BS=QT<T>::bs, G=g_of(BS), W=G*BS/4, BPQ=QT<T>::qk/QK8_1;
    const int S=blockDim.x/64, lane=threadIdx.x%64;
    const int wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    extern __shared__ float red[];
    __shared__ uint32_t lds[Fast<T>::lds_words > 0 ? Fast<T>::lds_words : 1];
    Fast<T>::init(lds);
    __syncthreads();
    const uint8_t * base=mat+size_t(blockIdx.x)*group;
    int dst[Count];
    const CAS int * in[Count];
    float acc[Count]={};
#pragma unroll
    for(int k=0;k<Count;k++) {
        dst[k]=k ? ((code >> (7*k)) & 127)-1 : int(blockIdx.z);
        in[k]=(const CAS int *)(y+(dst[k]>>shift)*pitch);
    }
    auto consume=[&](const uint32_t * words,int j) {
#pragma unroll
        for(int k=0;k<Count;k++) {
            float tmp[1]={acc[k]};
            fast_sb<T,1,0,0,G,BS,BPQ,W>(words,in[k],0,(int64_t)j*G*BPQ,tmp,lds);
            acc[k]=tmp[0];
            // Limit live Q8 activation loads to a pair at a time on gfx906.
            if constexpr (T == GGML_TYPE_Q8_0 && Count == 4) {
                if (k == 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
    };
    uint32_t wa[W];
    for(int j=wave;j<full;j+=S) {
        load_words<W,0,W>(base+size_t(j)*W*256,lane,wa);
        consume(wa,j);
    }
    if(rem && wave==full%S) {
        const auto * sb=base+size_t(full)*W*256;
#pragma unroll
        for(int j=0;j<W;j++)wa[j]=j<tail?((const GAS uint32_t *)(sb+j*256))[lane]:0u;
#pragma unroll
        for(int k=0;k<Count;k++)
            fast_blocks_tail<T,0,G,BS,BPQ>(wa,in[k]+int64_t(full)*G*BPQ*9,acc[k],lds,rem);
    }
#pragma unroll
    for(int k=0;k<Count;k++)red[(k*S+wave)*64+lane]=acc[k];
    __syncthreads();
    if(!wave) {
        const int row=blockIdx.x*64+lane;
#pragma unroll
        for(int k=0;k<Count;k++) {
            float sum=0;
            for(int j=0;j<S;j++)sum+=red[(k*S+j)*64+lane];
            if(row<N)out[dst[k]*N+row]=sum;
        }
    }
}

template<ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(T == GGML_TYPE_NVFP4 ? 6 : G9_FASTN_WPE)))
k_ink_groups(const uint8_t * w,size_t bytes,const int * plan,const block_q8_1 * y,int pitch,int shift,
             float * out,int N,int full,int rem,int tail,size_t group) {
    const int a=blockIdx.z,code=plan[a];
    if(code<0)return;
    const auto * mat=w+size_t(code & 127)*bytes;
    if(code>>21) {
        ink_columns<T,4>(mat,group,code,y,pitch,shift,out,N,full,rem,tail);
        return;
    }
    if(code>>14) {
        ink_columns<T,3>(mat,group,code,y,pitch,shift,out,N,full,rem,tail);
        return;
    }
    if(code>>7)ink_columns<T,2>(mat,group,code,y,pitch,shift,out,N,full,rem,tail);
    else mv_fast_body<T,1,0>(mat,y+(a>>shift)*pitch,0,out+a*N,0,N,full,rem,tail,group,0);
}

// The routing and projection launches must agree on the maximum group.
// A three-way match is legal in the four-column kernel.
static int ink_group_limit(int writers) {
    static const int limit = ink_group_override();
    if (limit == 2 || limit == 4) return limit;
    return writers <= 2 ? 2 : 4;
}

// The eight picks from each writer occupy a contiguous range of lanes.
// Intersect seven ballots to find lanes with equal 7-bit expert IDs.
// Each leader records the expert and up to three 1-based lane numbers.
// Followers do no work. Reduction still walks each writer's picks in order.
__global__ void k_ink_plan(const int * ids, int n, int * plan, int limit) {
    const int i = threadIdx.x, id = i < n ? ids[i] : 0;
    uint64_t peers = __ballot(i < n);
#pragma unroll
    for (int b = 0; b < 7; ++b) {
        const bool bit = (id >> b) & 1;
        const uint64_t mask = __ballot(bit);
        peers &= bit ? mask : ~mask;
    }
    if (i >= n) return;
    const uint64_t lower = (uint64_t(1) << i) - 1;
    uint64_t above = peers & ~(lower | (uint64_t(1) << i));
    if (__builtin_popcountll(peers & lower) % limit) { plan[i]=-1; return; }
    int code=id;
#pragma unroll
    for (int k=1;k<4;k++) {
        if (k<limit && above) {
            code|=(1+__builtin_ctzll(above))<<(7*k);
            above&=above-1;
        }
    }
    plan[i]=code;
}

void ink_plan_groups(const int * ids, int n, int * plan, hipStream_t s) {
    mv_units_load();
    k_ink_plan<<<1, 64, 0, s>>>(ids, n, plan, ink_group_limit(n/8));
}

// A block takes the same branch in all waves. The same split-K and
// reduction as mv_q8_ids apply to both outputs. No resort or scatter.
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(T == GGML_TYPE_NVFP4 ? 6 : G9_FASTN_WPE)))
k_ink_mv_pairs(const uint8_t * __restrict__ w, size_t bytes, const int * plan,
               const block_q8_1 * y, int pitch, int shift, float * out, int N,
               int full, int rem, int tail, size_t group) {
    const int a = blockIdx.z, code = plan[a];
    if (code < 0) return;
    const int b = (code >> 7) - 1;
    const auto * W = w + size_t(code & 127) * bytes;
    const auto * x = y + (a >> shift) * pitch;
    float * dst = out + a * N;
    if (b < 0)
        mv_fast_body<T,1,0>(W,x,0,dst,0,N,full,rem,tail,group,0);
    else
        mv_fast_body<T,2,0>(W,x,((b >> shift) - (a >> shift)) * pitch,
                             dst,(b - a) * N,N,full,rem,tail,group,0);
}

bool ink_mv_grouped(const DevMat & W, const int * plan, int writers, bool gate,
                  const void * y, float * out, hipStream_t s) {
    mv_units_load();
    const auto & L = W.L;
    if (L.row || g_generic || writers < 2 || writers > 8) return false;
    const int S = ids_waves(L);
    auto launch = [&](auto tag) {
        const dim3 grid((unsigned)L.n_rg,1,(unsigned)writers*8);
        if (ink_group_limit(writers)==4) {
            k_ink_groups<decltype(tag)::value><<<grid,64*S,4*S*64*sizeof(float),s>>>(
                W.d,L.mat_bytes,plan,(const block_q8_1 *)y,L.K/QK8,gate?3:0,out,
                L.N,L.nsb_full,L.rem,L.W_tail,L.rg_bytes);
        }
        else k_ink_mv_pairs<decltype(tag)::value><<<grid,64*S,2*S*64*sizeof(float),s>>>(
            W.d,L.mat_bytes,plan,(const block_q8_1 *)y,L.K/QK8,gate?3:0,out,
            L.N,L.nsb_full,L.rem,L.W_tail,L.rg_bytes);
    };
    if (L.type == GGML_TYPE_NVFP4) launch(std::integral_constant<ggml_type,GGML_TYPE_NVFP4>{});
    else if (L.type == GGML_TYPE_Q8_0) launch(std::integral_constant<ggml_type,GGML_TYPE_Q8_0>{});
    else return false;
    return true;
}

} // namespace g9
