// Score planes are [KV head][G query heads + pooled][stride].
__global__ void fold_standardize(float *scores, size_t stride, int G, int count) {
    __shared__ float red[4];
    float *plane = scores + ((size_t)blockIdx.y*(G+1)+blockIdx.x)*stride;
    float sum = 0;
    for (int i=threadIdx.x; i<count; i+=256) sum += plane[i];
    const float mean = block_sum256(sum, red)/count;
    float ss = 0;
    for (int i=threadIdx.x; i<count; i+=256) {
        const float x = plane[i]-mean;
        ss += x*x;
    }
    const float inv = 1.f/(sqrtf(block_sum256(ss, red)/count)+1e-6f);
    for (int i=threadIdx.x; i<count; i+=256) plane[i] = (plane[i]-mean)*inv;
}

__global__ void fold_pool(float *scores, size_t stride, int G, int count) {
    int i = blockIdx.x*256+threadIdx.x;
    if (i >= count) return;
    float *p = scores + (size_t)blockIdx.y*(G+1)*stride+i;
    float best = -INFINITY;
    for (int g=0; g<G; ++g) best = fmaxf(best,p[g*stride]);
    p[G*stride] = best;
}

using FoldRank = unsigned long long;
__device__ inline FoldRank fold_rank(float v, unsigned page) {
    // Use page ID only for exact ties, including signed zero.
    if (isnan(v)) v=-INFINITY;
    unsigned u = __float_as_uint(v == 0.f ? 0.f : v);
    unsigned key = (u >> 31) ? ~u : u ^ 0x80000000u;
    return (FoldRank(key)<<32) | ~page;
}

// Pass one finds the exact composite cutoff by MSD radix. Pass two
// compacts the unique winners and sorts them in LDS for quota merging.
__global__ void fold_rank_heads(const float *scores, size_t stride, int count, int k,
                                const int *map, int *ranks) {
    if (k<=0) return;
    constexpr int N = FOLD_MAX_CANDIDATES;
    static_assert(N == 256 && FOLD_MAX_K <= N);
    const int t = threadIdx.x, row = blockIdx.y*gridDim.x+blockIdx.x;
    scores += row*stride;
    if (map) map += blockIdx.y*N;
    __shared__ unsigned bins[256], remaining, used;
    __shared__ FoldRank cutoff, winners[N];
    if (t == 0) { remaining = k; cutoff = 0; used = 0; }
    winners[t] = 0;
    __syncthreads();
    FoldRank mask = 0;
    for (int shift=56; shift>=0 && count>N; shift-=8) {
        bins[t] = 0;
        __syncthreads();
        for (int i=t; i<count; i+=256) {
            FoldRank key = fold_rank(scores[i],map ? map[i] : i);
            if ((key & mask) == cutoff) atomicAdd(&bins[(key>>shift)&255],1u);
        }
        __syncthreads();
        if (t == 0) {
            for (int digit=255; digit>=0; --digit) {
                if (remaining <= bins[digit]) {
                    cutoff |= FoldRank(digit)<<shift;
                    break;
                }
                remaining -= bins[digit];
            }
        }
        mask |= FoldRank(255)<<shift;
        __syncthreads();
    }
    for (int i=t; i<count; i+=256) {
        FoldRank key = fold_rank(scores[i],map ? map[i] : i);
        if (count<=N) winners[t]=key;
        else if (key >= cutoff) winners[atomicAdd(&used,1u)] = key;
    }
    __syncthreads();
    for (int width=2; width<=N; width*=2) {
        for (int step=width/2; step; step/=2) {
            int j = t^step;
            if (j>t) {
                FoldRank a=winners[t], b=winners[j];
                if ((a<b) != bool(t&width)) { winners[t]=b; winners[j]=a; }
            }
            __syncthreads();
        }
    }
    if (t<k) ranks[row*N+t] = int(~unsigned(winners[t]));
}

// Each list has k unique entries. Even with complete overlap each head
// therefore has an unused candidate until the last slot is filled.
__global__ void fold_quota(const int *ranks, int G, int k, int *out, int pitch,
                           int *effective) {
    constexpr int N = FOLD_MAX_CANDIDATES;
    const int h=blockIdx.x, t=threadIdx.x;
    ranks += h*(G+1)*N;
    __shared__ int chosen[N];
    // Open addressing keeps the serial part linear on overlapping lists.
    __shared__ int seen[2*N];
    __shared__ int cursor[FOLD_MAX_G];
    seen[t]=seen[t+N]=-1;
    if (t<G) cursor[t]=0;
    __syncthreads();
    if (!t) {
        const int shared=(k+1)/2;
        for (int i=0; i<k; ++i) {
            const int g=i<shared ? G : (i-shared)%G;
            for (;;) {
                int page=ranks[g*N+(g==G ? i : cursor[g]++)];
                int slot=(unsigned(page)*2654435761u)>>23;
                while (seen[slot]>=0 && seen[slot]!=page) slot=(slot+1)%(2*N);
                if (seen[slot]>=0) continue;
                seen[slot]=page;
                chosen[i]=page;
                break;
            }
        }
        if (effective) effective[h]=k;
    }
    __syncthreads();
    if (t<k) {
        int index=0;
        for (int j=0; j<k; ++j) index += chosen[j]<chosen[t];
        out[h*pitch+index]=chosen[t];
    }
}
