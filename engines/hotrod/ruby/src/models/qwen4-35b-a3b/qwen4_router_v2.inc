// Plain Q4 packed router validated by the 202-case router-v2 lab fixture.
namespace q4_router_v2 {
// Single token, 256 experts, four expert rows per block and one shared-gate
// block. Keep Ruby's evaluation order inside each row and in the softmax.
__device__ unsigned int parallel_router_count;

struct RouteKey {
    unsigned score;
    int id;
};

static __device__ __forceinline__ bool better(RouteKey a, RouteKey b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

static __device__ __forceinline__ RouteKey shuffled(RouteKey key, int source) {
    return {__shfl(key.score, source, 64), __shfl(key.id, source, 64)};
}

// The softmax probabilities are non-negative. Unsigned FP32 words preserve
// their order. Equal words keep the reference's lower expert index first.
static __device__ __forceinline__ RouteKey wave_sort(RouteKey key, int lane) {
#pragma unroll
    for (int width = 2; width <= 64; width *= 2) {
#pragma unroll
        for (int stride = width / 2; stride; stride /= 2) {
            const RouteKey peer = shuffled(key, lane ^ stride);
            const bool prefer_better = ((lane & width) == 0) == ((lane & stride) == 0);
            if (better(peer, key) == prefer_better) key = peer;
        }
    }
    return key;
}

static __device__ __forceinline__ RouteKey sort_bitonic_eight(RouteKey key, int lane) {
#pragma unroll
    for (int stride = 4; stride; stride /= 2) {
        const RouteKey peer = shuffled(key, lane ^ stride);
        if (better(peer, key) == ((lane & stride) == 0)) key = peer;
    }
    return key;
}

static __device__ __forceinline__ float packed_low(unsigned word) {
    return __uint_as_float(word << 16);
}

static __device__ __forceinline__ float packed_high(unsigned word) {
    return __uint_as_float(word & 0xffff0000u);
}

static __device__ __forceinline__ float expert_dot(const uint2 * row, const float4 * x, int lane) {
    uint2 packed[8];
    float4 inputs[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed[k] = row[64 * k + lane];
        inputs[k] = x[64 * k + lane];
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc += packed_low(packed[k].x) * inputs[k].x;
        acc += packed_high(packed[k].x) * inputs[k].y;
        acc += packed_low(packed[k].y) * inputs[k].z;
        acc += packed_high(packed[k].y) * inputs[k].w;
    }
    return acc;
}

static __device__ __forceinline__ float shared_dot(const float4 * row, const float4 * x, int lane) {
    float4 weights[8], inputs[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        weights[k] = row[64 * k + lane];
        inputs[k] = x[64 * k + lane];
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc += weights[k].x * inputs[k].x;
        acc += weights[k].y * inputs[k].y;
        acc += weights[k].z * inputs[k].z;
        acc += weights[k].w * inputs[k].w;
    }
    return acc;
}

static __device__ __forceinline__ float wave_sum(float value) {
#pragma unroll
    for (int step = 32; step; step /= 2) value += __shfl_xor(value, step, 64);
    return value;
}

__global__ void __launch_bounds__(256)
k_parallel_router(const uint16_t * __restrict__ weights, const float * __restrict__ input,
                  int, float * logits, int, float scale, const float * __restrict__ shared,
                  int * ids, float * scores, float * gate, int) {
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    if (blockIdx.x < 64) {
        const int expert = 4 * blockIdx.x + tid / 64;
        const auto * row = reinterpret_cast<const uint2 *>(weights + size_t(expert) * Q4_E);
        const float sum = wave_sum(expert_dot(row, reinterpret_cast<const float4 *>(input), lane));
        if (lane == 0) logits[expert] = sum;
    } else if (tid < 64) {
        const float sum = wave_sum(shared_dot(reinterpret_cast<const float4 *>(shared),
                                               reinterpret_cast<const float4 *>(input), lane));
        if (lane == 0) *gate = 1.0f / (1.0f + expf(-sum));
    }

    // Same last-completer protocol as Ruby. No block waits for another.
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&parallel_router_count, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) parallel_router_count = 0;

    __shared__ float workspace[4];
    const float logit = __hip_atomic_load(logits + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const float maximum = block_max<256>(logit, workspace);
    const float ex = expf(logit - maximum);
    const float p = ex * (1.0f / block_sum<256>(ex, workspace));

    // Sort independently in all four waves and retain eight candidates per wave.
    __shared__ RouteKey keep[32];
    RouteKey key = wave_sort({__float_as_uint(p), tid}, lane);
    if (lane < 8) keep[(tid / 64) * 8 + lane] = key;
    __syncthreads();

    if (tid < 64) {
        key = tid < 32 ? keep[tid] : RouteKey{0, 0x7fffffff};
        // Merge wave pairs in parallel. Reverse the second list in each pair,
        // compare opposite entries, then sort the surviving bitonic eight.
        RouteKey peer = shuffled(key, tid ^ 15);
        if (better(peer, key)) key = peer;
        key = sort_bitonic_eight(key, lane);

        // Merge the two pair winners in lanes 0-7 and 16-23.
        peer = shuffled(key, 23 - (lane & 7));
        if (better(peer, key)) key = peer;
        key = sort_bitonic_eight(key, lane);

        // Reproduce the reference's ascending rank order of FP32 additions.
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += __uint_as_float(__shfl(key.score, i, 64));
        if (lane < 8) {
            ids[lane] = key.id;
            scores[lane] = __uint_as_float(key.score) / fmaxf(total, 6.103515625e-5f) * scale;
        }
    }
}
} // namespace q4_router_v2
