// The inputs and outputs use the existing R25 width-two ABI.
namespace q6_w2 {
using u4 = uint32_t __attribute__((ext_vector_type(4)));
#define Q6_W2_GLOBAL __attribute__((address_space(1)))
static __device__ __forceinline__ float hw_half(uint32_t bits) {
    __half_raw h;
    h.x = uint16_t(bits);
    return __half2float(__half(h));
}
static __device__ __forceinline__ uint32_t q6_code(const uint32_t *p, int k) {
    if (k < 3) return p[k] & 0x3f3f3f3fu;
    return ((p[0] >> 6) & 0x03030303u) | ((p[1] >> 4) & 0x0c0c0c0cu) | ((p[2] >> 2) & 0x30303030u);
}
static __device__ __forceinline__ uint32_t read_word(const uint32_t (&w)[17], int offset) {
    if (offset % 4 == 0) return w[offset / 4];
    return __builtin_amdgcn_alignbyte(w[offset / 4 + 1], w[offset / 4], offset % 4);
}
static __device__ __forceinline__ void shared_load(const uint8_t *p, int lane, uint32_t (&w)[17]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const auto words = __builtin_nontemporal_load((const Q6_W2_GLOBAL u4 *)(p + q * 1024) + lane);
        w[q*4] = words.x; w[q*4+1] = words.y; w[q*4+2] = words.z; w[q*4+3] = words.w;
    }
    w[16] = __builtin_nontemporal_load((const Q6_W2_GLOBAL uint32_t *)(p + 4096) + lane);
}
template<int Word>
__device__ __forceinline__ uint32_t weight_word(const uint8_t *p, unsigned lane) {
    const auto *quad = (const Q6_W2_GLOBAL uint32_t *)(p + (Word / 4) * 1024);
    const unsigned index = Word == 104 ? lane : 4 * lane + Word % 4;
    return __builtin_nontemporal_load(quad + index);
}

template<int Half, int Group, bool Paired>
__device__ __forceinline__ void dot_four_groups(const uint8_t *p, unsigned lane,
        const int *a, const int *b, float &x, float &y) {
    constexpr int Base = 53 * Half;
    const uint32_t scales = weight_word<Base + 48 + Group / 4>(p, lane);
    // Each four-dot group owns three packed words. Adjacent groups have
    // disjoint addresses, including the short tail at word 104.
    static_assert(Group % 4 == 0);
    auto dot = [&](auto index) {
        constexpr int i = decltype(index)::value;
        constexpr int Word = Base + 3 * i;
        const uint32_t words[]{weight_word<Word>(p, lane), weight_word<Word+1>(p, lane),
                               weight_word<Word+2>(p, lane)};
        const int *ya = a + 9 * (i / 2), *yb = b + 9 * (i / 2);
        const int sc = int8_t(scales >> (8 * (i % 4)));
        int sa = 0, sb = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = q6_code(words, j);
            const int qa = ya[1 + 4 * (i % 2) + j];
            sa = __builtin_amdgcn_sdot4(w, qa, sa, false);
            sa = __builtin_amdgcn_sdot4(0xe0e0e0e0, qa, sa, false);
            if constexpr (Paired) {
                const int qb = yb[1 + 4 * (i % 2) + j];
                sb = __builtin_amdgcn_sdot4(w, qb, sb, false);
                sb = __builtin_amdgcn_sdot4(0xe0e0e0e0, qb, sb, false);
            }
        }
        x = fmaf(hw_half(ya[0]), float(sa * sc), x);
        if constexpr (Paired) y = fmaf(hw_half(yb[0]), float(sb * sc), y);
    };
    dot(std::integral_constant<int,Group>{});
    dot(std::integral_constant<int,Group+1>{});
    dot(std::integral_constant<int,Group+2>{});
    dot(std::integral_constant<int,Group+3>{});
    asm volatile("" ::: "memory");
}

template<int Half, bool Paired>
__device__ __forceinline__ void paired_half(const uint8_t *p, unsigned lane, uint32_t d,
        const int *a, const int *b, float &x, float &y) {
    float ax = 0, by = 0;
    dot_four_groups<Half,0,Paired>(p,lane,a,b,ax,by);
    dot_four_groups<Half,4,Paired>(p,lane,a,b,ax,by);
    dot_four_groups<Half,8,Paired>(p,lane,a,b,ax,by);
    dot_four_groups<Half,12,Paired>(p,lane,a,b,ax,by);
    const float scale = hw_half(d >> (16 * Half));
    x = fmaf(ax, scale, x);
    if constexpr (Paired) y = fmaf(by, scale, y);
}

template<bool Paired>
__device__ __forceinline__ void routed_dot(const uint8_t *p, unsigned lane,
        const int *a, const int *b, float &x, float &y) {
    const uint32_t scale = weight_word<52>(p, lane);
    paired_half<0,Paired>(p,lane,scale,a,b,x,y);
    paired_half<1,Paired>(p,lane,scale,a+72,b+72,x,y);
}

__device__ __forceinline__ void paired_shared(const uint8_t *matrix, unsigned lane,
        const int *ya, const int *yb, float &a, float &b) {
#pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t w[17];
        shared_load(matrix + sb * 4352, lane, w);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int *x = ya + 18 * sb + 9 * half;
            const int *y = yb + 18 * sb + 9 * half;
            const float dw = hw_half(read_word(w, 34 * half));
            const float dx = dw * hw_half(x[0]), dy = dw * hw_half(y[0]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int w0 = read_word(w, 34 * half + 2 + 8 * j);
                const int w1 = read_word(w, 34 * half + 6 + 8 * j);
                int ax = __builtin_amdgcn_sdot4(w0, x[1 + 2 * j], 0, false);
                int by = __builtin_amdgcn_sdot4(w0, y[1 + 2 * j], 0, false);
                ax = __builtin_amdgcn_sdot4(w1, x[2 + 2 * j], ax, false);
                by = __builtin_amdgcn_sdot4(w1, y[2 + 2 * j], by, false);
                a = fmaf(dx, float(ax), a);
                b = fmaf(dy, float(by), b);
            }
        }
    }
}

struct Route { int expert, other; };

__global__ void __launch_bounds__(576)
k_q4_w2_q6_down(const uint8_t *down, size_t mat, size_t rg, const int *ids,
        const float *scores, const float *sg, const block_q8_1 *routed,
        const uint8_t *shared, size_t srg, const block_q8_1 *shq, float *output) {
    __shared__ __align__(16) int activation[18][144];
    __shared__ Route routes[16];
    __shared__ float partial[18][64];
    const unsigned lane = threadIdx.x % 64;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const unsigned tile = blockIdx.x;
    if (threadIdx.x < 16) {
        const unsigned rank = threadIdx.x;
        const int id = ids[rank];
        const unsigned other_base = rank < 8 ? 8 : 0;
        int other = -1;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (ids[other_base+j] == id) other = other_base+j;
        routes[rank] = {id, other};
    }
    for (unsigned i = threadIdx.x; i < 18 * 144; i += 576) {
        const auto *source = i < 16 * 144 ? routed : shq;
        const unsigned index = i < 16 * 144 ? i : i - 16 * 144;
        activation[i / 144][i % 144] = reinterpret_cast<const int *>(source)[index];
    }
    __syncthreads();

    if (wave == 8) {
        float a = 0, b = 0;
        paired_shared(shared + tile * srg, lane, activation[16], activation[17], a, b);
        partial[16][lane] = a;
        partial[17][lane] = b;
    } else {
#pragma unroll 1
        for (int slot = wave; slot < 16; slot += 8) {
            const Route route = routes[slot];
            if (slot >= 8 && route.other >= 0) continue;
            const auto *weights = down + mat * route.expert + rg * tile;
            const int *a = activation[slot];
            float x = 0, y = 0;
            if (route.other >= 0) {
                routed_dot<true>(weights, lane, a, activation[route.other], x, y);
                partial[route.other][lane] = y;
            } else {
                routed_dot<false>(weights, lane, a, a, x, y);
            }
            partial[slot][lane] = x;
        }
    }
    __syncthreads();
    if (wave < 2) {
        float sum = 0;
#pragma unroll
        for (int rank = 0; rank < 8; ++rank)
            sum = fmaf(scores[wave * 8 + rank], partial[wave * 8 + rank][lane], sum);
        output[wave * 2048 + tile * 64 + lane] = fmaf(partial[16 + wave][lane], sg[wave], sum);
    }
}
#undef Q6_W2_GLOBAL
} // namespace q6_w2

void q4_w2_q6_down(const DevMat & Wd, const DevMat & Sd, const int * ids, const float * wts,
        const float * sg, const block_q8_1 * hq, const block_q8_1 * shq, float * out, hipStream_t st) {
    q6_w2::k_q4_w2_q6_down<<<32, 576, 0, st>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq,
                                                 Sd.mat(0), Sd.L.rg_bytes, shq, out);
}
