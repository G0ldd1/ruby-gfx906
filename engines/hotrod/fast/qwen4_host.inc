
static __device__ __forceinline__ int exact25(int a,int s) {
    int p;
    asm("v_mul_i32_i24 %0, %1, %2" : "=v"(p) : "v"(a), "v"(s));
    return p;
}

static __device__ __forceinline__ void pair419(
        const uint8_t *sb, int lane, const int *y0, const int *y1,
        const int *sum0, const int *sum1, bool pair, float &a, float &b) {
    const auto *weights = (const Q4G q4u4 *) sb;
    const q4u4 header = weights[lane];
    const float d = q8_h2f(header.x & 0xffffu), dmin = q8_h2f(header.x >> 16);
    uint32_t fields = header.y, next = header.z, last = header.w;
    float sd0 = 0.f, sm0 = 0.f, sd1 = 0.f, sm1 = 0.f;
#pragma unroll 1
    for (int group = 0; group < 8; ++group) {
        const int scale = fields & 63u, minimum = (fields >> 6) & 63u;
        fields = (fields >> 12) | (next << 20);
        next = (next >> 12) | (last << 20);
        last >>= 12;

        const q4u4 codes = weights[(group + 1) * 64 + lane];
        int dot0 = 0, dot1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (codes[k & 3] >> (4 * (k >> 2))) & 0x0f0f0f0fu;
            dot0 = __builtin_amdgcn_sdot4(int(q), y0[group * 9 + 1 + k], dot0, false);
            if (pair)
                dot1 = __builtin_amdgcn_sdot4(int(q), y1[group * 9 + 1 + k], dot1, false);
        }
        const float d0 = q8_h2f(uint32_t(y0[group * 9]) & 0xffffu);
        sd0 += d0 * float(exact25(dot0, scale));
        sm0 += d0 * float(exact25(sum0[group], minimum));
        if (pair) {
            const float d1 = q8_h2f(uint32_t(y1[group * 9]) & 0xffffu);
            sd1 += d1 * float(exact25(dot1, scale));
            sm1 += d1 * float(exact25(sum1[group], minimum));
        }
    }
    a += d * sd0 - dmin * sm0;
    if (pair) b += d * sd1 - dmin * sm1;
}
static __device__ __forceinline__ void pair519(
        const uint8_t *sb, int lane, const int *y0, const int *y1,
        const int *sum0, const int *sum1, bool pair, float &a, float &b) {
    const auto *weights = (const Q4G q4u4 *) sb;
    const q4u4 header = weights[lane];
    const float d = q8_h2f(header.x & 0xffffu), dmin = q8_h2f(header.x >> 16);
    uint32_t fields = header.y, next = header.z, last = header.w;
    float sd0 = 0.f, sm0 = 0.f, sd1 = 0.f, sm1 = 0.f;
    // 4 groups per bank. The 5 packed quads are reused across both columns.
#pragma unroll 1
    for (int halfid = 0; halfid < 2; ++halfid) {
        uint32_t codes[20];
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const q4u4 pack = weights[(1 + 5 * halfid + t) * 64 + lane];
#pragma unroll
            for (int u = 0; u < 4; ++u) codes[t * 4 + u] = pack[u];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int group = halfid * 4 + j;
            const int scale = fields & 63u, minimum = (fields >> 6) & 63u;
            fields = (fields >> 12) | (next << 20);
            next = (next >> 12) | (last << 20);
            last >>= 12;


            int dot0 = 0, dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = q4_r11_code<GGML_TYPE_Q5_K>(codes + 5 * j, k);
                dot0 = __builtin_amdgcn_sdot4(int(q), y0[group * 9 + 1 + k], dot0, false);
                if (pair)
                    dot1 = __builtin_amdgcn_sdot4(int(q), y1[group * 9 + 1 + k], dot1, false);
            }
            const float d0 = q8_h2f(uint32_t(y0[group * 9]) & 0xffffu);
            sd0 += d0 * float(exact25(dot0, scale));
            sm0 += d0 * float(exact25(sum0[group], minimum));
            if (pair) {
                const float d1 = q8_h2f(uint32_t(y1[group * 9]) & 0xffffu);
                sd1 += d1 * float(exact25(dot1, scale));
                sm1 += d1 * float(exact25(sum1[group], minimum));
            }
        }
    }
    a += d * sd0 - dmin * sm0;
    if (pair) b += d * sd1 - dmin * sm1;
}
template<bool Q5>
__global__ void __launch_bounds__(512) k_pair25(
        const uint8_t *wg, const uint8_t *wu, const uint8_t *sg, const uint8_t *su,
        const int *ids, const block_q8_1 *y, block_q8_1 *hq, block_q8_1 *shq, size_t mat) {
    constexpr int NB = Q4_E / 32;
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int z = (int) blockIdx.y - 1;
    const bool shared = z < 0;
    int expert = 0, second = 1;
    if (!shared) {
        expert = __builtin_amdgcn_readfirstlane(ids[z]);
        const int other = z < 8 ? 8 : 0;
        const int probe = lane < 8 ? ids[other + lane] : -1;
        const auto hits = __ballot(probe == expert);
        // A repeated expert is handled by its first-column block, regardless of rank.
        if (z >= 8 && hits) return;
        second = hits ? 8 + __ffsll(hits) - 1 : -1;
    }
    const bool pair = second >= 0;
    const int slot[2] = {shared ? 0 : z, second};
    __shared__ int yi[2][NB * 9], sum[2][NB];
    __shared__ float gate[2][8][64], up[2][8][64];
    const int live = pair ? 2 : 1;
    for (int t = 0; t < live; ++t) {
        const auto *src = reinterpret_cast<const int *>(y + (shared ? slot[t] : slot[t] / 8) * NB);
        for (int i = tid; i < NB * 9; i += 512) yi[t][i] = src[i];
        if (!shared && tid < NB) {
            int s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = __builtin_amdgcn_sdot4(0x01010101, src[9 * tid + 1 + j], s, false);
            sum[t][tid] = s;
        }
    }
    __syncthreads();
    // Retire each projection into LDS before loading the next bank.
#pragma unroll 1
    for (int projection = 0; projection < 2; ++projection) {
        float a = 0.f, b = 0.f;
        if (shared) {
            const auto *base = projection ? su : sg;
#pragma unroll 1
            for (int sb = wave; sb < Q4_E / 64; sb += 8) {
                const size_t off = (row * (Q4_E / 64) + sb) * Q4_W2_PAIR_S_SB;
                uint32_t w[17];
                q4_r11_load<true>(base + off, lane, w);
                q8v4_dot(w, yi[0] + sb * 18, a);
                q8v4_dot(w, yi[1] + sb * 18, b);
            }
        } else {
            const auto *base = projection ? wu : wg;
            constexpr size_t stride = Q5 ? Q5_W2_PAIR_G_SB : Q4_W2_PAIR_G_SB;
            const size_t off = expert * mat + (row * 8 + wave) * stride;
            if constexpr (Q5)
                pair519(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
            else
                pair419(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
        }
        auto *dst = projection ? up : gate;
        dst[0][wave][lane] = a;
        if (pair) dst[1][wave][lane] = b;
    }
    __syncthreads();
    if (wave < live) {
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a += gate[wave][k][lane];
            b += up[wave][k][lane];
        }
        auto *dst = (shared ? shq : hq) + slot[wave] * (512 / 32);
        q8_1_store_f((a / (1.f + expf(-a))) * b, dst, row * 64 + lane);
    }
}

thread_local int tail33=0,seen33=0,pair33=0,n25=0;
static thread_local int by33[9]={},total25=0;
struct Backup33 {
    block_q8_1 gate[8*128],share[8*16];
    float out[8*2048];
    unsigned bad[5];
};
static thread_local Backup33 *bk33=nullptr;
static void start33(hipStream_t st) {
    if(!bk33){
        G9_CK(hipMalloc((void**)&bk33,sizeof(Backup33)));
        G9_CK(hipMemsetAsync(bk33,0,sizeof(Backup33),st));
    }
}
__global__ void cmp33(Backup33 *p,const block_q8_1 *g,const block_q8_1 *sh,const float *o,int z){
    int l=blockIdx.x*256+threadIdx.x,rows=o?1:2;
    unsigned *bad=p->bad+(o?0:3);
    if(l<rows*128*9&&((const unsigned*)(p->gate+z*128))[l]!=((const unsigned*)g)[l])atomicAdd(bad,1u);
    if(l<rows*16*9&&((const unsigned*)(p->share+z*16))[l]!=((const unsigned*)sh)[l])atomicAdd(bad+1,1u);
    if(o&&l<2048&&__float_as_uint(p->out[z*2048+l])!=__float_as_uint(o[l]))atomicAdd(bad+2,1u);
}
// Only the temporary LDS representation for Q4_K weights changes.
// The shared expert keeps its regular q8_1 view. A lane packs 8 bytes
// into 8 unsigned low nibbles and 8 signed high nibbles in R11 order.
static __device__ __forceinline__ void stage40(const int *src, int *yi,int *sum,unsigned tid,bool shared) {
    if(shared) {
        for(unsigned j=tid;j<576;j+=512)yi[j]=src[j];
    } else if(tid<256) {
        unsigned i=tid/4, j=tid%4;
        unsigned p=src[9*i+1+j],q=src[9*i+5+j];
        unsigned lo=(p&0x0f0f0f0fU)|((q<<4)&0xf0f0f0f0U);
        unsigned hi=((p>>4)&0x0f0f0f0fU)|(q&0xf0f0f0f0U);
        int h=__builtin_amdgcn_sdot8(int(hi),0x11111111,0,false);
        int s=__builtin_amdgcn_sdot4(int(p),0x01010101,0,false);
        s=__builtin_amdgcn_sdot4(int(q),0x01010101,s,false);
        s+=q4_dppi<0xB1>(s);
        h+=q4_dppi<0xB1>(h);
        s+=q4_dppi<0x4E>(s);
        h+=q4_dppi<0x4E>(h);
        yi[9*i+1+j]=int(lo);
        yi[9*i+5+j]=int(hi);
        if(!j){
            sum[i]=s;
            yi[9*i]=int((unsigned(src[9*i])&65535U)|(unsigned(h)<<19));
        }
    }
}
static __device__ __forceinline__ int dot40(const uint32_t *q,const int *y) {
    int high=y[0]>>16;
    unsigned low=0;
#pragma unroll
    for(int j=0;j<4;++j){
        high=__builtin_amdgcn_sdot8(int(q[j]^0x88888888u),y[j+5],high,false);
        low=__builtin_amdgcn_udot8(q[j],unsigned(y[j+1]),low,false);
    }
    return high*16+int(low);
}
static __device__ __forceinline__ void sb40(const uint8_t *sb,int lane,const int *y,const int *sums,float &a){
    uint32_t w[36];q4_r11_load<true>(sb,lane,w);
    const float d=q8_h2f(w[0]&65535u),m=q8_h2f(w[0]>>16);
    float sd=0.f,sm=0.f;
#pragma unroll
    for(int i=0;i<8;i++) {
        const float dy=q8_h2f(unsigned(y[i*9])&65535u);
        int dot=dot40(w+4+4*i,y+9*i);
        sd+=dy*float(dot*q4_r11_field(w,2*i));
        sm+=dy*float(sums[i]*q4_r11_field(w,2*i+1));
    }
    a+=d*sd-m*sm;
}


static __device__ __forceinline__ void two40(
        const uint8_t *sb, int lane, const int *y0, const int *y1,
        const int *sum0, const int *sum1, bool pair, float &a, float &b) {
    const auto *weights = (const Q4G q4u4 *) sb;
    const q4u4 header = weights[lane];
    const float d = q8_h2f(header.x & 0xffffu), dmin = q8_h2f(header.x >> 16);
    uint32_t fields = header.y, next = header.z, last = header.w;
    float sd0 = 0.f, sm0 = 0.f, sd1 = 0.f, sm1 = 0.f;
#pragma unroll 1
    for (int group = 0; group < 8; ++group) {
        const int scale = fields & 63u, minimum = (fields >> 6) & 63u;
        fields = (fields >> 12) | (next << 20);
        next = (next >> 12) | (last << 20);
        last >>= 12;

        const q4u4 codes = weights[(group + 1) * 64 + lane];

        uint32_t qw[4]={codes.x,codes.y,codes.z,codes.w};
        int dot0=dot40(qw,y0+group*9);
        int dot1=pair?dot40(qw,y1+group*9):0;
        const float d0 = q8_h2f(uint32_t(y0[group * 9]) & 0xffffu);
        sd0 += d0 * float(dot0 * scale);
        sm0 += d0 * float(sum0[group] * minimum);
        if (pair) {
            const float d1 = q8_h2f(uint32_t(y1[group * 9]) & 0xffffu);
            sd1 += d1 * float(dot1 * scale);
            sm1 += d1 * float(sum1[group] * minimum);
        }
    }
    a += d * sd0 - dmin * sm0;
    if (pair) b += d * sd1 - dmin * sm1;
}
template<bool Q5>
__global__ void __launch_bounds__(512) pair40(
        const uint8_t *wg, const uint8_t *wu, const uint8_t *sg, const uint8_t *su,
        const int *ids, const block_q8_1 *y, block_q8_1 *hq, block_q8_1 *shq, size_t mat) {
    constexpr int NB = Q4_E / 32;
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int z = (int) blockIdx.y - 1;
    const bool shared = z < 0;
    int expert = 0, second = 1;
    if (!shared) {
        expert = __builtin_amdgcn_readfirstlane(ids[z]);
        const int other = z < 8 ? 8 : 0;
        const int probe = lane < 8 ? ids[other + lane] : -1;
        const auto hits = __ballot(probe == expert);
        // A repeated expert is handled by its first-column block, regardless of rank.
        if (z >= 8 && hits) return;
        second = hits ? 8 + __ffsll(hits) - 1 : -1;
    }
    const bool pair = second >= 0;
    const int slot[2] = {shared ? 0 : z, second};
    __shared__ int yi[2][NB * 9], sum[2][NB];
    __shared__ float gate[2][8][64], up[2][8][64];
    const int live = pair ? 2 : 1;
    for (int t = 0; t < live; ++t) {
        const auto *src = reinterpret_cast<const int *>(y + (shared ? slot[t] : slot[t] / 8) * NB);
        stage40(src,yi[t],sum[t],tid,shared);
    }
    __syncthreads();
    // Retire each projection into LDS before loading the next bank.
#pragma unroll 1
    for (int projection = 0; projection < 2; ++projection) {
        float a = 0.f, b = 0.f;
        if (shared) {
            const auto *base = projection ? su : sg;
#pragma unroll 1
            for (int sb = wave; sb < Q4_E / 64; sb += 8) {
                const size_t off = (row * (Q4_E / 64) + sb) * Q4_W2_PAIR_S_SB;
                uint32_t w[17];
                q4_r11_load<true>(base + off, lane, w);
                q8v4_dot(w, yi[0] + sb * 18, a);
                q8v4_dot(w, yi[1] + sb * 18, b);
            }
        } else {
            const auto *base = projection ? wu : wg;
            constexpr size_t stride = Q5 ? Q5_W2_PAIR_G_SB : Q4_W2_PAIR_G_SB;
            const size_t off = expert * mat + (row * 8 + wave) * stride;
            if constexpr (Q5)
                q5_w2_pair_sb(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
            else
                two40(base + off, lane, yi[0] + wave * 72, yi[1] + wave * 72,
                              sum[0] + wave * 8, sum[1] + wave * 8, pair, a, b);
        }
        auto *dst = projection ? up : gate;
        dst[0][wave][lane] = a;
        if (pair) dst[1][wave][lane] = b;
    }
    __syncthreads();
    if (wave < live) {
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a += gate[wave][k][lane];
            b += up[wave][k][lane];
        }
        auto *dst = (shared ? shq : hq) + slot[wave] * (512 / 32);
        q8_1_store_f((a / (1.f + expf(-a))) * b, dst, row * 64 + lane);
    }
}
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) gate40(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.z : blockIdx.x;
    const int rank = (int) blockIdx.y - (Cached ? 1 : 0);
    const bool shared = Cached ? rank < 0 : rank == 8;
    const int z = shared ? t : t * 8 + rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    static_assert(Cached && !Compact && T==GGML_TYPE_Q4_K);
    stage40(reinterpret_cast<const int*>(y+t*NB),yi,ysum,tid,shared);
    __syncthreads();
    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            sb40((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            sb40(Wg + off, lane, yb, sy, ag);
            sb40(Wu + off, lane, yb, sy, au);
        }
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}

static __device__ __forceinline__ void dot56(const uint32_t (&w)[17], const int * __restrict__ yb, float & acc) {
    {
        const float dw = q8_h2f(w[0] & 0xFFFFu), dy = q8_h2f((uint32_t) yb[0] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int a0 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 1], w[2 * h], 2);
            const int a1 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 2], w[2 * h + 1], 2);
            int sumi = __builtin_amdgcn_sdot4(a0, yb[1 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4(a1, yb[2 + 2 * h], sumi, false);
            acc = fmaf(dw * dy, float(sumi), acc);
        }
    }
    {
        const float dw = q8_h2f(w[8] >> 16), dy = q8_h2f((uint32_t) yb[9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int sumi = __builtin_amdgcn_sdot4((int) w[9 + 2 * h], yb[10 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4((int) w[10 + 2 * h], yb[11 + 2 * h], sumi, false);
            acc = fmaf(dw * dy, float(sumi), acc);
        }
    }
}

static thread_local unsigned hist56[9][2]={};
static thread_local size_t count56=0;
static __device__ __forceinline__ void pairshared56(const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg,const uint8_t * __restrict__ Su,size_t srg_bytes,
        block_q8_1 * __restrict__ shq) {
    const unsigned x=blockIdx.x*2,m=x>=gridDim.x;
    const unsigned t=x-m*gridDim.x,r=blockIdx.z*2+m;
    const unsigned tid=threadIdx.x,lane=tid%64,wave=__builtin_amdgcn_readfirstlane(tid/64);
    __shared__ int yi[1152];
    __shared__ float gate[2][8][64],up[2][8][64];
    const int *src=(const int*)(y+t*64);
    yi[tid]=src[tid];yi[tid+512]=src[tid+512];
    if(tid<128)yi[tid+1024]=src[tid+1024];
    __syncthreads();
    float a=0.f,b=0.f,c=0.f,d=0.f;
#pragma unroll 1
    for(int sb=wave;sb<32;sb+=8){
        const size_t off=r*srg_bytes+sb*17*256;
        uint32_t g[17],u[17];
        q4_r11_load<true>(Sg+off,lane,g);
        q4_r11_load<true>(Su+off,lane,u);
        dot56(g,yi+sb*18,a);
        dot56(g,yi+576+sb*18,b);
        dot56(u,yi+sb*18,c);
        dot56(u,yi+576+sb*18,d);
    }
    gate[0][wave][lane]=a;gate[1][wave][lane]=b;
    up[0][wave][lane]=c;up[1][wave][lane]=d;
    __syncthreads();
    if(wave<2){
        float g=0.f,u=0.f;
#pragma unroll
        for(int k=0;k<8;k++){g+=gate[wave][k][lane];u+=up[wave][k][lane];}
        q8_1_store_f((g/(1.f+expf(-g)))*u,shq+(t+wave)*16,r*64+lane);
    }
}
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) p4gate56(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    static_assert(Cached && !Compact);
    const int t=blockIdx.x;
    if(blockIdx.y==0){
        pairshared56(y,Sg,Su,srg_bytes,shq);
        return;
    }
    const int y56=int(blockIdx.y)-1;
    const int r=2*int(blockIdx.z)+(y56>>3),rank=y56&7;
    constexpr bool shared=false;
    const int z=t*8+rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    static_assert(Cached && !Compact && T==GGML_TYPE_Q4_K);
    stage40(reinterpret_cast<const int*>(y+t*NB),yi,ysum,tid,shared);
    __syncthreads();
    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            sb40((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            sb40(Wg + off, lane, yb, sy, ag);
            sb40(Wu + off, lane, yb, sy, au);
        }
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) p5gate56(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    static_assert(Cached && !Compact);
    const int t=blockIdx.x;
    if(blockIdx.y==0){
        pairshared56(y,Sg,Su,srg_bytes,shq);
        return;
    }
    const int y56=int(blockIdx.y)-1;
    const int r=2*int(blockIdx.z)+(y56>>3),rank=y56&7;
    constexpr bool shared=false;
    const int z=t*8+rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    if constexpr (!Cached) {
        q4_yload(y, NB, yi, ysum, ys16);
    } else {
        const int * src = (const int *) (y + t * NB);
        const int b = tid / 8, j = tid % 8, i = b * 9 + 1 + j;
        const int q = src[i];
        yi[i] = q;
        if (tid < NB) yi[9 * tid] = src[9 * tid];
        if (!shared) {
            int s = __builtin_amdgcn_sdot4(0x01010101, q, 0, false);
            s += q4_dppi<0xB1>(s);
            s += q4_dppi<0x4E>(s);
            if constexpr (T == GGML_TYPE_Q6_K) {
                if ((j & 3) == 0) ys16[tid / 4] = s;
            } else {
                s += __shfl_xor(s, 4, 64);
                if (j == 0) ysum[b] = s;
            }
        }
        __syncthreads();
    }

    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            q4_r11_sb<T, Cached>((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            q4_r11_sb<T, Cached>(Wg + off, lane, yb, sy, ag);
            q4_r11_sb<T, Cached>(Wu + off, lane, yb, sy, au);
        }
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}
static __device__ __forceinline__ void pairshared57(const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg,const uint8_t * __restrict__ Su,size_t srg_bytes,
        block_q8_1 * __restrict__ shq) {
    const unsigned t=blockIdx.x*2,r=blockIdx.y;
    const unsigned live=t+1<(gridDim.x==26?3u:5u)?2:1;
    const unsigned tid=threadIdx.x,lane=tid%64,wave=__builtin_amdgcn_readfirstlane(tid/64);
    __shared__ int yi[1152];
    __shared__ float gate[2][8][64],up[2][8][64];
    const int *src=(const int*)(y+t*64);
    yi[tid]=src[tid];
    if(tid<64)yi[tid+512]=src[tid+512];
    if(live==2){
        yi[tid+576]=src[tid+576];
        if(tid<64)yi[tid+1088]=src[tid+1088];
    }
    __syncthreads();
    float a=0.f,b=0.f,c=0.f,d=0.f;
#pragma unroll 1
    for(int sb=wave;sb<32;sb+=8){
        const size_t off=r*srg_bytes+sb*17*256;
        uint32_t g[17],u[17];
        q4_r11_load<true>(Sg+off,lane,g);
        q4_r11_load<true>(Su+off,lane,u);
        dot56(g,yi+sb*18,a);
        if(live==2)dot56(g,yi+576+sb*18,b);
        dot56(u,yi+sb*18,c);
        if(live==2)dot56(u,yi+576+sb*18,d);
    }
    gate[0][wave][lane]=a;gate[1][wave][lane]=b;
    up[0][wave][lane]=c;up[1][wave][lane]=d;
    __syncthreads();
    if(wave<live){
        float g=0.f,u=0.f;
#pragma unroll
        for(int k=0;k<8;k++){g+=gate[wave][k][lane];u+=up[wave][k][lane];}
        q8_1_store_f((g/(1.f+expf(-g)))*u,shq+(t+wave)*16,r*64+lane);
    }
}
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) p4gate57(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    static_assert(Cached && !Compact);
    const unsigned w=gridDim.x==26?3:5;
    const unsigned x=blockIdx.x, head=(w+1)/2;
    if(x<head){
        pairshared57(y,Sg,Su,srg_bytes,shq);
        return;
    }
    const unsigned flat=x-head,inv=w==3?86:52;
    const int r=blockIdx.y,rank=(flat*inv)>>8,t=flat-rank*w;
    constexpr bool shared=false;
    const int z=t*8+rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    static_assert(Cached && !Compact && T==GGML_TYPE_Q4_K);
    stage40(reinterpret_cast<const int*>(y+t*NB),yi,ysum,tid,shared);
    __syncthreads();
    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            sb40((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            sb40(Wg + off, lane, yb, sy, ag);
            sb40(Wu + off, lane, yb, sy, au);
        }
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}
template <ggml_type T, bool Cached, bool Compact>
__global__ void __launch_bounds__(512) p5gate57(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids, const block_q8_1 * __restrict__ y,
        const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t srg_bytes,
        block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    constexpr int NB = Q4_E / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    static_assert(Cached && !Compact);
    const unsigned w=gridDim.x==26?3:5;
    const unsigned x=blockIdx.x, head=(w+1)/2;
    if(x<head){
        pairshared57(y,Sg,Su,srg_bytes,shq);
        return;
    }
    const unsigned flat=x-head,inv=w==3?86:52;
    const int r=blockIdx.y,rank=(flat*inv)>>8,t=flat-rank*w;
    constexpr bool shared=false;
    const int z=t*8+rank;
    const int e = shared ? 0 : ids[z];
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    __shared__ int yi[NB * 9], ysum[NB], ys16[NB * 2];
    __shared__ float rg[8][64], ru[8][64];

    if constexpr (!Cached) {
        q4_yload(y, NB, yi, ysum, ys16);
    } else {
        const int * src = (const int *) (y + t * NB);
        const int b = tid / 8, j = tid % 8, i = b * 9 + 1 + j;
        const int q = src[i];
        yi[i] = q;
        if (tid < NB) yi[9 * tid] = src[9 * tid];
        if (!shared) {
            int s = __builtin_amdgcn_sdot4(0x01010101, q, 0, false);
            s += q4_dppi<0xB1>(s);
            s += q4_dppi<0x4E>(s);
            if constexpr (T == GGML_TYPE_Q6_K) {
                if ((j & 3) == 0) ys16[tid / 4] = s;
            } else {
                s += __shfl_xor(s, 4, 64);
                if (j == 0) ysum[b] = s;
            }
        }
        __syncthreads();
    }

    float ag = 0.0f, au = 0.0f;
    int up_wave = wave;
    if constexpr (Compact) {
        // Loop gate then up, except where R9 assigns them to different waves.
        const bool split = Cached && G == 2 && !shared;
        if (split) up_wave = wave ^ 4;
        if (shared || split || wave < 8 / G) {
#pragma unroll 1
            for (int pass = 0; pass < (split ? 1 : 2); ++pass) {
                const bool up = split ? wave >= 4 : pass != 0;
                float a = 0.0f;
                if (shared) {
                    const uint8_t * base = (up ? Su : Sg) + (size_t) r * srg_bytes;
                    a = q4_r19_shared<Cached, Q4_E / 64, 8>(base, lane, yi, wave);
                } else {
                    const int sb = wave % (8 / G);
                    const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
                    const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
                    q4_r19_sb<T, Cached>((up ? Wu : Wg) + off, lane, yi + sb * 8 * G * 9, sy, a);
                }
                if (up) au = a;
                else ag = a;
            }
        }
    } else if (shared) {
#pragma unroll 2
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            const size_t off = (size_t) r * srg_bytes + (size_t) sb * 17 * 256;
            uint32_t w[17];
            q4_r11_load<Cached>(Sg + off, lane, w);
            q8v4_dot(w, yi + sb * 18, ag);
            q4_r11_load<Cached>(Su + off, lane, w);
            q8v4_dot(w, yi + sb * 18, au);
        }
    } else {
        const int sb = wave % (8 / G);
        const size_t off = (size_t) e * mat_bytes + (size_t) r * rg_bytes + (size_t) sb * W * 256;
        const int * yb = yi + sb * 8 * G * 9;
        const int * sy = G == 2 ? ys16 + sb * 32 : ysum + sb * 8;
        if constexpr (Cached && T == GGML_TYPE_Q6_K) {
            // Gate and up both occupy slots 0..3, each followed by four +0s.
            float a = 0.0f;
            q4_r11_sb<T, Cached>((wave < 4 ? Wg : Wu) + off, lane, yb, sy, a);
            if (wave < 4) ag = a;
            else au = a;
            up_wave = wave ^ 4;
        } else if (wave < 8 / G) {
            q4_r11_sb<T, Cached>(Wg + off, lane, yb, sy, ag);
            q4_r11_sb<T, Cached>(Wu + off, lane, yb, sy, au);
        }
    }
    rg[wave][lane] = ag;
    ru[up_wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        block_q8_1 * dst = (shared ? shq : hq) + z * (512 / 32);
        q8_1_store_f((g / (1.0f + expf(-g))) * u, dst, r * 64 + lane);
    }
}
// Only the long, single-stream verifier. Exactly one group wins per token bank.
// No waiting group. The independent shared sigmoid does not feed selection.
namespace route212 {

// Whole wave, four probability words per lane in original expert order.
static __device__ __forceinline__ unsigned qsort906_hi(unsigned a, unsigned b) {
    return a>b ? a : b;
}
static __device__ __forceinline__ void qsort906_pair(unsigned &a, unsigned &b) {
    const unsigned hi=qsort906_hi(a,b), lo=a<b ? a : b;
    a=hi; b=lo;
}
static __device__ __forceinline__ unsigned qsort906_wave(unsigned m) {
    m=qsort906_hi(m,(unsigned)q4_dppi<0xB1>((int)m));
    m=qsort906_hi(m,(unsigned)q4_dppi<0x4E>((int)m));
    m=qsort906_hi(m,(unsigned)q4_dppi<0x141>((int)m));
    m=qsort906_hi(m,(unsigned)q4_dppi<0x140>((int)m));
    const unsigned m0=(unsigned)__builtin_amdgcn_readlane((int)m,0);
    const unsigned m1=(unsigned)__builtin_amdgcn_readlane((int)m,16);
    const unsigned m2=(unsigned)__builtin_amdgcn_readlane((int)m,32);
    const unsigned m3=(unsigned)__builtin_amdgcn_readlane((int)m,48);
    return qsort906_hi(qsort906_hi(m0,m1),qsort906_hi(m2,m3));
}

static __device__ __forceinline__ float xor_sum113(float a){
    return sum99(a);
}
static __device__ __forceinline__ float max113(float a){
    float b=q4_max32(a);
    int i=__float_as_int(b);
    return fmaxf(__int_as_float(__builtin_amdgcn_readlane(i,0)),__int_as_float(__builtin_amdgcn_readlane(i,32)));
}
__device__ unsigned tickets[32]={};
template<int NT>
__global__ void __launch_bounds__(256,3) pairs(
        const uint4 *__restrict__ W,const float *__restrict__ x,const float *__restrict__ ws,
        float *lg,int *ids,float *wts,float *sg,float scale){
    static_assert(NT>=2 && NT<=8 && NT!=7 && Q4_E==2048);
    constexpr int K=8, pairs_per_group=NT==2?2:1;
    constexpr int groups=128/pairs_per_group, banks=NT>4?2:1, span=(NT+banks-1)/banks;
    const int lane=threadIdx.x&63;
    const int wave=__builtin_amdgcn_readfirstlane(int(threadIdx.x)>>6);
    const int b=blockIdx.x;
    if(b<banks){
        const int t=b*span+wave;
        if(wave<span && t<NT){
            float s=0.f;
#pragma unroll
            for(int k=0;k<8;k++){
                float4 h=reinterpret_cast<const float4*>(ws)[64*k+lane];
                float4 a=reinterpret_cast<const float4*>(x+t*2048)[64*k+lane];
                s=fmaf(h.x,a.x,s);s=fmaf(h.y,a.y,s);s=fmaf(h.z,a.z,s);s=fmaf(h.w,a.w,s);
            }
            s=sum99(s);
            if(!lane)sg[t]=1.f/(1.f+expf(-s));
        }
        return;
    }
    const int bank=(b-banks)%banks, group=(b-banks)/banks;
    const int slot=NT==2 ? (wave>>1) : 0;
    const int col=NT==2 ? (wave&1) : wave;
    const int t0=bank*span, token=t0+col;
    const int row=2*(group*pairs_per_group+slot);
    __shared__ uint2 tile[pairs_per_group*1024];
    __shared__ unsigned done;
    // Each uint4 is eight successive, losslessly narrowed FP32 weights.
#pragma unroll
    for(int u=0;u<pairs_per_group*2;u++){
        const unsigned i=threadIdx.x+u*256;
        const uint4 p=W[group*pairs_per_group*512+i];
        tile[i*2]=make_uint2(p.x,p.y);
        tile[i*2+1]=make_uint2(p.z,p.w);
    }
    __syncthreads();
    if(col<span && token<NT){
        float a=0.f,z=0.f;
#pragma unroll
        for(int k=0;k<8;++k){
            const int i=64*k+lane;
            const float4 v=reinterpret_cast<const float4*>(x+token*2048)[i];
            const uint2 p=tile[slot*1024+i],q=tile[slot*1024+512+i];
            a=fmaf(__uint_as_float(p.x<<16),v.x,a);
            z=fmaf(__uint_as_float(q.x<<16),v.x,z);
            a=fmaf(__uint_as_float(p.x&0xffff0000u),v.y,a);
            z=fmaf(__uint_as_float(q.x&0xffff0000u),v.y,z);
            a=fmaf(__uint_as_float(p.y<<16),v.z,a);
            z=fmaf(__uint_as_float(q.y<<16),v.z,z);
            a=fmaf(__uint_as_float(p.y&0xffff0000u),v.w,a);
            z=fmaf(__uint_as_float(q.y&0xffff0000u),v.w,z);
        }
        a=sum99(a);z=sum99(z);
        if(!lane){
            __hip_atomic_store(lg+token*256+row,a,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(lg+token*256+row+1,z,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __threadfence();
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
    if(!threadIdx.x){
        unsigned *p=tickets+16*bank;
        const unsigned old=__hip_atomic_fetch_add(p,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        done=old==groups-1;
        if(old==groups-1)__hip_atomic_store(p,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
    if(!done || wave>=span || t0+wave>=NT)return;
    __threadfence();
    const int t=t0+wave,e=lane,l=lane;
ids+=8*t;wts+=8*t;
    float kv[4];
#pragma unroll
    for(int j=0;j<4;++j) kv[j]=__hip_atomic_load(lg+t*256+j*64+l,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
    float mx=max113(fmaxf(fmaxf(kv[0],kv[1]),fmaxf(kv[2],kv[3])));
    float sum=0.f;
#pragma unroll
    for(int j=0;j<4;++j){
        kv[j]=expf(kv[j]-mx);
        float partial=xor_sum113(kv[j]);
        sum+=__int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(partial)));
    }
#pragma unroll
    for(int j=0;j<4;++j)kv[j]*=(1.f/sum);

        int myid = 0; float myw = 0.0f, s = 0.0f;

        unsigned key[4];
        bool bad=false;
#pragma unroll
        for(int j=0;j<4;++j) {
            const unsigned u=__float_as_uint(kv[j]);
            // Only +0 and positive normals <= 1. Preserve the old path for
            // signed zero, nonfinite values and any FTZ-sensitive comparison.
            bad |= u!=0 && u-0x00800000u>0x3f000000u;
            key[j]=(u<<2)+(4u-(unsigned)j);
        }
        if(!__ballot(bad)) {
            unsigned a=key[0], b=key[1], c=key[2], d=key[3];
            qsort906_pair(a,b); qsort906_pair(c,d);
            qsort906_pair(a,c); qsort906_pair(b,d); qsort906_pair(b,c);
#pragma unroll 1
            for(int k=0;k<8;++k) {
                const unsigned winner=qsort906_wave(a);
                const unsigned long long owners=__ballot(a==winner);
                const int ln=__ffsll((long long)owners)-1;
                const unsigned tkey=winner-1u;
                const int bi=(int)((3u-(tkey&3u))*64u)+ln;
                const float mx2=__uint_as_float(tkey>>2);
                const bool take=e==ln;
                a=take ? b : a; b=take ? c : b;
                c=take ? d : c; d=take ? 0u : d;
                if(e==k) { myid=bi; myw=mx2; }
                s+=mx2;
            }
        } else {
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            float m = bv;
            m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x141>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x140>(__float_as_int(m))));
            const int mi = __float_as_int(m);
            const float mx2 = fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
                                    fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
            int bi = 0x7fffffff;
            if (mx2 != -INFINITY) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == mx2 && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
            }
            if (e == k) { myid = bi; myw = mx2; }
            s += mx2;
        }
        }
        if (e < K) { ids[e] = myid; wts[e] = myw / fmaxf(s, 6.103515625e-5f) * scale; }
}

// Guard all inactive slots and all four output slices of Backup33::out.
constexpr int L=16,I=L+2048+16,B=I+64+16,S=B+64+16,WORDS=2304;
static_assert(S+8+16<=WORDS && WORDS<8*2048);
__global__ void compare(const float *p,const float *lg,const int *ids,const float *wt,
        const float *sg,int nt,unsigned *flag){
    int i=blockIdx.x*256+threadIdx.x;
    unsigned u=__float_as_uint(p[i]),bad=0;
    if(i>=L && i<L+256*nt)bad=(u!=__float_as_uint(lg[i-L]) || !isfinite(p[i]))?1:0;
    else if(i>=I && i<I+8*nt)bad=(u!=unsigned(ids[i-I]) || u>=256)?2:0;
    else if(i>=B && i<B+8*nt)bad=(u!=__float_as_uint(wt[i-B]) || !isfinite(p[i]))?4:0;
    else if(i>=S && i<S+nt)bad=(u!=__float_as_uint(sg[i-S]) || !isfinite(p[i]))?8:0;
    else bad=(u!=0xffffffffu)?16:0;
    if(!i && (tickets[0] || tickets[16] || q4_rb_cnt[0] || q4_rb_cnt[1]))bad|=32;
    if(bad)atomicOr(flag,bad);
}
struct State { hipStream_t st; const void *owner; unsigned mask,seen[9],fit; bool proof; };
static thread_local State s{};
static inline void must(bool ok){if(!ok)throw std::runtime_error("212 router admission or count");}
static void prep(const void *owner,hipStream_t st){
    if(s.owner){must(s.owner==owner && s.st==st);return;}
    const char *w=getenv("G9_ROUTE212_WIDTHS"),*p=getenv("G9_ROUTE212");
    must(w && *w && p && st);
    for(;*w;++w){
        must(*w>='2' && *w<='8' && *w!='7' && !(s.mask&(1u<<(*w-'0'))));
        s.mask|=1u<<(*w-'0');
    }
    s.proof=!strcmp(p,"check");
    must((s.proof || !strcmp(p,"measure")) && s.proof==bool(getenv("G9_LAB_COMPARE40")));
    hipStreamCaptureStatus cap;
    G9_CK(hipStreamIsCapturing(st,&cap));must(cap==hipStreamCaptureStatusNone);
    s.owner=owner;s.st=st;
}
template<int N> static void run(const uint4 *p,const float *x,const float *ws,
        float *lg,int *ids,float *wt,float *sg,float scale,hipStream_t st){
    constexpr int grid=N==2?65:(N>4?258:129);
    if(!(s.fit&(1u<<N))){
        hipFuncAttributes a{};int occ=0;
        G9_CK(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(pairs<N>)));
        G9_CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ,pairs<N>,256,0));
        must(a.numRegs>0 && a.numRegs<=84 && !a.localSizeBytes && a.maxThreadsPerBlock>=256 && occ>=3);
        fprintf(stderr,"FIT212 %d %d %d %zu\n",N,occ,a.numRegs,size_t(a.sharedSizeBytes));
        s.fit|=1u<<N;
    }
    pairs<N><<<grid,256,0,st>>>(p,x,ws,lg,ids,wt,sg,scale);
    G9_CK(hipGetLastError());++s.seen[N];
}
static void report(const unsigned *totals){
    if(!s.owner)return;
    for(int w:{2,3,4,5,6,8}){
        const unsigned expected=(s.mask&(1u<<w)) ? totals[w]/24*40 : 0;
        must(totals[w]%24==0 && s.seen[w]==expected);
        fprintf(stderr,"CHECK212 %d %u %u\n",w,s.seen[w],s.proof?273*w*s.seen[w]:0);
        s.seen[w]=0;
    }
}
__global__ void pack41(const unsigned *w,unsigned *o,unsigned *bad){
    const unsigned i=blockIdx.x*256+threadIdx.x,a=w[2*i],b=w[2*i+1];
    if((a|b)&0xffffu)atomicAdd(bad,1u);
    o[i]=(a>>16)|(b&0xffff0000u);
}
// The draft layer's router, packed once from the resident FP32 weights; null if the packing would lose a bit.
static const uint4* draft_router(const void *w,hipStream_t st){
    static const void *src=nullptr;static uint4 *p=nullptr;static bool ok=false;
    if(src==w)return ok?p:nullptr;
    must(!src);src=w;unsigned *bad=nullptr,n=0;
    G9_CK(hipMalloc((void**)&p,1048576));G9_CK(hipMalloc((void**)&bad,4));G9_CK(hipMemsetAsync(bad,0,4,st));
    pack41<<<1024,256,0,st>>>((const unsigned*)w,(unsigned*)p,bad);G9_CK(hipGetLastError());
    G9_CK(hipStreamSynchronize(st));G9_CK(hipMemcpy(&n,bad,4,hipMemcpyDeviceToHost));G9_CK(hipFree(bad));
    ok=!n;fprintf(stderr,"DROUTE packed, inexact words %u\n",n);return ok?p:nullptr;
}
} // namespace route212
// The draft layer's Q8_0 experts, one token, K = 8, F = 512: k_q4_gu's sums in their order, gate and up loaded before one wait (G9_DRAFT_EXP=0: k_q4_gu).
namespace draft8{
// all words of a superblock have arrived
static __device__ __forceinline__ void held(uint32_t (&w)[17]){asm volatile("" : "+v"(w[3]),"+v"(w[7]),"+v"(w[11]),"+v"(w[15]),"+v"(w[16]));}
__global__ void __launch_bounds__(512) gu(const uint8_t *__restrict__ Wg,const uint8_t *__restrict__ Wu,size_t mat,size_t rgb,const int *__restrict__ ids,
        const block_q8_1 *__restrict__ y,const uint8_t *__restrict__ Sg,const uint8_t *__restrict__ Su,size_t srg,block_q8_1 *__restrict__ hq,block_q8_1 *__restrict__ shq){
    __shared__ uint4 y4[144];__shared__ float rg[8][64],ru[8][64];
    const int z=blockIdx.y,tid=threadIdx.x,wave=tid/64,lane=tid%64;const bool sh=z>=8;
    if(tid<144)y4[tid]=((const uint4*)y)[tid];
    const int *yi=(const int*)y4;
    const size_t off=sh?(size_t)blockIdx.x*srg:(size_t)ids[z]*mat+(size_t)blockIdx.x*rgb;
    const uint8_t *G=(sh?Sg:Wg)+off,*U=(sh?Su:Wu)+off;float ag=0.0f,au=0.0f;
    uint32_t g[17],u[17];
    q8v4_load(G+(size_t)wave*4352,lane,g);q8v4_load(U+(size_t)wave*4352,lane,u);
    __syncthreads();
#pragma unroll
    for(int i=0;i<4;++i){
        const int sb=wave+8*i;
        if(i){q8v4_load(G+(size_t)sb*4352,lane,g);q8v4_load(U+(size_t)sb*4352,lane,u);}
        held(g);held(u);
        q8v4_dot(g,yi+sb*18,ag);q8v4_dot(u,yi+sb*18,au);
    }
    rg[wave][lane]=ag;ru[wave][lane]=au;
    __syncthreads();
    if(wave==0){
        float a=0.0f,b=0.0f;
#pragma unroll
        for(int k=0;k<8;++k){a+=rg[k][lane];b+=ru[k][lane];}
        q8_1_store_f((a/(1.0f+expf(-a)))*b,sh?shq:hq+(int64_t)z*16,blockIdx.x*64+lane);
    }
}
static bool on(){static const bool b=!getenv("G9_DRAFT_EXP")||atoi(getenv("G9_DRAFT_EXP"));return b;}
} // namespace draft8
thread_local int live40=0,n40=0;
static thread_local unsigned totals40[9]={};
__global__ void compare40(Backup33 *p,const block_q8_1 *g,const block_q8_1 *sh,int nt){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<nt*128*9&&((const unsigned*)p->gate)[i]!=((const unsigned*)g)[i])atomicAdd(p->bad+3,1u);
    if(i<nt*16*9&&((const unsigned*)p->share)[i]!=((const unsigned*)sh)[i])atomicAdd(p->bad+4,1u);
}


typedef unsigned s16x43 __attribute__((ext_vector_type(16)));
typedef unsigned s2x43 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ void row43(const uint32_t (&weights)[17],const int* ptr,float& acc){
    s16x43 q;
    s2x43 last;
    asm volatile("s_load_dwordx16 %0, %2, 0\n"
                 "s_load_dwordx2 %1, %2, 64\n"
                 "s_waitcnt lgkmcnt(0)\n"
                 : "=&s"(q),"=&s"(last):"s"(ptr):"memory");
    int words[18];
#pragma unroll
    for(int j=0;j<16;++j)words[j]=(int)q[j];
    words[16]=(int)last[0];words[17]=(int)last[1];
    q8v4_dot(weights,words,acc);
}
template <int m, int NC>
__global__ void __launch_bounds__(256) scalar43(const uint8_t * __restrict__ Wd, size_t rg_bytes, const block_q8_1 * __restrict__ yq,
        float * __restrict__ part, int64_t ps, int NL, int nt) {
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    __shared__ float red[NC][4][64];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64, s = blockIdx.y / m, p = blockIdx.y % m;
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t >= nt) break;
        const int * yb = (const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) row43(wv[i], yb + 2 * js * 9, acc);
        }
        red[t][wave][lane] = acc;
    }
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t >= nt) break;
                const float a = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
                part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
            }
        }
    }
}
static thread_local float* other43=nullptr;
static thread_local unsigned* mismatch43=nullptr;
static thread_local size_t compared43=0;
thread_local int n43=0;
__global__ void cmp43(const float*a,const float*b,unsigned n,unsigned*bad){
 unsigned i=blockIdx.x*256+threadIdx.x;
 if(i<n&&__float_as_uint(a[i])!=__float_as_uint(b[i]))atomicAdd(bad,1u);
}

static thread_local unsigned counts59[9]={};
static thread_local unsigned long long bytes59=0;
static thread_local unsigned* bad59=nullptr;
static thread_local float* saved59=nullptr;
static thread_local size_t space59=0;
__global__ void cmp59(const float *a,const float *b,unsigned *bad,int ps,int n0){
    const int t=blockIdx.y;
    const int i=threadIdx.x+blockIdx.x*256;
    const int size=((n0+t+31)>>5)*16*258;
    if(i<size && __float_as_uint(a[t*ps+i])!=__float_as_uint(b[t*ps+i]))atomicAdd(bad,1u);
}
// Pre-integration-only Q6 output head. Compact 1680 bytes per row, wave-owned row bundle.
namespace head101 {
using V4 = unsigned __attribute__((ext_vector_type(4)));
using V2 = unsigned __attribute__((ext_vector_type(2)));
constexpr unsigned Rows = 248320;
struct Table {
    V4 lo[Rows][64];
    V2 hi[Rows][64];
    unsigned short scales[Rows][64];
    unsigned short half[Rows][8];
};
static_assert(sizeof(Table)==417177600);
struct alignas(64) Audit {unsigned bad; unsigned logits[8*Rows];};
static thread_local Table* table=nullptr;
static thread_local Audit* expected=nullptr;
static thread_local const uint8_t* matrix=nullptr;
static thread_local unsigned called[9]={}, converted=0;
static thread_local size_t compared=0;
static __device__ __forceinline__ unsigned load32(const uint8_t *p){
    return (unsigned)p[0]|((unsigned)p[1]<<8)|((unsigned)p[2]<<16)|((unsigned)p[3]<<24);
}
__global__ void convert(Table *out,const uint8_t* __restrict__ w){
    const unsigned row=blockIdx.x,l=threadIdx.x,b=l/8,c=l%8,group=c/4,s=c%4;
    const uint8_t* src=w+row*1680+210*b;
    const uint8_t* lo=src+64*group+16*s;
    const uint8_t* hi=src+128+32*group+16*(s&1);
    V4 q;V2 hh;
#pragma unroll
    for(unsigned j=0;j<4;++j)q[j]=load32(lo+4*j);
#pragma unroll
    for(unsigned j=0;j<2;++j){
        unsigned a=(load32(hi+8*j)>>(2*(s/2)))&0x33333333u;
        unsigned d=(load32(hi+8*j+4)>>(2*(s/2)))&0x33333333u;
        hh[j]=a|(d<<2);
    }
    out->lo[row][l]=q;
    out->hi[row][l]=hh;
    out->scales[row][l]=src[192+8*group+s]|((unsigned)src[196+8*group+s]<<8);
    if(!c)out->half[row][b]=*(const unsigned short*)(src+208);
}
static __device__ __forceinline__ float product(float x,float y){
    float z;asm("v_mul_f32_e32 %0,%1,%2":"=v"(z):"v"(x),"v"(y));return z;
}
template<int D> static __device__ __forceinline__ float peer(float x){
    if constexpr (D==32)return __shfl_xor(x,32,64);
    else return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x),31|(D<<10)));
}
template<int D,int N> static __device__ __forceinline__ float scatter(float *u,int l){
    if constexpr(N>1){
#pragma unroll
        for(int i=0;i<N/2;++i){
            const bool up=(l&D);
            const float a=up?u[N/2+i]:u[i];
            const float b=up?u[i]:u[N/2+i];
            u[i]=a+peer<D>(b);
        }
        return scatter<D/2,N/2>(u,l);
    }else if constexpr(D>0){
        u[0]+=peer<D>(u[0]);
        return scatter<D/2,1>(u,l);
    }else return u[0];
}
// Include inside the existing head101 namespace, after scatter().
namespace packed {
struct Panel {
    V4 left[8][64],right[8][64];
    V2 info[8][64];
};
static_assert(sizeof(Panel)==20480);
static thread_local unsigned count[9]={}, prep=0;
static bool enabled(int n) {
    // Require explicit opt-in by width, bit n. The original dispatch remains the fallback.
    static const unsigned mask=[] {
        const char *m=getenv("G9_LAB_VOCAB_MASK");
        return m?unsigned(strtoul(m,nullptr,0)):0u;
    }();
    if(n<2||n>8||n==7||!(mask&(1u<<n))) return false;
    static thread_local int available=-1;
    if(available>=0)return available!=0;
    size_t freeB=0,totalB=0;
    G9_CK(hipMemGetInfo(&freeB,&totalB));
    available=(totalB >= (size_t(24)<<30) &&
               (table || freeB >= sizeof(Table)+sizeof(Audit)+(size_t(256)<<20)));
    return available!=0;
}
// eight words have no mask bit: the same room, asked for once. Without it the matrix is read as it is, the same bits
static bool table_room() {
    static thread_local int ok=-1;
    if(table)return true;
    if(ok<0){size_t f=0,t=0;G9_CK(hipMemGetInfo(&f,&t));ok=f>=sizeof(Table)+(size_t(256)<<20);}
    return ok!=0;
}
__global__ void __launch_bounds__(64) prepare(const block_q8_1 *__restrict__ y,Panel *__restrict__ out) {
    const unsigned l=threadIdx.x,n=blockIdx.x;
    const unsigned c=l%8, sub=c%4;
    const unsigned a=(l/8)*8+(c/4)*4+sub/2, byte=(sub%2)*16;
    const block_q8_1 *p=y+n*64+a;
    V4 x,b;
    int sx=0,sb=0;
#pragma unroll
    for(unsigned j=0;j<4;++j){
        x[j]=load32((const uint8_t *)p[0].qs+byte+4*j);
        b[j]=load32((const uint8_t *)p[2].qs+byte+4*j);
        sx=__builtin_amdgcn_sdot4(0x01010101,x[j],sx,false);
        sb=__builtin_amdgcn_sdot4(0x01010101,b[j],sb,false);
    }
    // Preserve both FP16 bit fields. The sums over each separate 16-byte half
    // always fit in signed 16 bits. Q8_1's second half field is not such a sum.
    const unsigned f=(load32((const uint8_t *)&p[0].ds)&65535u)|
                     (load32((const uint8_t *)&p[2].ds)<<16);
    const unsigned sums=(unsigned(sx)&65535u)|(unsigned(sb)<<16);
    out->left[n][l]=x;out->right[n][l]=b;
    out->info[n][l]=V2{f,sums};
}
template<int N,int L,int B>
static __device__ __forceinline__ void reduce(float* v,float* dest,unsigned row,unsigned lane){
    constexpr unsigned stride=64/L;
    float f=scatter<32,L>(v+B,lane);
    if(!(lane&(stride-1))){
        unsigned k=B+lane/stride;
        dest[(k%N)*Rows+row+k/N]=0.f+f;
    }
}
template<int N>
__global__ void __launch_bounds__(64) dense(const Table *__restrict__ w,
                                    const Panel *__restrict__ y,float *__restrict__ out){
    static_assert(N==2||N==3||N==4||N==5||N==6||N==8);
    constexpr int R=4;
    const unsigned lane=threadIdx.x, row=blockIdx.x*R;
    V4 lo[R];V2 hi[R];unsigned short scale[R],mult[R];
#pragma unroll
    for (int r=0;r<R;++r) {
        lo[r]=w->lo[row+r][lane];hi[r]=w->hi[row+r][lane];
        scale[r]=w->scales[row+r][lane];mult[r]=w->half[row+r][lane/8];
    }
    V4 left[R],right[R];float fa[R],fb[R];
#pragma unroll
    for (int r=0;r<R;++r){
        __half_raw h;h.x=mult[r];
        const float d=__half2float(__half(h));
        fa[r]=product(d,float((int8_t)scale[r]));fb[r]=product(d,float((int8_t)(scale[r]>>8)));
#pragma unroll
        for (int j=0;j<4;++j){
            unsigned v=hi[r][j/2]>>(2*(j%2));
            left[r][j]=(lo[r][j]&0x0f0f0f0fu)|((v&0x03030303u)<<4);
            right[r][j]=((lo[r][j]>>4)&0x0f0f0f0fu)|(v&0x30303030u);
        }
    }
    float v[R*N];
#pragma unroll
    for(int n=0;n<N;++n){
        V4 x=y->left[n][lane],b=y->right[n][lane];
        V2 info=y->info[n][lane];
        __half_raw u,t;u.x=static_cast<unsigned short>(info[0]);t.x=info[0]>>16;
        const float ya=__half2float(__half(u)),yb=__half2float(__half(t));
        const int ca=-32*int((int16_t)info[1]),cb=-32*int((int16_t)(info[1]>>16));
#pragma unroll
        for(int r=0;r<R;++r){
            int ia=ca,ib=cb;
#pragma unroll
            for(int j=0;j<4;++j){
                ia=__builtin_amdgcn_sdot4(left[r][j],x[j],ia,false);
                ib=__builtin_amdgcn_sdot4(right[r][j],b[j],ib,false);
            }
            v[r*N+n]=0.f+(product(product(ya,fa[r]),float(ia))+product(product(yb,fb[r]),float(ib)));
        }
    }
    // Match the split rs_red tree and the surviving lane for each output.
    if constexpr(N==3){ reduce<N,8,0>(v,out,row,lane); reduce<N,4,8>(v,out,row,lane); }
    else if constexpr(N==5){ reduce<N,16,0>(v,out,row,lane); reduce<N,4,16>(v,out,row,lane); }
    else if constexpr(N==6){ reduce<N,16,0>(v,out,row,lane); reduce<N,8,16>(v,out,row,lane); }
    else reduce<N,R*N,0>(v,out,row,lane);
}
static void run(hipStream_t stream,const block_q8_1* y, Panel* scratch,float* out,int n){
    prepare<<<n,64,0,stream>>>(y,scratch);G9_CK(hipGetLastError());++prep;
#define EACH_WIDTH(Q) case Q: dense<Q><<<Rows/4,64,0,stream>>>(table,scratch,out); break
    switch(n){
        EACH_WIDTH(2);EACH_WIDTH(3);EACH_WIDTH(4);
        EACH_WIDTH(5);EACH_WIDTH(6);EACH_WIDTH(8);
        default:throw std::runtime_error("vocab width");
    }
#undef EACH_WIDTH
    G9_CK(hipGetLastError());
    ++count[n];
}
} // packed

template<int R,int N>
__global__ void __launch_bounds__(64) project(const Table* __restrict__ w,
        const block_q8_1 * __restrict__ y,float * __restrict__ out){
#pragma clang fp contract(off)
    constexpr int M=R*N;
    static_assert(M<=64 && !(M&(M-1)));
    const unsigned l=threadIdx.x,first=blockIdx.x*R;
    const unsigned s=l&3, aidx=8*(l/8)+4*((l/4)&1)+(s>>1);
    const unsigned off=(s&1)*16;
    V4 lo[R], qa[R],qb[R];V2 hi[R];unsigned short scale[R],mult[R];
#pragma unroll
    for(unsigned r=0;r<R;++r){
        lo[r]=w->lo[first+r][l];hi[r]=w->hi[first+r][l];
        scale[r]=w->scales[first+r][l];mult[r]=w->half[first+r][l/8];
    }
    float fa[R],fb[R];
#pragma unroll
    for(unsigned r=0;r<R;++r){
        __half_raw h;h.x=mult[r];
        const float d=__half2float(__half(h));
        fa[r]=product(d,float((int8_t)scale[r]));fb[r]=product(d,float((int8_t)(scale[r]>>8)));
#pragma unroll
        for(unsigned j=0;j<4;++j){
            const unsigned t=(hi[r][j/2]>>(2*(j&1)));
            qa[r][j]=(lo[r][j]&0x0f0f0f0fu)|((t&0x03030303u)<<4);
            qb[r][j]=((lo[r][j]>>4)&0x0f0f0f0fu)|(t&0x30303030u);
        }
    }
    float v[M];
#pragma unroll
    for(unsigned n=0;n<N;++n){
        const auto *a=y+64*n+aidx;
        const unsigned *ap=(const unsigned*)(a[0].qs+off),*bp=(const unsigned*)(a[2].qs+off);
        V4 x,z;
        int sa=0,sb=0;
#pragma unroll
        for(int j=0;j<4;++j){
            x[j]=ap[j];z[j]=bp[j];
            sa=__builtin_amdgcn_sdot4(0x01010101,x[j],sa,false);
            sb=__builtin_amdgcn_sdot4(0x01010101,z[j],sb,false);
        }
        float ya=__low2float(a[0].ds),yb=__low2float(a[2].ds);
#pragma unroll
        for(unsigned r=0;r<R;++r){
            int ia=-32*sa,ib=-32*sb;
#pragma unroll
            for(int j=0;j<4;++j){
                ia=__builtin_amdgcn_sdot4(qa[r][j],x[j],ia,false);
                ib=__builtin_amdgcn_sdot4(qb[r][j],z[j],ib,false);
            }
            v[r*N+n]=0.f+(product(product(ya,fa[r]),float(ia))+product(product(yb,fb[r]),float(ib)));
        }
    }
    const float f=scatter<32,M>(v,l);
    if(!(l&(64/M-1))){
        const unsigned idx=l/(64/M);
        out[(idx%N)*Rows+first+idx/N]=0.f+f;
    }
}
__global__ void check(Audit* test,const unsigned* x,unsigned n){
    const unsigned i=blockIdx.x*256+threadIdx.x;
    if(i<n&&test->logits[i]!=x[i])atomicAdd(&test->bad,1u);
}
static void finish(hipStream_t s){
    fprintf(stderr,"CHECKVP %u %u %u %u %u %u %u %u %u\n",packed::count[2],packed::count[3],
            packed::count[4],packed::count[5],packed::count[6],packed::count[8],packed::prep,
            vocab_select::count,vocab_select::checked);
    for(auto &i:packed::count)i=0;
    packed::prep=0;vocab_select::count=vocab_select::checked=0;

    unsigned mismatches=0;
    if(expected){
        G9_CK(hipMemcpyAsync(&mismatches,&expected->bad,4,hipMemcpyDeviceToHost,s));
        G9_CK(hipStreamSynchronize(s));
    }
    fprintf(stderr,"CHECK101 %u %u %u %u %u %u %u %zu %u\n",called[2],called[3],called[4],called[5],called[6],called[8],converted,compared,mismatches);
    if(mismatches)throw std::runtime_error("101 vocabulary mismatch");
    for(auto &c:called)c=0;compared=0;
}
}


// Bound only from the first normal prefill through report33.
static void q4_ple_rows(const QwenConfig &,const int64_t *,int,int64_t *);
static bool q4_ple_pf();
struct Ple906 {
    PleLayoutV1 layout{};
    uint64_t ids[16*8]{};
    int64_t window[10]{};
    const QwenConfig *config=nullptr;
    const TensorInfo *tensor=nullptr;
    const uint8_t *base=nullptr;
    const void *owner=nullptr;
    bool tried=false,check=false;
    int past=-1;
    size_t early=0,tail=0,prompt=0,bodies=0,advice=0,checked=0,prompt_checked=0;
    static bool enabled(){
        static const bool flag=[](){
            const char *s=std::getenv("G9_Q906_PLE");
            if(!s || !*s || !std::strcmp(s,"0"))return false;
            if(std::strcmp(s,"1"))throw std::runtime_error("PLE906 option");
            return true;
        }();
        return flag;
    }
    static void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
    void begin(const void *m,const QwenConfig &c,const TensorInfo *t,const uint8_t *data){
        const char *pipe=std::getenv("G9_PLE_PIPE");
        if(!m || !t || !data || (pipe && std::atoi(pipe)) || !q4_ple_pf() ||
           c.ple_layer!=1 || c.ple_ngram!=3 || c.ple_heads_per!=8 || c.ple_dim!=128 ||
           c.n_embd!=2048 || c.n_vocab!=248320 || c.ple_mult.size()<3 ||
           c.ple_off.size()!=16 || c.ple_vocab.size()!=16 ||
           unsigned(c.ple_img)>=248320 || unsigned(c.ple_eos)>=248320 ||
           t->type!=GGML_TYPE_IQ4_NL || t->n_dims!=2 || t->ne[0]!=128 || t->ne[1]!=160003584 ||
           t->nbytes!=11520258048ull || t->own || ggml_row_size(t->type,128)!=72)return;
        layout.table_rows=160003584;layout.eos=c.ple_eos;layout.image=c.ple_img;
        for(int j=0;j<3;++j)layout.multipliers[j]=c.ple_mult[j];
        for(int j=0;j<16;++j){
            if(c.ple_off[j]<0 || c.ple_off[j]>=160003584 || c.ple_vocab[j]<=0 ||
               c.ple_vocab[j]>160003584-c.ple_off[j])return;
            layout.offsets[j]=uint64_t(c.ple_off[j]);layout.sizes[j]=uint64_t(c.ple_vocab[j]);
        }
        int device=-1;hipDeviceProp_t prop{};
        G9_CK(hipGetDevice(&device));
        G9_CK(hipGetDeviceProperties(&prop,device));
        if(device || prop.warpSize!=64 || prop.multiProcessorCount!=60 ||
           prop.totalGlobalMem<(30ull<<30) || std::strncmp(prop.gcnArchName,"gfx906",6) ||
           (prop.gcnArchName[6] && prop.gcnArchName[6]!=':'))return;
        check=std::getenv("G9_LAB_COMPARE40")!=nullptr;
        owner=m;config=&c;tensor=t;base=data;
    }
    void same(const void *m,const QwenConfig &c,const TensorInfo *t,const uint8_t *data)const{
        need(m==owner && config==&c && t==tensor && data==base && t->nbytes==11520258048ull && !t->own,"PLE906 table");
    }
    void prepare(const int64_t *all,int start,int n,bool want){
        need(start>=0 && n>0 && n<=8-start,"PLE906 range");
        auto *r=ids+16*start;
        need(!mi50_ple_prepare_v1(&layout,sizeof layout,all,size_t(n)+2,1,r,16*n),"PLE906 indices");
        if(check){
            int64_t ref[16];
            for(int i=0;i<n;++i){
                q4_ple_rows(*config,all,i,ref);
                for(int h=0;h<16;++h)need(uint64_t(ref[h])==r[16*i+h],"PLE906 index mismatch");
            }
            checked+=16*n;
        }
        if(want)for(int j=0;j<16*n;++j){
            need(r[j]<160003584,"PLE906 advice range");
            const uintptr_t a=(uintptr_t)(base+72*r[j]),a0=a&~uintptr_t(4095);
            madvise((void*)a0,(a+72-a0+4095)&~uintptr_t(4095),MADV_WILLNEED);
            ++advice;
        }
    }
    void gather(int start,int n,float *dst){
        need(start>=0 && n>0 && n<=8-start,"PLE906 span");
        need(!mi50_ple_gather_v1(base,tensor->nbytes,ids+16*start,16*n,dst,2048*n),"PLE906 decode");
    }
    void receipt()const{
        if(enabled())std::fprintf(stderr,"PLE906 %d %zu %zu %zu %zu %zu %zu %zu\n",
            owner?(check?2:1):0,early,tail,prompt,bodies,advice,checked,prompt_checked);
    }
};

// Scratch for one thread and one committed position. No access from other threads.
struct Rows102{
    Ple906 rust;
    alignas(64) float data[8*2048];
    int64_t history[16];
    const void* owner=nullptr;
    const uint8_t* table=nullptr;
    int past=-1, count=0, served=0, used=0, pending=0;
    unsigned hits[9]={};
    size_t compared=0,early=0,discarded=0,total=0;
    long long cost=0;
};
static thread_local Rows102 ahead102;
void ple_forget(){ahead102.pending=0;ahead102.count=0;ahead102.past=-1;ahead102.rust.past=-1;}   // room.h
// Cancellation proof only. The active draft keeps its original Rows102 object.
struct Shadow180 {
    Rows102 scratch{};
    unsigned char saved[sizeof(Rows102)];
    int past,width,staged;
    int32_t ids[8];
    bool gathered=false;
};
static thread_local std::unique_ptr<Shadow180> shadow180;
extern "C" void begin180(int past,int w,const int32_t *trial,int pending,int copy){
    if(!Ple906::enabled())return;
    auto &p=ahead102;
    Ple906::need(!shadow180 && trial && w>=2 && w<=8 && w!=7 && past>=0 &&
        copy==int(w==8) && unsigned(pending)<248320 && trial[0]==(pending+1)%248320 &&
        p.rust.owner && p.rust.tried && p.rust.past<0 && !p.pending &&
        p.count==(copy?0:w-1),"180 shadow begin");
    if(!copy)Ple906::need(p.past==past && p.history[2]==pending &&
        std::equal(trial+1,trial+w-1,p.history+3),"180 staged draft");
    shadow180.reset(new Shadow180{});
    auto &s=*shadow180;
    std::memcpy(s.saved,&p,sizeof p);
    s.past=past;s.width=w;s.staged=p.count;
    std::copy_n(trial,w,s.ids);
    auto &q=s.scratch.rust;
    q=p.rust;q.check=true;
    q.early=q.tail=q.prompt=q.bodies=q.advice=q.checked=q.prompt_checked=0;
}
static Rows102 &bulk180(int past,int n,const int64_t *all){
    if(!shadow180)return ahead102;
    auto &s=*shadow180;
    Ple906::need(!s.gathered && s.past==past && n==s.width && all &&
                 std::equal(s.ids,s.ids+n,all+2),"180 shadow input");
    s.gathered=true;
    return s.scratch;
}
extern "C" void finish180(){
    if(!Ple906::enabled())return;
    Ple906::need(bool(shadow180),"180 missing shadow");
    auto saved=std::move(shadow180);
    auto &s=*saved;
    const auto &q=s.scratch.rust;
    const size_t w=size_t(s.width);
    Ple906::need(s.gathered && q.prompt==w && q.bodies==1 && q.checked==16*w &&
                 q.prompt_checked==8192*w && !q.early && !q.tail && !q.advice &&
                 !s.scratch.pending && !s.scratch.count &&
                 !std::memcmp(s.saved,&ahead102,sizeof ahead102),"180 shadow proof");
    std::fprintf(stderr,"SHADOW180 %d %d %d %zu %zu 1\n",s.past,s.width,s.staged,q.checked,q.prompt_checked);
}


extern "C" unsigned qmem906_late(){
    return unsigned(head101::table!=nullptr)+2u*unsigned(head101::expected!=nullptr);
}
bool duo_enabled(int);
void duo_launch(int,const uint8_t*,const float*,const float*,const float*,const float*,float*,float*,float,hipStream_t);
bool expert_join_on(int,bool,bool);bool expert_x7_wide(int);void expert_join(int,bool,bool,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,const int*,const block_q8_1*,block_q8_1*,block_q8_1*,const uint8_t*,size_t,size_t,const float*,const float*,const uint8_t*,size_t,float*,hipStream_t,size_t gmat);
bool mix_join_on(int);void mix_join(int,const uint8_t*,const uint8_t*,float*,const float*,const float*,float*,const float*,float*,float*,float,float*,block_q8_1*,hipStream_t);void duo_count(int);

void duo_report(hipStream_t,const unsigned*);
// Private Q5 R11 down. Each wave keeps one full expert and one 64-row panel.
namespace q5_waves {
constexpr unsigned E=2048, pad=64, max_out=8*E, max_part=9*max_out;
static_assert(Q4_E==E && sizeof(block_q8_1)==36 && sizeof(float)==4 &&
              Q4K<GGML_TYPE_Q5_K>::W==44 && Q4K<GGML_TYPE_Q5_K>::G==1);

static __device__ __forceinline__ void publish_wave(){
    // The only readers of this data are in the same wave64. Both calls occur
    // after the masked producers reconverge. All cross-wave reads use CTA sync.
    asm volatile("s_waitcnt lgkmcnt(0)":::"memory");
    __builtin_amdgcn_wave_barrier();
    asm volatile("":::"memory");
}

static __device__ __forceinline__ void stage(const int *src,int *y,int lane,int rank){
    if(lane<48){
        const int a=src[lane],b=src[48+lane],c=src[96+lane];
        y[lane]=a;y[48+lane]=b;y[96+lane]=c;
    }
    publish_wave();
    if(rank<8){
        if(lane<16){
            const int *q=y+lane*9;
            int lo=0,hi=0;
#pragma unroll
            for(int i=0;i<4;++i){
                lo=__builtin_amdgcn_sdot4(0x01010101,q[1+i],lo,false);
                hi=__builtin_amdgcn_sdot4(0x01010101,q[5+i],hi,false);
            }
            // q8_1's rounded high half is unused by R11. Substitute the exact
            // signed byte sum, preserving original dy and all activation bytes.
            y[lane*9]=int((unsigned(q[0])&65535u)|(unsigned(lo+hi)<<16));
        }
        publish_wave();
    }
}

static __device__ __forceinline__ int dot(const uint32_t *p,const int *y){
    int even=0,odd=0;
#pragma unroll
    for(int i=0;i<8;i+=2){
        even=__builtin_amdgcn_sdot4(int(q4_r11_code<GGML_TYPE_Q5_K>(p,i)),y[1+i],even,false);
        odd=__builtin_amdgcn_sdot4(int(q4_r11_code<GGML_TYPE_Q5_K>(p,i+1)),y[2+i],odd,false);
    }
    return even+odd;
}

// Four 32-code groups per five aligned vector loads. No per-group VM drain.
static __device__ __forceinline__ float routed(const uint8_t *base,int lane,const int *y){
    float a=0.f;
#pragma unroll 1
    for(int sb=0;sb<2;++sb){
        const uint8_t *w0=base+sb*11264;
        typedef uint32_t Quad __attribute__((ext_vector_type(4)));
        static_assert(sizeof(Quad)==16 && sizeof(uintptr_t)==8);
        Quad h={};
        float sd=0.f,sm=0.f;
#pragma unroll 1
        for(int bank=0;bank<2;++bank){
            Quad x0,x1,x2,x3,x4;
            if(bank==0){
                const uintptr_t mid=uintptr_t(w0)+2048u+unsigned(lane)*16u;
                asm volatile(
                    "global_load_dwordx4 %0, %6, off offset:-2048\n"
                    "global_load_dwordx4 %1, %6, off offset:-1024\n"
                    "global_load_dwordx4 %2, %6, off\n"
                    "global_load_dwordx4 %3, %6, off offset:1024\n"
                    "global_load_dwordx4 %4, %6, off offset:2048\n"
                    "global_load_dwordx4 %5, %6, off offset:3072\n"
                    "s_waitcnt vmcnt(0)\n"
                    : "=&v"(h),"=&v"(x0),"=&v"(x1),"=&v"(x2),"=&v"(x3),"=&v"(x4)
                    : "v"(mid) : "memory");
            }else{
                const uintptr_t mid=uintptr_t(w0)+8192u+unsigned(lane)*16u;
                asm volatile(
                    "global_load_dwordx4 %0, %5, off offset:-2048\n"
                    "global_load_dwordx4 %1, %5, off offset:-1024\n"
                    "global_load_dwordx4 %2, %5, off\n"
                    "global_load_dwordx4 %3, %5, off offset:1024\n"
                    "global_load_dwordx4 %4, %5, off offset:2048\n"
                    "s_waitcnt vmcnt(0)\n"
                    : "=&v"(x0),"=&v"(x1),"=&v"(x2),"=&v"(x3),"=&v"(x4)
                    : "v"(mid) : "memory");
            }
            uint32_t w[20];
#pragma unroll
            for(int a5=0;a5<4;++a5){
                w[a5]=x0[a5];w[4+a5]=x1[a5];w[8+a5]=x2[a5];
                w[12+a5]=x3[a5];w[16+a5]=x4[a5];
            }
            const unsigned lo=bank?((h.z>>16)|(h.w<<16)):h.y;
            const unsigned hi=bank?(h.w>>16):(h.z&65535u);
#pragma unroll
            for(int i=0;i<4;++i){
                const unsigned fields=i==0?lo:i==1?lo>>12:i==2?(lo>>24)|(hi<<8):hi>>4;
                const int *b=y+72*sb+36*bank+9*i;
                const int sum=b[0]>>16;
                const float dy=q8_h2f(unsigned(b[0])&65535u);
                const int weighted=dot(w+i*5,b)*int(fields&63u);
                const int bias=sum*int((fields>>6)&63u);
                sd=fmaf(dy,float(weighted),sd);
                sm=fmaf(dy,float(bias),sm);
                if(i==1)asm volatile("" : "+v"(sd),"+v"(sm) :: "memory");
            }
        }
        const float subtract=q8_h2f(h.x>>16)*sm;
        a+=fmaf(sd,q8_h2f(h.x&65535u),-subtract);
    }
    return a;
}

__global__ void __launch_bounds__(576,5) fused(
        const uint8_t *__restrict__ wd,size_t mat,size_t rg,const int *__restrict__ ids,
        const float *__restrict__ wts,const float *__restrict__ sg,
        const block_q8_1 *__restrict__ hq,const uint8_t *__restrict__ sd,size_t srg,
        const block_q8_1 *__restrict__ shq,float *__restrict__ out,float *partial){
    const int t=blockIdx.x,r=blockIdx.y;
    const int k=__builtin_amdgcn_readfirstlane(threadIdx.x/64),lane=threadIdx.x%64;
    __shared__ int yi[9][144];
    __shared__ float dn[9][64];
    const int e=k<8?__builtin_amdgcn_readfirstlane(ids[t*8+k]):0;
    const int *src=(const int*)(k<8?hq+(8*t+k)*16:shq+t*16);
    stage(src,yi[k],lane,k);
    float a=0.f;
    if(k<8){
        a=routed(wd+size_t(e)*mat+size_t(r)*rg,lane,yi[k]);
    }else{
        const auto *base=sd+size_t(r)*srg;
#pragma unroll 1
        for(int sb=0;sb<8;++sb){
            uint32_t w[17];q4_r11_load<true>(base+sb*17*256,lane,w);
            dot56(w,yi[k]+sb*18,a);
        }
    }
    dn[k][lane]=a;
    __syncthreads();
    if(partial)partial[(t*9+k)*E+64*r+lane]=a;
    if(k==0){
        float s=0.f;
#pragma unroll
        for(int i=0;i<8;++i)s=fmaf(wts[8*t+i],dn[i][lane],s);
        out[t*E+64*r+lane]=fmaf(sg[t],dn[8][lane],s);
    }
}

template <ggml_type T, bool Cached, bool Compact, bool Stage = false>
__global__ void __launch_bounds__(576) raw_reference(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg,
        const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd, size_t srg_bytes,
        const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    constexpr int NB = 512 / 32, W = Q4K<T>::W, G = Q4K<T>::G;
    const int t = Cached ? blockIdx.x : 0, r = Cached ? blockIdx.y : blockIdx.x;
    const int tid = threadIdx.x;
    const int k = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    __shared__ int yi[9 * NB * 9], sums[8][NB * G];
    int * yb = yi + k * NB * 9;
    const int e = k < 8 ? __builtin_amdgcn_readfirstlane(ids[8 * t + k]) : 0;
    if constexpr (Cached) {
        const int * src = (const int *) (k < 8 ? hq + (8 * t + k) * NB : shq + t * NB);
        if constexpr (Stage) {
            // Three independent loads under one lane mask. Each wave owns one row.
            constexpr int span = 48;
            static_assert(NB * 9 == 3 * span, "R12 activation row");
            if (lane < span) {
                const int a = src[lane], b = src[lane + span], c = src[lane + 2 * span];
                yb[lane] = a;
                yb[lane + span] = b;
                yb[lane + 2 * span] = c;
            }
        } else {
            for (int i = lane; i < NB * 9; i += 64) yb[i] = src[i];
        }
    } else {
        const int * s0 = (const int *) hq, * s1 = (const int *) shq;
        for (int i = tid; i < 9 * NB * 9; i += 576)
            yi[i] = i < 8 * NB * 9 ? s0[i] : s1[i - 8 * NB * 9];
    }
    __syncthreads();
    const int row = Cached ? k : tid / NB, b = Cached ? lane : tid % NB;
    if (row < 8 && b < NB) {
        const int * qs = yi + (row * NB + b) * 9 + 1;
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo = __builtin_amdgcn_sdot4(0x01010101, qs[i], lo, false);
            hi = __builtin_amdgcn_sdot4(0x01010101, qs[4 + i], hi, false);
        }
        if constexpr (T == GGML_TYPE_Q6_K) { sums[row][2 * b] = lo; sums[row][2 * b + 1] = hi; }
        else sums[row][b] = lo + hi;
    }
    __syncthreads();
    float a = 0.0f;
    if constexpr (Compact) {
        if (k < 8) {
            const uint8_t * base = Wd + (size_t) e * mat_bytes + (size_t) r * rg_bytes;
#pragma unroll 1
            for (int sb = 0; sb < 2 / G; ++sb) {
                const int i = sb * 8 * G;
                q4_r19_sb<T, Cached>(base + (size_t) sb * W * 256, lane, yb + i * 9, sums[k] + i * G, a);
            }
        } else {
            a = q4_r19_shared<Cached, 512 / 64, 1>(Sd + (size_t) r * srg_bytes, lane, yb, 0);
        }
    } else if (k < 8) {
        const uint8_t * base = Wd + (size_t) e * mat_bytes + (size_t) r * rg_bytes;
#pragma unroll
        for (int sb = 0; sb < 2 / G; ++sb) {
            const int i = sb * 8 * G;
            q4_r11_sb<T, Cached>(base + (size_t) sb * W * 256, lane, yb + i * 9, sums[k] + i * G, a);
        }
    } else {
        const uint8_t * base = Sd + (size_t) r * srg_bytes;
#pragma unroll 2
        for (int sb = 0; sb < 512 / 64; ++sb) {
            uint32_t w[17];
            q4_r11_load<Cached>(base + (size_t) sb * 17 * 256, lane, w);
            q8v4_dot(w, yb + sb * 18, a);
        }
    }
    out[(t*9+k)*2048+r*64+lane]=a;
}


struct Records {
    unsigned count[9], output[9], guards[9], badpart,badout,badguard;
    unsigned why,nt,layer,idx,expected,got;
};
struct Arrays {
    float part[max_part+2*pad],raw[max_part+2*pad],merged[max_out+2*pad],ref[max_out+2*pad];
};
struct Proof { Arrays buf; Records rec; };
static_assert(sizeof(Proof)==(max_part*2+max_out*2+8*pad+36)*4);
static __device__ __forceinline__ void fail(Records *p,unsigned why,unsigned nt,unsigned il,
                                             unsigned i,unsigned a,unsigned b){
    if(atomicCAS(&p->why,0u,why)==0u){
        p->nt=nt;p->layer=il;p->idx=i;p->expected=a;p->got=b;
    }
}
static __device__ __forceinline__ unsigned edges(const float *x,unsigned i,unsigned n){
    return __float_as_uint(x[i])&__float_as_uint(x[i+n+pad]);
}
__global__ void __launch_bounds__(256) compare(Proof *p,float *live,unsigned nt,unsigned il){
    const unsigned i=blockIdx.x*256+threadIdx.x;
    const unsigned n=nt*E;
    const auto &g=p->buf;
    auto *r=&p->rec;
    const unsigned a=__float_as_uint(g.raw[i+pad]),b=__float_as_uint(g.part[i+pad]);
    if(a!=b || b==0xffffffffu){atomicExch(&r->badpart,1u);fail(r,1,nt,il,i,a,b);}
    if(i<n){
        const unsigned x=__float_as_uint(g.ref[i+pad]),y=__float_as_uint(g.merged[i+pad]);
        if(x!=y || y==0xffffffffu){atomicExch(&r->badout,1u);fail(r,2,nt,il,i,x,y);}
        reinterpret_cast<unsigned*>(live)[i]=(x==y?y:x);
    }
    if(i<pad){
        const unsigned z=edges(g.part,i,n*9)&edges(g.raw,i,n*9)&edges(g.merged,i,n)&edges(g.ref,i,n);
        if(z!=0xffffffffu){atomicExch(&r->badguard,1u);fail(r,3,nt,il,i,0xffffffffu,z);}
    }
    if(!threadIdx.x){
        atomicAdd(r->count+nt,1u);
        if(i<n)atomicAdd(r->output+nt,1u);
        if(!i)atomicAdd(r->guards+nt,1u);
    }
}

struct Session {
    unsigned status,calls[9],refs[9],oracles[9],compares[9];
    hipStream_t st;
    Proof *check;
};
static thread_local Session session{};
static unsigned mask(){
    static const unsigned value=[]()->unsigned{
        const char *s=getenv("G9_Q5_WAVES");
        if(!s || !*s || !strcmp(s,"0"))return 0;
        if(!strcmp(s,"all"))return 380;
        if(!s[1] && (*s=='2'||*s=='3'||*s=='4'||*s=='5'||*s=='6'||*s=='8'))return 1u<<(*s-'0');
        throw std::runtime_error("G9_Q5_WAVES expects 0,2,3,4,5,6,8,all");
    }();
    return value;
}
static void prepare(hipStream_t st){
    auto &s=session;
    if(!mask())return;
    if(s.status){
        if(st!=s.st)throw std::runtime_error("Q5 wave stream changed");
        return;
    }
    s.st=st;s.status=2;
    int n=0,dev=-1;
    G9_CK(hipGetDeviceCount(&n));G9_CK(hipGetDevice(&dev));
    if(n!=1 || dev!=0)return;
    hipDeviceProp_t p{};
    G9_CK(hipGetDeviceProperties(&p,dev));
    if(p.warpSize!=64 || p.maxThreadsPerBlock<576 || p.multiProcessorCount!=60 ||
       p.totalGlobalMem<(30ull<<30) || strncmp(p.gcnArchName,"gfx906",6) ||
       (p.gcnArchName[6] && p.gcnArchName[6]!=':'))return;
    if(getenv("G9_LAB_COMPARE40")){
        s.status=3;
        size_t avail=0,total=0;
        G9_CK(hipMemGetInfo(&avail,&total));
        if(total<(30ull<<30) || avail>total || avail>p.totalGlobalMem ||
           avail<2102845504ull+sizeof(Proof))return;
        G9_CK(hipGetLastError());
        hipError_t rc=hipMalloc((void**)&s.check,sizeof(Proof));
        if(rc==hipErrorOutOfMemory){
            hipError_t saved=hipGetLastError();
            if(saved!=hipSuccess && saved!=hipErrorOutOfMemory)G9_CK(saved);
            s.check=nullptr;return;
        }
        G9_CK(rc);
        if(!s.check)throw std::runtime_error("Q5 wave proof allocation");
        G9_CK(hipMemsetAsync(&s.check->rec,0,sizeof(Records),st));
    }
    s.status=1;
}
static bool active(int nt){
    return session.status==1 && nt>=2 && nt<=8 && (mask()&(1u<<nt));
}
static void launch(int nt,int il,hipStream_t st,const uint8_t *wd,size_t mat,size_t rg,
                   const int *ids,const float *wts,const float *sg,const block_q8_1 *hq,
                   const uint8_t *sd,size_t srg,const block_q8_1 *shq,float *out){
    auto &s=session;
    if(!active(nt) || !out || !wd || !ids || !wts || !sg || !hq || !sd || !shq ||
       s.st!=st || unsigned(il)!=s.calls[nt]%16)
        throw std::runtime_error("Q5 wave ownership");
    float *dst=out,*part=nullptr;
    const dim3 grid(nt,32);
    if(s.check){
        auto &g=s.check->buf;
        G9_CK(hipMemsetAsync(&g,0xff,sizeof(Arrays),st));
        static const bool stage12=getenv("G9_R12_DOWN") && !strcmp(getenv("G9_R12_DOWN"),"1");
        const bool staged=stage12 && nt<=5;
        auto *old=staged?k_q4_r11_down<GGML_TYPE_Q5_K,true,false,true>:
                         k_q4_r11_down<GGML_TYPE_Q5_K,true,false,false>;
        auto *raw=staged?raw_reference<GGML_TYPE_Q5_K,true,false,true>:
                         raw_reference<GGML_TYPE_Q5_K,true,false,false>;
        old<<<grid,576,0,st>>>(wd,mat,rg,ids,wts,sg,hq,sd,srg,shq,g.ref+pad);
        G9_CK(hipGetLastError());++s.refs[nt];
        raw<<<grid,576,0,st>>>(wd,mat,rg,ids,wts,sg,hq,sd,srg,shq,g.raw+pad);
        G9_CK(hipGetLastError());++s.oracles[nt];
        part=g.part+pad;dst=g.merged+pad;
    }
    fused<<<grid,576,0,st>>>(wd,mat,rg,ids,wts,sg,hq,sd,srg,shq,dst,part);
    G9_CK(hipGetLastError());++s.calls[nt];
    if(s.check){
        compare<<<nt*72,256,0,st>>>(s.check,out,nt,il);
        G9_CK(hipGetLastError());++s.compares[nt];
    }
}
static void report(hipStream_t st){
    auto &s=session;
    if(s.status && st!=s.st)throw std::runtime_error("Q5 wave report stream");
    Records r{};
    const bool proof=s.check!=nullptr;
    if(proof){
        G9_CK(hipMemcpyAsync(&r,&s.check->rec,sizeof(r),hipMemcpyDeviceToHost,st));
        G9_CK(hipStreamSynchronize(st));G9_CK(hipFree(s.check));
    }
    bool failed=r.badpart||r.badout||r.badguard||r.why;
    const unsigned widths[]={2,3,4,5,6,8};
    for(unsigned n:widths){
        const unsigned count=active(n)?totals40[n]/24*16:0;
        const unsigned audited=proof?count:0;
        if(totals40[n]%24 || s.calls[n]!=count || s.refs[n]!=audited ||
           s.oracles[n]!=audited || s.compares[n]!=audited ||
           r.count[n]!=audited*n*72 || r.output[n]!=audited*n*8 ||
           r.guards[n]!=audited)failed=true;
        fprintf(stderr,"Q5_WAVES %u %u %u %u %u %u %u %llu %llu %llu %u %u %u\n",
                s.status,mask(),n,s.calls[n],s.refs[n],s.oracles[n],s.compares[n],
                1024ull*r.count[n],1024ull*r.output[n],2048ull*r.guards[n],
                r.badpart,r.badout,r.badguard);
    }
    if(r.why)fprintf(stderr,"BAD_Q5_WAVES kind=%u nt=%u il=%u word=%u expected=%08x got=%08x\n",
                     r.why,r.nt,r.layer,r.idx,r.expected,r.got);
    s={};
    if(failed)throw std::runtime_error("Q5 wave coverage, guards or FP32 mismatch");
}
} // namespace q5_waves

void report33(hipStream_t st){
    if(short330::mode()){auto&z=seen330;fprintf(stderr,"SHORT330 runs %ld rows %ld full reads %ld wrong ids %ld other bits %ld longest %ld mean %.1f\n",z.runs,z.rows,z.over,z.bad_id,z.bad_bits,z.longest,z.rows?double(z.total)/z.rows:0.0);z={};}
    q5_waves::report(st);
    duo_report(st,totals40);
    auto& p=ahead102;
    if(p.pending)throw std::runtime_error("102 unconsumed");
    p.rust.receipt();p.rust=Ple906{};
    fprintf(stderr,"CHECK102 %u %u %u %u %u %u %zu %zu %d %zu %zu %lld\n",p.hits[2],p.hits[3],p.hits[4],p.hits[5],p.hits[6],p.hits[8],p.compared,p.total,p.served,p.early,p.discarded,p.cost);
    for(auto &h:p.hits)h=0;p.owner=nullptr;p.count=0;p.cost=p.total=p.early=p.served=p.compared=p.discarded=0;

    head101::finish(st);
 unsigned errors59=0;
 if(bad59){G9_CK(hipMemcpyAsync(&errors59,bad59,4,hipMemcpyDeviceToHost,st));G9_CK(hipStreamSynchronize(st));}
 fprintf(stderr,"CHECK59 %u %u %u %u %u %u %llu %u\n",counts59[2],counts59[3],counts59[4],counts59[5],counts59[6],counts59[8],bytes59,errors59);
 for(unsigned &v:counts59)v=0;
 bytes59=0;
 if(errors59)throw std::runtime_error("59 mismatch");

 unsigned z60[4]={};
 if(bad60){G9_CK(hipMemcpyAsync(z60,bad60,16,hipMemcpyDeviceToHost,st));G9_CK(hipStreamSynchronize(st));}
 fprintf(stderr,"CHECK60 %u %u %u %u %u %zu %u %u %u %u\n",count60[2],count60[3],count60[4],count60[5],count60[6],checked60,z60[0],z60[1],z60[2],z60[3]);
 for(auto &v:count60)v=0;
 checked60=0;
 for(unsigned e:z60)if(e)throw std::runtime_error("60 mismatch");

 fprintf(stderr,"CHECK57 %u %u %u %u\n",hist56[3][0],hist56[3][1],hist56[5][0],hist56[5][1]);
 fprintf(stderr,"CHECK56 %u %u %u %u %u %u %zu\n",hist56[4][0],hist56[4][1],hist56[6][0],hist56[6][1],hist56[8][0],hist56[8][1],count56);
 for(auto &p:hist56)for(auto &u:p)u=0;
 count56=0;

    unsigned z43=0;
    if(mismatch43){
      G9_CK(hipMemcpyAsync(&z43,mismatch43,4,hipMemcpyDeviceToHost,st));
      G9_CK(hipStreamSynchronize(st));
    }
    fprintf(stderr,"CHECK43 %zu %u\n",compared43,z43);
    if(z43)throw std::runtime_error("43 down mismatch");
    compared43=0;

    fprintf(stderr,"CALLS40 %u %u %u %u %u %u\n",totals40[2],totals40[3],totals40[4],totals40[5],totals40[6],totals40[8]);
    route212::report(totals40);
    for(auto &z:totals40)z=0;

    unsigned a[5]={};
    if(bk33){
        G9_CK(hipMemcpyAsync(a,bk33->bad,sizeof(a),hipMemcpyDeviceToHost,st));
        G9_CK(hipStreamSynchronize(st));
    }
    fprintf(stderr,"BAD33 %u %u %u %u %u\n",a[0],a[1],a[2],a[3],a[4]);
    for(auto z:a)if(z)throw std::runtime_error("33 compare");
    fprintf(stderr,"CALLS33 %d %d %d %d %d %d %d %d\n",by33[2],by33[3],by33[4],by33[5],by33[6],by33[7],by33[8],total25);
    for(auto &z:by33)z=0;
    total25=0;
}


// qwen4exp host side: the Qwen35 members used when QwenConfig::qwen4 (Qwen4-35B-A3B), included at the end of qwen35.hip
// (inside namespace g9). DRAFT on qwen4-draft: not compiled or run yet; scratch/v11/qwen4-bringup.md has the steps,
// the test plan and the open questions. Kernels: qwen4.inc.
//
// Per token: R = hc copies of the embedding; per layer: [PLE at ple_layer] mixer -> GDN / QSA -> combine -> mixer ->
// MoE -> combine; h (the MTP input) = R; the final mixer output_hc_* -> lm head. Phase 1 runs the attention layers dense,
// which is upstream's QSA exactly while a token sees at most idx_topk / idx_pool complete blocks (<= 2051 tokens).

static const char * q4_lm(const GGUFFile & f) { return f.find("output.weight") ? "output.weight" : "token_embd.weight"; }

#include "rs_hc.inc"   // G9_RS_HC: k_rshc_f in place of k_q4_hcf<3>

#include "qwen4_router_v2.inc"

static constexpr size_t q4_router_words = size_t(2048) * 256;

std::set<std::string> Qwen35::q4_load_packed_routers() {
    std::set<std::string> names;
    if (const char * r5 = getenv("G9_R5_ROUTER"); r5 && !strcmp(r5, "1")) return names;
    std::vector<const TensorInfo *> tensors;
    std::vector<int> slots(c_.n_layer, -1);
    for (int il = 0; il < c_.n_layer; ++il) {
        const auto * gate = f_.find(L(il, "ffn_gate_exps.weight"));
        if (!gate || (gate->type != GGML_TYPE_Q4_K && gate->type != GGML_TYPE_Q5_K)) continue;
        const auto * weight = f_.find(L(il, "ffn_gate_inp.weight"));
        if (!weight || weight->type != GGML_TYPE_F32 || weight->ne[0] != 2048 || weight->ne[1] != 256 ||
            weight->ne[2] != 1 || weight->ne[3] != 1) continue;
        const auto * raw = f_.data(*weight);
        bool exact = true;
        for (size_t i = 0; i < q4_router_words && exact; ++i) {
            uint32_t word;
            memcpy(&word, raw + i * sizeof(word), sizeof(word));
            exact = !(word & 0xffffu) && (word & 0x7f800000u) != 0x7f800000u;
        }
        if (!exact) continue;
        slots[il] = int(tensors.size());
        tensors.push_back(weight);
        names.insert(weight->name);
    }
    if (tensors.empty()) return names;
    const size_t bytes = tensors.size() * q4_router_words * sizeof(uint16_t);
    q4_packed_routers_.alloc(bytes);
    std::vector<uint16_t> host(q4_router_words);
    for (size_t layer = 0; layer < tensors.size(); ++layer) {
        const auto * raw = f_.data(*tensors[layer]);
        for (size_t i = 0; i < q4_router_words; ++i) {
            uint32_t word;
            memcpy(&word, raw + i * sizeof(word), sizeof(word));
            host[i] = uint16_t(word >> 16);
        }
        G9_CK(hipMemcpy(q4_packed_routers_.as<uint16_t>() + layer * q4_router_words, host.data(),
                        host.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    }
    q4_router_slot_ = std::move(slots);
    // fit_qwen_est conservatively keeps its original FP32 budget.
    fprintf(stderr, "qwen4: Q4 packed router storage: %zu layers, %zu resident bytes replacing %zu FP32 bytes\n",
            tensors.size(), bytes, 2 * bytes);
    return names;
}

const uint16_t * Qwen35::q4_packed_router(int il) const {
    if (il < 0 || size_t(il) >= q4_router_slot_.size() || q4_router_slot_[il] < 0) return nullptr;
    return q4_packed_routers_.as<uint16_t>() + size_t(q4_router_slot_[il]) * q4_router_words;
}


// hinj_ holds two halves (the fused mixer reads the previous inject from one and writes the new one to the other); the
// half with the latest inject
float * Qwen35::q4_inj() { return hinj_.as<float>() + (size_t) hinj_p_ * (hinj_.n / 8); }

// G9_HC_FUSE (default 1): the 2-launch mixer (k_q4_hcdown + k_q4_hcup) where it applies; 0: the 5-launch one.
// G9_HC_DM: down split-K partials a stream (default 3: 12 partials)
static bool q4_hc_fuse() { static const bool on = !getenv("G9_HC_FUSE") || atoi(getenv("G9_HC_FUSE")) != 0; return on; }
static bool q4_hc_b() { static const bool on = !getenv("G9_HC_B") || atoi(getenv("G9_HC_B")) != 0; return on; }   // q4-slotsmax
// the kernels that read a weight once for all columns: a decode_batch step's and (G9_VERIFY_B, default 1) the MTP verify's
static bool q4_cols() { static const bool v = !getenv("G9_VERIFY_B") || atoi(getenv("G9_VERIFY_B")) != 0; return v || g_q4_slots; }
static int q4_hc_dm() { static const int m = getenv("G9_HC_DM") ? std::max(1, std::min(4, atoi(getenv("G9_HC_DM")))) : 3; return m; }

// Only where R6 already owns an inject launch.
void q4_r27_hc(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes,
        float * R, const float * bo, const float * inj, float * inj_new, const float * w, float * part,
        float * scb, float eps, float * xo, block_q8_1 * qo, hipStream_t st, bool tile32 = false, bool half_pair = false);

void Qwen35::hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo, bool half_pair) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank;
    const auto *binding906=q906bind::take(this,p,inject);
    const std::string dn=binding906?std::string{}:p+(inject?"down_inject.weight":"down.weight");
    const DevMat &Wd=binding906?*binding906->down:M(dn);
    const DevMat &Wu=binding906?*binding906->up:M(p+"up.weight");
    const int NL = (int) Wd.L.N;   // rank (+ hc inject rows)
    static const bool slow = getenv("G9_HC_SLOW") != nullptr;   // A/B: the 8-launch mixer
    if (!slow && q4_hc_fuse() && nt <= mv_cols_ && E == Q4_E && c.hc == Q4_HC && RK == Q4_RK && NL == RK + (inject ? c.hc : 0) &&
        Wd.L.type == GGML_TYPE_Q8_0 && Wu.L.type == GGML_TYPE_Q8_0 && !Wd.L.row && !Wu.L.row && Wd.L.K == HW && Wd.L.nsb_full == HW / 64 &&
        Wd.L.rem == 0 && Wu.L.K == RK && Wu.L.N == HW && Wu.L.nsb_full == RK / 64 && Wu.L.rem == 0) {
        const int m = q4_hc_dm();
        const int64_t ps = (int64_t) nt * NL;
        float * io = q4_inj(), * inw = hinj_.as<float>() + (size_t) (hinj_p_ ^ 1) * (hinj_.n / 8);
        const float * nw = binding906?binding906->norm:Vv(p + "norm.weight");
        // hcc_ (decode_batch): columns a block (weights read once for them); 1 everywhere else
        const int Cw = nt > 1 ? std::min(hcc_, nt) : 1, C = Cw >= 8 ? 8 : Cw >= 4 ? 4 : Cw >= 2 ? 2 : 1, nz = (nt + C - 1) / C;
        const dim3 gd((unsigned) Wd.L.n_rg, 4 * m, nz), gu(E / 64, nz);
        float * hl = hli_.as<float>(), * sc = hxn_.as<float>(), * xo = xn_.as<float>();
        block_q8_1 * qo = (block_q8_1 *) q8_.p;
        float * inn = inject ? inw : nullptr;
#define Q4_HC_CASE(M_, C_) \
            k_q4_hcdown<M_, C_><<<gd, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
            k_q4_hcup<4 * M_, C_><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
#define Q4_HC_M(M_) case M_: if (C >= 8) { Q4_HC_CASE(M_, 8) } else if (C >= 4) { Q4_HC_CASE(M_, 4) } else if (C >= 2) { Q4_HC_CASE(M_, 2) } \
                             else { Q4_HC_CASE(M_, 1) } break;
        // G9_HC_P=2: nt > 1 columns side by side, 2 a block (k_q4_hcdown_p / k_q4_hcup_p; each column's numbers are C = 1's)
        static const int hp = getenv("G9_HC_P") ? atoi(getenv("G9_HC_P")) : 0;
        static const bool hf = !getenv("G9_HC_F") || atoi(getenv("G9_HC_F")) != 0;   // one column: k_q4_hcf (one launch); G9_HC_F=0 off
        // Opt in on layer splits, keeping shared streams on the existing path.
        static const bool layer_hc = getenv("G9_LAYER_HC") && atoi(getenv("G9_LAYER_HC")) != 0;
        static const bool r27 = getenv("G9_R27_HC") && atoi(getenv("G9_R27_HC")) == 1;
        static const bool r6 = getenv("G9_R6_HC") && atoi(getenv("G9_R6_HC")) == 1;   // one card only (G9_R6_HC)
        if (hf && !card_shared && nt == 1 && m == 3 && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg * 12 >= Q4_E / 64 && Wd.L.n_rg * 12 <= 60) {
            if (r27 && inject && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == 5)
                q4_r27_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_,
                           q4_plain_step_ && q4_r27_tile32_ && Wu.L.cut == 1 && Wu.L.n_mat == 1 &&
                           Wu.L.bs == 34 && Wu.L.W == 17 && Wu.L.rg_bytes == 4 * 4352);
            else if (r6 && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == (inject ? 5 : 4))
                q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
            else if (!rs_ || !rs_hc_f(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, (int) Wd.L.n_rg, R, bo, io, inn, nw, hl, ps, NL, sc, c.eps, xo, qo, st_))
                k_q4_hcf<3><<<dim3((unsigned) Wd.L.n_rg * 12), 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, (int) Wd.L.n_rg,
                    R, bo, io, inn, nw, hl, ps, NL, sc, c.eps, xo, qo);
        } else if (q4_cols() && nt > 1 && nt <= 8 && m == 3 && q4_hc_b()) {
            // q4-slotsmax: the down half for all B columns at once (k_hc_norm_b + k_hc_down_b, qwen4_slots.inc), then k_q4_hcup
            block_q8_1 * yqd = (block_q8_1 *) hgate_.p;   // [nt][hc][E / 32] q8_1 (hgate_ is the unfused path's; not used here)

            extern thread_local int trial18;
            if(trial18 && inject) {
                if(trial18!=nt || nt<2 || nt>8 || nt==7 || card_shared || split_ || comm_ || rs_ || o_.reader ||
                    Wd.L.n_rg!=5 || Wu.L.n_rg!=128 || Wd.L.rg_bytes!=128*4352 || Wu.L.rg_bytes!=4*4352 || NL!=260 ||
                    !inn || inn==io || !R || !yqd || !xo || !qo || !r27)throw std::runtime_error("18 geometry");
                extern void trial_step18(int,const uint8_t*,const uint8_t*,float*,const float*,const float*,float*,const float*,float*,float*,float,float*,block_q8_1*,hipStream_t);
                extern bool proof_start18(int,float*,float*&,float*&,float*&,block_q8_1*&,hipStream_t);
                float *r18=nullptr,*i18=nullptr,*x18=nullptr;block_q8_1 *q18=nullptr;
                if(proof_start18(nt,R,r18,i18,x18,q18,st_)){
                    if(nt<4){
                        q4_r27_hc(nt,Wd.mat(0),Wd.L.rg_bytes,Wu.mat(0),Wu.L.rg_bytes,r18,bo,io,i18,nw,hl,sc,c.eps,x18,q18,st_,false,false);
                    }else{
                        k_hc_norm_b<<<dim3(Q4_HC, nt),256,0,st_>>>(r18,bo,io,nw,yqd,sc,c.eps);
                        const dim3 dims18(5,12);
                        if(nt==4)k_hc_down_b<3,4><<<dims18,256,0,st_>>>(Wd.mat(0),Wd.L.rg_bytes,yqd,hl,ps,NL,nt);
                        else k_hc_down_b<3,8><<<dims18,256,0,st_>>>(Wd.mat(0),Wd.L.rg_bytes,yqd,hl,ps,NL,nt);
                        k_hc_up_h<12,2><<<dim3(32,(nt+1)/2),256,0,st_>>>(Wu.mat(0),Wu.L.rg_bytes,hl,ps,NL,r18,bo,io,i18,nw,sc,x18,q18,nt);
                        G9_CK(hipGetLastError());
                    }
                }
                trial_step18(nt,Wd.mat(0),Wu.mat(0),R,bo,io,inn,nw,hl,sc,c.eps,xo,qo,st_);
                hinj_p_^=1;
                q8_src_=xn_.as<float>();
                return;
            }

            static const int fn = getenv("G9_HC_FN") ? atoi(getenv("G9_HC_FN")) : 3;   // most columns it takes: from 4 (two cards) or 5 the launches below are faster
            if (nt <= fn && inject && !card_shared && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg == 5) {
#define Q4_FN(N_) case N_: k_hcfn<N_><<<60, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, yqd, hl, ps, NL, sc, \
                    c.eps, (block_q8_1 *) q8b_.p, xo, qo); break;
                if ((r27 || r6) && split_ == 0 && !comm_ && !rs_ && !o_.reader && nt <= 3) {
                    if (r27) q4_r27_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_,
                                       false, half_pair && nt == 2 && Wu.L.cut == 1 && Wu.L.n_mat == 1 &&
                                       Wu.L.bs == 34 && Wu.L.W == 17 && Wu.L.rg_bytes == 4 * 4352);
                    else q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
                } else if (!rs_ || !rs_hc_fn(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, yqd, hl, ps, NL, sc, c.eps,
                                   (block_q8_1 *) q8b_.p, xo, qo, st_))
                    switch (nt) { Q4_FN(2) Q4_FN(3) Q4_FN(4) Q4_FN(5) Q4_FN(6) Q4_FN(7) default: Q4_FN(8) }
#undef Q4_FN
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            }
            const bool duo48=inject && nt==live40 && (nt==4 || nt==8) && duo_enabled(nt);
            if(duo48 && (NL!=260 || ps!=nt*260 || Wd.L.n_rg!=5 || Wd.L.rg_bytes!=128*4352 ||
                !r27 || card_shared || split_ || comm_ || rs_ || o_.reader || !inn || inn==io))
                throw std::runtime_error("duo canonical layout");
            static const bool auditDuo=getenv("G9_LAB_COMPARE40")!=nullptr;
            const bool joinup=duo48 && !auditDuo && mix_join_on(nt) && Wu.L.rg_bytes==4*4352;
            if(!duo48 || auditDuo)k_hc_norm_b<<<dim3(Q4_HC, nt), 256, 0, st_>>>(R, bo, io, nw, yqd, sc, c.eps);
            const dim3 gdb((unsigned) Wd.L.n_rg, 12);
            if(live40==4||live40==8){
              if(nt!=live40 || (NL!=260 && NL!=256) || ps!=nt*NL || Wd.L.n_rg!=(NL+63)/64 || ++n43>2*c.n_layer+1)
                throw std::runtime_error("43 down layout");
              static const bool test43=getenv("G9_LAB_COMPARE40")!=nullptr;
              if(test43&&!other43){
                G9_CK(hipMalloc((void**)&other43,12*260*8*4));
                G9_CK(hipMalloc((void**)&mismatch43,4));
                G9_CK(hipMemsetAsync(mismatch43,0,4,st_));
              }
              auto *base43=nt==4?k_hc_down_b<3,4>:k_hc_down_b<3,8>;
              auto *new43=nt==4?scalar43<3,4>:scalar43<3,8>;
              if(test43){base43<<<gdb,256,0,st_>>>(Wd.mat(0),Wd.L.rg_bytes,yqd,other43,ps,NL,nt);
              G9_CK(hipGetLastError());
              }
              if(!duo48 || test43){
              new43<<<gdb,256,0,st_>>>(Wd.mat(0),Wd.L.rg_bytes,yqd,hl,ps,NL,nt);
              G9_CK(hipGetLastError());
              }
              if(test43){cmp43<<<(12*ps+255)/256,256,0,st_>>>(other43,hl,12*ps,mismatch43);
              G9_CK(hipGetLastError());
              compared43+=12*ps*4;}
              if(joinup){duo_count(nt);mix_join(nt,Wd.mat(0),Wu.mat(0),R,bo,io,inn,nw,hl,sc,c.eps,xo,qo,st_);}
              else if(duo48)duo_launch(nt,Wd.mat(0),R,bo,io,nw,hl,sc,c.eps,st_);
            } else if (nt <= 2) k_hc_down_b<3, 2><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else if (nt <= 4) k_hc_down_b<3, 4><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else k_hc_down_b<3, 8><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            // the up half stays k_q4_hcup (its C columns a block: grid (E / 64, nz) keeps the CUs busy; one block for all
            // columns was 40 us a mixer at B = 8 against 27)
            // G9_HC_UH = columns a block of k_hc_up_h (2 blocks a CU; default 2), 0: k_q4_hcup
            static const int uh = getenv("G9_HC_UH") ? atoi(getenv("G9_HC_UH")) : 2;
            if (joinup) {
            } else if (uh > 0) {
                const int nc = uh >= 8 ? 8 : uh >= 4 ? 4 : 2;
                const dim3 gh(E / 64, (nt + nc - 1) / nc);
                if (nc == 8) k_hc_up_h<12, 8><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else if (nc == 4) k_hc_up_h<12, 4><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else k_hc_up_h<12, 2><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            } else if (C >= 8) k_q4_hcup<12, 8><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 4) k_q4_hcup<12, 4><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 2) k_q4_hcup<12, 2><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else k_q4_hcup<12, 1><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
        } else if (hp == 2 && nt > 1) {
            const unsigned nz2 = (unsigned) ((nt + 1) / 2);
            const dim3 gd2((unsigned) Wd.L.n_rg, 4 * m, nz2), gu2(E / 64, nz2);
#define Q4_HCP(M_) case M_: k_q4_hcdown_p<M_, 2><<<gd2, 512, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
                k_q4_hcup_p<4 * M_, 2><<<gu2, 512, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt); break;
            switch (m) { Q4_HCP(1) Q4_HCP(2) Q4_HCP(3) default: Q4_HCP(4) }
#undef Q4_HCP
        } else
        switch (m) {
        Q4_HC_M(1) Q4_HC_M(2) Q4_HC_M(3) default: Q4_HC_M(4)
        }
#undef Q4_HC_M
#undef Q4_HC_CASE
        if (inject) hinj_p_ ^= 1;
        q8_src_ = xn_.as<float>();
        return;
    }
    if(binding906)throw std::runtime_error("906 unexpected mixer fallback");
    const bool pn = !slow && E % 256 == 0 && E <= 16 * 256;
    // G9_HC_PQ (prompt chunks, the down GEMM on Gemm's int8 path): the norm writes the down GEMM's int8 rows and the scales,
    // k_hc_mix computes the norms again from R and writes the next GEMM's int8 rows of x; hxn is not written (qwen4.inc)
    static const bool pq_on = !getenv("G9_HC_PQ") || atoi(getenv("G9_HC_PQ")) != 0;
    if (pq_on && pn && E == 8 * 256 && nt > mv_cols_ && gemm_ && !gemm_->xjoin && !rs_ && dq_supported(Wd.L.type) && Gemm::int8_path(Wd) &&
        dq_supported(Wu.L.type) && Wd.L.K == HW && Wu.L.K == RK && Wu.L.N == HW && (size_t) nt * c.hc <= hxn_.n / 4) {
        int8_t * xq; float * xd, * xs;
        float * scs = hxn_.as<float>();   // [nt][hc]
        gemm_->qx_for(nt, HW, &xq, &xd, &xs);
        k_hc_post_norm_pq<256, 8><<<dim3(c.hc, nt), 256, 0, st_>>>(R, bo, q4_inj(), Vv(p + "norm.weight"), scs, xq, xd, xs, c.eps);
        gemm_->preq(hxn_.as<float>(), nt, HW);
        q8_src_ = nullptr;
        mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);   // reads the int8 rows above, not hxn
        k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? q4_inj() : nullptr);
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
        const bool xi8 = E % 128 == 0;
        if (xi8) gemm_->qx_for(nt, E, &xq, &xd, &xs);
        static const bool mix4 = !getenv("G9_HC_MIX4") || atoi(getenv("G9_HC_MIX4")) != 0;   // k_hc_mix_pq4, same bits
        if (mix4 && c.hc == 4)
            k_hc_mix_pq4<4><<<dim3(E / 2048, nt), 512, 0, st_>>>(R, scs, Vv(p + "norm.weight"), hgate_.as<float>(), E, xn_.as<float>(),
                (block_q8_1 *) q8_.p, xi8 ? xq : nullptr, xd, xs);
        else k_hc_mix_pq<<<dim3(E / 2048, nt), 256, 0, st_>>>(R, scs, Vv(p + "norm.weight"), hgate_.as<float>(), E, c.hc, xn_.as<float>(),
            (block_q8_1 *) q8_.p, xi8 ? xq : nullptr, xd, xs);
        if (xi8) gemm_->preq(xn_.as<float>(), nt, E);
        q8_src_ = xn_.as<float>();
        return;
    }
    if (pn) k_hc_post_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, bo, q4_inj(), Vv(p + "norm.weight"), hxn_.as<float>(),
                                                               nt <= mv_cols_ ? (block_q8_1 *) q8_.p : nullptr, E, c.eps);
    else {
        if (bo) k_hc_post<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(R, bo, q4_inj(), E, c.hc);
        k_hc_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, Vv(p + "norm.weight"), hxn_.as<float>(), E, c.eps);
    }
    q8_src_ = nullptr;
    if (pn && nt <= mv_cols_ && Wd.quant() && Wu.quant() && RK % 64 == 0 && RK <= 1024 && Wd.L.K == HW && Wu.L.K == RK) {
        // decode / forward_n: q8_ is the norm's q8_1; down split-K; partial sum + silu -> q8b_; up
        const int ks = mv_splits(Wd);
        mv_q8(Wd, 0, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, st_, ks, (int64_t) nt * NL);
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), ks, (int64_t) nt * NL, NL, RK, c.hc, (block_q8_1 *) q8b_.p,
                                    inject ? q4_inj() : nullptr);
        mv_q8(Wu, 0, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt, st_);
    } else {
        mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);
        k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? q4_inj() : nullptr);
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
    }
    // the block input, fp32 and q8_1 (the next matvecs and layer_moe's shared expert reuse q8_)
    k_hc_mix<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(hxn_.as<float>(), hgate_.as<float>(), E, c.hc, xn_.as<float>(), (block_q8_1 *) q8_.p);
    q8_src_ = xn_.as<float>();
}

float * Qwen35::q4_stage(int which, int n) {
    if (!pin_) {
        pin_cap_ = std::max<int>({(int) NMAX, (int) BMAX, pm_});
        G9_CK(hipHostMalloc((void **) &pin_, (size_t) 2 * pin_cap_ * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
        G9_CK(hipEventRecord(pin_ev_, st_));
    }
    if (n > pin_cap_) return nullptr;
    G9_CK(hipEventSynchronize(pin_ev_));
    return pin_ + (size_t) which * pin_cap_ * c_.n_embd;
}

void Qwen35::hc_post(int nt) {
    k_hc_post<<<dim3((c_.n_embd + 255) / 256, nt), 256, r19_lds(c_.n_embd == 2048 && nt == 2 ? 12 : 0, 256, 0), st_>>>(hres_.as<float>(), t_.as<float>(), q4_inj(), c_.n_embd, c_.hc);
}

void Qwen35::q4_embed(const float * rows, int nt) {
    const int E = c_.n_embd;
    float * pin = q4_stage(0, nt);
    if (pin) {
        memcpy(pin, rows, (size_t) nt * E * 4);
        G9_CK(hipMemcpyAsync(xn_.p, pin, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xn_.p, rows, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
    k_hc_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc);
    q8_src_ = nullptr;
}

// PLE rows (llm_graph_input_qwen4exp_ple::set_input): token i's window is (x_i, x_{i-1}, .., x_{i-ngram+1}); predecessors
// from the committed history ptok_ then the chunk itself; a missing one or an EOS (ple.eos_token_id) cuts the window
// and everything before it reads as EOS (the token's own EOS does not cut). Embedding rows (toks null or < 0) hash as
// the image token. n-gram g (2 .. ngram): mixed = x_i m_0 ^ x_{i-1} m_1 ^ .. (uint64, wrapping); head h of it reads row
// mixed % vocab[h] + offset[h]. The 16 rows of 128 (IQ4_NL, ggml's dequantiser) make the 2048-float input of ple_key /
// ple_value, heads in order.
// host time in ple_gather (printed at exit): the gather reads an mmap, so page faults show here
struct Q4HostTime {
    double ms = 0, mx = 0; long calls = 0, toks = 0;
    ~Q4HostTime() { if (calls) fprintf(stderr, "qwen4 ple gather: %ld calls %ld tokens %.3f ms (%.4f ms a token; max call %.3f ms)\n", calls, toks, ms, ms / toks, mx); }
};
static Q4HostTime q4_ht;
static std::atomic<int64_t> q4_table_us{0};
double Qwen35::table_ms() { return q4_table_us.load() * 1e-3; }

// the table rows of token i of ple_all_ (NP predecessors first): row of head h at rows[h], h < (ngram - 1) heads_per
static void q4_ple_rows(const QwenConfig & c, const int64_t * all, int i, int64_t * rows) {
    const int NP = c.ple_ngram - 1, per = c.ple_heads_per;
    const int64_t eos = c.ple_eos;
    int64_t ctx[8];
    ctx[0] = all[NP + i];
    bool cut = false;
    for (int s = 1; s <= NP; ++s) {
        const int64_t t = cut ? -1 : all[NP + i - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int g = 2; g <= c.ple_ngram; ++g) {
        uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
        for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
        for (int k = 0; k < per; ++k) {
            const int h = (g - 2) * per + k;
            rows[h] = (int64_t) (mixed % (uint64_t) c.ple_vocab[h]) + c.ple_off[h];
        }
    }
}

// G9_PLE_PF (default 1): ple_prep asks the kernel to read the pages of the rows the gather will need (MADV_WILLNEED, no
// wait), so the reads run in parallel while the host launches the layers before the PLE layer. Measured before: a run
// whose table pages had left the page cache spent 5.4 ms a token in the gather (tg128 85 -> 54 tok/s).
static bool q4_ple_pf() {
    static const bool on = !getenv("G9_PLE_PF") || atoi(getenv("G9_PLE_PF")) != 0;
    return on;
}

// asks for the pages of the rows of tokens i0 .. i1 - 1 of all (NP predecessors first)
static void q4_ple_want(const QwenConfig & c, const TensorInfo & t, const uint8_t * base, const int64_t * all, int i0, int i1) {
    const size_t rb = ggml_row_size(t.type, c.ple_dim), pg = 4096;
    const int nh = (c.ple_ngram - 1) * c.ple_heads_per;
    int64_t rows[64];
    for (int i = i0; i < i1; ++i) {
        q4_ple_rows(c, all, i, rows);
        for (int h = 0; h < nh; ++h) {
            const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
            madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
        }
    }
}

// JOINT_PLE_LATE=1: an eight-token pass asks for its table rows after layer 0 is queued, where the card has work meanwhile
// (2: every checking pass). JOINT_PLE_CLK=1: host time of the asking and the reading, printed at exit.
struct LatePle {
    const int32_t * toks = nullptr; int n = 0;
    static int on() { static const int v = [] { const char * e = getenv("JOINT_PLE_LATE"); return e && !strcmp(e, "1") ? 1 : e && !strcmp(e, "2") ? 2 : 0; }(); return v; }
    ~LatePle() { toks = nullptr; n = 0; }
};
static thread_local LatePle late_ple;
struct LatePleOff { ~LatePleOff() { late_ple.toks = nullptr; late_ple.n = 0; } };
struct PleClk {
    const bool on = getenv("JOINT_PLE_CLK") && !strcmp(getenv("JOINT_PLE_CLK"), "1");
    std::vector<float> v[3][9]; std::chrono::steady_clock::time_point t;
    void go() { if (on) t = std::chrono::steady_clock::now(); }
    void add(int k, int n) { if (on && n <= 8) v[k][n].push_back(std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t).count()); }
    ~PleClk() {
        const char * w[] = {"ask", "read", "queue layer 0"};
        for (int k = 0; k < 3; ++k) for (int n = 1; n < 9; ++n) if (auto & a = v[k][n]; !a.empty()) {
            std::sort(a.begin(), a.end());
            fprintf(stderr, "PLECLK %s, %d tokens: n %zu median %.1f 90%% %.1f us\n", w[k], n, a.size(), a[a.size() / 2], a[a.size() * 9 / 10]);
        }
    }
};
static PleClk ple_clk, ple_clk0;

void Qwen35::ple_prep(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1;
    ple_all_.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) ple_all_[j] = ptok_[j];
    for (int i = 0; i < n; ++i) ple_all_[NP + i] = toks && toks[i] >= 0 ? toks[i] : c.ple_img;
    ple_n_ = n;
    auto &r906=ahead102.rust;
    if(!r906.tried && !live40){
        r906.tried=true;
        if(Ple906::enabled() && n_past_==0 && !ahead102.pending && !ahead102.count &&
           !ple_B_ && !ple_pre_ && pemb_t_ && mtp_on_ && !g_q4_slots &&
           !split_ && !comm_ && !rs_ && !dfl_ && !clef_dst_ &&
           !o_.reader && !o_.share && o_.replicas==1 &&
           !f_.replaced() && f_.low_rank.empty())
            r906.begin(this,c,pemb_t_,(pf_?*pf_:f_).data(*pemb_t_));
    }
    if(live40){
        if(n!=live40||n<2||n>8||n==7||pla_need_||ple_B_||ple_pre_||!pemb_t_||!q4_ple_pf()||
           c.ple_layer!=1||c.n_embd!=2048||NP<1||NP>7||c.ple_dim!=128||NP*c.ple_heads_per!=16)
              throw std::runtime_error("102 prepare");
        auto& p=ahead102;
        if(p.pending)throw std::runtime_error("102 duplicate");
        const auto* tab=(pf_?*pf_:f_).data(*pemb_t_);
        int keep=0;
        if(p.owner==this&&p.table==tab&&p.past==n_past_&&p.count>0&&p.count<=n&&
            std::equal(p.history,p.history+NP+p.count,ple_all_.begin()))
            keep=p.count;
        p.pending=n;p.used=keep;p.served+=keep;p.total+=n;p.discarded+=p.count-keep;
        if(r906.owner){
            r906.same(this,c,pemb_t_,tab);
            r906.past=n_past_;
            std::copy_n(ple_all_.data(),n+2,r906.window);
            if(keep<n)r906.prepare(ple_all_.data()+keep,keep,n-keep,true);
        }else        if(keep<n)q4_ple_want(c,*pemb_t_,tab,ple_all_.data(),keep,n);
        p.count=0;
        return;
    }
    if (pla_need_) return;   // a prefill chunk: ple_ahead's thread asks
    if (q4_ple_pf() && pemb_t_ && n <= 64) {
        const auto t0 = std::chrono::steady_clock::now();
        q4_ple_want(c, *pemb_t_, (pf_ ? *pf_ : f_).data(*pemb_t_), ple_all_.data(), 0, n);
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
}

// G9_PLE_AHEAD (default 1): a prompt's table rows are asked for in one go by a host thread as its reading starts. Cold rows
// (measured, a QLC NVMe, 16 rows a token): 11 ms a token as page faults, 0.1 ms asked for ahead.
bool Qwen35::ple_ahead(const int32_t * toks, int n, PleAhead & ah) {
    static const bool on = q4_ple_pf() && (!getenv("G9_PLE_AHEAD") || atoi(getenv("G9_PLE_AHEAD")) != 0);
    if (!on || !pemb_t_ || c_.ple_layer < 0) return false;
    const int NP = c_.ple_ngram - 1;
    PleAhead * a = &ah;
    a->all.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) a->all[j] = ptok_[j];
    for (int i = 0; i < n; ++i) a->all[NP + i] = toks[i] >= 0 ? toks[i] : c_.ple_img;
    const uint8_t * base = (pf_ ? *pf_ : f_).data(*pemb_t_);
    a->t = std::thread([this, a, n, base] {
        for (int i = 0; i < n && !a->stop; i += 32) {
            const int e = std::min(n, i + 32);
            q4_ple_want(c_, *pemb_t_, base, a->all.data(), i, e);
            a->at = e;
        }
    });
    return true;
}

// the n-gram rows of n tokens into dst (n x E floats); all: the NP predecessors, then the n tokens
void Qwen35::ple_rows(const int64_t * all, int n, float * dst) const {
    const QwenConfig & c = c_;
    const int PD = c.ple_dim, E = c.n_embd, nh = (c.ple_ngram - 1) * c.ple_heads_per;
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    int64_t rows[64];
    for (int i = 0; i < n; ++i) {
        q4_ple_rows(c, all, i, rows);
        for (int h = 0; h < nh; ++h) {
            float * d = dst + (size_t) i * E + (size_t) h * PD;
            const uint8_t * src = base + (size_t) rows[h] * rb;
            if (pemb_t_->type == GGML_TYPE_F32) memcpy(d, src, (size_t) PD * 4);
            else tr->to_float(src, d, PD);
        }
    }
}

void Qwen35::ple_gather() {
    const QwenConfig & c = c_;
    const int PD = c.ple_dim, E = c.n_embd, n = ple_n_, nh = (c.ple_ngram - 1) * c.ple_heads_per;
    const auto t0 = std::chrono::steady_clock::now();
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    int64_t rows[64];
    const int NP = c.ple_ngram - 1;
    const float * rsrc = prow_.data();
    if(live40){
        auto& p=ahead102;
        if(p.pending!=n||n!=live40||p.used>n||p.used<0||pla_need_||ple_pre_||ple_B_)throw std::runtime_error("102 join");
        if(p.rust.owner){
            auto &r=p.rust;
            r.same(this,c,pemb_t_,base);
            Ple906::need(r.past==n_past_ && std::equal(r.window,r.window+n+2,ple_all_.begin()),"PLE906 pending history");
            if(p.used<n){
                r.gather(p.used,n-p.used,p.data+p.used*2048);
                r.tail+=n-p.used;
            }
            r.past=-1;
        }else        if(p.used<n)ple_rows(ple_all_.data()+p.used,n-p.used,p.data+p.used*2048);
        static const bool check102=getenv("G9_LAB_COMPARE40")!=nullptr;
        if(check102){
            ple_rows(ple_all_.data(),n,prow_.data());
            const size_t bytes=(size_t)n*2048*4;
            if(memcmp(p.data,prow_.data(),bytes))throw std::runtime_error("102 PLE mismatch");
            p.compared+=bytes;
        }
        ple_pre_=p.data;++p.hits[n];p.pending=0;
    }

    if (ple_pre_ && !ple_B_) { rsrc = ple_pre_; ple_pre_ = nullptr; }   // G9_PLE_PIPE: gathered during the chunk before
    else {
    ple_pre_ = nullptr;
    if (pla_need_) while (pla_->at < pla_need_) std::this_thread::sleep_for(std::chrono::microseconds(50));
    if(!live40 && !ple_B_ && ahead102.rust.owner){
        // rows a draft prepared for a step alone that became a step for two: a prompt right after it drops them
        if(!shadow180 && !ahead102.pending){ahead102.discarded+=ahead102.count;ahead102.count=0;}
        auto &p=bulk180(n_past_,n,ple_all_.data());
        auto &r=p.rust;
        r.same(this,c,pemb_t_,base);
        Ple906::need(n>0 && n<=8192 && !p.pending && !p.count && r.past<0 &&
                     ple_all_.size()==size_t(n)+2 && prow_.size()>=size_t(n)*2048,"PLE906 prompt");
        for(int i=0;i<n;i+=8){
            const int len=std::min(n-i,8);
            const auto *all=ple_all_.data()+i;
            float *dst=prow_.data()+size_t(i)*2048;
            r.prepare(all,0,len,false);
            r.gather(0,len,dst);
            if(r.check){
                ple_rows(all,len,p.data);
                const size_t bytes=size_t(len)*8192;
                Ple906::need(!std::memcmp(p.data,dst,bytes),"PLE906 prompt mismatch");
                r.prompt_checked+=bytes;
            }
            r.prompt+=len;
        }
        ++r.bodies;
    }else    for (int i = 0; i < n; ++i) {   // decode_batch (ple_B_): column i's own window
        if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows);
        else q4_ple_rows(c, ple_all_.data(), i, rows);
        for (int h = 0; h < nh; ++h) {
            float * dst = prow_.data() + (size_t) i * E + (size_t) h * PD;
            const uint8_t * src = base + (size_t) rows[h] * rb;
            if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
            else tr->to_float(src, dst, PD);
        }
    }
    }
    // TODO(perf): random 72-byte reads from an 11.5 GB mmap; upstream prefetches the rows (llama_prefetch_rows)
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    q4_table_us += (int64_t) (ms * 1e3);
    q4_ht.ms += ms; q4_ht.mx = std::max(q4_ht.mx, ms); ++q4_ht.calls; q4_ht.toks += n;
    ple_n_ = 0; ple_B_ = 0;
    float * pin = q4_stage(1, n);   // the embedding upload of this token / chunk (queued first) has to be done
    if (pin) {
        memcpy(pin, rsrc, (size_t) n * E * 4);
        G9_CK(hipMemcpyAsync(pemb_.p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else {
        if (rsrc != prow_.data()) memcpy(prow_.data(), rsrc, (size_t) n * E * 4);
        G9_CK(hipMemcpyAsync(pemb_.p, prow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
    }
}

void Qwen35::ple_apply(int nt, const int * slots) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    const std::string p = L(c.ple_layer, "ple_");
    if (late_ple.n) {
        if (late_ple.n != nt || slots || ple_n_) throw std::runtime_error("late table rows");
        ple_clk0.add(2, nt);
        ple_clk.go(); ple_prep(late_ple.toks, nt); ple_clk.add(0, nt);
        late_ple.toks = nullptr; late_ple.n = 0;
    } else ple_clk0.add(2, nt);
    ple_clk.go();
    struct Read { int n; ~Read() { ple_clk.add(1, n); } };
    if (ple_n_ > 0) if (Read r{nt}; true) ple_gather();   // here, not in ple_prep: the GPU runs the layers before this meanwhile
    if (!mvf1::run(M(p + "key.weight"), pemb_.as<float>(), E, pkey_.as<float>(), nt, st_))
    mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), nt);     // BF16: mv_f32 (decode), GEMM (prefill)
    if (!mvf1::run(M(p + "value.weight"), pemb_.as<float>(), E, pval_.as<float>(), nt, st_))
    mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), nt);
    k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(), Vv(p + "norm_key.weight"),
        Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"), pg_.as<float>(), saved(pn_).as<float>(), E, c.eps);
    if (slots) {   // decode_batch: each column's conv over its own slot's history
        const int keep = slot_;
        for (int b = 0; b < nt; b += vc_) {
            use_slot(slots[b]);
            const size_t o = (size_t) b * HW;
            k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(saved(pn_).as<float>() + o, pg_.as<float>() + o, saved(pconv_).as<float>() + (size_t) pcp_ * HN * HW,
                Vv(p + "conv1d.weight"), hres_.as<float>() + o, vc_, HW, c.ple_conv, c.ple_ngram);
        }
        use_slot(keep);
        return;
    }
    k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(saved(pn_).as<float>(), pg_.as<float>(), saved(pconv_).as<float>() + (size_t) pcp_ * HN * HW,
        Vv(p + "conv1d.weight"), hres_.as<float>(), nt, HW, c.ple_conv, c.ple_ngram);
}

// after a committed tokens (decode 1, a prefill chunk, commit(a) of a forward_n): the conv history takes the last rows of
// saved(pn_) (still the forward_n's: nothing between forward_n and commit runs the PLE layer), the host history the tokens
void Qwen35::ple_commit(const int32_t * toks, int a, int col) {
    const QwenConfig & c = c_;
    const int HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    float * h = saved(pconv_).as<float>();
    const bool home = split_ && !far_;   // the PLE layer's buffers are on the far card
    go_far();
    k_ple_hist<<<(HW + 255) / 256, 256, 0, st_>>>(h + (size_t) pcp_ * HN * HW, saved(pn_).as<float>() + (size_t) col * HW, a, HW, HN, h + (size_t) (pcp_ ^ 1) * HN * HW);
    if (home) go_home();
    ple_advance(toks, a);
}

void Qwen35::ple_advance(const int32_t * toks, int a) {
    pcp_ ^= 1;
    for (int i = 0; i < a; ++i) {
        ptok_.erase(ptok_.begin());
        ptok_.push_back(toks && toks[i] >= 0 ? toks[i] : c_.ple_img);
    }
}

// indexer cache of attention layer il (phase 2 groundwork, G9_QSA_IDX=1): raw keys of the nt tokens at rows pbase ..,
// then the pooled key of every block whose last row is among them (j from pbase / P to (pbase + nt) / P - 1)
void Qwen35::qsa_index(int il, int nt, int pbase, bool defer) {
    const QwenConfig & c = c_;
    const int DI = c.idx_dim, P = c.idx_pool;
    mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), c.n_embd, kidx_.as<float>(), nt);   // BF16: mv_f32, q8_ untouched
    if (defer) return;   // k_q4_r8_prep consumes kidx_ after the independent Q/K/V projections
    k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), pbase, DI, qsa_W_);
    const int j0 = pbase / P, j1 = (pbase + nt) / P;
    if (j1 > j0) {
        RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
        k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                             c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
    }
    // the selection itself: q4_attn (qwen4_qsa.inc)
}

static thread_local unsigned long long book122[14]={};
extern "C" void start122(){for(auto &x:book122)x=0;}
extern "C" void report122(){
    q906bind::report();
 fprintf(stderr,"GRAPH122");for(auto u:book122)fprintf(stderr," %llu",u);
 fprintf(stderr,"\n");
}
void Qwen35::q4_body(int nt, const int pos4[4], int pbase, int mode, bool verify) {
    bank(slot_).n = bank(slot_).cnt = 0;   // a step that failed before its commit: its state is not the next pass's
    q5_waves::prepare(st_);
    const QwenConfig & c = c_;
    const int HW = c.hcw();
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;   // dense == upstream's selection up to here
    if (pbase + nt > lim && !qsa_dense_ && !qsa_on_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    q4_record_pool_positions(pbase, nt);
    // each block's combine (R += out 2 sigmoid(inject)) runs inside the next mixer's norm (hc_pre bo); PLE needs it first
    const float * pend = nullptr;
    part(-nt);
    struct PlainStep {
        bool & active;
        ~PlainStep() { active = false; }
    } plain_step{q4_plain_step_};
    q4_plain_step_ = mode == 0 && nt == 1;
    const bool ch = (nt == 1 ? mode == 0 : mode == 1) && !dfl_ && chain_on(nt);   // G9_Q4_CHAIN (qwen4_chain.inc)
    static const bool half_r27 = q4_opt("G9_Q4_W2_R27");
    static const bool pair = half_r27 || q4_opt("G9_Q4_W2_PAIR") || q4_opt("G9_Q4_W2_Q6_DOWN") || q4_opt("G9_Q4_W2_Q5_GU");
    const bool w2_verify = pair && verify && nt == 2 && mtp_on_ && !ch && !dfl_ && !clef_dst_ &&
                           !split_ && !comm_ && !rs_ && !g_q4_slots && !card_shared &&
                           o_.replicas == 1 && !o_.share && !o_.reader &&
                           !f_.replaced() && f_.low_rank.empty() && f_.arch() == "qwen4exp" &&
                           (c.n_layer == 40 || c.n_layer == 48) && c.n_expert == 256;
    // The separate native executable remains the fallback. This ABI deliberately
    // refuses incompatible layouts and multi-user scheduling before submission.
    const bool lab122=q4tx::mi50_tx_binding_v1()->owner==this;   // the lab program drives: its fixed profile holds
    if(lab122 && (ch || split_ || comm_ || rs_ || g_q4_slots || card_shared || dfl_ ||
       o_.n_slots!=1 || o_.replicas!=1 || o_.share || o_.reader || f_.replaced() ||
       !f_.low_rank.empty() || c.n_layer!=40 || c.n_expert!=256 || c.n_expert_used!=8 ||
       c.n_embd!=2048 || c.ple_layer!=1 || HW!=8192 || mode<0 || mode>2))
        throw std::runtime_error("122 unsupported model or topology");
    uint64_t mask122=0;
    for(int i=0;i<c.n_layer;++i)mask122|=uint64_t(bool(c.is_recr[i]))<<i;
    RGraph122 graph={0x10122u,unsigned(mode),unsigned(pbase),unsigned(nt),unsigned(o_.n_ctx),
                     c.ple_layer,mask122,nullptr,nullptr,{}};
    if(lab122 && (o_.n_ctx!=147456 || qsa_W_!=o_.n_ctx || kvh_ || kvq8_ || !idx_on_ || !qsa_on_ ||
       qsa_dense_ || pos_off_ || img_pos_ || q4_pool_pos_.p))
        throw std::runtime_error("147 unbound model state");
    if(lab122){
    #include "register.inc"
    }

    q906bind::Table *bound906=nullptr;
    const int opt906=q906bind::setting();
    const bool target906=mode==1 && verify && nt>=2 && nt<=8 && nt!=7 && live40==nt;
    // Last prompt token warms the table. Its original mixer calls are untouched.
    if(opt906 && (target906 || (mode==1 && nt==1))){
        static const bool blocked906=std::getenv("G9_HC_SLOW") || q4_opt("G9_LAB_SUBMIT_W2");
        bool safe906=!blocked906 && !clef_dst_ && mtp_on_ && s_lmap.empty() && st_ &&
            !ch && !split_ && !comm_ && !rs_ && !dfl_ && !g_q4_slots && !card_shared &&
            !o_.reader && !o_.share && o_.replicas==1 &&
            (c.n_layer==40 || c.n_layer==48) && c.hc==4 && c.hc_rank==256 && c.n_embd==2048 && HW==8192 &&
            !f_.replaced() && f_.low_rank.empty() && nt<=mv_cols_ && q4_hc_fuse();
        if(safe906){
            if(!q906bind::table || q906bind::table->model!=this || q906bind::table->stream!=st_){
                int device906=-1;
                hipDeviceProp_t prop906{};
                G9_CK(hipGetDevice(&device906));
                G9_CK(hipGetDeviceProperties(&prop906,device906));
                safe906=device906==0 && prop906.warpSize==64 &&
                    prop906.multiProcessorCount==60 && prop906.totalGlobalMem>=(30ull<<30) &&
                    !std::strncmp(prop906.gcnArchName,"gfx906",6) &&
                    (!prop906.gcnArchName[6] || prop906.gcnArchName[6]==':') &&
                    f_.arch()=="qwen4exp";
            }
        }
        if(safe906){
            auto prefix906=[&c](int i)->std::string{
                if(i==2*c.n_layer)return "output_hc_";
                return L(i/2,i%2?"hc_ffn_":"hc_attn_");
            };
            auto *t906=q906bind::prepare(this,st_,target906 && opt906==2,2*c.n_layer+1,prefix906,
                [&](const std::string &name)->const DevMat&{return M(name);},
                [&](const std::string &name){return Vv(name);});
            if(target906)bound906=t906;
        }else{
            q906bind::invalidate(this);
            if(target906)++q906bind::skipped;
        }
    }
    unsigned count906=0;
    int seq122=0;
    bool crossed=false;
    auto cross=[&](int il){   // layer split: the combine first (as for PLE), then the hc residual crosses
        if(!split_ || il!=split_ || crossed)return;
        crossed=true;
        if(pend)hc_post(nt);
        pend=nullptr;
        hop(hres_,(size_t)nt*HW*4);
        if(mode==2)pf_yield(true,true);
        if(mode==2 && gemm_)gemm_->begin();
    };
    auto exec122=[&](int op,int il,int tag)->int{
        // Check identity as well as totals, including the injection boundary.
        int seq=seq122++;
        if(seq==4){
            if(op!=1||il!=1)return -21;
        }else if(seq<4*c.n_layer+1){
            int p=seq-(seq>4);
            if(il!=p/4)return -22;
            int expected[]={2,c.is_recr[il]?3:4,5,6};
            if(op!=expected[p%4])return -23;
        }else if(il!=c.n_layer||op!=seq-(4*c.n_layer-6)||seq>4*c.n_layer+2)return -24;
        switch(op){
        case 1:
            cross(il);
            if(mode==2)pf_yield(true);
            if(pend)hc_post(nt);
            pend=nullptr;
            ple_apply(nt);
            break;
        case 2:
            if(il && il!=c.ple_layer && mode==2)pf_yield(true);
            cross(il);
            part(POTHER);
            if(bound906){
                q906bind::dispatch(bound906,il*2,[&](const std::string &prefix){hc_pre(prefix,hres_.as<float>(),nt,true,pend,half_r27 && w2_verify);});
                ++count906;
            }else hc_pre(L(il,"hc_attn_"),hres_.as<float>(),nt,true,pend,half_r27 && w2_verify);
            dfl_tap(il,nt);
            part(PMIX);
            break;
        case 3:
            if(tag!=mode)return -25;
            if(tag==0)layer_gdn(il);
            else if(tag==1)layer_gdn_n(il,nt);
            else layer_gdn_pf(il,nt);
            part(PGDN);
            ts_sum(t_.as<float>(),(size_t)nt*c.n_embd);
            break;
        case 4:
            if(tag!=mode)return -26;
            layer_attn(il,pos4,nt,pbase);
            part(PATT);
            ts_sum(t_.as<float>(),(size_t)nt*c.n_embd);
            break;
        case 5:
            if(bound906){
                q906bind::dispatch(bound906,il*2+1,[&](const std::string &prefix){hc_pre(prefix,hres_.as<float>(),nt,true,t_.as<float>(),half_r27&&w2_verify);});
                ++count906;
            }else hc_pre(L(il,"hc_ffn_"),hres_.as<float>(),nt,true,t_.as<float>(),half_r27&&w2_verify);
            part(PMIX);
            break;
        case 6:
            if(tag!=(il<16?45:il<24?46:56))return -27;
            layer_moe(il,nt,w2_verify);
            part(PFFN);
            ts_sum(t_.as<float>(),(size_t)nt*c.n_embd);
            pend=t_.as<float>();
            break;
        case 7:
            if(bound906){
                q906bind::dispatch(bound906,2*c.n_layer,[&](const std::string &prefix){hc_pre(prefix,hres_.as<float>(),nt,false,pend);});
                ++count906;
            }else hc_pre("output_hc_",hres_.as<float>(),nt,false,pend);
            break;
        case 8:
            if(tag!=nt)return -28;
            G9_CK(hipMemcpyAsync(hbuf_.p,hres_.p,(size_t)nt*HW*4,hipMemcpyDeviceToDevice,st_));
            part(PMIX,true);
            break;
        default:return -29;
        }
        return 0;
    };
    if(lab122)visit122(graph,exec122);
    else{
        auto go=[&](int op,int il,int tag){if(int e=exec122(op,il,tag))throw std::runtime_error("qwen4 stage "+std::to_string(op)+" layer "+std::to_string(il)+": "+std::to_string(e));};
        for(int il=0;il<c.n_layer;++il){
            if(il==c.ple_layer)go(1,il,0);
            go(2,il,mode);go(c.is_recr[il]?3:4,il,mode);go(5,il,0);go(6,il,il<16?45:il<24?46:56);
        }
        go(7,c.n_layer,0);go(8,c.n_layer,nt);
    }
    if(bound906 && count906!=unsigned(2*c.n_layer+1))throw std::runtime_error("906 incomplete binding");
    if(seq122!=4*c.n_layer+3)throw std::runtime_error("122 stage order");
    ++book122[mode];book122[3+mode]+=nt;
    for(int i=1;i<=8;i++)book122[5+i]+=graph.receipt[i];


}

// G9_HC_CV (default 1): hc mixer columns a block in the MTP verify (forward_n) and a multi-pair draft step: the weights
// are read once for C columns (k_q4_hcdown / k_q4_hcup C > 1, decode_batch's; each column's sums are the C = 1 kernel's)
static int q4_hc_cv() { static const int v = getenv("G9_HC_CV") ? std::max(1, atoi(getenv("G9_HC_CV"))) : 1; return v; }
struct HcCols { int & m; int v; HcCols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~HcCols() { m = v; } };

const float * Qwen35::q4_decode(int token, const float * embd, const int * pos4in) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    q4_embed(embd, 1);
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    const int32_t tk = token;
    if (c.ple_layer >= 0) ple_prep(&tk, 1);
    q4_body(1, pos4, n_past_, 0);
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>());
    if (c.ple_layer >= 0) ple_commit(&tk, 1);
    dfl_feed(0, 1, n_past_);
    ++n_past_;
    kvh_flush();
    return logits_.as<float>();
}

// Hidden extraction based on @tolylee's Clef-2 prototype (discussion #46).
void Qwen35::clef_append(int n) {
    if (n > clef_left_) throw std::runtime_error("Clef hidden row overflow");
    const size_t cells = (size_t)n * c_.n_embd;
    G9_CK(hipMemcpyAsync(clef_dst_, xn_.p, cells * sizeof(float), hipMemcpyDeviceToDevice, st_));
    clef_left_ -= n;
    clef_dst_ += cells;
}

void Qwen35::clef_rows(const clef::Record & record, float * device_rows) {
    const int n = (int)record.ids.size();
    const int32_t * ids = record.ids.data();
    if (f_.arch() != "clef2" || split_ || comm_ || n < 1 || n > o_.n_ctx || !device_rows || clef_dst_)
        throw std::runtime_error("Clef requires one card and one complete record");
    reset();
    clef_dst_ = device_rows;
    clef_left_ = n;
    try {
        int offset = 0;
        for (const auto & im : record.images) {
            const int64_t count = (int64_t)im.nx * im.ny;
            if (im.at < offset || im.nx < 1 || im.ny < 1 || count > n - im.at ||
                im.rows.size() != size_t(count) * c_.n_embd)
                throw std::runtime_error("invalid Clef vision span");
            if (offset < im.at) q4_prefill(ids + offset, im.at-offset, false, nullptr);
            q4_prefill_image(im.rows.data(), im.nx, im.ny, false);
            offset = im.at + int(count);
        }
        if (offset < n) q4_prefill(ids + offset, n-offset, false, nullptr);
        G9_CK(hipStreamSynchronize(st_));
        if (clef_left_) throw std::runtime_error("incomplete Clef hidden rows");
    } catch (...) {
        clef_dst_ = nullptr;
        hipStreamSynchronize(st_);
        throw;
    }
    clef_dst_ = nullptr;
}

void Qwen35::q4_forward_n(const int32_t * toks, int n, bool verify) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen4: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    q4_embed(hrow_.data(), n);
    fwd_toks_.assign(toks, toks + n);
    LatePleOff late_off;   // a pass that throws leaves nothing behind
    if (c.ple_layer >= 0) {
        if (live40 == n && n >= 2 && (n == 8 ? LatePle::on() > 0 : LatePle::on() == 2)) { late_ple.toks = fwd_toks_.data(); late_ple.n = n; }
        else { ple_clk.go(); ple_prep(toks, n); ple_clk.add(0, n); }
    }
    ple_clk0.go();
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    {
        HcCols hc(hcc_, q4_hc_cv());
        q4_body(n, pos4, n_past_, 1, verify);
    }
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    seen330.n=0;
    if(short330::mode() && !full330 && !clef_dst_ && live40==n && n>=2 && n<=8 && n!=7 && verify && mtp_on_ && !o_.reader &&
        !rs_ && !comm_ && !split_ && !ts_ && !g_q4_slots && lora_.empty() && !f_.replaced() && tk_mapped_ && q8_src_==xn_.as<float>()){
        const DevMat &W=M(q4_lm(f_));
        if(ds_.V!=248320||ds_.K!=2048||ds_.groups()!=970||W.L.type!=GGML_TYPE_Q6_K||!W.L.row||W.L.r4||W.L.row_bytes!=1680||W.L.K!=2048||W.L.N!=248320||W.L.n_mat!=1||W.L.cut!=1)
            throw std::runtime_error("short330 layout");
        short330::run(ds_.tab.as<uint32_t>(),W.mat(0),xn_.as<float>(),q8_.p,n,st_);
        seen330.n=n;++seen330.runs;seen330.rows+=n;
        if(short330::mode()==1){last_n_=n;return;}
    }
    if (clef_dst_) clef_append(n);
    else if(live40==n && n>=2 && n<=8 && n!=7 && verify && mtp_on_ &&
        !o_.reader && !rs_ && !comm_ && !split_ && !g_q4_slots &&
        lora_.empty() && !f_.replaced() && q8_src_==xn_.as<float>() &&
        tkv_.n>=sizeof(head101::packed::Panel) && head101::packed::enabled(n)){
        using namespace head101;
        const DevMat &W=M(q4_lm(f_));
        if(n>mv_cols_||rs_||comm_||split_||ts_rank_==1||q8_src_!=xn_.as<float>()||
          W.L.type!=GGML_TYPE_Q6_K||!W.L.row||W.L.r4||W.L.row_bytes!=1680||W.L.K!=2048||W.L.N!=head101::Rows||
          W.L.n_mat!=1||W.L.cut!=1||!verify||!mtp_on_||g_q4_slots||E!=2048)
            throw std::runtime_error("101 layout");
        static const bool ck101=getenv("G9_LAB_COMPARE40")!=nullptr;
        if(!table){
            G9_CK(hipMalloc((void**)&table,sizeof(Table)));
            matrix=W.mat(0);++converted;
            convert<<<head101::Rows,64,0,st_>>>(table,matrix);G9_CK(hipGetLastError());
            if(ck101){
                G9_CK(hipMalloc((void**)&expected,sizeof(Audit)));
                G9_CK(hipMemsetAsync(expected,0,4,st_));
            }
        }
        if(matrix!=W.mat(0))throw std::runtime_error("101 matrix");
        if(ck101)mv(q4_lm(f_),xn_.as<float>(),E,(float*)expected->logits,n);
        packed::run(st_,(const block_q8_1*)q8_.p,(packed::Panel*)tkv_.p,logits_.as<float>(),n);
        if(ck101){
            unsigned size=n*head101::Rows;
            head101::check<<<(size+255)/256,256,0,st_>>>(expected,(const unsigned*)logits_.p,size);
            G9_CK(hipGetLastError());compared+=size*4;
        }
        ++called[n];
    }
    else if(live40==8 && head101::packed::table_room()){
        using namespace head101;
        const DevMat &W=M(q4_lm(f_));
        if(n!=8||n>mv_cols_||rs_||comm_||split_||ts_rank_==1||q8_src_!=xn_.as<float>()||
          W.L.type!=GGML_TYPE_Q6_K||!W.L.row||W.L.r4||W.L.row_bytes!=1680||W.L.K!=2048||W.L.N!=head101::Rows||
          W.L.n_mat!=1||W.L.cut!=1||!verify||!mtp_on_||g_q4_slots||E!=2048)
            throw std::runtime_error("101 layout");
        static const bool ck101=getenv("G9_LAB_COMPARE40")!=nullptr;
        if(!table){
            G9_CK(hipMalloc((void**)&table,sizeof(Table)));
            matrix=W.mat(0);++converted;
            convert<<<head101::Rows,64,0,st_>>>(table,matrix);G9_CK(hipGetLastError());
            if(ck101){
                G9_CK(hipMalloc((void**)&expected,sizeof(Audit)));
                G9_CK(hipMemsetAsync(expected,0,4,st_));
            }
        }
        if(matrix!=W.mat(0))throw std::runtime_error("101 matrix");
        if(ck101)mv(q4_lm(f_),xn_.as<float>(),E,(float*)expected->logits,n);
        constexpr unsigned R=4;
        head101::project<R,8><<<head101::Rows/R,64,0,st_>>>(table,(const block_q8_1*)q8_.p,logits_.as<float>());
        G9_CK(hipGetLastError());
        if(ck101){
            unsigned size=n*head101::Rows;
            head101::check<<<(size+255)/256,256,0,st_>>>(expected,(const unsigned*)logits_.p,size);
            G9_CK(hipGetLastError());compared+=size*4;
        }
        ++called[n];
    }
    else mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), n);
    last_n_ = n;
}

const float * Qwen35::q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab, HW = c.hcw();
    if (n < 1) throw std::runtime_error("qwen4: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    auto pairs = [&](const float * hrows, int k, const int32_t * tk, int p0) {   // MTP pairs (h_{j-1}, x_j), h rows HW wide
        G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + HW, hrows, (size_t) (k - 1) * HW * 4, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(hpend_.p, hrows + (size_t) (k - 1) * HW, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        mtp_fill(hcat_.as<float>(), tk, k, p0);
    };
    if (pm_ <= 0 || (!all_logits && n < pf_min_)) {   // forward_n chunks (decode's arithmetic)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            q4_forward_n(toks + s, k, false);
            if (all_logits) {
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) s * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
            commit(k);
            if (!clef_dst_ && s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            if (mtp_on_ && mtp_pairs) pairs(h_n(0), k, toks + s, p0);
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    PleAhead ahead;
    const bool ask = ple_ahead(toks, n, ahead);
    struct Need { int & v; ~Need() { v = 0; } } need{pla_need_};
    // G9_PLE_PIPE (default 0: no steady gain at 16K to 100K tokens): chunk k + 1's n-gram rows are gathered on a host thread while chunk k runs, so the GPU does
    // not wait for the host gather at the PLE layer (64K prompt, measured: 62 gaps of ~11 ms). The same rows, the same bits.
    static const bool ple_pipe = getenv("G9_PLE_PIPE") && atoi(getenv("G9_PLE_PIPE")) != 0;
    const bool ppipe = ple_pipe && c.ple_layer >= 0 && pemb_t_ && nch > 1;
    const int PNP = c.ple_ngram - 1;
    const std::vector<int64_t> ptok0(ptok_.end() - std::min<size_t>(ptok_.size(), (size_t) std::max(PNP, 0)), ptok_.end());
    std::vector<float> pbuf[2];
    int pnext = -1, plen = 0;   // the prepared chunk: its first token and its length
    auto prep_rows = [&, toks](int s0, int n0, std::vector<float> & dst) {
        std::vector<int64_t> all((size_t) PNP + n0);
        for (int j = 0; j < PNP + n0; ++j) {
            const int i = s0 - PNP + j;
            all[j] = i >= 0 ? (toks[i] >= 0 ? toks[i] : c.ple_img) : ptok0[(size_t) (PNP + i)];
        }
        if (ask) while (ahead.at < s0 + n0 && !ahead.stop) std::this_thread::sleep_for(std::chrono::microseconds(50));
        dst.resize((size_t) n0 * E);
        ple_rows(all.data(), n0, dst.data());
    };
    std::thread pth;
    struct PJoin { std::thread & t; const float *& pre; ~PJoin() { if (t.joinable()) t.join(); pre = nullptr; } } pjoin{pth, ple_pre_};
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        pla_need_ = 0;   // pf_yield may run a decode round or read another prompt on this object
        if (ci) pf_yield(false);
        P = (n - s + nch - ci - 1) / (nch - ci);
        if (ppipe) {
            const bool ready = pnext == s && plen == P;
            if (pth.joinable()) pth.join();
            ple_pre_ = ready ? pbuf[ci & 1].data() : nullptr;
            if (s + P < n) {
                const int s1 = s + P, P1 = (n - s1 + nch - ci - 2) / (nch - ci - 1);
                std::vector<float> & dst = pbuf[(ci + 1) & 1];
                pth = std::thread([&prep_rows, &dst, s1, P1] { prep_rows(s1, P1, dst); });
                pnext = s1; plen = P1;
            }
        }
        go_far();
        gemm_->begin();
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        q4_embed(hrow_.data(), P);
        if (ask) { pla_ = &ahead; pla_need_ = s + P; }
        if (c.ple_layer >= 0) ple_prep(toks + s, P);
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        q4_body(P, pos4, n_past_, 2);
        if (clef_dst_) clef_append(P);
        if (c.ple_layer >= 0) ple_commit(toks + s, P);
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(q4_lm(f_), xn_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (!clef_dst_ && s + P == n) mv(q4_lm(f_), xn_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);   // before the MTP pass reuses xn_
        if (mtp_on_ && mtp_pairs) pairs(hbuf_.as<float>(), P, toks + s, n_past_);
        if (n - s - P < 2048) dfl_feed(0, P, n_past_);   // a chunk whose rows all leave the drafter's window: skipped
        n_past_ += P;
        if (chunk_done) chunk_done();
        kvh_flush();
    }
    last_n_ = 0;
    return logits_.as<float>();
}

// graph_mtp: per stream s, res_s = eh_proj . [rms(e) enorm ; rms(h_s) hnorm_s] (one column a (token, stream)), then the
// QSA + MoE layer with its mixers; its residual (hc E) is the next draft step's h (mtp_h()); logits: the nextn.hc_head
// mixer on the last pair, then the trunk lm head.
extern thread_local bool private_width_eight;
const float * Qwen35::q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    input245(this,h,hpend_.as<float>(),hbuf_.as<float>(),mtph_.as<float>(),n,pos0,n_past_,mtp_fill_,want_logits);
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), il = c.n_layer, NC = n * c.hc;
    if (!mtp_on_) throw std::runtime_error("qwen4: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen4: mtp 1..NMAX (prefill: chunk) pairs");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (pos0 + n > lim && !qsa_dense_ && !qsa_on_) throw std::runtime_error("qwen4: MTP past the dense-exact range (QSA phase 2)");
    short330::near_seen(toks,n);
    clk330.mark(1);
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    clk330.mark(2);
    mtp_upload(embd, n);
    clk330.mark(3);
    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    h = rs_mtp_h(h, (size_t) n * HW);   // rs_mtp.inc: ts_h, or this rank's own copy
    k_mtp_cat<256><<<dim3(c.hc, n), 256, r19_lds(n == 1 && c.hc == 4 ? 12 : 0, 256, 16), st_>>>(near330 ? near330 : mtpe_.as<float>(), Vv(nx + "enorm.weight"), h, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
    // the output rows (t, s) are the residual's layout. A decode's pairs (n <= NMAX: up to 4 NMAX columns) go through matvecs
    // of mv_cols_ columns: past mv_cols_ a call, mv() takes the prefill's path (the whole matrix to fp16, then a rocBLAS GEMM),
    // about 0.75 ms more on gfx900 for each head call with 3 or more pairs (rocprof, MTP code: a draft step 1.18 -> 0.98 ms
    // on average, 151.9 -> 154.3 tok/s). A prefill chunk's pairs keep the GEMM.
    const int ehc = n <= NMAX ? mv_cols_ : mnb_;
    static const bool eh8 = !getenv("G9_DROUTE") || atoi(getenv("G9_DROUTE"));
    struct Eight { bool was = private_width_eight; ~Eight() { private_width_eight = was; } } eight;
    if (eh8) private_width_eight = true;
    for (int r = 0; r < NC; r += ehc)
        mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E, hres_.as<float>() + (size_t) r * E, std::min(ehc, NC - r));
    private_width_eight = eight.was;
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    HcCols hcv(hcc_, q4_hc_cv());
    hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
    q4_record_pool_positions(pos0, n);
    layer_attn(il, pos4, n, pos0);
    auto stage102=[&]{
        const int idx=pos0+n-1-n_past_,np=c.ple_ngram-1;
        if(!toks||n>8||n<1||idx<0||idx>=8||c.ple_layer!=1||np<1||np>7||!pemb_t_||
            c.n_embd!=2048||c.ple_dim!=128||np*c.ple_heads_per!=16||!q4_ple_pf()||pla_need_||
            ple_pre_||ple_B_||!mtp_on_||g_q4_slots||split_||comm_||rs_||o_.reader||!want_logits)return;
        const auto ts102=std::chrono::steady_clock::now();
        auto &p=ahead102;
        const uint8_t* tab=(pf_?*pf_:f_).data(*pemb_t_);
        if(!idx){
            p.owner=this;p.past=n_past_;p.count=0;p.table=tab;
            for(int j=0;j<np;++j)p.history[j]=ptok_[j];
        }
        if(p.count!=idx||p.owner!=this||p.table!=tab||p.past!=n_past_||p.pending)return;
        const int id=toks[n-1];
        p.history[np+idx]=id>=0?id:c.ple_img;
        // Since history is causal, one row can be evaluated while the GPU finishes the enqueued step.
        if(p.rust.owner){
            p.rust.same(this,c,pemb_t_,tab);
            p.rust.prepare(p.history+idx,idx,1,true);
            p.rust.gather(idx,1,p.data+2048*idx);
            ++p.rust.early;
        }else{
        q4_ple_want(c,*pemb_t_,tab,p.history+idx,0,1);
        ple_rows(p.history+idx,1,p.data+2048*idx);
        }
        ++p.count;++p.early;
        p.cost+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-ts102).count();
    };

    if (mtp_fill_) return nullptr;   // mtp_fill(): nothing reads this layer's output
    ts_sum(t_.as<float>(), (size_t) n * E);
    hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
    layer_moe(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
    static const bool last_only = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
    if (last_only) {
        k_hc_post_last<<<dim3((E + 255) / 256, c.hc), 256, 0, st_>>>(
            hl, t_.as<float>() + (size_t) (n - 1) * E, q4_inj() + (size_t) (n - 1) * c.hc, mtph_.as<float>(), E);
        hl = mtph_.as<float>();
    } else {
        hc_post(n);
        G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
    }
    if (!want_logits || (ts_rank_ && !rs_)) return nullptr;
    hc_pre(nx + "hc_head_", hl, 1, false);   // -> xn_ row 0
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M(q4_lm(f_));
    mtp_nlog_ = rs_ ? c.n_vocab : (int) Wo.L.N;
    dtail_ = DraftTail();
    ds_n_ = 0;
    if (rs_ && mtp_vocab > 0 && mtp_vocab < c.n_vocab) {
        mtp_nlog_ = std::min<int>((mtp_vocab + 2 * RS_RUN - 1) / (2 * RS_RUN) * (2 * RS_RUN), c.n_vocab);
        rs_lm(xn_.as<float>(), mtplog_.as<float>(), 1, mtp_nlog_);
        {stage102();return mtplog_.as<float>();}
    }
    if (ds_.tab.p && mtp_short) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
        if (ds_head(Wo, x)) {stage102();return mtplog_.as<float>();}
    }
    if (!rs_ && mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1) {   // reduced draft vocab: the first rows of the same matrix (mtp()'s)
        DevMat Wr = Wo;
        if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        if (split_ || comm_ || o_.share || !r19_draft(Wr, q8_.p, mtplog_.as<float>(), r19_jmajor_, r19_source_, st_))
            mvq(Wr, mtplog_.as<float>());   // q8_ holds xn_ row 0 (k_hc_mix)
        mtp_nlog_ = (int) Wr.L.N;
        DevMat Ws;
        if (draft_special(Wo, Wr.L.N, Ws)) { mvq(Ws, mtplog_.as<float>() + mtp_nlog_); mtp_nlog_ += dtail_.n; }
    } else mv(q4_lm(f_), xn_.as<float>(), E, mtplog_.as<float>(), 1);
    {stage102();return mtplog_.as<float>();}
}

// Compiled separately in qwen4_r25.hip. The packed layout checks stay in q4_moe.
void q4_w2_q6_down(const DevMat & Wd, const DevMat & Sd, const int * ids, const float * wts,
        const float * sg, const block_q8_1 * hq, const block_q8_1 * shq, float * out, hipStream_t st);

static bool q4_w2_q6_down_layout(const V4Layout & routed, const V4Layout & shared) {
    constexpr size_t routed_group = 64 * 2 * 210;
    constexpr size_t shared_group = 64 * 16 * 34;
    return routed.type == GGML_TYPE_Q6_K && routed.r11 && !routed.row && routed.cut == 1 &&
           routed.K == 512 && routed.N == 2048 && routed.n_mat == 256 && routed.n_rg == 32 &&
           routed.rem == 0 && routed.nsb_full == 1 && routed.W == 105 &&
           routed.rg_bytes == routed_group && routed.mat_bytes == 32 * routed_group &&
           shared.type == GGML_TYPE_Q8_0 && !shared.r11 && !shared.row && shared.cut == 1 &&
           shared.K == 512 && shared.N == 2048 && shared.n_mat == 1 && shared.n_rg == 32 &&
           shared.rem == 0 && shared.nsb_full == 8 && shared.W == 17 &&
           shared.rg_bytes == shared_group && shared.mat_bytes == 32 * shared_group;
}
void q4_r25_down(int nt, const DevMat & Wd, const DevMat & Sd, const int * ids, const float * wts,
        const float * sg, const block_q8_1 * hq, const block_q8_1 * shq, float * out, hipStream_t st);

// qwen4 MoE FFN for nt <= mv_cols_ (decode, forward_n) in 3 launches: router + route (k_q4_router), k_q4_gu (experts +
// shared gate / up / SwiGLU -> q8_1), k_q4_down (experts + shared down + weighted sum -> t_). G9_MOE_FUSE=0: layer_moe's
// 9-launch path. False when a tensor's type / layout is not the one the kernels take.
bool Qwen35::q4_moe(int il, int nt, bool w2_verify) {
    static const bool on = !getenv("G9_MOE_FUSE") || atoi(getenv("G9_MOE_FUSE")) != 0;
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, NE = c.n_expert;
    if (!on || c.gate_up_merged || K != 8 || F != 512 || E != Q4_E || nt > mv_cols_) return false;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto kq = [](const DevMat & W, ggml_type t, int64_t K_, int64_t N_) {
        const int G = t == GGML_TYPE_Q6_K ? 2 : 1;
        return !W.L.row && W.L.type == t && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / (256 * G) && W.L.n_rg == N_ / 64;
    };
    auto q8 = [](const DevMat & W, int64_t K_, int64_t N_) {
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64 && W.L.n_mat == 1;
    };
    auto q8e = [](const DevMat & W, int64_t K_, int64_t N_) {   // Q8_0 routed experts (v4, a matrix an expert)
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64;
    };
    const bool e8 = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0;   // an all-Q8_0 MTP head file
    // The first fused path changed greedy output for Q5_K_XL's all-Q6_K layers, so they stay on layer_moe,
    // unless q4_r11_names packed them for G9_Q6_EXACT (qwen4_q6x.inc). Readers inherit the owner's layout.
    const bool q6x = tg == GGML_TYPE_Q6_K && Wg.L.r11 && Wu.L.r11 && Wd.L.r11 && td == GGML_TYPE_Q6_K;
    const bool q4x = tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q4_K && Wg.L.r11 && Wu.L.r11 && Wd.L.r11;   // qwen4_q4x.inc
    if (tg == GGML_TYPE_Q6_K && !q6x) {
        static const bool requested = getenv("G9_Q6_FUSE") && atoi(getenv("G9_Q6_FUSE")) != 0;
        if (requested) {
            static const int logged = fprintf(stderr, "qwen4: G9_Q6_FUSE requested; Q6_K gate/up use the stock expert path (greedy identity)\n");
            (void) logged;
        }
        return false;
    }
    if (e8) { if (!q8e(Wg, E, F) || !q8e(Wu, E, F) || !q8e(Wd, F, E) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes) return false; }
    else {
    if (!(tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K || q6x) || !(td == GGML_TYPE_Q5_K || td == GGML_TYPE_Q6_K || (q4x && NE <= 256 && nt <= 64))) return false;
    if (!kq(Wg, tg, E, F) || !kq(Wu, tg, E, F) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || !kq(Wd, td, F, E)) return false;
    }
    const ggml_type ts = Sg.L.type;   // the shared expert: Q8_0, or Q5_K (blk.40, the MTP layer)
    if (ts == GGML_TYPE_Q8_0) { if (!q8(Sg, E, F) || !q8(Su, E, F) || !q8(Sd, F, E)) return false; }
    else if (e8) return false;
    else if (ts != GGML_TYPE_Q5_K || !kq(Sg, ts, E, F) || !kq(Su, ts, E, F) || !kq(Sd, ts, F, E)) return false;
    if (Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * K), * sg = wts + (size_t) mnb_ * K;
    static const bool r1 = !getenv("G9_ROUTE1") || atoi(getenv("G9_ROUTE1")) != 0;   // 0: router and route as 2 launches
    const auto * packed_router = q4_packed_router(il);
    const void * router_weights = packed_router ? static_cast<const void *>(packed_router)
                                                : Vv(L(il, "ffn_gate_inp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    static const bool droute=!getenv("G9_DROUTE") || atoi(getenv("G9_DROUTE"));
    const uint4 *draft41=droute && il==c.n_layer && !live40 && nt>=1 && nt<=8 && nt!=7 && mnb_>=8 && r1 && NE==256 && K==8 && E==2048 && ws && !packed_router && !o_.reader && !q6x
        ? route212::draft_router(router_weights,st_) : nullptr;
    if(draft41){   // one token runs the two-token kernel; its second column is spare
        float *lg=mlog_.as<float>();const float sc=c.expert_weights_scale;
#define D41(N,G) route212::pairs<N><<<G,256,0,st_>>>(draft41,x,ws,lg,ids,wts,sg,sc)
        switch(nt){case 1:case 2:D41(2,65);break;case 3:D41(3,129);break;case 4:D41(4,129);break;case 5:D41(5,258);break;case 6:D41(6,258);break;default:D41(8,258);}
#undef D41
        G9_CK(hipGetLastError());
    } else
    if (q4x) q4x_router(nt, router_weights, packed_router != nullptr, x, NE, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, st_);
    else if (packed_router && q4_plain_step_ && nt == 1 && r1 && NE == 256 && K == 8 && ws) {
        q4_router_v2::k_parallel_router<<<65, 256, 0, st_>>>(packed_router, x, NE, mlog_.as<float>(),
                                                           K, c.expert_weights_scale, ws, ids, wts, sg, 0);
        G9_CK(hipGetLastError());
        static const int receipt = fprintf(stderr, "qwen4: Q4 packed router dispatched (parallel v2, width 1)\n");
        (void) receipt;
    } else if (r1 && q6x && NE <= 256 && nt <= 64)
        q6x_router(nt, Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), c.expert_weights_scale,
                   Vv(L(il, "ffn_gate_inp_shexp.weight")), ids, wts, sg, o_.reader ? 64 : 0, st_);
    else if (r1 && NE <= 256 && nt <= 64)
    {
        // decode_batch B > 1: k_q4_router_b reads the router weights once for all columns (G9_ROUTER_B=0: k_q4_router)
        static const bool rb = !getenv("G9_ROUTER_B") || atoi(getenv("G9_ROUTER_B")) != 0;
        const int nrb = (NE + (ws ? 1 : 0) + 3) / 4;
        static const bool r5 = getenv("G9_R5_ROUTER") && atoi(getenv("G9_R5_ROUTER")) == 1;
        if (r5 && !packed_router && NE == 256 && ws && !o_.reader && !split_ && !comm_ && !g_q4_slots &&
                (nt == 1 || (nt > 1 && nt <= 8 && rb && q4_cols()))) {
            static const bool check = getenv("G9_R5_CHECK") && atoi(getenv("G9_R5_CHECK")) == 1;
            static const int logged = fprintf(stderr, "qwen4: G9_R5_ROUTER=1 active (first layer %d, nt=%d, bit check=%d)\n",
                                              il, nt, (int) check);
            (void) logged;
            const float * W = Vv(L(il, "ffn_gate_inp.weight"));
            auto * router = r19_ic() ? k_q4_router_r5<true> : k_q4_router_r5<false>;
            router<<<64 + nt, 256, 0, st_>>>(W, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, nt);
            if (check) q4_r5_check(W, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, msh_.as<int>(), il, nt, st_);
        }
        else if (rb && !o_.reader && q4_cols() && nt > 1 && nt <= 8) {
            static const bool arm212=getenv("G9_ROUTE212")!=nullptr;
            if(arm212 && live40)route212::prep(this,st_);
            const bool want212=arm212 && live40 && nt>=2 && nt<=8 &&
                (route212::s.mask&(1u<<nt))!=0;
            if(want212){
                route212::must(live40==nt && (c.n_layer==40 || c.n_layer==48) && il>=0 && il<c.n_layer && c.qwen4 &&
                    !o_.reader && !split_ && !comm_ && !rs_ && !o_.share &&
                    !g_q4_slots && o_.replicas==1 && mtp_on_ &&
                    nrb==65 && NE==256 && K==8 && E==2048 && F==512 && !e8 && !q6x &&
                    !packed_router && q4_router_slot_.empty() && q4_packed_routers_.p &&
                    q4_packed_routers_.n>=size_t(c.n_layer)*1048576 && ws && router_weights && x && mnb_>=nt &&
                    ((uintptr_t(q4_packed_routers_.p)|uintptr_t(ws)|uintptr_t(x)|uintptr_t(router_weights))&15u)==0);
                const bool proof=route212::s.proof;
                if(proof){
                    start33(st_);
                    G9_CK(hipMemsetAsync(bk33->out,255,route212::WORDS*4,st_));
                }
                auto *frame=proof?bk33->out:nullptr;
                const auto *pair212=reinterpret_cast<const uint4*>(q4_packed_routers_.p)+size_t(il)*65536;
                auto go212=[&](auto fn){
                    fn(pair212,x,ws,proof?frame+route212::L:mlog_.as<float>(),
                       proof?reinterpret_cast<int*>(frame+route212::I):ids,
                       proof?frame+route212::B:wts,proof?frame+route212::S:sg,
                       c.expert_weights_scale,st_);
                };
                switch(nt){
                    case 2:go212(route212::run<2>);break;
                    case 3:go212(route212::run<3>);break;
                    case 4:go212(route212::run<4>);break;
                    case 5:go212(route212::run<5>);break;
                    case 6:go212(route212::run<6>);break;
                    case 8:go212(route212::run<8>);break;
                    default:throw std::runtime_error("212 invalid width");
                }
                if(proof){
                    k_q4_router_b<false><<<65+nt,256,0,st_>>>(router_weights,x,NE,mlog_.as<float>(),K,
                                        c.expert_weights_scale,ws,ids,wts,sg,65,nt);
                    G9_CK(hipGetLastError());
                    route212::compare<<<9,256,0,st_>>>(frame,mlog_.as<float>(),ids,wts,sg,nt,bk33->bad+2);
                    G9_CK(hipGetLastError());
                }
            }else{
            auto route = packed_router ? k_q4_router_b<true> : k_q4_router_b<false>;
            route<<<nrb + nt, 256, 0, st_>>>(router_weights, x, NE, mlog_.as<float>(), K,
                                              c.expert_weights_scale, ws, ids, wts, sg, nrb, nt);
            }
        } else {
            auto route = packed_router ? k_q4_router<true> : k_q4_router<false>;
            route<<<dim3(nrb, nt), 256, 0, st_>>>(router_weights, x, NE, mlog_.as<float>(), K,
                                                   c.expert_weights_scale, ws, ids, wts, sg, o_.reader ? 64 : 0);
        }
    }
    else {
        auto route = packed_router ? k_router_f32<true> : k_router_f32<false>;
        route<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(router_weights, x, E, NE, mlog_.as<float>());
        k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    }
    {   // G9_MOE_STAT=1 (measurement only, syncs): distinct routed experts a layer step for nt columns, printed at exit
        static const bool stat = getenv("G9_MOE_STAT") != nullptr;
        if (stat) {
            static long long ns[65] = {}, nu[65] = {};
            static bool reg = false;
            if (!reg) { reg = true; atexit([] { for (int n = 1; n <= 64; ++n) if (ns[n]) fprintf(stderr, "moe stat: nt %d: %lld layer steps, %.2f distinct experts a layer step (of %d slots)\n", n, ns[n], (double) nu[n] / ns[n], 8 * n); }); }
            std::vector<int> h((size_t) nt * K);
            G9_CK(hipMemcpyAsync(h.data(), ids, h.size() * sizeof(int), hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            std::sort(h.begin(), h.end());
            if (nt <= 64) { ns[nt] += 1; nu[nt] += std::unique(h.begin(), h.end()) - h.begin(); }
        }
    }
    const int nz = nt * K;
    block_q8_1 * hq = (block_q8_1 *) mhq_.p, * shq = (block_q8_1 *) q8b_.p;
    const block_q8_1 * y8 = (const block_q8_1 *) q8_.p;
    float * out = t_.as<float>();
    if(tail33 && il==c.n_layer && !e8){   // the last pair only, as below, with 4- or 5-bit experts
        if(tail33!=nt || nt<2 || nt>8 || w2_verify || o_.reader || split_ || comm_ || rs_ || g_q4_slots || ++seen33!=1)throw std::runtime_error("33 MTP guard, small experts");
        const int z=nt-1;ids+=z*K;wts+=z*K;sg+=z;y8+=z*64;out+=z*E;++by33[nt];nt=1;
    }
    // The layout belongs to the weights (also for readers sharing them).
    // Cover every fused width before any v4-only grouped, paired or test path.
    if (Wg.L.r11 || Wu.L.r11 || Wd.L.r11) {
        if (!Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11 || e8 || ts != GGML_TYPE_Q8_0)
            throw std::runtime_error("qwen4: incompatible R11 expert layouts");
        if (q6x) {
            q6x_moe(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_);
            return true;
        }
        if (q4x) {
            q4x_moe(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_);
            return true;
        }
        if (nt==1 && il==c.n_layer && !live40 && tg==GGML_TYPE_Q4_K && (td==GGML_TYPE_Q5_K||td==GGML_TYPE_Q6_K) && expert_join_on(1,false,td==GGML_TYPE_Q5_K) &&
            q4_w2_pair_layout(tight(Wg.L),false) && q4_w2_pair_layout(tight(Wu.L),false) && q4_w2_pair_layout(Sg.L,true) && q4_w2_pair_layout(Su.L,true) && Sd.L.rg_bytes==34816 &&
            (td==GGML_TYPE_Q5_K ? Wd.L.W==44&&Wd.L.rg_bytes==22528&&tight(Wd.L).mat_bytes==720896 : q4_w2_q6_down_layout(tight(Wd.L),Sd.L))){
            static const int said=fprintf(stderr,"EXPERT JOIN width 1\n");(void)said;
            expert_join(1,false,td==GGML_TYPE_Q5_K,Wg.d,Wu.d,Sg.mat(0),Su.mat(0),ids,y8,hq,shq,Wd.d,Wd.L.mat_bytes,Wd.L.rg_bytes,wts,sg,Sd.mat(0),Sd.L.rg_bytes,out,st_,Wg.L.mat_bytes);
            return true;
        }
        static const bool r25 = q4_opt("G9_R25_ASM");
        if (r25 && nt == 1 && td == GGML_TYPE_Q6_K && (tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) && r19_ic()) {
            // One column: q4_r11_moe<false, true>'s gate/up, then the same down kernel.
            auto * gu = tg == GGML_TYPE_Q4_K ? k_q4_r11_gu<GGML_TYPE_Q4_K, false, true> : k_q4_r11_gu<GGML_TYPE_Q5_K, false, true>;
            gu<<<dim3(512 / 64, 9), 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
            q4_r25_down(nt, Wd, Sd, ids, wts, sg, hq, shq, out, st_);
            return true;
        }
        static const bool pair_gu = q4_opt("G9_Q4_W2_PAIR");
        static const bool pair5 = q4_opt("G9_Q4_W2_Q5_GU");
        // two rows outside the fast steps (a prompt piece of two tokens, as between two pictures): the pair kernels there
        // step from one expert to the next by a fixed size, so with spread experts the general kernel below reads them
        const bool fixed_ok = pair33 || live40 || !expert_slot(Wg.d);
        const bool paired5 = fixed_ok && pair5 && w2_verify && nt == 2 && il < c.n_layer && r25 && td == GGML_TYPE_Q6_K &&
                             q5_w2_pair_layout(tight(Wg.L)) && q5_w2_pair_layout(tight(Wu.L)) &&
                             q4_w2_pair_layout(Sg.L, true) && q4_w2_pair_layout(Su.L, true);
        const bool paired = paired5 || (fixed_ok && pair_gu && w2_verify && il < c.n_layer &&
                            q4_w2_pair_layout(tight(Wg.L), false) && q4_w2_pair_layout(tight(Wu.L), false) &&
                            q4_w2_pair_layout(Sg.L, true) && q4_w2_pair_layout(Su.L, true));

        const bool test56=live40 && ((nt==3&&tg==GGML_TYPE_Q5_K)||nt==4||nt==5||nt==6||nt==8);
        const bool test40=test56 || (live40 && tg==GGML_TYPE_Q4_K);
        const bool gate5=tg==GGML_TYPE_Q5_K,down5=td==GGML_TYPE_Q5_K;
        static const bool audit_ex=getenv("G9_LAB_COMPARE40")||getenv("G9_LAB_COMPARE33");
        if(live40 && live40==nt && il>=0 && il<c.n_layer && r25 && !audit_ex && (test40||(paired5&&pair33)) && (down5||td==GGML_TYPE_Q6_K) &&
           expert_join_on(nt,gate5,down5) && (expert_x7_wide(nt) || !q5_waves::active(nt)) && E==2048 && K==8 && F==512 &&
           (gate5 ? q5_w2_pair_layout(tight(Wg.L))&&q5_w2_pair_layout(tight(Wu.L)) : tg==GGML_TYPE_Q4_K&&q4_w2_pair_layout(tight(Wg.L),false)&&q4_w2_pair_layout(tight(Wu.L),false)) &&
           q4_w2_pair_layout(Sg.L,true) && q4_w2_pair_layout(Su.L,true) && Sd.L.rg_bytes==34816 &&
           (down5 ? Wd.L.W==44&&Wd.L.rg_bytes==22528&&tight(Wd.L).mat_bytes==720896 : q4_w2_q6_down_layout(tight(Wd.L),Sd.L))){
            if(!gate5){if(++n40>(c.n_layer==40?24:c.n_layer))throw std::runtime_error("joined experts count");++totals40[nt];}
            if(test56)++hist56[nt][gate5];
            if(paired5){++n25;++total25;}
            static thread_local unsigned said=0;if(!(said&(1u<<nt))){said|=1u<<nt;fprintf(stderr,"EXPERT JOIN width %d\n",nt);}
            expert_join(nt,gate5,down5,Wg.d,Wu.d,Sg.mat(0),Su.mat(0),ids,y8,hq,shq,Wd.d,Wd.L.mat_bytes,Wd.L.rg_bytes,wts,sg,Sd.mat(0),Sd.L.rg_bytes,out,st_,Wg.L.mat_bytes);
            return true;
        }
        if(test56){
            const bool q4=tg==GGML_TYPE_Q4_K;
            if(nt!=live40 || paired || paired5 || E!=2048 || K!=8 || F!=512 || il>=c.n_layer ||
               !q4_w2_pair_layout(Sg.L,true) || !q4_w2_pair_layout(Su.L,true) ||
               (q4 ? (!q4_w2_pair_layout(tight(Wg.L),false)||!q4_w2_pair_layout(tight(Wu.L),false)) :
               (tg!=GGML_TYPE_Q5_K || !q5_w2_pair_layout(tight(Wg.L)) || !q5_w2_pair_layout(tight(Wu.L)))))
                throw std::runtime_error("56 guard");
            if(q4){
                if(++n40>(c.n_layer==40?24:c.n_layer))throw std::runtime_error("56 gate");
                ++totals40[nt];
            }
            static const bool ck56=getenv("G9_LAB_COMPARE40")!=nullptr;
            if(ck56){
                start33(st_);
                auto *ref=q4?k_q4_r11_gu<GGML_TYPE_Q4_K,true,false>:k_q4_r11_gu<GGML_TYPE_Q5_K,true,false>;
                ref<<<dim3(nt,9,8),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,bk33->gate,bk33->share);
                G9_CK(hipGetLastError());
            }
            if(nt&1){
                auto *g57=q4?p4gate57<GGML_TYPE_Q4_K,true,false>:p5gate57<GGML_TYPE_Q5_K,true,false>;
                g57<<<dim3(nt==3?26:43,8),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,hq,shq);
            }else{
            auto *g56=q4?p4gate56<GGML_TYPE_Q4_K,true,false>:p5gate56<GGML_TYPE_Q5_K,true,false>;
            g56<<<dim3(nt,17,4),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,hq,shq);
            }
            G9_CK(hipGetLastError());
            ++hist56[nt][!q4];
            if(ck56){
                compare40<<<(nt*128*9+255)/256,256,0,st_>>>(bk33,hq,shq,nt);
                G9_CK(hipGetLastError());
                count56+=nt*144*36;
            }
        }else if(test40){
            if(live40!=nt || nt<2 || nt>8 || nt==7 || il>=c.n_layer || paired5 || paired!=(nt==2) ||
               !q4_w2_pair_layout(tight(Wg.L),false) || !q4_w2_pair_layout(tight(Wu.L),false) ||
               !q4_w2_pair_layout(Sg.L,true) || !q4_w2_pair_layout(Su.L,true) || ++n40>(c.n_layer==40?24:c.n_layer))
                throw std::runtime_error("40 gate layout");
            ++totals40[nt];
            static const bool check40=getenv("G9_LAB_COMPARE40")!=nullptr;
            if(check40)start33(st_);
            if(paired){
                if(check40)q4_w2_pair_gu(Wg,Wu,Sg,Su,ids,y8,bk33->gate,bk33->share,st_);
                G9_CK(hipGetLastError());
                pair40<false><<<dim3(8,17),512,0,st_>>>(Wg.d,Wu.d,Sg.mat(0),Su.mat(0),ids,y8,hq,shq,Wg.L.mat_bytes);
            }else{
                if(check40){
                    k_q4_r11_gu<GGML_TYPE_Q4_K,true,false><<<dim3(nt,9,8),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,bk33->gate,bk33->share);
                    G9_CK(hipGetLastError());
                }
                gate40<GGML_TYPE_Q4_K,true,false><<<dim3(nt,9,8),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,hq,shq);
            }
            G9_CK(hipGetLastError());
            if(check40){
                compare40<<<(nt*128*9+255)/256,256,0,st_>>>(bk33,hq,shq,nt);
                G9_CK(hipGetLastError());
            }
        }else if (paired5) {
            if(pair33){
                ++n25;++total25;
                static const bool check=getenv("G9_LAB_COMPARE33")!=nullptr;
                if(check){
                    start33(st_);
                    k_q5_w2_pair_gu<<<dim3(8,17),512,0,st_>>>(Wg.d,Wu.d,Sg.mat(0),Su.mat(0),ids,y8,bk33->gate,bk33->share);
                    G9_CK(hipGetLastError());
                }
                k_pair25<true><<<dim3(8,17),512,0,st_>>>(Wg.d,Wu.d,Sg.mat(0),Su.mat(0),ids,y8,hq,shq,Wg.L.mat_bytes);
                G9_CK(hipGetLastError());
                if(check)cmp33<<<9,256,0,st_>>>(bk33,hq,shq,nullptr,0);
            }else{if(expert_slot(Wg.d))throw std::runtime_error("spread experts: fixed-step kernel");k_q5_w2_pair_gu<<<dim3(8, 17), 512, 0, st_>>>(Wg.d, Wu.d, Sg.mat(0), Su.mat(0), ids, y8, hq, shq);}
            G9_CK(hipGetLastError());
            static const int receipt = fprintf(stderr,
                "qwen4: G9_Q4_W2_Q5_GU=1 dispatched packed Q5_K gate/up (nt=2, first layer=%d)\n", il);
            (void) receipt;
        } else if (paired) {
            if(expert_slot(Wg.d))throw std::runtime_error("spread experts: fixed-step kernel");
            q4_w2_pair_gu(Wg, Wu, Sg, Su, ids, y8, hq, shq, st_);
            static const int receipt = fprintf(stderr,
                "qwen4: G9_Q4_W2_PAIR=1 dispatched packed gate/up (nt=2, first layer=%d)\n", il);
            (void) receipt;
        }
        static const bool try_late = q4_opt("G9_PRIVATE_R25_LATE");
        const bool late_r25 = try_late && (nt==7 || nt==8) && il<c.n_layer && mtp_on_ &&
            (tg==GGML_TYPE_Q4_K || tg==GGML_TYPE_Q5_K) && q4_w2_q6_down_layout(tight(Wd.L), Sd.L);
        if (r25 && nt >= 2 && (nt<=6 || late_r25) && td == GGML_TYPE_Q6_K) {
            if (late_r25) {
                static thread_local unsigned emitted=0;
                if (!(emitted & (1u << nt))) {
                    fprintf(stderr,"PRIVATE late R25 nt %d layer %d\n",nt,il);
                    emitted |= 1u << nt;
                }
            }
            // Same cached GU dispatch and occupancy caps as q4_r11_moe<true, false>.
            auto * gu = tg == GGML_TYPE_Q4_K ? k_q4_r11_gu<GGML_TYPE_Q4_K, true, false> :
                        tg == GGML_TYPE_Q5_K ? k_q4_r11_gu<GGML_TYPE_Q5_K, true, false> :
                                               k_q4_r11_gu<GGML_TYPE_Q6_K, true, false>;
            size_t lds = 0;
            if (tg == GGML_TYPE_Q5_K) {
                if (nt <= 3) lds = r19_lds(4, 512, 6656);
            }
            if (tg == GGML_TYPE_Q6_K && nt != 5) lds = r19_lds(24, 512, 6912);
            if (!paired && !test40)
                gu<<<dim3(nt, 9, 512 / 64), 512, lds, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y8,
                                                            Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
            static const bool pair_down = q4_opt("G9_Q4_W2_Q6_DOWN");
            if (pair_down && w2_verify && nt == 2 && il < c.n_layer && q4_w2_q6_down_layout(tight(Wd.L), Sd.L)) {
                q4_w2_q6_down(Wd, Sd, ids, wts, sg, hq, shq, out, st_);
                static const int receipt = fprintf(stderr,
                    "qwen4: G9_Q4_W2_Q6_DOWN=1 dispatched paired R25 down (nt=2, first layer=%d)\n", il);
                (void) receipt;
            } else q4_r25_down(nt, Wd, Sd, ids, wts, sg, hq, shq, out, st_);
            return true;
        }
        // G9_R19_IC: only the one-column gate/up gains from rolled loops (the cached kernels lose 7-10 %)
        auto * run = nt > 1 ? q4_r11_moe<true, false> : r19_ic() ? q4_r11_moe<false, true> : q4_r11_moe<false, false>;
        if(live40 && il>=0 && il<16 && q5_waves::active(nt)){
            const auto &a=Wd.L,&b=Sd.L;
            if(live40!=nt || !test40 || test56!=(nt>=4) || paired!=(nt==2) || paired5 || !mtp_on_ || c.n_layer!=40 ||
               NE!=256 || K!=8 || F!=512 || E!=2048 || tg!=GGML_TYPE_Q4_K ||
               td!=GGML_TYPE_Q5_K || ts!=GGML_TYPE_Q8_0 ||
               !a.r11 || a.row || a.cut!=1 || a.K!=512 || a.N!=2048 ||
               a.n_mat!=256 || a.n_rg!=32 || a.rem || a.nsb_full!=2 || a.W!=44 ||
               a.rg_bytes!=22528 || tight(a).mat_bytes!=720896 ||
               b.type!=GGML_TYPE_Q8_0 || b.r11 || b.row || b.cut!=1 ||
               b.K!=512 || b.N!=2048 || b.n_mat!=1 || b.n_rg!=32 || b.rem ||
               b.nsb_full!=8 || b.W!=17 || b.rg_bytes!=34816 || b.mat_bytes!=1114112 ||
               ((uintptr_t(Wd.d)|uintptr_t(Sd.mat(0)))&15u))
                throw std::runtime_error("Q5 waves layout");
            q5_waves::launch(nt,il,st_,Wd.d,a.mat_bytes,a.rg_bytes,ids,wts,sg,hq,
                            Sd.mat(0),b.rg_bytes,shq,out);
        }else if(td==GGML_TYPE_Q4_K){   // 4-bit gates and a 4-bit down: the ordinary gate unless a fast one ran, then the packed down
            const bool many=nt>1;
            if(!paired && !test40){
                auto *gu=many?k_q4_r11_gu<GGML_TYPE_Q4_K,true,false>:r19_ic()?k_q4_r11_gu<GGML_TYPE_Q4_K,false,true>:k_q4_r11_gu<GGML_TYPE_Q4_K,false,false>;
                gu<<<many?dim3(nt,9,8):dim3(8,9),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,hq,shq);
                G9_CK(hipGetLastError());
            }
            auto *dn=many?k_q4_r11_down<GGML_TYPE_Q4_K,true,false,false>:k_q4_r11_down<GGML_TYPE_Q4_K,false,false,false>;
            dn<<<many?dim3(nt,32):dim3(32,1),576,0,st_>>>(Wd.d,Wd.L.mat_bytes,Wd.L.rg_bytes,ids,wts,sg,hq,Sd.mat(0),Sd.L.rg_bytes,shq,out);
            G9_CK(hipGetLastError());
        }else{
            run(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_, paired || test40);
        }
        return true;
    }
    const size_t gu_sm = r19_lds(e8 && nt == 1 ? 16 : 0, 512, 7168);

    if(tail33){
        if(il!=c.n_layer || tail33!=nt || nt<2 || nt>8 || !e8 || ts!=GGML_TYPE_Q8_0 || E!=2048 || F!=512 || K!=8 ||
           w2_verify || q8_src_!=x || o_.reader || split_ || comm_ || rs_ || g_q4_slots || ++seen33!=1)
            throw std::runtime_error("33 MTP guard");
        ++by33[nt];
        static const bool check=getenv("G9_LAB_COMPARE33")!=nullptr;
        auto *gu=k_q4_gu<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>;
        auto *dn=k_q4_down<GGML_TYPE_Q8_0,GGML_TYPE_Q8_0>;
        if(check){
            start33(st_);
            gu<<<dim3(8,nz+nt),512,gu_sm,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,nz,K,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,F,bk33->gate,bk33->share);
            dn<<<dim3(32,nt),576,0,st_>>>(Wd.d,Wd.L.mat_bytes,Wd.L.rg_bytes,ids,wts,sg,K,F,bk33->gate,Sd.mat(0),Sd.L.rg_bytes,bk33->share,bk33->out);
            G9_CK(hipGetLastError());
        }
        const int z=nt-1,u=z*K;
        auto *g=hq+u*16,*s=shq+z*16;
        float *o=out+z*E;
        if(draft8::on())draft8::gu<<<dim3(8,9),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids+u,y8+z*64,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,g,s);
        else gu<<<dim3(8,9),512,r19_lds(16,512,7168),st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids+u,K,K,y8+z*64,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,F,g,s);
        dn<<<dim3(32,1),576,0,st_>>>(Wd.d,Wd.L.mat_bytes,Wd.L.rg_bytes,ids+u,wts+u,sg+z,K,F,g,Sd.mat(0),Sd.L.rg_bytes,s,o);
        G9_CK(hipGetLastError());
        if(check){cmp33<<<8,256,0,st_>>>(bk33,g,s,o,z);G9_CK(hipGetLastError());}
        return true;
    }


#define Q4_GU(TG_, TS_) k_q4_gu<TG_, TS_><<<dim3(F / 64, nz + nt), 512, gu_sm, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K,         y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq)
#define Q4_DN(TD_, TS_) k_q4_down<TD_, TS_><<<dim3(E / 64, nt), 64 * (K + 1), 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg,         K, F, hq, Sd.mat(0), Sd.L.rg_bytes, shq, out)
    const bool s8 = ts == GGML_TYPE_Q8_0;
    // q4-slotsmax: decode_batch B > 1 reads each expert's gate / up rows once for all its tokens (k_q4_gu_g, qwen4_slots.inc);
    // G9_GU_G = shared-expert tokens a block (default 2), 0: k_q4_gu
    static const int gug = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : 2;
    static const int gmin = getenv("G9_GU_GMIN") ? atoi(getenv("G9_GU_GMIN")) : 8;   // from B = gmin (B = 2 / 4 lose 4 / 1 %)
    // G9_R3_MOE: 1 both, 2 paired GU only, 3 tiled down only. Keep explicit
    // grouped GU choices. The Q8_0 draft layer is excluded.
    static const int r3 = getenv("G9_R3_MOE") ? atoi(getenv("G9_R3_MOE")) : 0;
    const bool small = r3 >= 1 && r3 <= 3 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 &&
                       (!split_ || fast_split()) && !comm_ && !o_.reader && !g_q4_slots && q4_cols();
    const bool pair_gu = small && r3 != 3 && (tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) &&
                         !(gug > 0 && nt >= std::max(2, gmin));
    const bool tile_dn = small && r3 != 2;
    if (pair_gu || tile_dn) {
        static const int logged = fprintf(stderr, "qwen4: G9_R3_MOE=%d active (first layer %d, nt=%d, paired GU=%d, tiled down=%d)\n",
                                          r3, il, nt, (int) pair_gu, (int) tile_dn);
        (void) logged;
    }
    static const bool r9 = getenv("G9_R9_VER") && atoi(getenv("G9_R9_VER")) == 1;
    if (r9 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 && (!split_ || fast_split()) && !comm_ && !rs_ &&
            !o_.reader && !g_q4_slots && q4_cols() && !pair_gu && !(gug > 0 && nt >= std::max(2, gmin)))
        q4_r9_gu(nt, Wg, Wu, ids, y8, Sg, Su, hq, shq, st_);
    else if (gug > 0 && q4_cols() && nt >= std::max(2, gmin) && nt <= 8 && !e8)
        q4_gu_g(tg, s8, Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq, nt, std::min(gug, 8), st_);
    else if (pair_gu) {
        const dim3 grid(F / 64, nz + (nt + 1) / 2);
#define Q4_PAIR(T_) k_q4_gu_pair<T_><<<grid, 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, y8, \
                                                           Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq)
        if (tg == GGML_TYPE_Q4_K) Q4_PAIR(GGML_TYPE_Q4_K);
        else Q4_PAIR(GGML_TYPE_Q5_K);
#undef Q4_PAIR
    }
    else if (e8 && nt == 1 && E == 2048 && F == 512 && K == 8 && ts == GGML_TYPE_Q8_0 && draft8::on())
        draft8::gu<<<dim3(8,9),512,0,st_>>>(Wg.d,Wu.d,Wg.L.mat_bytes,Wg.L.rg_bytes,ids,y8,Sg.mat(0),Su.mat(0),Sg.L.rg_bytes,hq,shq);
    else if (e8) Q4_GU(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q4_K) { if (s8) Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    if (tile_dn) {
        const dim3 grid(nt, E / 64);
#define Q4_TILE(T_) k_q4_down_tile<T_><<<grid, 576, 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq, \
                                                             Sd.mat(0), Sd.L.rg_bytes, shq, out)
        if (td == GGML_TYPE_Q5_K) Q4_TILE(GGML_TYPE_Q5_K);
        else Q4_TILE(GGML_TYPE_Q6_K);
#undef Q4_TILE
    }
    else if (e8) Q4_DN(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (td == GGML_TYPE_Q5_K) { if (s8) Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q5_K); }
#undef Q4_GU
#undef Q4_DN
    return true;
}

// GDN decode: qkv and z are row views of one matrix (attn_qkv_gate): one launch over all its rows into qkv_ (z right after
// the conv_dim qkv rows) instead of two. Each row's arithmetic is the same kernel's, so forward_n (two views, NT columns)
// is unchanged against decode. G9_QKVZ=0: two launches. Returns z (null: not applicable, the caller runs the views).
// q4_qkvz_mat: the checks and the one-time tune entry; the merged matrix, or null (not applicable: run the two views).
// Also the verify's (forward_n) entry point (layer_gdn_n: one mv over nt columns, qkv and z at stride C + inner).
const DevMat * Qwen35::q4_qkvz_mat(int il) {
    static const bool on = !getenv("G9_QKVZ") || atoi(getenv("G9_QKVZ")) != 0;
    const QwenConfig & c = c_;
    if (!on || !c.qwen4 || !fuse_) return nullptr;   // the unfused GDN path reads z_
    const DevMat * Wm = (split_ && il < split_ ? wf_ : w_).find_mat(L(il, "attn_qkv_gate.weight"));   // layer split: the far card's layers in wf_
    const int64_t C = c.conv_dim();
    if (!Wm || !Wm->quant() || Wm->L.row || Wm->L.n_mat != 1 || Wm->L.K != c.n_embd || Wm->L.N != C + c.ssm_inner || C % 64 ||
        qkv_.n < (size_t) Wm->L.N * 4 || mv_splits(*Wm) != 1) return nullptr;
    // the same waves a block as each view gets (mv.hip waves_for), so every row sums in the same order as forward_n's
    // two-view matvecs (check-n): the merged shape gets the views' S in the tune table, once
    static int s_ok = -1;
    if (s_ok < 0) {
        const DevMat & Wq = M(L(il, "attn_qkv.weight")), & Wz = M(L(il, "attn_gate.weight"));
        auto rule = [](const V4Layout & V) {
            static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
            int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, (target + V.rgf() - 1) / V.rgf()));
            const int tv = tune_get(TUNE_MV_S, V.type, V.Nf(), V.K);
            if (tv > 0) S = std::min(tv, 8);
            return (int) std::min<int64_t>(S, std::max<int64_t>(1, V.nsb()));
        };
        const int sq = rule(Wq.L), sz = rule(Wz.L);
        s_ok = sq == sz && mv_splits(Wq) == 1 && mv_splits(Wz) == 1 && tune_get(TUNE_MV_S, Wm->L.type, Wm->L.Nf(), Wm->L.K) <= 0 &&
               tune_set("mv_s", std::string(ggml_type_name(Wm->L.type)) + "/" + std::to_string(Wm->L.Nf()) + "x" + std::to_string(Wm->L.K), sq) ? 1 : 0;
        if (rule(Wm->L) != sq) s_ok = 0;
    }
    return s_ok ? Wm : nullptr;
}

float * Qwen35::q4_qkvz(int il) {
    const DevMat * Wm = q4_qkvz_mat(il);
    if (!Wm) return nullptr;
    const QwenConfig & c = c_;
    const int64_t C = c.conv_dim();
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, c.n_embd, 1, st_); q8_src_ = x; }
    mvq(*Wm, qkv_.as<float>());
    return qkv_.as<float>() + C;
}
