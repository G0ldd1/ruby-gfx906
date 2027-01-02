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


#ifndef Q4G
#define Q4G __attribute__((address_space(1)))
typedef uint32_t q4u4 __attribute__((ext_vector_type(4)));
#endif
template <ggml_type T>
static __device__ __forceinline__ uint32_t q4_r11_code(const uint32_t * p, int k) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        return (p[k & 3] >> (4 * (k >> 2))) & 0x0f0f0f0fu;
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        if (k < 5) return p[k] & 0x1f1f1f1fu;
        const uint32_t lo = (p[k - 5] >> 5) & 0x07070707u;
        if (k < 7) return lo | ((p[k - 2] >> 2) & 0x18181818u);
        return lo | ((p[3] >> 4) & 0x08080808u) | ((p[4] >> 3) & 0x10101010u);
    } else {
        static_assert(T == GGML_TYPE_Q6_K, "R11 K-quant type");
        p += 3 * (k >> 2);
        if ((k & 3) < 3) return p[k & 3] & 0x3f3f3f3fu;
        return ((p[0] >> 6) & 0x03030303u) | ((p[1] >> 4) & 0x0c0c0c0cu) | ((p[2] >> 2) & 0x30303030u);
    }
}
static __device__ __forceinline__ int exact25(int a,int s) {
    int p;
    asm("v_mul_i32_i24 %0, %1, %2" : "=v"(p) : "v"(a), "v"(s));
    return p;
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
static __device__ __forceinline__ float r25_q6(const uint8_t * p, const block_q8_1 * y,
        unsigned lane, unsigned lds, const uint32_t * flag, uint32_t need) {
    float a;
    asm volatile(
        "v_lshlrev_b32_e32 v36, 4, %[lane]\n"
        "v_lshrrev_b32_e32 v33, 1, %[lane]\n"
        "v_lshl_add_u32 v34, v33, 2, v36\n"
        "v_mul_lo_u32 v33, v33, 36\n"
        "global_load_dwordx4 v[0:3], v36, %[p]\n"
        "v_add_u32_e32 v37, 12288, v36\n"
        "global_load_dwordx4 v[4:7], v37, %[p]\n"
        "global_load_dwordx4 v[8:11], v36, %[p] offset:1024\n"
        "global_load_dwordx4 v[12:15], v36, %[p] offset:2048\n"
        "global_load_dwordx4 v[16:19], v36, %[p] offset:3072\n"
        "v_mov_b32_e32 v35, 0\n"
        "9:\n"
        "global_load_dword v24, v35, %[flag] glc\n"
        "s_waitcnt vmcnt(0)\n"
        "v_readfirstlane_b32 s38, v24\n"
        "s_sub_u32 s38, s38, %[need]\n"
        "s_cmp_lt_i32 s38, 0\n"
        "s_cbranch_scc1 9b\n"
        "buffer_wbinvl1_vol\n"
        "v_cmp_gt_u32_e32 vcc, 32, %[lane]\n"
        "s_and_saveexec_b64 s[40:41], vcc\n"
        "global_load_dwordx4 v[20:23], v34, %[y] offset:4\n"
        "global_load_dword v25, v33, %[y]\n"
        "s_or_b64 exec, exec, s[40:41]\n"
        "s_waitcnt vmcnt(0)\n"
        "s_mov_b32 s38, 0x0c0c0c0c\n"
        "s_mov_b32 s39, 0x30303030\n"
        "s_mov_b32 s42, 0xe0e0e0e0\n"
        "v_mov_b32_e32 v35, 0\n"
        "v_add_u32_e32 v32, %[lds], v36\n"
        "v_lshl_add_u32 v33, %[lane], 2, %[lds]\n"
        "v_cmp_gt_u32_e32 vcc, 32, %[lane]\n"
        "s_and_saveexec_b64 s[40:41], vcc\n"
        "s_waitcnt vmcnt(5)\n"
        "v_dot4_i32_i8 v24, s42, v20, 0\n"
        "ds_write_b64 v32, v[20:21]\n"
        "v_dot4_i32_i8 v24, s42, v21, v24\n"
        "ds_write_b64 v32, v[22:23] offset:8\n"
        "v_dot4_i32_i8 v24, s42, v22, v24\n"
        "v_dot4_i32_i8 v24, s42, v23, v24\n"
        "ds_write2_b32 v33, v24, v25 offset0:128 offset1:160\n"
        "s_or_b64 exec, exec, s[40:41]\n"
        "s_waitcnt lgkmcnt(0)\n"
        "ds_read_b128 v[20:23], %[lds]\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:128 offset1:160\n"
        "ds_read_b128 v[26:29], %[lds] offset:16\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:129 offset1:161\n"
        "s_waitcnt vmcnt(4)\n"
        "v_lshrrev_b32_e32 v32, 6, v0\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v0\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v1\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_lshrrev_b32_e32 v34, 2, v2\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "s_waitcnt vmcnt(3)\n"
        "v_bfe_i32 v34, v4, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:32\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:130 offset1:162\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v3\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v8\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v8\n"
        "v_lshrrev_b32_e32 v34, 2, v9\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v9\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v4, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 4096, v36\n"
        "global_load_dwordx4 v[0:3], v37, %[p]\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:48\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:131 offset1:163\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v10\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v10\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v11\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v11\n"
        "v_lshrrev_b32_e32 v34, 2, v12\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v4, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 4096, v36\n"
        "global_load_dwordx4 v[8:11], v37, %[p] offset:1024\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:64\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:132 offset1:164\n"
        "v_lshrrev_b32_e32 v32, 6, v13\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v14\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_lshrrev_b32_e32 v34, 2, v15\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v4\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 4096, v36\n"
        "global_load_dwordx4 v[12:15], v37, %[p] offset:2048\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:80\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:133 offset1:165\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v16\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v17\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_lshrrev_b32_e32 v34, 2, v18\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v5, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:96\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:134 offset1:166\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v19\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v0\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v0\n"
        "v_lshrrev_b32_e32 v34, 2, v1\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v5, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 4096, v36\n"
        "global_load_dwordx4 v[16:19], v37, %[p] offset:3072\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:112\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:135 offset1:167\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v2\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v3\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_lshrrev_b32_e32 v34, 2, v8\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v8\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v5, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 8192, v36\n"
        "global_load_dwordx4 v[0:3], v37, %[p]\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:128\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:136 offset1:168\n"
        "v_lshrrev_b32_e32 v32, 6, v9\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v9\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v10\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v10\n"
        "v_lshrrev_b32_e32 v34, 2, v11\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v11\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v5\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 8192, v36\n"
        "global_load_dwordx4 v[8:11], v37, %[p] offset:1024\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:144\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:137 offset1:169\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v12\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v13\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_lshrrev_b32_e32 v34, 2, v14\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v6, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:160\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:138 offset1:170\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v15\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v16\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_lshrrev_b32_e32 v34, 2, v17\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v6, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 8192, v36\n"
        "global_load_dwordx4 v[12:15], v37, %[p] offset:2048\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:176\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:139 offset1:171\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v18\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v19\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_lshrrev_b32_e32 v34, 2, v0\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v0\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v6, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 8192, v36\n"
        "global_load_dwordx4 v[16:19], v37, %[p] offset:3072\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:192\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:140 offset1:172\n"
        "v_lshrrev_b32_e32 v32, 6, v1\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v2\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_lshrrev_b32_e32 v34, 2, v3\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v6\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 12288, v36\n"
        "global_load_dwordx4 v[0:3], v37, %[p] offset:1024\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:208\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:141 offset1:173\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v8\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v8\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v9\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v9\n"
        "v_lshrrev_b32_e32 v34, 2, v10\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v10\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v7, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:224\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:142 offset1:174\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v11\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v11\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v12\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_lshrrev_b32_e32 v34, 2, v13\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v7, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 24576, v36\n"
        "global_load_dwordx4 v[8:11], v37, %[p] offset:1024\n"
        "v_lshlrev_b32_e32 v37, 2, %[lane]\n"
        "v_add_u32_e32 v37, 26624, v37\n"
        "global_load_dword v39, v37, %[p]\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:240\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:143 offset1:175\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v14\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v15\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_lshrrev_b32_e32 v34, 2, v16\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v7, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 12288, v36\n"
        "global_load_dwordx4 v[12:15], v37, %[p] offset:2048\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:256\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:144 offset1:176\n"
        "v_lshrrev_b32_e32 v32, 6, v17\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v18\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_lshrrev_b32_e32 v34, 2, v19\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v7\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "s_waitcnt vmcnt(3)\n"
        "v_mov_b32_e32 v38, v0\n"
        "v_add_u32_e32 v37, 12288, v36\n"
        "global_load_dwordx4 v[16:19], v37, %[p] offset:3072\n"
        "v_add_u32_e32 v37, 16384, v36\n"
        "global_load_dwordx4 v[4:7], v37, %[p]\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:272\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:145 offset1:177\n"
        "v_fma_mix_f32 %[a], v35, v38, 0 op_sel_hi:[0,1,0]\n"
        "v_mov_b32_e32 v35, 0\n"
        "v_lshrrev_b32_e32 v32, 6, v1\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v2\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_lshrrev_b32_e32 v34, 2, v3\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "s_waitcnt vmcnt(4)\n"
        "v_bfe_i32 v34, v9, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 16384, v36\n"
        "global_load_dwordx4 v[0:3], v37, %[p] offset:1024\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:288\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:146 offset1:178\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v12\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v13\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_lshrrev_b32_e32 v34, 2, v14\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v9, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:304\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:147 offset1:179\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v15\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v16\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_lshrrev_b32_e32 v34, 2, v17\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v9, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 16384, v36\n"
        "global_load_dwordx4 v[12:15], v37, %[p] offset:2048\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:320\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:148 offset1:180\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v18\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v19\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_lshrrev_b32_e32 v34, 2, v4\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v4\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v9\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 16384, v36\n"
        "global_load_dwordx4 v[16:19], v37, %[p] offset:3072\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:336\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:149 offset1:181\n"
        "v_lshrrev_b32_e32 v32, 6, v5\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v5\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v6\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v6\n"
        "v_lshrrev_b32_e32 v34, 2, v7\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v7\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v10, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 20480, v36\n"
        "global_load_dwordx4 v[4:7], v37, %[p]\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:352\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:150 offset1:182\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v0\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v0\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v1\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_lshrrev_b32_e32 v34, 2, v2\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v10, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:368\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:151 offset1:183\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v3\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v12\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_lshrrev_b32_e32 v34, 2, v13\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v10, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 20480, v36\n"
        "global_load_dwordx4 v[0:3], v37, %[p] offset:1024\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:384\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:152 offset1:184\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v14\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v15\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_lshrrev_b32_e32 v34, 2, v16\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v10\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_add_u32_e32 v37, 20480, v36\n"
        "global_load_dwordx4 v[12:15], v37, %[p] offset:2048\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:400\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:153 offset1:185\n"
        "v_lshrrev_b32_e32 v32, 6, v17\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v18\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_lshrrev_b32_e32 v34, 2, v19\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v11, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 20480, v36\n"
        "global_load_dwordx4 v[16:19], v37, %[p] offset:3072\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:416\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:154 offset1:186\n"
        "s_waitcnt vmcnt(3)\n"
        "v_lshrrev_b32_e32 v32, 6, v4\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v4\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v5\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v5\n"
        "v_lshrrev_b32_e32 v34, 2, v6\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v6\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v11, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:432\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:155 offset1:187\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v7\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v7\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v0\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v0\n"
        "v_lshrrev_b32_e32 v34, 2, v1\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v1\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v11, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_add_u32_e32 v37, 24576, v36\n"
        "global_load_dwordx4 v[4:7], v37, %[p]\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:448\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:156 offset1:188\n"
        "s_waitcnt vmcnt(2)\n"
        "v_lshrrev_b32_e32 v32, 6, v2\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v2\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v3\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v3\n"
        "v_lshrrev_b32_e32 v34, 2, v12\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v12\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v11\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:464\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:157 offset1:189\n"
        "v_lshrrev_b32_e32 v32, 6, v13\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v13\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v14\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v14\n"
        "v_lshrrev_b32_e32 v34, 2, v15\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v15\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v39, 0, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[20:23], %[lds] offset:480\n"
        "ds_read2_b32 v[24:25], %[lds] offset0:158 offset1:190\n"
        "s_waitcnt vmcnt(1)\n"
        "v_lshrrev_b32_e32 v32, 6, v16\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v16\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v17\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v17\n"
        "v_lshrrev_b32_e32 v34, 2, v18\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v18\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_bfe_i32 v34, v39, 8, 8\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "ds_read_b128 v[26:29], %[lds] offset:496\n"
        "ds_read2_b32 v[30:31], %[lds] offset0:159 offset1:191\n"
        "s_waitcnt vmcnt(0)\n"
        "v_lshrrev_b32_e32 v32, 6, v19\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v19\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v4\n"
        "s_waitcnt lgkmcnt(2)\n"
        "v_dot4_i32_i8 v24, v33, v20, v24\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v4\n"
        "v_lshrrev_b32_e32 v34, 2, v5\n"
        "v_dot4_i32_i8 v24, v33, v21, v24\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v5\n"
        "v_dot4_i32_i8 v24, v33, v22, v24\n"
        "v_bfe_i32 v34, v39, 16, 8\n"
        "v_dot4_i32_i8 v24, v32, v23, v24\n"
        "v_mul_lo_u32 v24, v24, v34\n"
        "v_cvt_f32_i32_e32 v24, v24\n"
        "v_fma_mix_f32 v35, v25, v24, v35 op_sel_hi:[1,0,0]\n"
        "v_lshrrev_b32_e32 v32, 6, v6\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v6\n"
        "v_and_b32_e32 v32, 0x03030303, v32\n"
        "v_lshrrev_b32_e32 v34, 4, v7\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dot4_i32_i8 v30, v33, v26, v30\n"
        "v_and_or_b32 v32, v34, s38, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v7\n"
        "v_lshrrev_b32_e32 v34, 2, v8\n"
        "v_dot4_i32_i8 v30, v33, v27, v30\n"
        "v_and_or_b32 v32, v34, s39, v32\n"
        "v_and_b32_e32 v33, 0x3f3f3f3f, v8\n"
        "v_dot4_i32_i8 v30, v33, v28, v30\n"
        "v_ashrrev_i32_e32 v34, 24, v39\n"
        "v_dot4_i32_i8 v30, v32, v29, v30\n"
        "v_mul_lo_u32 v30, v30, v34\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_fma_mix_f32 v35, v31, v30, v35 op_sel_hi:[1,0,0]\n"
        "v_fma_mix_f32 %[a], v35, v38, %[a] op_sel:[0,1,0] op_sel_hi:[0,1,0]\n"
        : [a]"=&v"(a)
        : [lane]"v"(lane), [lds]"v"(lds), [p]"s"(p), [flag]"s"(flag), [need]"s"(need), [y]"s"(y)
        : "memory", "scc", "vcc", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39");
    return a;
}
static __device__ __forceinline__ float r25_shared_down(const uint8_t * p, const block_q8_1 * y, unsigned lane) {
    float a;
    asm volatile(
        "v_lshlrev_b32_e32 v36, 4, %[lane]\n"
        "v_lshlrev_b32_e32 v37, 2, %[lane]\n"
        "v_add_u32_e32 v37, 4096, v37\n"
        "v_mov_b32_e32 %[a], 0\n"
        "s_mov_b32 s54, 0\n"
        "s_mov_b32 s56, 0\n"
        "v_add_u32_e32 v38, s56, v36\n"
        "v_add_u32_e32 v39, s56, v37\n"
        "global_load_dwordx4 v[0:3], v38, %[p]\n"
        "global_load_dwordx4 v[4:7], v38, %[p] offset:1024\n"
        "global_load_dwordx4 v[8:11], v38, %[p] offset:2048\n"
        "global_load_dwordx4 v[12:15], v38, %[p] offset:3072\n"
        "global_load_dword v16, v39, %[p]\n"
        "1:\n"
        "s_add_u32 s55, s54, 64\n"
        "s_load_dwordx16 s[36:51], %[y], s54\n"
        "s_load_dwordx2 s[52:53], %[y], s55\n"
        "s_add_u32 s54, s54, 72\n"
        "s_add_u32 s56, s56, 4352\n"
        "v_add_u32_e32 v38, s56, v36\n"
        "v_add_u32_e32 v39, s56, v37\n"
        "global_load_dwordx4 v[17:20], v38, %[p]\n"
        "global_load_dwordx4 v[21:24], v38, %[p] offset:1024\n"
        "global_load_dwordx4 v[25:28], v38, %[p] offset:2048\n"
        "global_load_dwordx4 v[29:32], v38, %[p] offset:3072\n"
        "global_load_dword v33, v39, %[p]\n"
        "s_waitcnt vmcnt(9)\n"
        "v_cvt_f32_f16_e32 v34, v0\n"
        "v_alignbyte_b32 v0, v1, v0, 2\n"
        "v_alignbyte_b32 v1, v2, v1, 2\n"
        "v_alignbyte_b32 v2, v3, v2, 2\n"
        "s_waitcnt vmcnt(8)\n"
        "v_alignbyte_b32 v3, v4, v3, 2\n"
        "v_alignbyte_b32 v4, v5, v4, 2\n"
        "v_alignbyte_b32 v5, v6, v5, 2\n"
        "v_alignbyte_b32 v6, v7, v6, 2\n"
        "s_waitcnt vmcnt(7)\n"
        "v_alignbyte_b32 v7, v8, v7, 2\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_cvt_f32_f16_e32 v35, s36\n"
        "v_dot4_i32_i8 v0, v0, s37, 0\n"
        "v_dot4_i32_i8 v2, v2, s39, 0\n"
        "v_dot4_i32_i8 v4, v4, s41, 0\n"
        "v_dot4_i32_i8 v6, v6, s43, 0\n"
        "v_mul_f32_e32 v34, v34, v35\n"
        "v_dot4_i32_i8 v0, v1, s38, v0\n"
        "v_dot4_i32_i8 v2, v3, s40, v2\n"
        "v_dot4_i32_i8 v4, v5, s42, v4\n"
        "v_dot4_i32_i8 v6, v7, s44, v6\n"
        "v_cvt_f32_i32_e32 v0, v0\n"
        "v_cvt_f32_i32_e32 v2, v2\n"
        "v_cvt_f32_i32_e32 v4, v4\n"
        "v_cvt_f32_i32_e32 v6, v6\n"
        "v_fmac_f32_e32 %[a], v34, v0\n"
        "v_fmac_f32_e32 %[a], v34, v2\n"
        "v_fmac_f32_e32 %[a], v34, v4\n"
        "v_fmac_f32_e32 %[a], v34, v6\n"
        "v_lshrrev_b32_e32 v34, 16, v8\n"
        "v_cvt_f32_f16_e32 v34, v34\n"
        "v_cvt_f32_f16_e32 v35, s45\n"
        "v_dot4_i32_i8 v9, v9, s46, 0\n"
        "v_dot4_i32_i8 v11, v11, s48, 0\n"
        "s_waitcnt vmcnt(6)\n"
        "v_dot4_i32_i8 v13, v13, s50, 0\n"
        "v_dot4_i32_i8 v15, v15, s52, 0\n"
        "v_mul_f32_e32 v34, v34, v35\n"
        "v_dot4_i32_i8 v9, v10, s47, v9\n"
        "v_dot4_i32_i8 v11, v12, s49, v11\n"
        "v_dot4_i32_i8 v13, v14, s51, v13\n"
        "s_waitcnt vmcnt(5)\n"
        "v_dot4_i32_i8 v15, v16, s53, v15\n"
        "v_cvt_f32_i32_e32 v9, v9\n"
        "v_cvt_f32_i32_e32 v11, v11\n"
        "v_cvt_f32_i32_e32 v13, v13\n"
        "v_cvt_f32_i32_e32 v15, v15\n"
        "v_fmac_f32_e32 %[a], v34, v9\n"
        "v_fmac_f32_e32 %[a], v34, v11\n"
        "v_fmac_f32_e32 %[a], v34, v13\n"
        "v_fmac_f32_e32 %[a], v34, v15\n"
        "s_add_u32 s55, s54, 64\n"
        "s_load_dwordx16 s[36:51], %[y], s54\n"
        "s_load_dwordx2 s[52:53], %[y], s55\n"
        "s_add_u32 s54, s54, 72\n"
        "s_add_u32 s56, s56, 4352\n"
        "s_cmp_lt_u32 s56, 34816\n"
        "s_cbranch_scc0 2f\n"
        "v_add_u32_e32 v38, s56, v36\n"
        "v_add_u32_e32 v39, s56, v37\n"
        "global_load_dwordx4 v[0:3], v38, %[p]\n"
        "global_load_dwordx4 v[4:7], v38, %[p] offset:1024\n"
        "global_load_dwordx4 v[8:11], v38, %[p] offset:2048\n"
        "global_load_dwordx4 v[12:15], v38, %[p] offset:3072\n"
        "global_load_dword v16, v39, %[p]\n"
        "s_branch 3f\n"
        "2:\n"
        "s_waitcnt vmcnt(0)\n"
        "3:\n"
        "s_waitcnt vmcnt(9)\n"
        "v_cvt_f32_f16_e32 v34, v17\n"
        "v_alignbyte_b32 v17, v18, v17, 2\n"
        "v_alignbyte_b32 v18, v19, v18, 2\n"
        "v_alignbyte_b32 v19, v20, v19, 2\n"
        "s_waitcnt vmcnt(8)\n"
        "v_alignbyte_b32 v20, v21, v20, 2\n"
        "v_alignbyte_b32 v21, v22, v21, 2\n"
        "v_alignbyte_b32 v22, v23, v22, 2\n"
        "v_alignbyte_b32 v23, v24, v23, 2\n"
        "s_waitcnt vmcnt(7)\n"
        "v_alignbyte_b32 v24, v25, v24, 2\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_cvt_f32_f16_e32 v35, s36\n"
        "v_dot4_i32_i8 v17, v17, s37, 0\n"
        "v_dot4_i32_i8 v19, v19, s39, 0\n"
        "v_dot4_i32_i8 v21, v21, s41, 0\n"
        "v_dot4_i32_i8 v23, v23, s43, 0\n"
        "v_mul_f32_e32 v34, v34, v35\n"
        "v_dot4_i32_i8 v17, v18, s38, v17\n"
        "v_dot4_i32_i8 v19, v20, s40, v19\n"
        "v_dot4_i32_i8 v21, v22, s42, v21\n"
        "v_dot4_i32_i8 v23, v24, s44, v23\n"
        "v_cvt_f32_i32_e32 v17, v17\n"
        "v_cvt_f32_i32_e32 v19, v19\n"
        "v_cvt_f32_i32_e32 v21, v21\n"
        "v_cvt_f32_i32_e32 v23, v23\n"
        "v_fmac_f32_e32 %[a], v34, v17\n"
        "v_fmac_f32_e32 %[a], v34, v19\n"
        "v_fmac_f32_e32 %[a], v34, v21\n"
        "v_fmac_f32_e32 %[a], v34, v23\n"
        "v_lshrrev_b32_e32 v34, 16, v25\n"
        "v_cvt_f32_f16_e32 v34, v34\n"
        "v_cvt_f32_f16_e32 v35, s45\n"
        "v_dot4_i32_i8 v26, v26, s46, 0\n"
        "v_dot4_i32_i8 v28, v28, s48, 0\n"
        "s_waitcnt vmcnt(6)\n"
        "v_dot4_i32_i8 v30, v30, s50, 0\n"
        "v_dot4_i32_i8 v32, v32, s52, 0\n"
        "v_mul_f32_e32 v34, v34, v35\n"
        "v_dot4_i32_i8 v26, v27, s47, v26\n"
        "v_dot4_i32_i8 v28, v29, s49, v28\n"
        "v_dot4_i32_i8 v30, v31, s51, v30\n"
        "s_waitcnt vmcnt(5)\n"
        "v_dot4_i32_i8 v32, v33, s53, v32\n"
        "v_cvt_f32_i32_e32 v26, v26\n"
        "v_cvt_f32_i32_e32 v28, v28\n"
        "v_cvt_f32_i32_e32 v30, v30\n"
        "v_cvt_f32_i32_e32 v32, v32\n"
        "v_fmac_f32_e32 %[a], v34, v26\n"
        "v_fmac_f32_e32 %[a], v34, v28\n"
        "v_fmac_f32_e32 %[a], v34, v30\n"
        "v_fmac_f32_e32 %[a], v34, v32\n"
        "s_cmp_lt_u32 s56, 34816\n"
        "s_cbranch_scc1 1b\n"
        : [a]"=&v"(a)
        : [lane]"v"(lane), [p]"s"(p), [y]"s"(y)
        : "memory", "scc", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39");
    return a;
}
static __device__ __forceinline__ void ge_load17(const uint8_t*p,int lane,uint32_t(&w)[17]){
  const auto*q=(const Q4G q4u4*)p;const q4u4 a=q[lane],b=q[64+lane],c=q[128+lane],d=q[192+lane];
#pragma unroll
  for(int i=0;i<4;i++){w[i]=a[i];w[4+i]=b[i];w[8+i]=c[i];w[12+i]=d[i];}
  w[16]=((const Q4G uint32_t*)(p+4096))[lane];}
static __device__ __forceinline__ void ge_issue(){__asm__ volatile("" ::: "memory");__builtin_amdgcn_sched_barrier(0);}

// Both expert steps in one launch: groups of the first (gate, up) come first; each wave of the second (down) asks for its weights,
// waits until the eight rows of its own expert are stored, and the last of nine adds up a row block.
static __device__ __forceinline__ void ej_wait(const uint32_t*f,uint32_t need){
  uint32_t v;do{asm volatile("s_sleep 1\n global_load_dword %0, %1, off glc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(f):"memory");}while((int)(__builtin_amdgcn_readfirstlane(v)-need)<0);
  __atomic_thread_fence(__ATOMIC_ACQUIRE);}
template<bool Q5> static __device__ __forceinline__ void ej_gate(const uint8_t*wg,const uint8_t*wu,const uint8_t*sg,const uint8_t*su,const int*ids,const block_q8_1*y,block_q8_1*hq,block_q8_1*shq,uint32_t*done,int N,int*lds,size_t gmat){
  const int S=((N+1)/2)*8,K=8*N,b=blockIdx.x,tid=threadIdx.x,wave=__builtin_amdgcn_readfirstlane(tid/64),lane=tid%64,row=b&7;const bool shared=b<S;
  int s0,s1=-1,t0,t1=0,e=0;
  if(shared){t0=2*(b>>3);s0=K+t0;if(t0+1<N){t1=t0+1;s1=K+t1;}}
  else{const int z=(b-S)>>3,v=lane<K?ids[lane]:-1;e=__builtin_amdgcn_readlane(v,z);const uint64_t hit=__ballot(v==e);
    if(__builtin_popcountll(hit&((1ull<<z)-1))&1)return;
    const uint64_t rest=z<63?hit>>(z+1):0;s0=z;if(rest)s1=z+__builtin_ffsll((long long)rest);t0=z>>3;t1=s1>>3;}
  const bool two=s1>=0;const int live=two?2:1;
  int(*yi)[576]=(int(*)[576])lds;int(*sum)[64]=(int(*)[64])(lds+1152);float(*gate)[8][64]=(float(*)[8][64])(lds+1280),(*up)[8][64]=(float(*)[8][64])(lds+2304);
  for(int t=0;t<live;t++){const int*src=(const int*)(y+(t?t1:t0)*64);
    if constexpr(Q5){for(int i=tid;i<576;i+=512)yi[t][i]=src[i];
      if(!shared&&tid<64){int s=0;
#pragma unroll
        for(int j=0;j<8;j++)s=__builtin_amdgcn_sdot4(0x01010101,src[9*tid+1+j],s,false);
        sum[t][tid]=s;}
    }else stage40(src,yi[t],sum[t],tid,shared);}
  __syncthreads();
#pragma unroll 1
  for(int p=0;p<2;p++){float a=0.f,c=0.f;
    if(shared){const uint8_t*base=p?su:sg;
#pragma unroll 1
      for(int sb=wave;sb<32;sb+=8){uint32_t w[17];ge_load17(base+size_t(row*32+sb)*17*256,lane,w);q8v4_dot(w,yi[0]+sb*18,a);if(two)q8v4_dot(w,yi[1]+sb*18,c);}
    }else{constexpr size_t SB=(Q5?44:36)*256;const uint8_t*q=(p?wu:wg)+e*gmat+(row*8+wave)*SB;
      if constexpr(Q5)pair519(q,lane,yi[0]+wave*72,yi[1]+wave*72,sum[0]+wave*8,sum[1]+wave*8,two,a,c);
      else two40(q,lane,yi[0]+wave*72,yi[1]+wave*72,sum[0]+wave*8,sum[1]+wave*8,two,a,c);}
    auto*d=p?up:gate;d[0][wave][lane]=a;if(two)d[1][wave][lane]=c;}
  __syncthreads();
  if(wave<live){float a=0.f,c=0.f;
#pragma unroll
    for(int j=0;j<8;j++){a+=gate[wave][j][lane];c+=up[wave][j][lane];}
    const int s=wave?s1:s0;q8_1_store_f((a/(1.f+expf(-a)))*c,shared?shq+(s-K)*16:hq+s*16,row*64+lane);
    __threadfence();if(!lane)atomicAdd(done+s,1u);}}
static __device__ __forceinline__ float ej_down5(const uint8_t*p,const block_q8_1*hq,int lane,int*yb,const uint32_t*flag,uint32_t need){
  const auto*q=(const Q4G q4u4*)p;q4u4 h=q[lane],c[5];float a=0.f;
#pragma unroll
  for(int i=0;i<5;i++)c[i]=q[(1+i)*64+lane];
  ge_issue();ej_wait(flag,need);
  const int*src=(const int*)hq;int*sum=yb+144;
  if(lane<48){const int x=src[lane],y=src[48+lane],z=src[96+lane];yb[lane]=x;yb[48+lane]=y;yb[96+lane]=z;}
  asm volatile("s_waitcnt lgkmcnt(0)":::"memory");
  if(lane<16){int s=0;
#pragma unroll
    for(int j=0;j<8;j++)s=__builtin_amdgcn_sdot4(0x01010101,yb[9*lane+1+j],s,false);
    sum[lane]=s;}
  asm volatile("s_waitcnt lgkmcnt(0)":::"memory");
#pragma unroll 1
  for(int sb=0;sb<2;sb++){const auto*r=q+sb*(44*16);const int*y=yb+sb*72,*sm=sum+sb*8;
    const float d=q8_h2f(h.x&0xffffu),dm=q8_h2f(h.x>>16);uint32_t f=h.y,n=h.z,l=h.w;float s0=0.f,s1=0.f;
#pragma unroll 1
    for(int bank=0;bank<2;bank++){uint32_t w[20];
#pragma unroll
      for(int i=0;i<5;i++){w[4*i]=c[i].x;w[4*i+1]=c[i].y;w[4*i+2]=c[i].z;w[4*i+3]=c[i].w;}
#pragma unroll
      for(int j=0;j<4;j++){const int g=bank*4+j;const int sc=f&63u,mn=(f>>6)&63u;f=(f>>12)|(n<<20);n=(n>>12)|(l<<20);l>>=12;int dt=0;
#pragma unroll
        for(int k=0;k<8;k++)dt=__builtin_amdgcn_sdot4(int(q4_r11_code<GGML_TYPE_Q5_K>(w+5*j,k)),y[g*9+1+k],dt,false);
        const float e=q8_h2f(uint32_t(y[g*9])&0xffffu);s0+=e*float(exact25(dt,sc));s1+=e*float(exact25(sm[g],mn));asm volatile("":"+v"(s0),"+v"(s1));ge_issue();}
      if(!bank){
#pragma unroll
        for(int i=0;i<5;i++)c[i]=r[(6+i)*64+lane];
      }else if(!sb){const auto*r2=q+44*16;h=r2[lane];
#pragma unroll
        for(int i=0;i<5;i++)c[i]=r2[(1+i)*64+lane];}
      ge_issue();}
    a+=d*s0-dm*s1;}
  return a;}
template<bool GQ5,bool DQ5> __global__ void __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(64)))
experts_one(const uint8_t*wg,const uint8_t*wu,const uint8_t*sg,const uint8_t*su,const int*ids,const block_q8_1*y,block_q8_1*hq,block_q8_1*shq,
    const uint8_t*wd,size_t mat,size_t rg,const float*wts,const float*gs,const uint8_t*sd,size_t srg,float*out,float*part,uint32_t*cnt,uint32_t*done,uint32_t need,int N,size_t gmat){
  __shared__ __align__(16) int lds[3328];
  const int G=((N+1)/2)*8+64*N;
  if((int)blockIdx.x<G){ej_gate<GQ5>(wg,wu,sg,su,ids,y,hq,shq,done,N,lds,gmat);return;}
  const int w=__builtin_amdgcn_readfirstlane(threadIdx.x/64),lane=threadIdx.x%64,b=(blockIdx.x-G)*8+w;
  const int r=b/(9*N),t=b/9%N,k=b%9,z=8*t+k;float a;
  if(k<8){const int e=__builtin_amdgcn_readfirstlane(ids[z]);const uint8_t*p=wd+(size_t)e*mat+r*rg;
    if constexpr(DQ5)a=ej_down5(p,hq+z*16,lane,lds+w*192,done+z,need);
    else a=r25_q6(p,hq+z*16,lane,(unsigned)(uintptr_t)(lds+w*192),done+z,need);
  }else{ej_wait(done+8*N+t,need);a=r25_shared_down(sd+r*srg,shq+t*16,lane);}
  float*p=part+(t*32+r)*576;p[k*64+lane]=a;__threadfence();
  unsigned n=0;if(!lane)n=atomicAdd(cnt+t*32+r,1u);
  if(__builtin_amdgcn_readfirstlane(n)%9!=8)return;
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  float v[9],s=0.f;
#pragma unroll
  for(int j=0;j<9;j++)v[j]=p[j*64+lane];
#pragma unroll
  for(int j=0;j<8;j++)s=fmaf(wts[8*t+j],v[j],s);
  out[t*2048+r*64+lane]=fmaf(v[8],gs[t],s);}
#include "experts7.inc"
#include "lineread.inc"
#include "room.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
// G9_EXPERT_JOIN=1: the experts' two steps in one launch, where it was faster in whole runs: every layer at two tokens, Q5 gates at three and four
// G9_X7=1: experts7.inc instead, every layer, at the widths named in G9_X7_W (23 when not set)
static bool x7_on(int nt){static const bool on=getenv("G9_X7")&&atoi(getenv("G9_X7"));static const char*w=getenv("G9_X7_W")?getenv("G9_X7_W"):"23";return on&&strchr(w,'0'+nt)!=nullptr&&nt!=7;}
bool expert_x7_wide(int nt){return nt>3&&x7_on(nt);}
bool expert_join_on(int nt,bool g5,bool){if(x7_on(nt))return true;static const bool on=getenv("G9_EXPERT_JOIN")&&atoi(getenv("G9_EXPERT_JOIN"));return on&&(nt==2||((nt==3||nt==4)&&g5));}
void expert_join(int nt,bool g5,bool d5,const uint8_t*wg,const uint8_t*wu,const uint8_t*sg,const uint8_t*su,const int*ids,const block_q8_1*y,block_q8_1*hq,block_q8_1*shq,
    const uint8_t*wd,size_t mat,size_t rg,const float*wts,const float*gs,const uint8_t*sd,size_t srg,float*out,hipStream_t st,size_t gmat){
  static thread_local float*part=nullptr;static thread_local uint32_t*cnt,*fl;static thread_local uint32_t need[9]={};
  if(nt<(x7_on(1)&&!g5?1:2)||nt>8)throw std::runtime_error("expert_join width");
  if(x7_on(nt)){static thread_local int*hs=nullptr;static thread_local float*pt;static thread_local uint32_t*cn,*dn;static thread_local uint32_t nd[9]={};
    if(!hs){const size_t nh=(64+8)*32*4+4096,np=8*32*576*4,nc=8*32*4*4,nn=9*512;G9_CK(hipMalloc((void**)&hs,nh));G9_CK(hipMalloc((void**)&pt,np));G9_CK(hipMalloc((void**)&cn,nc));G9_CK(hipMalloc((void**)&dn,nn));G9_CK(hipMemsetAsync(cn,0,nc,st));G9_CK(hipMemsetAsync(dn,0,nn,st));}
    XP p{};p.wg=wg;p.wu=wu;p.sg=sg;p.su=su;p.ids=ids;p.y=y;p.hq=hq;p.shq=shq;p.wd=wd;p.mat=mat;p.rg=rg;p.wts=wts;p.gs=gs;p.sd=sd;p.srg=srg;p.out=out;p.gmat=gmat;p.N=nt;p.part=pt;p.cnt=cn;p.done=dn+nt*128;p.need=nd[nt]+=8;p.hs=hs;p.opt=1;p.pre=8;
#define X7P(N) (g5?(d5?x6_40<true,true,N,true,true,false>:x6_40<true,false,N,true,true,false>):(d5?x6_40<false,true,N,true,true,false>:x6_40<false,false,N,true,true,false>))
    if(nt==1){auto*k=d5?x6_40<false,true,1,true,true,false>:x6_40<false,false,1,true,true,false>;k<<<180,512,0,st>>>(p);G9_CK(hipGetLastError());return;}
    auto*k=nt==2?X7P(2):nt==3?X7P(3):nt==4?X7P(4):nt==5?X7P(5):nt==6?X7P(6):X7P(8);k<<<20*x6_sc(nt)+96*nt,512,0,st>>>(p);G9_CK(hipGetLastError());return;}
  if(!part){G9_CK(hipMalloc((void**)&cnt,8*32*4));G9_CK(hipMalloc((void**)&fl,9*128*4));G9_CK(hipMemsetAsync(cnt,0,8*32*4,st));G9_CK(hipMemsetAsync(fl,0,9*128*4,st));G9_CK(hipMalloc((void**)&part,8*32*576*4));}
  need[nt]+=8;auto*k=g5?(d5?experts_one<true,true>:experts_one<true,false>):(d5?experts_one<false,true>:experts_one<false,false>);
  k<<<((nt+1)/2)*8+100*nt,512,0,st>>>(wg,wu,sg,su,ids,y,hq,shq,wd,mat,rg,wts,gs,sd,srg,out,part,cnt,fl+nt*128,need[nt],nt,gmat);
  G9_CK(hipGetLastError());}
// second copies of the matrices, in the order one moving line reads them
// of the 30 input projections these many get a second copy: MEM906 leaves room for 8 beside the middle copy, 30 needs every width in line order
// G9_LINE80_LAYERS=48: a model of 48 layers (three in four are linear), not 40
static int line_layers(){static const int n=getenv("G9_LINE80_LAYERS")&&atoi(getenv("G9_LINE80_LAYERS"))==48?48:40;return n;}
static int ins_n(){static const int n=getenv("G9_LINE80_IN")?std::min(line_layers()*3/4,std::max(0,atoi(getenv("G9_LINE80_IN")))):8;return n;}
bool line80_all(){return ins_n()==line_layers()*3/4;}   // six and eight tokens then read the original weights
// G9_LINE_GUESS=1: the guess layer too, and one token
bool line_guess(){static const bool on=getenv("G9_LINE_GUESS")&&atoi(getenv("G9_LINE_GUESS"));return on;}
size_t line_room(){return((size_t)ins_n()*192*32+(size_t)(line_layers()+(line_guess()?2:0))*32*64+(size_t)(line_layers()/4+(line_guess()?1:0))*144*32)*4352;}
// what q4plug.cpp set aside at load, before the thread that runs the passes started (room.h)
static bool line_set=false;static uint8_t*line_mem=nullptr;static size_t line_cap=0;
bool line_reserve(size_t bytes){line_set=true;line_cap=0;if(!bytes)return true;if(hipMalloc((void**)&line_mem,bytes)){(void)hipGetLastError();line_mem=nullptr;return false;}line_cap=bytes;return true;}
static uint8_t*line_copy(const uint8_t*key,size_t n,bool&fresh){static thread_local const uint8_t*had[112]={};static thread_local uint8_t*to[112]={};static thread_local int k=0;static thread_local uint8_t*ar=nullptr;static thread_local size_t used=0;static thread_local bool no=false;
  const size_t cap=line_set?line_cap:line_room();fresh=false;
  for(int i=0;i<k;i++)if(had[i]==key)return to[i];
  if(no)return nullptr;
  if(line_set){if(!line_mem||k==112||used+n>cap)return nullptr;ar=line_mem;}   // no room for this one; a smaller one may still fit
  if(!ar&&line_layers()==48){size_t fr=0,tt=0;if(hipMemGetInfo(&fr,&tt)||fr<cap+(size_t(700)<<20)){(void)hipGetLastError();no=true;fprintf(stderr,"qwen4: no card memory for the line copy of the weights (%.2f GB, %.2f free): a shorter --ctx gives it room\n",cap/1e9,fr/1e9);return nullptr;}}
  if(!ar&&hipMalloc((void**)&ar,cap)){(void)hipGetLastError();ar=nullptr;no=true;fprintf(stderr,"qwen4: no card memory for the line copy of the weights\n");return nullptr;}
  if(k==112||used+n>cap){no=true;fprintf(stderr,"qwen4: the line copy of the weights is full\n");return nullptr;}
  had[k]=key;to[k]=ar+used;used+=n;fresh=true;return to[k++];}
static bool line_width(const char*env,int nt){const char*w=getenv(env)?getenv(env):"23";return nt>1&&nt<9&&nt!=7&&strchr(w,'0'+nt)!=nullptr;}
bool line80(const uint8_t*W,const void*y,unsigned ys,float*out,int64_t os,unsigned nsb,unsigned groups,int nt,hipStream_t st){static const bool on=getenv("G9_LINE80")&&atoi(getenv("G9_LINE80"));static const unsigned ws=[]{unsigned m=0;for(int i=2;i<9;i++)if(line_width("G9_LINE80_W",i))m|=1u<<i;return m;}();
  if(!on||!(nt==1?line_guess():ws>>nt&1)||!((nsb==32&&groups==192&&nt<6)||(nsb==64&&groups==32)))return false;
  if(nsb==32){static thread_local const uint8_t*in[36]={};const int I=ins_n();int i=0;while(i<I&&in[i]&&in[i]!=W)i++;if(i==I)return false;in[i]=W;}
  bool f;uint8_t*d=line_copy(W,(size_t)groups*nsb*4352,f);if(!d)return false;
  if(f)pl_convert2<<<groups*nsb,64,0,st>>>(W,d,nsb,32u,0u,1);
  auto*k=nt==1?pl_line2<1,false>:nt==2?pl_line2<2,false>:nt==3?pl_line2<3,false>:nt==4?pl_line2<4,false>:nt==5?pl_line2<5,false>:nt==6?pl_line2<6,false>:pl_line2<8,false>;k<<<32,512,nt==1?40000:0,st>>>(d,y,ys,out,os,nsb==32?6u:2u,nsb==32?1u:2u,32u,nullptr);G9_CK(hipGetLastError());return true;}
bool lineq(const uint8_t*q,const uint8_t*kk,const uint8_t*v,const uint8_t*idx,const float*x,const void*y,float*qo,float*ko,float*vo,float*io,int nt,hipStream_t st){static const bool on=getenv("G9_LINEQ")&&atoi(getenv("G9_LINEQ"));static const unsigned ws=[]{unsigned m=0;for(int i=2;i<9;i++)if(line_width("G9_LINEQ_W",i))m|=1u<<i;return m;}();
  if(!on||!(nt==1?line_guess():ws>>nt&1))return false;bool f;uint8_t*d=line_copy(q,(size_t)144*32*4352,f);if(!d)return false;
  if(f){pl_convert2<<<128*32,64,0,st>>>(q,d,32u,48u,0u,1);pl_convert2<<<8*32,64,0,st>>>(kk,d,32u,48u,128u,1);pl_convert2<<<8*32,64,0,st>>>(v,d,32u,48u,136u,1);}
  auto*k=nt==1?pl_qkv<1,false>:nt==2?pl_qkv<2,false>:nt==3?pl_qkv<3,false>:nt==4?pl_qkv<4,false>:nt==5?pl_qkv<5,false>:nt==6?pl_qkv<6,false>:pl_qkv<8,false>;k<<<(nt>4?52:50),512,nt==1?40000:0,st>>>(d,idx,x,y,qo,ko,vo,io,nullptr);G9_CK(hipGetLastError());return true;}
}
