// Selected attention of a prompt group (included by qwen4_qsa.inc after k_attn_sel): k_qs_e (scores and each chunk softmax) ->
// k_qs_w (the chunk weights and the denominator) -> k_qs_v (values and the gate), in place of k_attn_sel + k_attn_combine.
// The same products, sums and order, so the same bits. Two things differ: the 65 x 256 partial values a head and query
// never go out to VRAM and back, and what a wave shares (queries, softmax values) comes through scalar loads as SGPR
// operands, where k_attn_sel read one LDS word a product and was bound by that. No LDS, no barriers.
// Isolated (1024 queries over 12K rows, contract off): 23.5 -> 10.7 ms. f16 KV only.
#define QS_CAS __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads
#define QS_KEYS 2112   // 33 waves of 64 keys (the list has 2080 cells)
#define QS_LDC 66      // chunks a row in ml
#define QS_LDW 66      // w[65], den
#define QS_ROW (QS_KEYS + 2 * QS_LDC + QS_LDW)   // floats of scratch a (query, head) row
typedef float qs_f8 __attribute__((ext_vector_type(8)));
typedef float qs_f16 __attribute__((ext_vector_type(16)));
typedef float qs_f4 __attribute__((ext_vector_type(4)));
typedef int qs_i4 __attribute__((ext_vector_type(4)));

// 32-lane (half-wave) reductions on gfx906 using 1-cycle DPP + ds_swizzle (zero ds_bpermute_b32)
static __device__ __forceinline__ float qs_max32(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
#endif
}

static __device__ __forceinline__ float qs_sum32(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
#endif
}

static __device__ __forceinline__ float qs_max8(float v) {
#if defined(__gfx906__) && defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false)));
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
#endif
}

// Quantize a Q group [n][nh][256] (fp32) to q8_0 rows of 288 B ([0..31]: 8 float scales, [32..287]: 64 int32 packed int8).
// Grid (nh, n), block 64 (1 wave per head, 4 contiguous dims per lane, 0 LDS).
constexpr int QS_Q8_ROW = 288;
__global__ void __launch_bounds__(64) k_qs_q2q8(const float * __restrict__ q, uint8_t * __restrict__ dst, int nh) {
    const int h = blockIdx.x, qq = blockIdx.y, t = threadIdx.x;
    const float4 xv = ((const float4 *) (q + ((int64_t) qq * nh + h) * 256))[t];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = qs_max8(amax);
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    auto q8c = [](float x) -> uint32_t {
        int v = (int) rintf(x);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        return (uint32_t) (int8_t) v & 0xFFu;
    };
    const uint32_t pk = q8c(xv.x * id) | (q8c(xv.y * id) << 8) | (q8c(xv.z * id) << 16) | (q8c(xv.w * id) << 24);
    uint8_t * row = dst + ((int64_t) qq * nh + h) * QS_Q8_ROW;
    ((uint32_t *) (row + 32))[t] = pk;
    if ((t & 7) == 0) ((float *) row)[t >> 3] = d;
}

// Q8_0 KV selected-attention scores + per-32-key softmax (same eo / ml outputs as k_qs_e2 so k_qs_w is reused).
// A lane holds one selected key (RB = 272 B: 16 B of 8 fp16 scales + 256 B int8 = 8 x 32-byte blocks across 4 L1 lines).
// Double-buffers 1 block (32 B = 2 x uint4) at a time so both DOT4=true and DOT4=false stay <= 64 VGPRs (OCC=4, 0 spills, 0 LDS).
// DOT4 = true: scalar-loaded qq8_ + hardware v_dot4_i32_i8 (4x FP32 throughput).
// DOT4 = false: scalar-loaded fp32 q x int8 K * scale (exact arithmetic of k_attn_sel<8, true>).
template <int BW, bool DOT4>
__global__ void __launch_bounds__(64 * BW) k_qs_e2_q8(const void * __restrict__ qptr, const uint8_t * __restrict__ K,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = 16 + HD;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB;
    const uint4 ksc_raw = *(const uint4 *) kr;   // 16-byte aligned (RB = 272 = 17 * 16): all 8 fp16 scales in registers
    const uint4 * kq = (const uint4 *) (kr + 16);
    auto u16_to_f32 = [](uint32_t bits) -> float {
        __half h;
        uint16_t u = (uint16_t) bits;
        __builtin_memcpy(&h, &u, 2);
        return __half2float(h);
    };
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    uint4 kw0 = kq[0], kw1 = kq[1];   // block 0 (32 dims)
#pragma unroll 1
    for (int bl = 0; bl < 8; ++bl) {
        uint4 kn0, kn1;
        if (bl < 7) {
            asm volatile("" : "+v"(kq));
            kn0 = kq[2 * (bl + 1) + 0];
            kn1 = kq[2 * (bl + 1) + 1];
        }
        const uint32_t sc_pair = (bl < 2) ? ksc_raw.x : ((bl < 4) ? ksc_raw.y : ((bl < 6) ? ksc_raw.z : ksc_raw.w));
        const float dk = u16_to_f32((bl & 1) ? (sc_pair >> 16) : (sc_pair & 0xFFFFu));
        if constexpr (DOT4) {
            const QS_CAS uint8_t * qb = (const QS_CAS uint8_t *) qptr + ((int64_t) qq * nh + kvh * G) * QS_Q8_ROW;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const QS_CAS uint8_t * qh = qb + h * QS_Q8_ROW;
                const QS_CAS float * qd = (const QS_CAS float *) qh;
                const QS_CAS qs_i4 * qp = (const QS_CAS qs_i4 *) (qh + 32 + bl * 32);
                const qs_i4 y0 = qp[0], y1 = qp[1];
                int i0 = 0;
                i0 = __builtin_amdgcn_sdot4(y0[0], (int) kw0.x, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[1], (int) kw0.y, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[2], (int) kw0.z, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[3], (int) kw0.w, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[0], (int) kw1.x, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[1], (int) kw1.y, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[2], (int) kw1.z, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[3], (int) kw1.w, i0, false);
                s[h] = fmaf((float) i0, dk * qd[bl], s[h]);
            }
        } else {
            const QS_CAS float * qp = (const QS_CAS float *) qptr + ((int64_t) qq * nh + kvh * G) * HD + 32 * bl;
            auto dot8 = [&](uint32_t v0, uint32_t v1, const QS_CAS float * qs, float dkv) {
                const float k0 = (float) (int8_t) (v0 & 0xFFu);
                const float k1 = (float) (int8_t) ((v0 >> 8) & 0xFFu);
                const float k2 = (float) (int8_t) ((v0 >> 16) & 0xFFu);
                const float k3 = (float) (int8_t) (v0 >> 24);
                const float k4 = (float) (int8_t) (v1 & 0xFFu);
                const float k5 = (float) (int8_t) ((v1 >> 8) & 0xFFu);
                const float k6 = (float) (int8_t) ((v1 >> 16) & 0xFFu);
                const float k7 = (float) (int8_t) (v1 >> 24);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const qs_f8 y = *(const QS_CAS qs_f8 *) (qs + h * HD);
                    float ps = 0.0f;
                    ps = fmaf(y[0], k0, ps); ps = fmaf(y[1], k1, ps);
                    ps = fmaf(y[2], k2, ps); ps = fmaf(y[3], k3, ps);
                    ps = fmaf(y[4], k4, ps); ps = fmaf(y[5], k5, ps);
                    ps = fmaf(y[6], k6, ps); ps = fmaf(y[7], k7, ps);
                    s[h] = fmaf(ps, dkv, s[h]);
                }
            };
            dot8(kw0.x, kw0.y, qp + 0, dk);
            dot8(kw0.z, kw0.w, qp + 8, dk);
            dot8(kw1.x, kw1.y, qp + 16, dk);
            dot8(kw1.z, kw1.w, qp + 24, dk);
        }
        if (bl < 7) { kw0 = kn0; kw1 = kn1; }
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        const float mx = qs_max32(x);
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        const float sum = qs_sum32(e);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}

// Q8_0 KV selected-attention V accumulation: 2 waves (128 threads), 2 contiguous dims per lane (uint16_t coalesced
// 128-byte wave loads), packs (vq16 | (vs16 << 16)) into 1 VGPR per row so it fits <= 64 VGPRs (OCC=4, 0 spills, 0 LDS).
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v2_q8(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd,
        const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 16 + HD;
    const int qd = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    const int d = qd * 128 + 2 * l, sb = d >> 5;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32;
    auto load = [&](int en, uint32_t (&v)[4]) {
        int id = en < nf ? ls[min(en, KB - 1)] : idt;
        const bool ok = en < nf || (en == nf && tail > 0);
        if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
        const uint8_t * vr = vb + (ok ? (int64_t) id * 4 : 0) * rs;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t pk = 0u;
            if (en < nf || (en == nf && r < tail)) {
                const uint8_t * row = vr + (int64_t) r * rs;
                const uint32_t q2 = *(const uint16_t *) (row + 16 + d);
                const uint32_t sc = ((const uint16_t *) row)[sb];
                pk = q2 | (sc << 16);
            }
            v[r] = pk;
        }
    };
    auto u16_to_f32 = [](uint32_t bits) -> float {
        __half h;
        uint16_t u = (uint16_t) bits;
        __builtin_memcpy(&h, &u, 2);
        return __half2float(h);
    };
    float n[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h][0] = n[h][1] = 0.0f;
    uint32_t cur[4], nxt[4];
    if (nch > 0) load(0, cur);
    for (int c = 0; c < nch; ++c) {
        float a[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) a[h][0] = a[h][1] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const int cn = b < 7 ? c : c + 1, bn = b < 7 ? b + 1 : 0;
            if (cn < nch) load(cn * 8 + bn, nxt);
            float fv0[4], fv1[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t pk = cur[k];
                const float sc = u16_to_f32(pk >> 16);
                fv0[k] = sc * (float) (int8_t) (pk & 0xFFu);
                fv1[k] = sc * (float) (int8_t) ((pk >> 8) & 0xFFu);
            }
#pragma unroll
            for (int h0 = 0; h0 < G; h0 += 2) {
                qs_f4 y[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) y[j] = *(const QS_CAS qs_f4 *) (ep + (h0 + j) * QS_KEYS + c * 32 + b * 4);
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float yk = y[j][k];
                        a[h0 + j][0] = fmaf(yk, fv0[k], a[h0 + j][0]);
                        a[h0 + j][1] = fmaf(yk, fv1[k], a[h0 + j][1]);
                    }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) cur[k] = nxt[k];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float wc = wp[h * QS_LDW + c];
            n[h][0] = fmaf(wc, a[h][0], n[h][0]);
            n[h][1] = fmaf(wc, a[h][1], n[h][1]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t o = (r0 + h) * HD + d + i;
            out[o] = (n[h][i] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[o])));
        }
}

// TQ4 KV selected-attention scores + per-32-key softmax (same eo / ml outputs as k_qs_e2 so k_qs_w is reused).
// Each lane holds one selected key (TQ4_RB = 136 B: 8 B of 4 fp16 scales + 128 B packed Lloyd-Max nibbles).
// Decodes 4 nibbles -> 4 packed signed int8s via hardware v_perm_b32 (tq4_lut4_i8) and multiplies against rotated Q
// via hardware v_dot4_i32_i8 (DOT4=true) or FP32 (DOT4=false), double-buffering 16 B (32 dims) per block (0 LDS, 0 spills).
template <int BW, bool DOT4>
__global__ void __launch_bounds__(64 * BW) k_qs_e2_tq4(const void * __restrict__ qptr, const uint8_t * __restrict__ K,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = TQ4_RB;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB;
    const uint2 ksc_raw = *(const uint2 *) kr;     // 8-byte aligned: all 4 fp16 scales in 2 VGPRs
    const uint2 * kq = (const uint2 *) (kr + 8);   // 16 x uint2 = 128 B nibbles (8 blocks of 2 x uint2 = 32 dims)
    auto u16_to_f32 = [](uint32_t bits) -> float {
        __half h;
        uint16_t u = (uint16_t) bits;
        __builtin_memcpy(&h, &u, 2);
        return __half2float(h);
    };
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    uint2 kw0 = kq[0], kw1 = kq[1];   // block 0 (32 dims = 16 B)
#pragma unroll 1
    for (int bl = 0; bl < 8; ++bl) {
        uint2 kn0, kn1;
        if (bl < 7) {
            asm volatile("" : "+v"(kq));
            kn0 = kq[2 * (bl + 1) + 0];
            kn1 = kq[2 * (bl + 1) + 1];
        }
        const uint32_t sc_pair = (bl < 4) ? ksc_raw.x : ksc_raw.y;
        const float dk = u16_to_f32((bl & 2) ? (sc_pair >> 16) : (sc_pair & 0xFFFFu));
        const int k0 = tq4_lut4_i8(kw0.x & 0x0F0F0F0Fu);
        const int k1 = tq4_lut4_i8((kw0.x >> 4) & 0x0F0F0F0Fu);
        const int k2 = tq4_lut4_i8(kw0.y & 0x0F0F0F0Fu);
        const int k3 = tq4_lut4_i8((kw0.y >> 4) & 0x0F0F0F0Fu);
        const int k4 = tq4_lut4_i8(kw1.x & 0x0F0F0F0Fu);
        const int k5 = tq4_lut4_i8((kw1.x >> 4) & 0x0F0F0F0Fu);
        const int k6 = tq4_lut4_i8(kw1.y & 0x0F0F0F0Fu);
        const int k7 = tq4_lut4_i8((kw1.y >> 4) & 0x0F0F0F0Fu);
        if constexpr (DOT4) {
            const QS_CAS uint8_t * qb = (const QS_CAS uint8_t *) qptr + ((int64_t) qq * nh + kvh * G) * QS_Q8_ROW;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const QS_CAS uint8_t * qh = qb + h * QS_Q8_ROW;
                const QS_CAS float * qd = (const QS_CAS float *) qh;
                const QS_CAS qs_i4 * qp = (const QS_CAS qs_i4 *) (qh + 32 + bl * 32);
                const qs_i4 y0 = qp[0], y1 = qp[1];
                int i0 = 0;
                i0 = __builtin_amdgcn_sdot4(y0[0], k0, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[1], k1, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[2], k2, i0, false);
                i0 = __builtin_amdgcn_sdot4(y0[3], k3, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[0], k4, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[1], k5, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[2], k6, i0, false);
                i0 = __builtin_amdgcn_sdot4(y1[3], k7, i0, false);
                s[h] = fmaf((float) i0, dk * qd[bl], s[h]);
            }
        } else {
            const QS_CAS float * qp = (const QS_CAS float *) qptr + ((int64_t) qq * nh + kvh * G) * HD + 32 * bl;
            auto dot8 = [&](uint32_t v0, uint32_t v1, const QS_CAS float * qs, float dkv) {
                const float f0 = (float) (int8_t) (v0 & 0xFFu);
                const float f1 = (float) (int8_t) ((v0 >> 8) & 0xFFu);
                const float f2 = (float) (int8_t) ((v0 >> 16) & 0xFFu);
                const float f3 = (float) (int8_t) (v0 >> 24);
                const float f4 = (float) (int8_t) (v1 & 0xFFu);
                const float f5 = (float) (int8_t) ((v1 >> 8) & 0xFFu);
                const float f6 = (float) (int8_t) ((v1 >> 16) & 0xFFu);
                const float f7 = (float) (int8_t) (v1 >> 24);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const qs_f8 y = *(const QS_CAS qs_f8 *) (qs + h * HD);
                    float ps = 0.0f;
                    ps = fmaf(y[0], f0, ps); ps = fmaf(y[1], f1, ps);
                    ps = fmaf(y[2], f2, ps); ps = fmaf(y[3], f3, ps);
                    ps = fmaf(y[4], f4, ps); ps = fmaf(y[5], f5, ps);
                    ps = fmaf(y[6], f6, ps); ps = fmaf(y[7], f7, ps);
                    s[h] = fmaf(ps, dkv, s[h]);
                }
            };
            dot8((uint32_t) k0, (uint32_t) k1, qp + 0, dk);
            dot8((uint32_t) k2, (uint32_t) k3, qp + 8, dk);
            dot8((uint32_t) k4, (uint32_t) k5, qp + 16, dk);
            dot8((uint32_t) k6, (uint32_t) k7, qp + 24, dk);
        }
        if (bl < 7) { kw0 = kn0; kw1 = kn1; }
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        const float mx = qs_max32(x);
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        const float sum = qs_sum32(e);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}

// TQ4 KV selected-attention V accumulation + single in-register Wave64 inverse FWHT-256 + sigmoid gate.
// One Wave64 (64 threads, BW=1) owns all 256 dims (4 contiguous dims per lane: 4*l .. 4*l+3).
// Accumulates directly into n[G][4] weighted by chunk weight wc[h] so it fits <= 64 VGPRs (OCC=4, 0 spills, 0 LDS).
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v2_tq4(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd,
        const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = TQ4_RB;
    const int l = threadIdx.x, kvh = blockIdx.y, qq = blockIdx.z;
    const int wu = l >> 1, nhi = (l & 1) << 2, sb = l >> 4;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32;
    auto load = [&](int en, uint32_t (&v)[4]) {
        int id = en < nf ? ls[min(en, KB - 1)] : idt;
        const bool ok = en < nf || (en == nf && tail > 0);
        if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
        const uint8_t * vr = vb + (ok ? (int64_t) id * 4 : 0) * rs;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t pk = 0u;
            if (en < nf || (en == nf && r < tail)) {
                const uint8_t * row = vr + (int64_t) r * rs;
                const uint32_t w = ((const uint32_t *) (row + 8))[wu];
                const uint32_t s = (w >> nhi) & 0x0F0F0F0Fu;
                const uint32_t nib16 = (s & 0xFu) | ((s >> 4) & 0xF0u) | ((s >> 8) & 0xF00u) | ((s >> 12) & 0xF000u);
                const uint32_t sc = ((const uint16_t *) row)[sb];
                pk = nib16 | (sc << 16);
            }
            v[r] = pk;
        }
    };
    auto u16_to_f32 = [](uint32_t bits) -> float {
        __half h;
        uint16_t u = (uint16_t) bits;
        __builtin_memcpy(&h, &u, 2);
        return __half2float(h);
    };
    float n[G][4];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h][0] = n[h][1] = n[h][2] = n[h][3] = 0.0f;
    uint32_t cur[4], nxt[4];
    if (nch > 0) load(0, cur);
    for (int c = 0; c < nch; ++c) {
        float wc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) wc[h] = wp[h * QS_LDW + c];
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const int cn = b < 7 ? c : c + 1, bn = b < 7 ? b + 1 : 0;
            if (cn < nch) load(cn * 8 + bn, nxt);
            qs_f4 y[G];
#pragma unroll
            for (int h = 0; h < G; ++h) y[h] = *(const QS_CAS qs_f4 *) (ep + h * QS_KEYS + c * 32 + b * 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t pk = cur[k];
                const float sc = u16_to_f32(pk >> 16);
                const uint32_t sel4 = (pk & 0xFu) | ((pk & 0xF0u) << 4) | ((pk & 0xF00u) << 8) | ((pk & 0xF000u) << 12);
                const uint32_t q4 = (uint32_t) tq4_lut4_i8(sel4);
                const float f0 = sc * (float) (int8_t) (q4 & 0xFFu);
                const float f1 = sc * (float) (int8_t) ((q4 >> 8) & 0xFFu);
                const float f2 = sc * (float) (int8_t) ((q4 >> 16) & 0xFFu);
                const float f3 = sc * (float) (int8_t) (q4 >> 24);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float yk = y[h][k] * wc[h];
                    n[h][0] = fmaf(yk, f0, n[h][0]);
                    n[h][1] = fmaf(yk, f1, n[h][1]);
                    n[h][2] = fmaf(yk, f2, n[h][2]);
                    n[h][3] = fmaf(yk, f3, n[h][3]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) cur[k] = nxt[k];
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float inv_den = 1.0f / wp[h * QS_LDW + 65];
        float v[4] = {n[h][0] * inv_den, n[h][1] * inv_den, n[h][2] * inv_den, n[h][3] * inv_den};
        tq4_fwht256_wave64(v, l, true);
        const int64_t o0 = (r0 + h) * HD + 4 * l;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[o0 + i] = v[i] * (1.0f / (1.0f + expf(-gate[o0 + i])));
        }
    }
}
// ml: [q][row h][chunk](m, l). e: [q][row h][key]
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_e(const float * __restrict__ q, const uint8_t * __restrict__ K, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint4 * kr = (const uint4 *) (K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB);
    const QS_CAS float * qp = (const QS_CAS float *) (q + ((int64_t) qq * nh + kvh * G) * HD);
    float s1[G], s2[G], s[G], last = 0.0f;
    uint4 kw[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) kw[u] = kr[8 * u];
    // a head's 32 values of part p (SGPRs) are asked for while the batch before is summed: the empty asm ties the order
    qs_f8 y[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) y[u] = *(const QS_CAS qs_f8 *) (qp + 64 * u);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint4 kn[4];
        float2 f[16];
#pragma unroll
        for (int u = 0; u < 4; ++u) { const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) f[4 * u + e] = __half22float2(h2[e]); }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float a = 0.0f;
            qs_f8 yn[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a += y[u][2 * e] * f[4 * u + e].x + y[u][2 * e + 1] * f[4 * u + e].y;
                    if (u == 0 && e == 0) {
                        const int j = p * 8 + h + 1;
                        if (j < 64) { asm volatile("" : "+s"(qp), "+v"(a), "+v"(last));
#pragma unroll
                            for (int w = 0; w < 4; ++w) yn[w] = *(const QS_CAS qs_f8 *) (qp + (j % 8) * HD + 8 * (j / 8 + 8 * w)); }
                        if (h == 2 && p < 7) { asm volatile("" : "+v"(kr), "+v"(a), "+v"(last));
#pragma unroll
                            for (int w = 0; w < 4; ++w) kn[w] = kr[p + 1 + 8 * w]; }
                    }
                }
            asm volatile("" : "+v"(a), "+s"(qp));
            last = a;
            // the shuffle tree over the 8 parts
            if (p & 1) { a = s1[h] + a; if (p & 2) { a = s2[h] + a; if (p & 4) a = s[h] + a; s[h] = a; } else s2[h] = a; } else s1[h] = a;
#pragma unroll
            for (int u = 0; u < 4; ++u) y[u] = yn[u];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kn[u];
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}
// a row: M = max m_c, w_c = exp(m_c - M), den = the pairwise tree over 128 (lane c: chunks c and c + 64)
__global__ void __launch_bounds__(64) k_qs_w(const float * __restrict__ ml, float * __restrict__ wd) {
    const int c = threadIdx.x; const int64_t r = blockIdx.x;
    const float * m = ml + r * QS_LDC * 2;
    const float ma = m[2 * c], la = m[2 * c + 1], mb = c == 0 ? m[128] : -INFINITY, lb = c == 0 ? m[129] : 0.0f;
    float M = fmaxf(ma, mb);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor(M, o, 64));
    const float wa = ma == -INFINITY ? 0.0f : expf(ma - M), wb = mb == -INFINITY ? 0.0f : expf(mb - M);
    float v = (ma == -INFINITY ? 0.0f : wa * la) + (mb == -INFINITY ? 0.0f : wb * lb);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    float * w = wd + r * QS_LDW;
    w[c] = wa;
    if (c == 0) { w[64] = wb; w[65] = v; }
}
// wave: 64 dims (quarter) of the 8 query heads of (kv head, query)
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map,
        int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd, const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int qd = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z, d = qd * 64 + l;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB + qd * 128;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32;
    float n[G];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h] = 0.0f;
    for (int g = 0; g < 16 && g < nch; ++g) {
        float num[G];
#pragma unroll
        for (int h = 0; h < G; ++h) num[h] = 0.0f;
        for (int c = g; c < nch; c += 16) {
            __half vh[32];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int en = c * 8 + b;
                int id = en < nf ? ls[min(en, KB - 1)] : idt;
                const bool ok = en < nf || (en == nf && tail > 0);
                if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
                const __half * vr = (const __half *) (vb + (ok ? (int64_t) id * 4 : 0) * rs);
#pragma unroll
                for (int r = 0; r < 4; ++r) vh[4 * b + r] = vr[r * (rs / 2) + l];
            }
#pragma unroll
            for (int h0 = 0; h0 < G; h0 += 2) {
                qs_f16 y[2][2];
#pragma unroll
                for (int j = 0; j < 2; ++j) { y[j][0] = *(const QS_CAS qs_f16 *) (ep + (h0 + j) * QS_KEYS + c * 32); y[j][1] = *(const QS_CAS qs_f16 *) (ep + (h0 + j) * QS_KEYS + c * 32 + 16); }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float a = 0.0f;
#pragma unroll
                    for (int k = 0; k < 32; ++k) a += y[j][k / 16][k % 16] * __half2float(vh[k]);
                    num[h0 + j] += wp[(h0 + j) * QS_LDW + c] * a;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) n[h] += num[h];
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int64_t i = (r0 + h) * HD + d;
        out[i] = (n[h] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[i])));
    }
}

// G9_PF_ATT (default 1): k_qs_e2 / k_qs_v2 in place of k_qs_e<11> / k_qs_v<4>. The same products, sums and order, so the
// same bits; only the order of the loads and which lane does what differ.
// k_qs_e2: a lane holds one key as k_qs_e does, but reads its row a 64-byte line at a time (four 16-byte loads in a row, so
// the L1 holds the line between them), where k_qs_e read 16 bytes of each of four lines a part and came back to them a part
// later, by when the L1 had dropped them: each line came from L2 four times. Line 2u + ph holds quarter u of parts 4 ph ..
// 4 ph + 3, so the four parts' sums run side by side (a[part][head], each still over u then e), the next line in flight;
// the tree over the 8 parts is k_qs_e's: ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)). One wave a block.
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_e2(const float * __restrict__ q, const uint8_t * __restrict__ K, const int * __restrict__ sel, int ldsel, int KB,
        const int * __restrict__ map, int hcb, int Wb, float * __restrict__ eo, float * __restrict__ ml, int nkv, int nh, float scale) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int wv = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z;
    if (wv >= QS_KEYS / 64) return;
    const int * ls = sel + (int64_t) qq * ldsel;
    const int c = wv * 64 + l, en = c >> 2, r = c & 3, nf = ls[KB];
    int id = -1;
    if (en < nf) id = ls[en];
    else if (en == nf && r < ls[KB + 2]) id = ls[KB + 1];
    const int pr = id < 0 ? -1 : (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
    const uint4 * kr = (const uint4 *) (K + (int64_t) max(pr, 0) * ((int64_t) nkv * RB) + kvh * RB);
    const QS_CAS float * qp = (const QS_CAS float *) (q + ((int64_t) qq * nh + kvh * G) * HD);
    float s[G], a[4][G];
    uint4 kw[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) kw[e] = kr[e];   // line 0
#pragma unroll 1
    for (int st = 0; st < 8; ++st) {   // line 2 u + ph, st = 4 ph + u
        const int ph = st >> 2, u = st & 3;
        if (u == 0) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int h = 0; h < G; ++h) a[e][h] = 0.0f;
        }
        float2 f[16];   // f[4 e + i]: dims 64 u + 32 ph + 8 e + 2 i, + 1 (part 4 ph + e)
#pragma unroll
        for (int e = 0; e < 4; ++e) { const __half2 * h2 = (const __half2 *) &kw[e];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[4 * e + i] = __half22float2(h2[i]); }
        if (st < 7) {   // the next line: 2 (u + 1) + ph, or line 1 after line 6
            const int ln = u < 3 ? 2 * (u + 1) + ph : 1;
            asm volatile("" : "+v"(kr));
#pragma unroll
            for (int e = 0; e < 4; ++e) kw[e] = kr[4 * ln + e];
        }
        const QS_CAS float * qs = qp + 64 * u + 32 * ph;
        qs_f8 y[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) y[e] = *(const QS_CAS qs_f8 *) (qs + 8 * e);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            qs_f8 yn[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[e][h] += y[e][2 * i] * f[4 * e + i].x + y[e][2 * i + 1] * f[4 * e + i].y;
                    if (e == 0 && i == 0 && h + 1 < G) { asm volatile("" : "+s"(qs), "+v"(a[0][h]));
#pragma unroll
                        for (int w = 0; w < 4; ++w) yn[w] = *(const QS_CAS qs_f8 *) (qs + (h + 1) * HD + 8 * w); }
                }
            asm volatile("" : "+v"(a[3][h]), "+s"(qs));
            if (h + 1 < G) {
#pragma unroll
                for (int w = 0; w < 4; ++w) y[w] = yn[w];
            }
        }
        if (u == 3) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float t = (a[0][h] + a[1][h]) + (a[2][h] + a[3][h]);
                s[h] = ph == 0 ? t : s[h] + t;
            }
        }
    }
    const int k = l & 31, ch = c >> 5;
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float x = pr >= 0 ? s[h] * scale : -INFINITY;
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        eo[(r0 + h) * QS_KEYS + c] = e;
        if (k == 0) { float * m = ml + ((r0 + h) * QS_LDC + ch) * 2; m[0] = mx; m[1] = sum; }
    }
}
// k_qs_v2: k_qs_v with a lane on 2 dims (a wave 128 dims; half2 loads, so half the loads and address math a product), the
// next entry's 4 keys in flight while these 4 are summed. The same sums in the same order: a chunk's 32 keys in turn, the
// chunks c = g, g + 16, .. into num, the 16 g into n.
template <int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_v2(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map,
        int hcb, int Wb, const float * __restrict__ ei, const float * __restrict__ wd, const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int qd = blockIdx.x * BW + threadIdx.x / 64, l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z, d = qd * 128 + 2 * l;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G, rs = (int64_t) nkv * RB;
    const QS_CAS float * ep = (const QS_CAS float *) (ei + r0 * QS_KEYS), * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * vb = V + kvh * RB + qd * 256 + 4 * l;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32, ng = min(16, nch);
    auto load = [&](int en, __half2 (&v)[4]) {   // the 4 keys of entry en
        int id = en < nf ? ls[min(en, KB - 1)] : idt;
        const bool ok = en < nf || (en == nf && tail > 0);
        if (map) id = id >= hcb ? id % Wb : Wb + ((const QS_CAS int *) map)[ok ? id : 0];
        const __half2 * vr = (const __half2 *) (vb + (ok ? (int64_t) id * 4 : 0) * rs);
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = vr[r * (rs / 4)];
    };
    float n[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h][0] = n[h][1] = 0.0f;
    __half2 cur[4], nxt[4];
    if (ng > 0) load(0, cur);
    for (int g = 0; g < ng; ++g) {
        float num[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) num[h][0] = num[h][1] = 0.0f;
        for (int c = g; c < nch; c += 16) {
            float a[G][2];
#pragma unroll
            for (int h = 0; h < G; ++h) a[h][0] = a[h][1] = 0.0f;
#pragma unroll 2
            for (int b = 0; b < 8; ++b) {   // entry c * 8 + b: keys 4 b .. 4 b + 3 of the chunk
                // the next entry: the rest of this chunk, chunk c + 16, or the next g's first chunk (g + 1)
                const int cn = b < 7 ? c : c + 16 < nch ? c + 16 : g + 1, bn = b < 7 ? b + 1 : 0;
                if (cn < nch && (b < 7 || c + 16 < nch || g + 1 < ng)) load(cn * 8 + bn, nxt);
#pragma unroll
                for (int h0 = 0; h0 < G; h0 += 2) {
                    qs_f4 y[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) y[j] = *(const QS_CAS qs_f4 *) (ep + (h0 + j) * QS_KEYS + c * 32 + b * 4);
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 f = __half22float2(cur[k]);
                            const float yk = y[j][k];
                            a[h0 + j][0] += yk * f.x;
                            a[h0 + j][1] += yk * f.y;
                        }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) cur[k] = nxt[k];
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                num[h][0] += wp[h * QS_LDW + c] * a[h][0];
                num[h][1] += wp[h * QS_LDW + c] * a[h][1];
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) { n[h][0] += num[h][0]; n[h][1] += num[h][1]; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t o = (r0 + h) * HD + d + i;
            out[o] = (n[h][i] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[o])));
        }
}

// k_qs_v6 (G9_QSV_ASM, default 1): k_qs_v2 for map == nullptr, nkv == 2, KB % 8 == 0, with its chunk loop
// hand-scheduled in one inline-asm block (qsv_asm.inc, generated by qsv_asm.py). k_qs_v2 waited for each entry's scalar
// loads right after asking for them (lgkmcnt(0)) and for its V one entry later (vmcnt(0)): V now comes a chunk ahead in a
// ring (entry b's 4 VGPRs take entry b of the next chunk once summed), the softmax values half an entry ahead in
// double-buffered SGPRs, the list ids two chunks ahead. The same sums in the same order (the v_fma_mix_f32 / v_fmac_f32 /
// v_add_f32 the compiler emits for k_qs_v2), so the same bits. Isolated, 512 queries over 80K rows: 1.83 -> 1.42 ms.
#include "qsv_asm.inc"
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(2, 2))) k_qs_v6(const uint8_t * __restrict__ V, const int * __restrict__ sel, int ldsel, int KB,
        const float * __restrict__ ei, const float * __restrict__ wd, const float * __restrict__ gate, float * __restrict__ out, int nkv, int nh) {
    constexpr int G = 8, HD = 256, RB = 512;
    const int qd = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), l = threadIdx.x % 64, kvh = blockIdx.y, qq = blockIdx.z, d = qd * 128 + 2 * l;
    const QS_CAS int * ls = (const QS_CAS int *) (sel + (int64_t) qq * ldsel);
    const int64_t r0 = (int64_t) qq * nh + kvh * G;
    const float * ep = ei + r0 * QS_KEYS;
    const QS_CAS float * wp = (const QS_CAS float *) (wd + r0 * QS_LDW);
    const uint8_t * S = V + kvh * RB;
    const int nf = ls[KB], tail = ls[KB + 2], idt = ls[KB + 1], nch = (nf * 4 + tail + 31) / 32, ng = min(16, nch);
    const int nfx = nf + (tail > 0 ? 1 : 0), kb8 = KB - 8, rs4 = 4 * nkv * RB, voff = qd * 256 + 4 * l;
    float n[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) n[h][0] = n[h][1] = 0.0f;
    if (ng > 0) {
        const uint64_t e64 = (uint64_t) ep, w64 = (uint64_t) wp, l64 = (uint64_t) ls, s64 = (uint64_t) S;
        G9_QSV_CHUNKS(n, (uint32_t) e64, (uint32_t) (e64 >> 32), (uint32_t) w64, (uint32_t) (w64 >> 32), (uint32_t) l64, (uint32_t) (l64 >> 32),
                      (uint32_t) s64, (uint32_t) (s64 >> 32), nf, nfx, idt, nch, ng, kb8, rs4, voff);
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t o = (r0 + h) * HD + d + i;
            out[o] = (n[h][i] / wp[h * QS_LDW + 65]) * (1.0f / (1.0f + expf(-gate[o])));
        }
}

// k_qsa_score for a prompt group, without LDS: a wave = 64 blocks, QT queries as SGPR operands. The key comes in 16 pieces of 8
// dims, a piece used by all the tile's queries. Each sum runs over the dims in the same order: the same bits. Isolated, 64
// queries: 96 -> 47 us over 2.5K blocks, 734 -> 355 us over 25K (a 100K chat), 1430 -> 763 us over 50K (QT 4; 8 and 16: slower).
template <int NH, int QT, int BW>
__global__ void __launch_bounds__(64 * BW) k_qs_score(const float * __restrict__ qi, const __half * __restrict__ ip, float * __restrict__ sc,
                                                      int64_t ldsc, int nq, int t0, int P, float scale) {
    constexpr int DI = 128;
    const int qb = blockIdx.y * QT, j = blockIdx.x * 64 * BW + threadIdx.x;
    const int nqt = min(QT, nq - qb);
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    const uint4 * kp = (const uint4 *) ip + (int64_t) (j >> 6) * 1024 + (j & 63);   // piece-major (q4_ipu): piece u at kp[(u + gs) % 16 * 64]
    const int gs = (j >> 6) & 15;   // the same for the whole wave
    const QS_CAS float * qp = (const QS_CAS float *) (qi + (int64_t) qb * NH * DI);
    float d0[QT][NH], d1[QT][NH];
#pragma unroll
    for (int q = 0; q < QT; ++q)
#pragma unroll
        for (int h = 0; h < NH; ++h) d0[q][h] = d1[q][h] = 0.0f;
    uint4 kw = kp[gs * 64];
    qs_f8 y[NH];   // the next (piece, query)'s values are asked for while this one is summed: the empty asm ties the order
#pragma unroll
    for (int h = 0; h < NH; ++h) y[h] = *(const QS_CAS qs_f8 *) (qp + h * DI);
#pragma unroll
    for (int u = 0; u < DI / 8; ++u) {
        uint4 kn;
        if (u + 1 < DI / 8) kn = kp[((u + 1 + gs) & 15) * 64];
        float2 f[4];
        const __half2 * h2 = (const __half2 *) &kw;
#pragma unroll
        for (int e = 0; e < 4; ++e) f[e] = __half22float2(h2[e]);
#pragma unroll
        for (int q = 0; q < QT; ++q) {
            const int un = q + 1 < QT ? u : u + 1, qn = q + 1 < QT ? min(q + 1, nqt - 1) : 0;
            qs_f8 yn[NH];
            if (un < DI / 8) {
                asm volatile("" : "+s"(qp));
#pragma unroll
                for (int h = 0; h < NH; ++h) yn[h] = *(const QS_CAS qs_f8 *) (qp + (qn * NH + h) * DI + 8 * un);
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { d0[q][h] += y[h][2 * e] * f[e].x; d1[q][h] += y[h][2 * e + 1] * f[e].y; }
                asm volatile("" : "+v"(d0[q][h]), "+v"(d1[q][h]), "+s"(qp), "+v"(kp));
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) y[h] = yn[h];
        }
        kw = kn;
    }
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q >= nqt || j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) s += fmaxf(d0[q][h] + d1[q][h], 0.0f);
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}
