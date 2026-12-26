#include "r19.h"

namespace g9 {

// SGPRs start at s36: s32 is the stack pointer, reserved by the compiler.
// A wave per 64 rows, 32 complete Q8_0 pairs.
// Each bank is four quads and one dword. Only the GLOBAL reads count toward
// vmcnt. Keep both banks and their consumers inside one asm, including the
// drain, so register allocation cannot copy or spill a pending load.
#define R19_LOAD(r0,r1,r2,r3,r4) \
    "global_load_dwordx4 " r0 ", %[a], %[p] glc slc\n" \
    "global_load_dwordx4 " r1 ", %[a], %[p] offset:1024 glc slc\n" \
    "global_load_dwordx4 " r2 ", %[a], %[p] offset:2048 glc slc\n" \
    "global_load_dwordx4 " r3 ", %[a], %[p] offset:3072 glc slc\n" \
    "global_load_dword "   r4 ", %[b], %[p] glc slc\n" \
    "v_add_u32_e32 %[a], %[step], %[a]\nv_add_u32_e32 %[b], %[step], %[b]\n"
#define R19_A R19_LOAD("v[0:3]", "v[4:7]", "v[8:11]", "v[12:15]", "v16")
#define R19_B R19_LOAD("v[17:20]", "v[21:24]", "v[25:28]", "v[29:32]", "v33")
#define R19_Y \
    "s_add_u32 s55, s54, 64\ns_load_dwordx16 s[36:51], %[y], s54\ns_load_dwordx2 s[52:53], %[y], s55\n"
#define R19_ALIGN(d,h,l) "v_alignbyte_b32 v" #d ", v" #h ", v" #l ", 2\n"
#define R19_DOT(d,x,y,z) "v_dot4_i32_i8 v" #d ", v" #x ", s" #y ", " #z "\n"
#define R19_SCALE(i) "v_cvt_f32_i32_e32 v" #i ", v" #i "\nv_mul_f32_e32 v" #i ", v44, v" #i "\n"
// Fast<Q8_0>::block, including the leading +0 and the separate (dw * dy)
// and (* sumi) roundings. Add the two 32-element blocks in storage order.
#define R19_ADD(c) \
    R19_SCALE(45) R19_SCALE(46) R19_SCALE(47) R19_SCALE(48) \
    "v_add_f32_e32 v45, 0, v45\nv_add_f32_e32 v45, v45, v46\n" \
    "v_add_f32_e32 v45, v45, v47\nv_add_f32_e32 v45, v45, v48\n" \
    "v_add_f32_e32 %[c" #c "], %[c" #c "], v45\n"
#define R19_COL(c,i,j,k,l,m,n,o,p) \
    ".if %[nt] > " #c "\n" \
    "s_waitcnt lgkmcnt(0)\nv_cvt_f32_f16_e32 v44, s36\n" \
    R19_DOT(45,35,37,0) R19_DOT(46,37,39,0) R19_DOT(47,39,41,0) R19_DOT(48,41,43,0) \
    "v_mul_f32_e32 v44, v34, v44\n" \
    R19_DOT(45,36,38,v45) R19_DOT(46,38,40,v46) R19_DOT(47,40,42,v47) R19_DOT(48,42,44,v48) \
    R19_ADD(c) \
    "v_cvt_f32_f16_e32 v44, s45\n" \
    R19_DOT(45,i,46,0) R19_DOT(46,k,48,0) R19_DOT(45,j,47,v45) \
    "v_mul_f32_e32 v44, v43, v44\n" \
    ".if " #c " == 0\ns_waitcnt vmcnt(6)\n.endif\n" \
    R19_DOT(47,m,50,0) R19_DOT(48,o,52,0) R19_DOT(46,l,49,v46) R19_DOT(47,n,51,v47) \
    ".if " #c " == 0\ns_waitcnt vmcnt(5)\n.endif\n" \
    R19_DOT(48,p,53,v48) \
    ".if %[nt] > (" #c "+1)\ns_add_u32 s54, s54, 2304\n" R19_Y ".endif\n" \
    R19_ADD(c) ".endif\n"
// First scale in word 0 low, second in word 8 high. Only the first block's
// bytes need joining. Reuse its eight decoded words across all columns.
#define R19_USE(a,b,c,d,e,f,g,h,i,...) \
    "s_mov_b32 s54, s56\n" R19_Y \
    "s_waitcnt vmcnt(9)\nv_cvt_f32_f16_e32 v34, v" #a "\n" \
    R19_ALIGN(35,b,a) R19_ALIGN(36,c,b) R19_ALIGN(37,d,c) \
    "s_waitcnt vmcnt(8)\n" \
    R19_ALIGN(38,e,d) R19_ALIGN(39,f,e) R19_ALIGN(40,g,f) R19_ALIGN(41,h,g) \
    "s_waitcnt vmcnt(7)\n" R19_ALIGN(42,i,h) \
    "v_lshrrev_b32_e32 v43, 16, v" #i "\nv_cvt_f32_f16_e32 v43, v43\n" \
    R19_COL(0,__VA_ARGS__) R19_COL(1,__VA_ARGS__) R19_COL(2,__VA_ARGS__) R19_COL(3,__VA_ARGS__) \
    R19_COL(4,__VA_ARGS__) R19_COL(5,__VA_ARGS__) R19_COL(6,__VA_ARGS__) R19_COL(7,__VA_ARGS__) \
    "s_add_u32 s56, s56, 72\n"

template <int NT>
__global__ void __launch_bounds__(64) k_mv_r19_head(const uint8_t * __restrict__ W, const void * __restrict__ y,
        float * __restrict__ out, int64_t os, unsigned pitch, unsigned step) {
    static_assert(NT >= 1 && NT <= 8 && QK8 == 32 && Q8_BYTES == 36);
    const unsigned lane = threadIdx.x, base = blockIdx.x * pitch;
    unsigned a = base + lane * 16, b = base + 4096 + lane * 4;
    float c[8] = {};
    asm volatile(
        "s_mov_b32 s56, 0\n" R19_A "1:\n" R19_B
        R19_USE(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)
        // No younger A on the last iteration. Drain B before reusing its consumer.
        "s_cmp_eq_u32 s56, 2232\ns_cbranch_scc1 2f\n" R19_A "s_branch 3f\n"
        "2:\ns_waitcnt vmcnt(0)\n3:\n"
        R19_USE(17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33)
        "s_cmp_lt_u32 s56, 2304\ns_cbranch_scc1 1b\n"
        : [a]"+&v"(a), [b]"+&v"(b),
          [c0]"+&v"(c[0]), [c1]"+&v"(c[1]), [c2]"+&v"(c[2]), [c3]"+&v"(c[3]),
          [c4]"+&v"(c[4]), [c5]"+&v"(c[5]), [c6]"+&v"(c[6]), [c7]"+&v"(c[7])
        : [p]"s"(W), [y]"s"(y), [step]"s"(step), [nt]"n"(NT)
        : "scc","memory",
          "s36","s37","s38","s39","s40","s41","s42","s43","s44","s45","s46","s47","s48","s49","s50","s51",
          "s52","s53","s54","s55","s56",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16",
          "v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","v32","v33",
          "v34","v35","v36","v37","v38","v39","v40","v41","v42","v43","v44","v45","v46","v47","v48");
#pragma unroll
    for (int t = 0; t < NT; ++t) out[t * os + blockIdx.x * 64 + lane] = 0.0f + c[t]; // S=1 reduction
}
#undef R19_USE
#undef R19_COL
#undef R19_ADD
#undef R19_SCALE
#undef R19_DOT
#undef R19_ALIGN
#undef R19_Y
#undef R19_B
#undef R19_A
#undef R19_LOAD

static bool r19_is_head(const V4Layout & L) {
    static const char * const v = getenv("G9_R19_HEAD");
    static const bool on = v && !strcmp(v, "1");
    return on && L.type == GGML_TYPE_Q8_0 && !L.row && !L.r11 && L.cut == 1 && L.n_mat == 1 &&
        (L.N == 98304 || L.N == 248320) && L.n_rg * 64 == L.N && L.K == 2048 && L.bs == 34 && L.W == 17 &&
        !L.rem && L.nsb_full == 32 && L.rg_bytes == 32 * 4352;
}

bool r19_head(const DevMat & W, const void * y, float * out, int64_t os, int nt, size_t sm, hipStream_t s) {
    if (!r19_is_head(W.L)) return false;
#define R19_HEAD(N) case N: k_mv_r19_head<N><<<(unsigned) W.L.n_rg, 64, sm, s>>>(W.d, y, out, os, 32 * 4352, 4352); return true
    switch (nt) {
        R19_HEAD(1); R19_HEAD(2); R19_HEAD(3); R19_HEAD(4); R19_HEAD(5); R19_HEAD(6); R19_HEAD(8);
        default: return false;
    }
#undef R19_HEAD
}

// The reduced draft vocabulary aliases the trunk's first 1536 groups. Copy
// whole superblocks once, leaving the full projection and all other readers alone.
__global__ void __launch_bounds__(256) k_r19_jmajor(const uint4 * __restrict__ src, uint4 * __restrict__ dst) {
    const unsigned g = blockIdx.x, j = blockIdx.y;
    for (unsigned i = threadIdx.x; i < 272; i += 256) dst[(j * 1536 + g) * 272 + i] = src[(g * 32 + j) * 272 + i];
}

bool r19_draft(const DevMat & W, const void * y, float * out, DevBuf & cache, const uint8_t * & source, hipStream_t s) {
    if (W.L.N != 98304 || !r19_is_head(W.L) || !r19_draft_allowed(W.L)) return false;
    if (!source) {
        hipStreamCaptureStatus status;
        G9_CK(hipStreamIsCapturing(s, &status));
        if (status != hipStreamCaptureStatusNone) return false;
        constexpr size_t bytes = 1536u * 32 * 4352;
        size_t free_bytes, total;
        G9_CK(hipMemGetInfo(&free_bytes, &total));
        source = W.d; // immutable for this model, try only once
        if (free_bytes < bytes + (64u << 20)) return false;
        void * p = nullptr;
        const hipError_t e = hipMalloc(&p, bytes);
        if (e == hipErrorOutOfMemory) { (void) hipGetLastError(); return false; }
        G9_CK(e);
        cache.p = p; cache.n = bytes;
        k_r19_jmajor<<<dim3(1536, 32), 256, 0, s>>>((const uint4 *) W.d, cache.as<uint4>());
        G9_CK(hipGetLastError());
    }
    if (!cache.p || source != W.d) return false;
    k_mv_r19_head<1><<<1536, 64, r19_lds(4, 64, 0, 256), s>>>(cache.as<uint8_t>(), y,
        out, W.L.N, 4352, 1536 * 4352);
    return true;
}

} // namespace g9
