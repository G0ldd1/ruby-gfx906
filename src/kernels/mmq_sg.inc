// k_mmq_sg (G9_MMQ_SG, default 1; 0: k_mmq_pf for every shape): the Q8_0 v4 prompt GEMM with lane = row and the
// activations in SGPRs, no LDS. A wave: the 64 rows of one v4 row group x 32 tokens; a block: 4 waves on 4 consecutive
// row groups and the same 32 tokens (they read the same activation words through one CU's scalar cache). The k loop is
// one generated asm block (mmq_sg_asm.py, which explains the schedule). Per output the arithmetic is k_mmq_pf's, with the
// same k range per split (kc): bit-identical outputs and partial sums.
// Why: at the 190 W cap k_mmq_pf holds ~1400 MHz; the same dot4/cvt/mul/fma per output with one operand from an SGPR and
// no LDS traffic costs less energy, so this kernel holds ~1580 MHz. Isolated, 190 W, T 1920: N 12288 K 2048 -12.7 %,
// N 9216 -11.8 %, N 8192 K 256 -10 %, N 2048 -3.9 %; N 1024 (+25 %: 240 blocks on 180 slots) and the split-K N 384
// (+27 %) stay on k_mmq_pf (launch: N >= 2048, no split-K).
// Block order: groups of 8 row blocks, the token tiles inside a group (a group's weights and the tiles' activations
// stay in L2): -12 % kernel time against plain token-fastest order. Block order only: same bits.
// SUB: weights with integer sub-scales (k_q4s) and an activation scale per 64 k: K % 256 == 0, no split-K. Its activations
// lie tile by tile in the order of the k loop (k_qx64), and the groups are 2 row blocks: together -14 to -20 % kernel time
// (MI50, 200 W cap, T 2048), the same bits. Either one alone: 0 to -13 %.
// A second loop adds the mins (k_q4s's wm, k_xs16's xm and mf, mq columns): fp16 pairs in fp32 sums (v_dot2_f32_f16), the
// acc in units of 1 / mf[t], a power of two. As a GEMM of their own in fp32 they took 1.7 times as long.
#include "mmq_sg_asm.inc"
#include "mmq_sgs_asm.inc"
#include "mmq_sgm_asm.inc"
template <bool SUB = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3, 3), amdgpu_num_vgpr(84)))
k_mmq_sg(const int8_t * __restrict__ xq, const float * __restrict__ xd, SplitOut so, int N, int K, int T, int kc,
         float * __restrict__ part, Q8Src q8, const uint8_t * __restrict__ wm = nullptr, const uint32_t * __restrict__ xm = nullptr,
         const float * __restrict__ mf = nullptr, int mq = 0) {
    constexpr int TB = 32, GM = SUB ? 2 : 8;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int L = blockIdx.x + blockIdx.y * gridDim.x, per = GM * gridDim.x, g = L / per, rem = L % per;
    const int gm = min(GM, (int) gridDim.y - g * GM), rb = g * GM + rem % gm, tt = rem / gm;
    const int n0 = (rb * 4 + wave) * 64, t0 = tt * TB, nt = min(TB, T - t0);
    if (n0 >= N) return;   // the whole wave (no barriers)
    // the wave's matrix, from n0 (uniform). The launch requires every matrix start c0 % 128 == 0, so a 64-row group is
    // in one matrix; a clamped row (n0 + lane >= N) reads its lane of the last group and is not stored (k_mmq_pf)
    const uint8_t * wb = q8.base[0];
    size_t rgb = q8.rg_bytes[0];
    int64_t c0 = 0;
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < q8.n && n0 >= q8.c0[m]) { wb = q8.base[m]; rgb = q8.rg_bytes[m]; c0 = q8.c0[m]; }
    const int nr = (int) (min(n0 + lane, N - 1) - c0);
    const uint32_t wo = (uint32_t) ((size_t) (nr / 64) * rgb + 16 * lane);   // < 4 GiB: checked at launch
    const uint32_t wot = wo + 4096 - 12 * lane;   // the lane's tail word
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    typedef int i4v __attribute__((ext_vector_type(4)));
    const uint64_t wa = (uint64_t) (uintptr_t) wb;
    const i4v rw = {(int) (uint32_t) wa, (int) (uint32_t) (wa >> 32), -1, 0x00020000};   // raw buffer resource (gfx9)
    const uint32_t ns = (uint32_t) ((ke - kb) / 64);   // superblocks, even (kc % 128 == 0)
    uint32_t sw = (uint32_t) (kb / 64) * 4352u, cnt = ns;
    const uint32_t swl = (uint32_t) (kb / 64 + ns - 1) * 4352u;
    // activations: the tile's first token; byte offsets of token t, k: t K + k (quants), t K / 8 + k / 8 (scales):
    // < 2^31, checked at launch
    const uint64_t yq = (uint64_t) (uintptr_t) (xq + (size_t) t0 * K), yd = (uint64_t) (uintptr_t) (xd + (size_t) t0 * (K / (SUB ? 64 : 32)));
    const uint32_t kq = (uint32_t) K, kd = (uint32_t) K / 8;
    uint32_t koq = (uint32_t) kb, kod = (uint32_t) kb / 8, oqm = (uint32_t) (nt - 1) * kq + koq, odm = (uint32_t) (nt - 1) * kd + kod;
    uint32_t oq, od;
    // the L2 prefetch's per-lane token offset (lane % 32: the tile's tokens, clamped) and its last k
    // SUB: the line's offset in the next superblock's 2048 bytes, and in the tile's last one
    const uint32_t ptb = SUB ? (uint32_t) (lane % 32) * 64 + 2048 : (uint32_t) min(lane % 32, nt - 1) * kq;
    const uint32_t ptm = SUB ? (uint32_t) (lane % 32) * 64 + (uint32_t) (K - 64) * 32 : ptb + (uint32_t) (ke - 64);
    float acc[TB] = {};
    if constexpr (SUB) G9_MMQ_SGS_ASM(acc);
    else G9_MMQ_SG_ASM(acc);
    if constexpr (SUB) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] *= mf[min(t0 + t, T - 1)];
        const uint64_t ma = (uint64_t) (uintptr_t) wm, yq = (uint64_t) (uintptr_t) (xm + (size_t) t0 * (mq / 2));
        const i4v rw = {(int) (uint32_t) ma, (int) (uint32_t) (ma >> 32), -1, 0x00020000};
        uint32_t sw = 0, cnt = (uint32_t) mq / 32, oq = 0;   // 32 columns a step: 4096 bytes of wm, 2048 of xm
        const uint32_t swl = (cnt - 1) * 4096, wmo = (uint32_t) (nr / 64) * (cnt * 4096) + 16 * lane;
        const uint32_t ptb = (uint32_t) (lane % 32) * 64 + 2048 - 128, ptm = (uint32_t) (lane % 32) * 64 + swl / 2;   // oq is 2 tokens ahead
        G9_MMQ_SGM_ASM(acc);
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] *= 1.0f / mf[min(t0 + t, T - 1)];
    }
    const int n = n0 + lane;
    if (n >= N) return;
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N + n;
#pragma unroll
        for (int t = 0; t < TB; ++t) if (t < nt) pz[(int64_t) (t0 + t) * N] = acc[t];
        return;
    }
    float * yb = so.y[0];   // the output of row n, as k_mmq_pf finds it
    int64_t d0 = 0, d1 = so.c0[1];
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < so.n && n >= so.c0[m]) { yb = so.y[m]; d0 = so.c0[m]; d1 = so.c0[m + 1]; }
    float * y = yb + (n - d0);
#pragma unroll
    for (int t = 0; t < TB; ++t) if (t < nt) y[(int64_t) (t0 + t) * (d1 - d0)] = acc[t];
}
