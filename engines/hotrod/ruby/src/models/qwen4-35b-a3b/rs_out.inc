// Row split (G9_RSPLIT): the GDN and attention output matrices (ssm_out, attn_output) cut across the two cards.
// Included at the end of qwen35.hip (inside namespace g9). G9_RS_OUT=0: the v2 path (join the inputs, every row on both cards).
//
// v2: k_rs_join puts both cards' head outputs together, then each card runs the whole 4096 x 2048 Q8_0 matvec (k_mv_fast,
// 32 blocks of 8 waves). Here one launch a card does both, for one column:
//  1. each card puts its half of the input (q8_1, a superblock of 64 values a block) in host memory, a flag each;
//  2. each card computes only its half of the row groups (card r: row groups r n / 2 ..), every wave of k_mv_fast's block
//     as its own one-wave block, all of the wave's superblocks loaded at once (more reads in flight than k_mv_fast);
//     the superblocks whose input is on the other card wait for that card's flags (the weights are read meanwhile);
//  3. the last wave of a row group adds the 8 waves' sums in k_mv_fast's order, writes the 64 rows to t_ and to host
//     memory, raises a flag and copies the other card's row group with the same index.
// Each number is k_mv_fast's (the same products in the same order, the same sum of the waves), so t_ is the v2 t_ bit for
// bit on both cards. Each card reads half of the matrix: 4.45 of 8.9 MB a layer. Taken only where it applies (Q8_0 v4
// layout, 8 waves a row group (waves_for), 8 superblocks a wave, one column); else false and the v2 path runs.
//
// Exchange through TsComm::rb (pinned host memory, no peer copies): offsets past k_ffn's and k_ffn2's, in the half of
// rb that (seq >> 1) & 1 picks, so a card can be a launch ahead. Every wait has the TsComm deadline.

namespace rso {
constexpr int SW = 8;                                         // k_mv_fast's waves a row group for these matrices
constexpr int NJ = 8;                                         // superblocks a wave (K = 4096)
constexpr int RB = 98304;                                     // in a half of rb: k_ffn ends at 61440, k_ffn2 at 92672
constexpr int IN = RB, OUT = RB + 2048, FIN = RB + 6144, FOUT = RB + 7168;   // inputs (<= 64 superblocks), rows (<= 64 row groups), flags
static_assert(FOUT + 64 * TS_FS <= (1 << 17), "rs_out: past the half of rb");

struct Args {
    const uint8_t * W; size_t rgb;      // the whole matrix (mirrored on both cards), a row group's bytes
    const int * y;                      // this card's input, q8_1 blocks as ints (9 a block)
    float * out;                        // t_ (all rows on return)
    int card, nrgh, cw, nsl;            // row groups a card; values of a card's piece of the input; this card's superblocks
    int * mine; const int * other;      // rb of this card / the other card (device pointers of host memory)
    float * part; unsigned * cnt;       // VRAM: the waves' sums [row group][wave][64]; arrivals a row group
    int * err; unsigned long long lim;
};

// k_mv_fast's Fast<Q8_0>::block<BO> (mv_fast.inc) on a superblock in registers and one q8_1 block (LDS)
template <int B> static __device__ __forceinline__ uint32_t rd32w(const uint32_t (&w)[17]) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
template <int BO, int H = 0> static __device__ __forceinline__ void q8blk_h(const uint32_t (&w)[17], const int * yq, float dw, float & s) {
    if constexpr (H < 4) {
        int sumi = __builtin_amdgcn_sdot4((int) rd32w<BO + 2 + 8 * H>(w), yq[1 + 2 * H], 0, false);
        sumi = __builtin_amdgcn_sdot4((int) rd32w<BO + 6 + 8 * H>(w), yq[1 + 2 * H + 1], sumi, false);
        s += dw * q8_h2f((uint32_t) yq[0] & 0xFFFFu) * sumi;
        q8blk_h<BO, H + 1>(w, yq, dw, s);
    }
}
template <int BO> static __device__ __forceinline__ float q8blk(const uint32_t (&w)[17], const int * yq) {
    const float dw = q8_h2f((w[BO / 4] >> (8 * (BO % 4))) & 0xFFFFu);
    float s = 0.0f;
    q8blk_h<BO>(w, yq, dw, s);
    return s;
}

// a global superblock j of the input -> its card and its index there (the cards' pieces of cw values alternate)
static __device__ __forceinline__ int where(int j, int cw, int & card) {
    const int v = 64 * j, J = v / (2 * cw), wi = v % (2 * cw);
    card = wi / cw;
    return (J * cw + wi % cw) / 64;
}

__global__ void __launch_bounds__(64) k_rs_out(Args A, int seq) {
    const int lane = threadIdx.x, b = blockIdx.x, g = b / SW, w = b % SW, r = A.card;
    const int h = ((seq >> 1) & 1) << 17;
    int * mine = A.mine + h; const int * other = A.other + h;
    __shared__ int yl[NJ * 18];
    // 1. this card's superblock b of the input to host memory, then its flag
    if (b < A.nsl) {
        if (lane < 18) mine[IN + b * 18 + lane] = A.y[b * 18 + lane];
        __threadfence_system();
        if (lane == 0) __hip_atomic_store(mine + FIN + b * TS_FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    // 2. the wave's weights: superblocks w, w + 8, .. of row group rg (k_mv_fast's wave w of block rg)
    const int rg = r * A.nrgh + g;
    const uint8_t * base = A.W + (size_t) rg * A.rgb;
    uint32_t wv[NJ][17];
#pragma unroll
    for (int m = 0; m < NJ; ++m) q8v4_load(base + (size_t) (w + SW * m) * 17 * 256, lane, wv[m]);
    // 3. their inputs into LDS: this card's from VRAM, the other card's from host memory once flagged
    {
        int c = r, l = 0;
        if (lane < NJ) l = where(w + SW * lane, A.cw, c);
        bool done = lane >= NJ || c == r;
        const unsigned long long t0 = wall_clock64();
        while (true) {
            if (!done) done = __hip_atomic_load(other + FIN + l * TS_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq >= 0;
            if (__all(done)) break;
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { if (lane == 0) *(volatile int *) A.err = seq; break; }
        }
    }
    __threadfence_system();
    for (int q = lane; q < NJ * 18; q += 64) {
        int c; const int l = where(w + SW * (q / 18), A.cw, c);
        yl[q] = c == r ? A.y[l * 18 + q % 18] : other[IN + l * 18 + q % 18];
    }
    __syncthreads();
    // 4. k_mv_fast's products in its order (fast_sb: block 0 then block 1 of each superblock, superblocks in order)
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < NJ; ++m) {
        acc += q8blk<0>(wv[m], yl + m * 18);
        acc += q8blk<34>(wv[m], yl + m * 18 + 9);
    }
    // 5. the row group's last wave: the waves' sums in k_mv_fast's order -> t_ and the other card; then the other card's rows
    float * pp = A.part + (size_t) g * SW * 64;
    pp[w * 64 + lane] = acc;
    __threadfence();
    unsigned old = 0;
    if (lane == 0) old = atomicAdd(A.cnt + g, 1u);
    old = __shfl(old, 0, 64);
    if (old % SW != SW - 1) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    float s = 0.0f;
    for (int k = 0; k < SW; ++k) s += pp[k * 64 + lane];
    A.out[rg * 64 + lane] = s;
    mine[OUT + g * 64 + lane] = __float_as_int(s);
    __threadfence_system();
    if (lane == 0) __hip_atomic_store(mine + FOUT + g * TS_FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    {
        const unsigned long long t0 = wall_clock64();
        while (true) {
            const int f = lane == 0 ? __hip_atomic_load(other + FOUT + g * TS_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : seq;
            if (__all(f - seq >= 0)) break;
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { if (lane == 0) *(volatile int *) A.err = seq; break; }
        }
    }
    __threadfence_system();
    A.out[((r ^ 1) * A.nrgh + g) * 64 + lane] = __int_as_float(other[OUT + g * 64 + lane]);
}

// mv.hip's waves_for: k_mv_fast's waves a row group for this matrix
static int waves(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
    const int64_t want = (target + L.rgf() - 1) / L.rgf();
    int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, want));
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    if (tv > 0) S = std::min(tv, 8);
    S = std::min<int64_t>(S, std::max<int64_t>(1, L.nsb()));
    return (int) S;
}

// a card's scratch (VRAM), by device
struct Scr { float * part = nullptr; unsigned * cnt = nullptr; };
static Scr scratch(int dev, hipStream_t s) {
    static std::mutex mu;
    static std::map<int, Scr> by;
    std::lock_guard<std::mutex> lk(mu);
    Scr & x = by[dev];
    if (!x.part) {
        G9_CK(hipMalloc((void **) &x.part, (size_t) 64 * SW * 64 * 4));
        G9_CK(hipMalloc((void **) &x.cnt, 64 * 4));
        G9_CK(hipMemsetAsync(x.cnt, 0, 64 * 4, s));
    }
    return x;
}
} // namespace rso

// G9_RS_OUT=1 (default 0): the output matrix of layer il's GDN (gdn) or attention on this card's half of the rows, the input and
// output halves exchanged inside the launch; t_ as out_gdn / out_attn leave it. false: not applicable (nothing run)
bool Qwen35::rs_out(int il, int nt, bool gdn) {
    static const bool on = getenv("G9_RS_OUT") && atoi(getenv("G9_RS_OUT")) != 0;
    static const bool generic = getenv("G9_GENERIC") != nullptr;   // mv.hip's g_generic: k_mv_q8, not k_mv_fast
    if (!on || generic || !rs_ || !comm_ || nt != 1) return false;
    const DevMat & W = M(L(il, gdn ? "ssm_out.weight" : "attn_output.weight"));
    const V4Layout & Lw = W.L;
    const int Kl = gdn ? c_.ssm_inner : c_.n_head * c_.head_dim, cw = gdn ? c_.key_dim() : Kl;
    if (Lw.type != GGML_TYPE_Q8_0 || Lw.row || Lw.cut != 1 || Lw.n_mat != 1 || Lw.W != 17 || Lw.K != 2 * (int64_t) Kl || Lw.rem ||
        Lw.nsb_full != Lw.K / 64 || Lw.nsb_full != rso::SW * rso::NJ || Lw.N != Lw.n_rg * 64 || Lw.n_rg % 2 || Lw.n_rg / 2 > 64 ||
        cw <= 0 || cw % 64 || Kl % cw || Kl / 64 > 64 || Kl / 64 > Lw.n_rg / 2 * rso::SW || rso::waves(Lw) != rso::SW) return false;
    const void * y = q8b_.p;
    if (!gdn) {   // the attention heads' fp32 output: this card's half quantised here (32-value blocks: v2's blocks of the joined row)
        quantize_q8_1(ao_.as<float>(), q8_.p, Kl, 1, st_);
        q8_src_ = nullptr;
        y = q8_.p;
    }
    part(gdn ? PGDN : PATT);
    const int r = ts_rank_;
    TsComm & C = *comm_;
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    const rso::Scr S = rso::scratch(dev, st_);
    rso::Args A{};
    A.W = W.mat(0); A.rgb = Lw.rg_bytes; A.y = (const int *) y; A.out = t_.as<float>();
    A.card = r; A.nrgh = (int) (Lw.n_rg / 2); A.cw = cw; A.nsl = Kl / 64;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.part = S.part; A.cnt = S.cnt; A.err = C.derr[r]; A.lim = C.limit[r];
    const int seq = (int) (C.seq2[r] + 1);
    C.seq2[r] += 2;
    rso::k_rs_out<<<A.nrgh * rso::SW, 64, 0, st_>>>(A, seq);
    return true;
}
