// GDN decode head, column-split and with the row split's output exchange inside (G9_RS_GDN=1; default off until it is
// measured bit-identical: unset or 0 is the v2 path, k_gdn_head then k_rs_join). Included by qwen35.hip just before Qwen35::layer_gdn (inside namespace g9).
//
// v2 runs k_gdn_head as one 512-thread block a v head: 32 blocks on one card, 16 a card with G9_RSPLIT, on 60 CUs, and
// each block streams its head's whole 128 x 128 state (64 KiB in, 64 KiB out) through one CU. Here a head's 128 state
// columns are cut over P blocks (P = 4 for 16 heads, 2 for 32: H P = 64 blocks, every CU busy):
//  - every block of a head repeats steps 1-3 (alpha / beta, conv + silu, l2norm: the same values, so the same math);
//    only block 0 of the head writes the conv window;
//  - step 4 runs on the block's SV / P columns, each column with k_gdn_head's lanes, order and formulas;
//  - the head's outputs go through a global scratch; the last of its P blocks to finish (a counter) reads all SV of
//    them and does step 5 (gated rms norm + q8_1) exactly as k_gdn_head does;
//  - row split: the last head to finish does k_rs_join's work (nb = 1) in the same launch: its half to the host buffer
//    and to rsj_, the flag, the wait for the other card, the other half into rsj_. Same buffers, flags and sequence
//    numbers as TsComm::join, so it pairs with a k_rs_join on the other card as well.
// Bit-identical to v2: every number is computed by the same expression in the same order; only who computes it moves.
// G9_RS_GDN_P=1|2|4 forces P (1: no column split, only the fused exchange).
// G9_RS_GDN_J=0: the exchange stays a k_rs_join launch. Every global input is loaded at the start (v2 loads the conv
// window, z and the norm weight only when it gets to them); the cross-block values go through L2 (agent-scope atomics).

struct RsgJoin {
    int * dst; int64_t ds; int w, n, rank;
    int * mine; const int * other; int * fm; const int * fo; int seq; int * err; unsigned long long limit;
};

template <int SV, int BF, int P, bool JOIN, bool SW>
__global__ void __launch_bounds__(512) k_rsg_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * yq, int Hk, float eps, float scale,
        float * sog, unsigned * cnt, unsigned gen, RsgJoin J) {
    static_assert(!SW || P == 2, "the swap: two blocks a head");
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2], rab[8], rl[8];
    __shared__ int last;
    __shared__ block_q8_1 yl[JOIN ? SV / 32 : 1];   // JOIN: this block's q8_1 output (SW: the first SV / 64)
    const int h = blockIdx.x / P, pc = blockIdx.x % P;
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    constexpr int LPC = 16, CPP = 512 / LPC, CPB = SV / P, RPL = SV / LPC, NP = CPB / CPP;
    static_assert(CPB % CPP == 0, "a block's columns: whole passes");
    const int cb = pc * CPB;
    // the block's state rows (step 4's), loaded first: in flight during steps 1-3
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + t % LPC];
    }
    // everything else the block reads, loaded up front as well (v2 waits for each in turn): the conv window and
    // weights, z and the norm weight, dt and a. The same values, read earlier: the arithmetic below is unchanged.
    constexpr int KCC = 4;   // conv width (rs_gdn checks ssm_conv == 4)
    const int cpart = t / SV, cj = t % SV;
    const int ch = cpart == 0 ? hk * SV + cj : cpart == 1 ? key_dim + hk * SV + cj : 2 * key_dim + h * SV + cj;
    float win[KCC], cwv[KCC];
    if (t < 3 * SV) {
#pragma unroll
        for (int i = 0; i < KCC - 1; ++i) win[i] = sin[ch * (KCC - 1) + i];
        win[KCC - 1] = qkv[ch];
#pragma unroll
        for (int i = 0; i < KCC; ++i) cwv[i] = cw[ch * KCC + i];
    }
    constexpr int NO = SW ? SV / 2 : SV;   // the outputs whose gated norm this block computes (SW: its own columns)
    const int oc = SW ? pc * (SV / 2) + t : t;
    const float zz = t < NO ? z[h * SV + oc] : 0.0f, nwt = t < NO ? nw[oc] : 0.0f;
    const float dth = dt[h], sah = sa[h];
    // 1. alpha (threads 0..255), beta (threads 256..511): gdn_head_body's step 1
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const float2 u = *(const float2 *) (w + j); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * j);
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xq[i].qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) rab[wv] = p;
    }
    // 2. conv + silu (the window written by the head's block 0 only); 3. l2norm's sums straight from the conv output (the
    // values v2 reads back from sq / sk: thread t < 2 SV holds q[t] or k[t - SV] itself). Two barriers instead of six.
    float v = 0.0f;
    if (t < 3 * SV) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KCC; ++i) s += win[i] * cwv[i];
        const float o = s / (1.0f + expf(-s));
        if (cpart == 2) sv[cj] = o; else v = o;
        if (pc == 0 && (cpart == 2 || h < Hk)) {
#pragma unroll
            for (int i = 0; i < KCC - 1; ++i) sout[ch * (KCC - 1) + i] = win[i + 1];
        }
    }
    {
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) rl[wv] = s;
    }
    __syncthreads();
    if (t == 0 || t == 256) {
        float s = 0.0f;
        for (int w = t / 64; w < t / 64 + 4; ++w) s += rab[w];
        if (t == 0) { const float x = s + dth; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sah; }
        else gb[1] = 1.0f / (1.0f + expf(-s));
    }
    if (t < 2 * SV) {
        const int b0 = t < SV ? 0 : SV / 64;
        float ss = 0.0f;
        for (int i = 0; i < SV / 64; ++i) ss += rl[b0 + i];
        const float sc = rsqrtf(ss / SV + eps / SV);
        const float r = (v * sc) * (1.0f / sqrtf((float) SV));
        if (t < SV) sq[t] = r; else sk[t - SV] = r;
    }
    __syncthreads();
    // 4. the step on this block's columns: 16 lanes a column, 32 columns a pass
    {
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = cb + pp * CPP + t / LPC;
            float * row = S + ((int64_t) h * SV + col) * SV;
            float m[RPL];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = mm[pp][r];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) { if constexpr (P > 1 && !SW) __hip_atomic_store(sog + h * SV + col, at * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); else so[col] = at * scale; }
            if constexpr (P > 1 && !SW) {   // stored after the count below
#pragma unroll
                for (int r = 0; r < RPL; ++r) mm[pp][r] = m[r];
            } else {
#pragma unroll
                for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
            }
        }
    }
    if constexpr (P > 1 && !SW) {   // the head's last block to get here does step 5 on all SV outputs
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (P - 1);
            if (last) __hip_atomic_store(cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {   // the new state, written while the count is in flight
            float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + t % LPC] = mm[pp][r];
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (t < SV) so[t] = __hip_atomic_load(sog + h * SV + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // from L2, never a stale L1 line
    }
    __syncthreads();
    // 5. gated rms norm + q8_1: gdn_head_body's step 5. SW: each block's 64 columns are one of v2's two waves of the sum
    // of squares (lane l holds column 64 pc + l, the same butterfly); the two blocks swap their wave sums through L2 and
    // add them in v2's order, then each does its own 64 outputs.
    {
        const float v = t < NO ? so[oc] : 0.0f;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if constexpr (SW) {
            if (t == 0) {
                unsigned * fl = cnt + 64 + 2 * h;
                float * pt = (float *) (cnt + 192) + 2 * h;
                __hip_atomic_store(pt + pc, s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(fl + pc, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                const unsigned long long t0 = wall_clock64(), lim = J.limit ? J.limit : 100000000ull;
                while (__hip_atomic_load(fl + (pc ^ 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != gen) {
                    __builtin_amdgcn_s_sleep(1);
                    if (wall_clock64() - t0 > lim) { if (J.err) *(volatile int *) J.err = -1; break; }
                }
                const float o = __hip_atomic_load(pt + (pc ^ 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                red[0] = pc == 0 ? s : o; red[1] = pc == 0 ? o : s;
            }
        } else {
            if ((t & 63) == 0) red[wv] = s;
        }
        __syncthreads();
        if (t < NO) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float yi = (sc * v * nwt) * gdn_gate(zz);
            const int i = h * SV + oc;
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
            if constexpr (JOIN) {   // the same bytes in LDS, for the exchange below
                yl[t / 32].qs[t % 32] = q;
                if (t % 32 == 0) yl[t / 32].ds = make_half2(d, d * sum);
            }
        }
    }
    if constexpr (JOIN) {   // k_rs_join's work: each head puts its own ints out, the last head to finish raises the flag
        constexpr int NI = NO / 32 * 9;   // the block's ints of yq (packed [n][w] = the host buffer's layout)
        __syncthreads();
        if (t < NI) {
            const int i = (h * SV + (SW ? pc * NO : 0)) / 32 * 9 + t, v = ((const int *) yl)[t];
            J.mine[i] = v;
            J.dst[(i / J.w) * J.ds + J.rank * J.w + i % J.w] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + 63, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (gridDim.x / (SW ? 1 : P) - 1);
            if (last) __hip_atomic_store(cnt + 63, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence_system();
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        if (t == 0) {
            *(volatile int *) J.fm = J.seq;
            __threadfence_system();
            const volatile int * fo = J.fo;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = t; i < n4; i += 512) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
    }
}

static bool rs_gdn_on() {
    static const bool on = !getenv("G9_RS_GDN") || atoi(getenv("G9_RS_GDN")) != 0;   // on: rounds 3-8
    return on;
}

// layer il's GDN decode head (one column) + ssm_out into t_; false: not applicable, nothing run (the v2 path follows).
// Called from layer_gdn's fused branch (its conditions hold: row-layout alpha / beta of q8_0 / bf16 / f32, SV 128, conv <= 8).
static std::atomic<unsigned> rsg_gen_{0};   // the swap's generation: a new value every launch (both ranks' threads share it)

bool Qwen35::rs_gdn(int il, float * zp) {
    if (!rs_gdn_on() || split_) return false;   // layer split: its two groups in flight may share a card (the counters)
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    if (!gpf) return false;   // G9_GDN_PF=0 asks for v2's late state loads
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    if (c.ssm_conv != 4 || H > 63 || H < 1 || il < 0 || il >= c.n_layer_all) return false;
    static const int pe = getenv("G9_RS_GDN_P") ? atoi(getenv("G9_RS_GDN_P")) : 0;
    const int P = pe == 1 || pe == 2 || pe == 4 ? pe : H <= 16 ? 4 : H <= 32 ? 2 : 1;
    static const bool swe = !getenv("G9_RS_GDN_SW") || atoi(getenv("G9_RS_GDN_SW")) != 0;   // P 2: swap the two wave sums (0: last block does it)
    const bool sw = P == 2 && swe;
    // the exchange in the launch: TsComm::join's one-chunk, one-block case only (else the v2 join after it)
    const int KD = c.key_dim(), w = KD / 32 * 9, n = c.ssm_inner / KD;
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    static const bool jon = !getenv("G9_RS_GDN_J") || atoi(getenv("G9_RS_GDN_J")) != 0;   // 0: the exchange stays k_rs_join's
    const bool join = jon && rs_ && comm_ && KD % 32 == 0 && c.ssm_inner % KD == 0 && w % 4 == 0 && (size_t) n * w <= 2048 &&
                      (size_t) n * w <= TS_FLOATS && !(dma && (size_t) n * w * 4 >= dma);
    if (P == 1 && !join) return false;   // nothing gained over v2
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16, ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    // counters (64 a layer: one a head, [63] the exchange) and the heads' step outputs; counters go back to 0 after each use
    const size_t cb = (size_t) c.n_layer_all * 320 * 4, need = cb + (size_t) 8 * H * SV * 4;   // the verify's size too (rs_gdn_ver)
    if (rsg_.n < need) { rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 320;   // [64] counters, [128] swap flags, [128] swap sums
    float * sog = (float *) ((char *) rsg_.p + cb);
    RsgJoin J{};
    if (join) {
        const int r = ts_rank_;
        const uint32_t q = ++comm_->seq[r];
        const int slot = q & 1;
        J.dst = rsj_.as<int>(); J.ds = 2 * w; J.w = w; J.n = n; J.rank = r;
        J.mine = (int *) comm_->dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) comm_->dbuf[r][r ^ 1] + slot * TS_FLOATS;
        J.fm = comm_->fl(r, r, slot); J.fo = comm_->fl(r, r ^ 1, slot);
        J.seq = (int) q; J.err = comm_->derr[r]; J.limit = comm_->limit[r];
    }
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    float * cs = conv_[il].as<float>();
    const int p = n_past_ & 1;
#define RSG_K(BF, PP, JN, SWP) k_rsg_head<128, BF, PP, JN, SWP>
#define RSG_P(BF, JN) (P == 4 ? RSG_K(BF, 4, JN, false) : P == 2 ? (sw ? RSG_K(BF, 2, JN, true) : RSG_K(BF, 2, JN, false)) : RSG_K(BF, 1, JN, false))
#define RSG_J(BF) (join ? RSG_P(BF, true) : RSG_P(BF, false))
    auto * kern = ff32 ? RSG_J(2) : fbf ? RSG_J(1) : RSG_J(0);
#undef RSG_J
#undef RSG_P
#undef RSG_K
    kern<<<H * P, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), cs + p * half, cs + (p ^ 1) * half,
        Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV), sog, cnt, ++rsg_gen_, J);
    if (!join) { out_gdn(il, 1); return true; }
    part(PGDN);   // the exchange is inside the launch: counted as GDN
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    mv_q8(Wo, 0, rsj_.p, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, 1, st_);
    return true;
}

// G9_RS_GDN_VP (default 0 since the kmap of 18 Dec: Flash-Next row split, MTP 3, untraced 80.2 tok/s with it, 80.9 without;
// traced 13.72 vs 13.00 ms a token): 1 runs the fused verify (k_rsg_ver / k_rsg_ver2) at every P. Its state update compiled to
// fma(delta, k, eg m) at P 1 and 2 where scan_c and k_rsg_head have fma(eg, m, delta k): forward_n's columns then
// differed from decode() (Flash-Next, 24 heads a card: check-n 28 of 29). Pinned with fmaf; 0: P 4 only, the
// scan_c path at P 1 and 2 (as 7fa0578)
static bool rs_gdn_vp() { static const bool on = getenv("G9_RS_GDN_VP") && atoi(getenv("G9_RS_GDN_VP")) != 0; return on; }

// ---- the MTP / draft verify (layer_gdn_n's column path): k_gdn_pf_scan_c + k_gdn_pf_post + the row split's exchange in
// one launch, after k_gdn_pf_pre (unchanged). Block (h, pc) runs SV / P columns of head h over the nt tokens with
// k_gdn_pf_scan_c<.., DPP>'s lanes, order and sums (row16_sum), the state NOT written (k_gdn_commit advances it); the
// head's last block (a counter; the outputs through L2) does k_gdn_pf_post for every token: one 128-thread group a token,
// the same butterfly, sums and q8_1. JOIN: each head puts its own ints out, the last head raises the flag (as above).
template <int SV, int P, bool JOIN, int NTM>
__global__ void __launch_bounds__(512) k_rsg_ver(int nt, const float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, int Hk, int H, float scale,
        const float * __restrict__ z, int64_t zst, const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * yq, float eps,
        float * sog, unsigned * cnt, RsgJoin J) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, CPB = SV / P, NP = CPB / CPP, TPR = 512 / SV;   // TPR tokens a post round
    static_assert(CPB % CPP == 0 && SV == 128, "k_rsg_ver shape");
    __shared__ float lk[NTM][SV], lq[NTM][SV], lv[NTM][CPB], lg[NTM][2], sol[NTM][SV], red[2 * NTM];
    __shared__ block_q8_1 yl[JOIN ? NTM * SV / 32 : 1];
    __shared__ int last;
    const int h = blockIdx.x / P, pc = blockIdx.x % P, t = threadIdx.x, hk = h % Hk, lc = t % LPC, cb = pc * CPB;
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + lc];
    }
    constexpr int NR = (NTM + TPR - 1) / TPR;   // post rounds
    float zz[NR], nwt = nw[t % SV];
#pragma unroll
    for (int u = 0; u < NR; ++u) { const int tk = t / SV + TPR * u; zz[u] = tk < nt ? z[(int64_t) tk * zst + h * SV + t % SV] : 0.0f; }
    for (int i = t; i < nt * SV; i += 512) {
        const int tk = i / SV, j = i % SV;
        const int64_t o = ((int64_t) tk * Hk + hk) * SV + j;
        lk[tk][j] = ks[o]; lq[tk][j] = qs[o];
    }
    for (int i = t; i < nt * CPB; i += 512) lv[i / CPB][i % CPB] = vs[((int64_t) (i / CPB) * H + h) * SV + cb + i % CPB];
    if (t < 2 * nt) lg[t / 2][t % 2] = gs[((int64_t) (t / 2) * H + h) * 2 + t % 2];
    __syncthreads();
    for (int tt = 0; tt < nt; ++tt) {
        const float eg = expf(lg[tt][0]), be = lg[tt][1];
        float k[RPL], q[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) { k[r] = lk[tt][r * LPC + lc]; q[r] = lq[tt][r * LPC + lc]; }
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int cl = pp * CPP + t / LPC, col = cb + cl;
            const float v = lv[tt][cl];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += mm[pp][r] * k[r];
            kv = row16_sum(kv);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { mm[pp][r] = fmaf(eg, mm[pp][r], k[r] * delta); at += mm[pp][r] * q[r]; }   // scan_c's contraction, pinned (fma(delta, k, eg m) at P 1 and 2 before)
            at = row16_sum(at);
            if (lc == 0) {
                if constexpr (P > 1) __hip_atomic_store(sog + ((int64_t) tt * H + h) * SV + col, at * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                else sol[tt][col] = at * scale;
            }
        }
    }
    if constexpr (P > 1) {
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (P - 1);
            if (last) __hip_atomic_store(cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        for (int i = t; i < nt * SV; i += 512)
            sol[i / SV][i % SV] = __hip_atomic_load(sog + ((int64_t) (i / SV) * H + h) * SV + i % SV, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    // k_gdn_pf_post for (h, tk): thread t is column t % SV of token t / SV + TPR u
    const int c = t % SV, HS = H * SV;
    float vv[NR];
#pragma unroll
    for (int u = 0; u < NR; ++u) {
        const int tk = t / SV + TPR * u;
        vv[u] = tk < nt ? sol[tk][c] : 0.0f;
        float s = vv[u] * vv[u];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0 && tk < nt) red[tk * 2 + c / 64] = s;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NR; ++u) {
        const int tk = t / SV + TPR * u;
        if (tk >= nt) continue;   // a whole 128-thread group: the 32-lane shuffles stay inside it
        float ss = 0.0f;
        for (int k2 = 0; k2 < SV / 64; ++k2) ss += red[tk * 2 + k2];
        const float sc = rsqrtf(ss / SV + eps);
        const float yi = (sc * vv[u] * nwt) * gdn_gate(zz[u]);
        const int i = tk * HS + h * SV + c;
        y[i] = yi;
        float amax = fabsf(yi);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
        int sum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        block_q8_1 * bq = yq + i / 32;
        bq->qs[i % 32] = q;
        if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        if constexpr (JOIN) {
            block_q8_1 & lb = yl[tk * (SV / 32) + c / 32];
            lb.qs[c % 32] = q;
            if (c % 32 == 0) lb.ds = make_half2(d, d * sum);
        }
    }
    if constexpr (JOIN) {
        constexpr int NI = SV / 32 * 9;   // a token's ints of this head
        const int TI = HS / 32 * 9;       // a token's ints of all heads
        __syncthreads();
        for (int x = t; x < nt * NI; x += 512) {
            const int tk = x / NI, i = tk * TI + h * NI + x % NI, v = ((const int *) yl)[x];
            J.mine[i] = v;
            J.dst[(i / J.w) * J.ds + J.rank * J.w + i % J.w] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + 63, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (gridDim.x / P - 1);
            if (last) __hip_atomic_store(cnt + 63, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence_system();
        if (t == 0) {
            *(volatile int *) J.fm = J.seq;
            __threadfence_system();
            const volatile int * fo = J.fo;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        for (int i = t; i < n4; i += 512) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
    }
}

// layer il's verify (nt columns, after k_gdn_pf_pre): the fused scan + post (+ exchange) and ssm_out into t_; false:
// not applicable, nothing run (scan_c, post and out_gdn follow). G9_RS_GDN=1 and G9_RS_GDN_V (default 1) turn it on.
// G9_RS_GDN_V=3 (debug): k_rsg_ver runs without the exchange, its outputs (the step outputs in sog, y) are kept and false
// is returned, so scan_c + post + out_gdn run as usual; layer_gdn_n then compares (rsv_dbg_cmp) and prints what differs
struct RsvDbg { bool on = false; int il = 0, nt = 0, H = 0, SV = 0, P = 0; std::vector<float> so, y; long calls = 0, bad = 0; };
static thread_local RsvDbg g_rsv;
bool Qwen35::rs_gdn_ver(int il, int nt, const float * qs, const float * ks, const float * vs, const float * gs, const float * zp, int64_t zst) {
    static const bool von = !getenv("G9_RS_GDN_V") || atoi(getenv("G9_RS_GDN_V")) != 0;
    static const bool vdbg = getenv("G9_RS_GDN_V") && atoi(getenv("G9_RS_GDN_V")) == 3;
    if (!rs_gdn_on() || !von || split_ || !rs_) return false;   // row split only: on one card forward_n must match decode() (gate 1217-040401 check-n)
    const QwenConfig & c = c_;
    const int H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    constexpr int NTM = 8;
    if (SV != 128 || nt < 1 || nt > NTM || H > 63 || H < 1 || il < 0 || il >= c.n_layer_all || zst <= 0) return false;
    static const int pe = getenv("G9_RS_GDN_P") ? atoi(getenv("G9_RS_GDN_P")) : 0;
    // P 4 by default: P 2 and 1 (several column passes a block) gave other numbers than decode() on Qwen3.8-27B (24 heads a
    // card: check-n 28 of 29 columns, G9_RS_GDN_P=1 and =2 alike, 17 Dec); P 4 matched. Qwen4 (16 heads a card) had P 4 already.
    const int P = pe == 1 || pe == 2 || pe == 4 ? pe : 4;
    const int KD = c.key_dim(), w = KD / 32 * 9, n = nt * (c.ssm_inner / KD);
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    static const bool jon = !getenv("G9_RS_GDN_J") || atoi(getenv("G9_RS_GDN_J")) != 0;
    const bool join = !vdbg && jon && rs_ && comm_ && KD % 32 == 0 && c.ssm_inner % KD == 0 && w % 4 == 0 &&
                      (size_t) n * w <= TS_FLOATS && !(dma && (size_t) n * w * 4 >= dma);
    const size_t cb = (size_t) c.n_layer_all * 320 * 4, need = cb + (size_t) NTM * H * SV * 4;
    if (rsg_.n < need) { rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 320;
    float * sog = (float *) ((char *) rsg_.p + cb);
    RsgJoin J{};
    if (join) {
        const int r = ts_rank_;
        const uint32_t q = ++comm_->seq[r];
        const int slot = q & 1;
        J.dst = rsj_.as<int>(); J.ds = 2 * w; J.w = w; J.n = n; J.rank = r;
        J.mine = (int *) comm_->dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) comm_->dbuf[r][r ^ 1] + slot * TS_FLOATS;
        J.fm = comm_->fl(r, r, slot); J.fo = comm_->fl(r, r ^ 1, slot);
        J.seq = (int) q; J.err = comm_->derr[r]; J.limit = comm_->limit[r];
    }
#define RSV_K(PP, JN) k_rsg_ver<128, PP, JN, NTM>
#define RSV_P(JN) (P == 4 ? RSV_K(4, JN) : P == 2 ? RSV_K(2, JN) : RSV_K(1, JN))
    auto * kern = join ? RSV_P(true) : RSV_P(false);
#undef RSV_P
#undef RSV_K
    kern<<<H * P, 512, 0, st_>>>(nt, ssm_[il].as<float>(), qs, ks, vs, gs, Hk, H, 1.0f / sqrtf((float) SV), zp, zst,
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, c.eps, sog, cnt, J);
    if (vdbg) {
        G9_CK(hipStreamSynchronize(st_));
        g_rsv.on = true; g_rsv.il = il; g_rsv.nt = nt; g_rsv.H = H; g_rsv.SV = SV; g_rsv.P = P;
        g_rsv.so.resize((size_t) nt * H * SV); g_rsv.y.resize((size_t) nt * H * SV);
        if (P > 1) G9_CK(hipMemcpy(g_rsv.so.data(), sog, g_rsv.so.size() * 4, hipMemcpyDeviceToHost));
        G9_CK(hipMemcpy(g_rsv.y.data(), gn_.p, g_rsv.y.size() * 4, hipMemcpyDeviceToHost));
        return false;
    }
    if (!join) { out_gdn(il, nt); return true; }
    part(PGDN);
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    mv_q8(Wo, 0, rsj_.p, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, nt, st_);
    return true;
}

// ---- k_rsg_ver2: k_gdn_pf_pre folded in as well (q8_0 alpha / beta with nbE <= 64, conv width 4): one launch a layer for
// the whole GDN verify. Each block computes pre's steps for its head and all nt tokens itself (the head's P blocks
// repeat them; q / k depend on h % Hk only), spread over the block: a wave a dot (pre's dot lives in its wave 0, its
// other three waves add +0 in order: kept), a thread an (token, channel) of the conv, two waves a (token, q or k) for
// l2norm. The head's block 0 writes ks / vs / gs for k_gdn_commit (ks by the first Hk heads, as pre does).
template <int SV, int P, bool JOIN, int NTM>
__global__ void __launch_bounds__(512) k_rsg_ver2(int nt, const block_q8_1 * __restrict__ xq, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, int64_t qst, const float * __restrict__ sin, const float * __restrict__ cw, int key_dim,
        float * __restrict__ ksg, float * __restrict__ vsg, float * __restrict__ gsg, const float * __restrict__ S, int Hk, int H,
        float scale, const float * __restrict__ z, int64_t zst, const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * yq,
        float eps, float * sog, unsigned * cnt, RsgJoin J) {
    constexpr int KC = 4, LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, CPB = SV / P, NP = CPB / CPP, TPR = 512 / SV;
    static_assert(CPB % CPP == 0 && SV == 128, "k_rsg_ver2 shape");
    __shared__ float lk[NTM][SV], lq[NTM][SV], lv[NTM][SV], lg[NTM][2], sol[NTM][SV], red[2 * NTM], rab[NTM][2], rl[NTM][4];
    __shared__ block_q8_1 yl[JOIN ? NTM * SV / 32 : 1];
    __shared__ int last;
    const int h = blockIdx.x / P, pc = blockIdx.x % P, t = threadIdx.x, hk = h % Hk, lc = t % LPC, cb = pc * CPB, wv = t / 64, ln = t % 64;
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + lc];
    }
    constexpr int NR = (NTM + TPR - 1) / TPR;
    float zz[NR];
    const float nwt = nw[t % SV], dth = dt[h], sah = sa[h];
#pragma unroll
    for (int u = 0; u < NR; ++u) { const int tk = t / SV + TPR * u; zz[u] = tk < nt ? z[(int64_t) tk * zst + h * SV + t % SV] : 0.0f; }
    // pre 1: alpha / beta, dot d = (token d / 2, alpha or beta) on wave d % 8
    {
        const uint8_t * w = (ln < nbE) ? ((wv & 1) ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34 : nullptr;
        int wq[8] = {}; float d8 = 0.0f;
        if (w) {
            __half_raw hr; hr.x = *(const uint16_t *) w;
            d8 = __half2float(__half(hr));
#pragma unroll
            for (int k = 0; k < 8; ++k) wq[k] = *(const int *) (w + 2 + 4 * k);
        }
#pragma unroll
        for (int u = 0; u < (2 * NTM + 7) / 8; ++u) {
            const int d = wv + 8 * u, tk = d / 2;
            if (tk >= nt) break;   // wave-uniform
            float p = 0.0f;
            if (w) {
                const block_q8_1 & xb = xq[(int64_t) tk * nbE + ln];
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(wq[k], *(const int *) (xb.qs + 4 * k), sumi, false);
                p = d8 * __low2float(xb.ds) * (float) sumi;
            }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
            if (ln == 0) rab[tk][d & 1] = p;
        }
    }
    // pre 2: conv + silu, item (token, channel of q k v)
    constexpr int NCI = (NTM * 3 * SV + 511) / 512;
#pragma unroll
    for (int u = 0; u < NCI; ++u) {
        const int it = t + 512 * u, tk = it / (3 * SV), cc = it % (3 * SV), part = cc / SV, j = cc % SV;
        if (tk >= nt) break;
        const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
        float win[KC];
#pragma unroll
        for (int i = 0; i < KC; ++i) {
            const int r = tk - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * qst + ch];
        }
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (part == 0) lq[tk][j] = o; else if (part == 1) lk[tk][j] = o; else lv[tk][j] = o;
    }
    __syncthreads();
    // pre 1 (end): g, beta as pre computes them (its waves 1-3 add +0)
    if (t < 2 * nt) {
        const int tk = t / 2;
        float s = 0.0f;
        s += rab[tk][t & 1]; s += 0.0f; s += 0.0f; s += 0.0f;
        if ((t & 1) == 0) { const float x = s + dth; const float sp = x > 20.0f ? x : log1pf(expf(x)); lg[tk][0] = sp * sah; }
        else lg[tk][1] = 1.0f / (1.0f + expf(-s));
    }
    // pre 3: l2norm, sums: (token, q / k) on two waves
    constexpr int NLI = (NTM * 2 * SV + 511) / 512;
    float lvv[NLI];
#pragma unroll
    for (int u = 0; u < NLI; ++u) {
        const int it = t + 512 * u, tk = it / (2 * SV), j = it % (2 * SV);
        lvv[u] = 0.0f;
        if (tk >= nt) break;
        lvv[u] = j < SV ? lq[tk][j] : lk[tk][j - SV];
        float s = lvv[u] * lvv[u];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if (ln == 0) rl[tk][j / 64] = s;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NLI; ++u) {
        const int it = t + 512 * u, tk = it / (2 * SV), j = it % (2 * SV);
        if (tk >= nt) break;
        const int b0 = j < SV ? 0 : SV / 64;
        float ss = 0.0f;
        for (int i = 0; i < SV / 64; ++i) ss += rl[tk][b0 + i];
        const float sc = rsqrtf(ss / SV + eps / SV);
        const float r = (lvv[u] * sc) * (1.0f / sqrtf((float) SV));
        if (j < SV) lq[tk][j] = r;
        else {
            lk[tk][j - SV] = r;
            if (pc == 0 && h < Hk) ksg[((int64_t) tk * Hk + hk) * SV + j - SV] = r;
        }
    }
    if (pc == 0) {   // the saved rows k_gdn_commit reads
        for (int i = t; i < nt * SV; i += 512) vsg[((int64_t) (i / SV) * H + h) * SV + i % SV] = lv[i / SV][i % SV];
    }
    __syncthreads();
    if (pc == 0 && t < 2 * nt) gsg[((int64_t) (t / 2) * H + h) * 2 + t % 2] = lg[t / 2][t % 2];
    // scan (k_gdn_pf_scan_c's math, as k_rsg_ver)
    for (int tt = 0; tt < nt; ++tt) {
        const float eg = expf(lg[tt][0]), be = lg[tt][1];
        float k[RPL], q[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) { k[r] = lk[tt][r * LPC + lc]; q[r] = lq[tt][r * LPC + lc]; }
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = cb + pp * CPP + t / LPC;
            const float v = lv[tt][col];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += mm[pp][r] * k[r];
            kv = row16_sum(kv);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { mm[pp][r] = fmaf(eg, mm[pp][r], k[r] * delta); at += mm[pp][r] * q[r]; }   // scan_c's contraction, pinned (fma(delta, k, eg m) at P 1 and 2 before)
            at = row16_sum(at);
            if (lc == 0) {
                if constexpr (P > 1) __hip_atomic_store(sog + ((int64_t) tt * H + h) * SV + col, at * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                else sol[tt][col] = at * scale;
            }
        }
    }
    if constexpr (P > 1) {
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (P - 1);
            if (last) __hip_atomic_store(cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        for (int i = t; i < nt * SV; i += 512)
            sol[i / SV][i % SV] = __hip_atomic_load(sog + ((int64_t) (i / SV) * H + h) * SV + i % SV, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    // post (as k_rsg_ver)
    const int c = t % SV, HS = H * SV;
    float vv[NR];
#pragma unroll
    for (int u = 0; u < NR; ++u) {
        const int tk = t / SV + TPR * u;
        vv[u] = tk < nt ? sol[tk][c] : 0.0f;
        float s = vv[u] * vv[u];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0 && tk < nt) red[tk * 2 + c / 64] = s;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NR; ++u) {
        const int tk = t / SV + TPR * u;
        if (tk >= nt) continue;
        float ss = 0.0f;
        for (int k2 = 0; k2 < SV / 64; ++k2) ss += red[tk * 2 + k2];
        const float sc = rsqrtf(ss / SV + eps);
        const float yi = (sc * vv[u] * nwt) * gdn_gate(zz[u]);
        const int i = tk * HS + h * SV + c;
        y[i] = yi;
        float amax = fabsf(yi);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
        int sum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        block_q8_1 * bq = yq + i / 32;
        bq->qs[i % 32] = q;
        if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        if constexpr (JOIN) {
            block_q8_1 & lb = yl[tk * (SV / 32) + c / 32];
            lb.qs[c % 32] = q;
            if (c % 32 == 0) lb.ds = make_half2(d, d * sum);
        }
    }
    if constexpr (JOIN) {
        constexpr int NI = SV / 32 * 9;
        const int TI = HS / 32 * 9;
        __syncthreads();
        for (int x = t; x < nt * NI; x += 512) {
            const int tk = x / NI, i = tk * TI + h * NI + x % NI, v = ((const int *) yl)[x];
            J.mine[i] = v;
            J.dst[(i / J.w) * J.ds + J.rank * J.w + i % J.w] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + 63, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (gridDim.x / P - 1);
            if (last) __hip_atomic_store(cnt + 63, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence_system();
        if (t == 0) {
            *(volatile int *) J.fm = J.seq;
            __threadfence_system();
            const volatile int * fo = J.fo;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        for (int i = t; i < n4; i += 512) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
    }
}

// layer il's whole verify GDN (k_gdn_pf_pre's inputs: qkv rows qst apart, z rows zst apart; ks / vs / gs: the saved rows
// for k_gdn_commit) + ssm_out into t_; false: not applicable (pre, then rs_gdn_ver or scan_c / post follow).
// G9_RS_GDN=1 and G9_RS_GDN_V (default 1); G9_RS_GDN_PRE=0 keeps pre a launch of its own.
bool Qwen35::rs_gdn_ver2(int il, int nt, const float * qkvs, int64_t qst, float * ks, float * vs, float * gs, const float * zp, int64_t zst) {
    static const bool von = !getenv("G9_RS_GDN_V") || atoi(getenv("G9_RS_GDN_V")) != 0;
    static const bool pon = !getenv("G9_RS_GDN_PRE") || atoi(getenv("G9_RS_GDN_PRE")) != 0;
    if (!rs_gdn_on() || !von || !pon || split_ || !rs_) return false;   // row split only (as rs_gdn_ver)
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    constexpr int NTM = 8;
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    if (SV != 128 || c.ssm_conv != 4 || nt < 1 || nt > NTM || H > 63 || H < 1 || il < 0 || il >= c.n_layer_all || zst <= 0 ||
        Wa.L.type != GGML_TYPE_Q8_0 || Wb.L.type != GGML_TYPE_Q8_0 || !Wa.L.row || !Wb.L.row || E / 32 > 64 || E % 32) return false;
    static const int pe = getenv("G9_RS_GDN_P") ? atoi(getenv("G9_RS_GDN_P")) : 0;
    const int P = pe == 1 || pe == 2 || pe == 4 ? pe : H <= 16 ? 4 : H <= 32 ? 2 : 1;
    // G9_RS_GDN_VP=0: P 4 only (P 1 and 2 take scan + post + out_gdn, as 7fa0578); G9_RS_GDN_V=2: k_rsg_ver2 at any P
    static const bool vany = getenv("G9_RS_GDN_V") && atoi(getenv("G9_RS_GDN_V")) == 2;
    if (P != 4 && !vany && !rs_gdn_vp()) return false;
    const int KD = c.key_dim(), w = KD / 32 * 9, n = nt * (c.ssm_inner / KD);
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    static const bool jon = !getenv("G9_RS_GDN_J") || atoi(getenv("G9_RS_GDN_J")) != 0;
    const bool join = jon && rs_ && comm_ && KD % 32 == 0 && c.ssm_inner % KD == 0 && w % 4 == 0 &&
                      (size_t) n * w <= TS_FLOATS && !(dma && (size_t) n * w * 4 >= dma);
    const size_t cb = (size_t) c.n_layer_all * 320 * 4, need = cb + (size_t) NTM * H * SV * 4;
    if (rsg_.n < need) { rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 320;
    float * sog = (float *) ((char *) rsg_.p + cb);
    RsgJoin J{};
    if (join) {
        const int r = ts_rank_;
        const uint32_t q = ++comm_->seq[r];
        const int slot = q & 1;
        J.dst = rsj_.as<int>(); J.ds = 2 * w; J.w = w; J.n = n; J.rank = r;
        J.mine = (int *) comm_->dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) comm_->dbuf[r][r ^ 1] + slot * TS_FLOATS;
        J.fm = comm_->fl(r, r, slot); J.fo = comm_->fl(r, r ^ 1, slot);
        J.seq = (int) q; J.err = comm_->derr[r]; J.limit = comm_->limit[r];
    }
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
#define RSV_K(PP, JN) k_rsg_ver2<128, PP, JN, NTM>
#define RSV_P(JN) (P == 4 ? RSV_K(4, JN) : P == 2 ? RSV_K(2, JN) : RSV_K(1, JN))
    auto * kern = join ? RSV_P(true) : RSV_P(false);
#undef RSV_P
#undef RSV_K
    kern<<<H * P, 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, qst, conv_[il].as<float>() + (n_past_ & 1) * half,
        Vv(L(il, "ssm_conv1d.weight")), c.key_dim(), ks, vs, gs, ssm_[il].as<float>(), Hk, H, 1.0f / sqrtf((float) SV), zp, zst,
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, c.eps, sog, cnt, J);
    if (!join) { out_gdn(il, nt); return true; }
    part(PGDN);
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    mv_q8(Wo, 0, rsj_.p, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, nt, st_);
    return true;
}

// ---- k_rsg_commit: k_gdn_commit with every load issued up front (v2's waits for each token's k, v, g in turn, a pass
// of 32 columns at a time: latency, not bytes). Block (h P + pc, layer): columns pc SV / P .. of head h, the same
// per-column math, lanes and sums (__shfl_xor butterfly); the conv window shift by the head's block 0, as v2's.
template <int SV, int P, int AM>
__global__ void __launch_bounds__(512) k_rsg_commit(const GdnCommitRow * __restrict__ Ls, int a, int key_dim, int64_t half, int pin,
        int pout, int Hk, int H, int64_t qst) {
    constexpr int KC = 4, LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, CPB = SV / P, NP = CPB / CPP;
    static_assert(CPB % CPP == 0, "k_rsg_commit shape");
    __shared__ float lk[AM][SV], lv[AM][CPB], lg[AM][2];
    const GdnCommitRow Lr = Ls[blockIdx.y];
    const int h = blockIdx.x / P, pc = blockIdx.x % P, t = threadIdx.x, hk = h % Hk, lc = t % LPC, cb = pc * CPB;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = Lr.S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    for (int i = t; i < a * SV; i += 512) lk[i / SV][i % SV] = Lr.ks[((int64_t) (i / SV) * Hk + hk) * SV + i % SV];
    for (int i = t; i < a * CPB; i += 512) lv[i / CPB][i % CPB] = Lr.vs[(int64_t) (i / CPB) * H * SV + h * SV + cb + i % CPB];
    if (t < 2 * a) lg[t / 2][t % 2] = Lr.gs[((int64_t) (t / 2) * H + h) * 2 + t % 2];
    if (pc == 0 && t < 3 * SV) {   // k_gdn_commit's conv window shift
        const int part = t / SV, j = t % SV;
        if (part == 2 || h < Hk) {
            const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
            float st[KC - 1];
#pragma unroll
            for (int i = 0; i < KC - 1; ++i) st[i] = Lr.conv[pin * half + ch * (KC - 1) + i];
            for (int tk = 0; tk < a; ++tk) {
#pragma unroll
                for (int i = 0; i + 1 < KC - 1; ++i) st[i] = st[i + 1];
                st[KC - 2] = Lr.qkv[(int64_t) tk * qst + ch];
            }
#pragma unroll
            for (int i = 0; i < KC - 1; ++i) Lr.conv[pout * half + ch * (KC - 1) + i] = st[i];
        }
    }
    __syncthreads();
    for (int tk = 0; tk < a; ++tk) {
        const float eg = expf(lg[tk][0]), be = lg[tk][1];
        float kr[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) kr[r] = lk[tk][r * LPC + lc];
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[pp][r] * kr[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (lv[tk][pp * CPP + t / LPC] - eg * kv) * be;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[pp][r] = eg * m[pp][r] + kr[r] * delta;
        }
    }
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        float * row = Lr.S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
    }
}

// commit()'s k_gdn_commit launch (table cl, nr layers, a tokens); false: not applicable (v2's launch follows).
// G9_RS_GDN=1 and G9_RS_GDN_C=1 (default off); G9_RS_GDN_CP=1|2|4: columns split over that many blocks a head (default 1)
bool Qwen35::rs_gdn_commit(const DevBuf & cl, int nr, int a) {
    static const bool con = getenv("G9_RS_GDN_C") && atoi(getenv("G9_RS_GDN_C")) != 0;   // OFF by default: not bit-identical (micro 1216-044940: MTP 4 round text changed)
    if (!rs_gdn_on() || !con || split_) return false;
    const QwenConfig & c = c_;
    constexpr int AM = 8;
    if (c.ssm_state != 128 || c.ssm_conv != 4 || a < 1 || a > AM || nr < 1 || !cl.p) return false;
    static const int pe = getenv("G9_RS_GDN_CP") ? atoi(getenv("G9_RS_GDN_CP")) : 1;
    const int P = pe == 2 || pe == 4 ? pe : 1;
    auto * kern = P == 4 ? k_rsg_commit<128, 4, AM> : P == 2 ? k_rsg_commit<128, 2, AM> : k_rsg_commit<128, 1, AM>;
    kern<<<dim3(c.ssm_v_heads * P, nr), 512, 0, st_>>>((const GdnCommitRow *) cl.p, a, c.key_dim(), (int64_t) c.conv_dim() * (c.ssm_conv - 1),
        n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_ > 0 ? qst_ : (int64_t) c.conv_dim());
    return true;
}
