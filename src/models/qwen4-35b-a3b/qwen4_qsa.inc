// qwen4exp QSA past the dense-exact range, and the host-RAM KV cache (ruby). Included at the end of qwen35.hip
// (namespace g9), after qwen4_host.inc.
//
// Upstream's QSA (qwen4exp.cpp build_qsa_sel / build_attn_qsa, llama-memory-hybrid-idx.cpp set_input_kpool): the token
// at row t sees nv = (t + 1) / P complete blocks of P cells. It attends to the min(nv, KB = top_k / P) blocks with the
// largest score sum_h relu(q_h . k_pool) / sqrt(DI), plus the (t + 1) % P newest cells (its incomplete block). While
// nv <= KB that is every cell (dense). Ties (equal scores, e.g. blocks every head scores <= 0): the higher block ids
// win (upstream's GPU top_k leaves the choice open).
//
// Selection, for every token t >= lim = top_k + P - 1 (earlier tokens take the dense kernels: there the selection is
// every visible block): k_idx_q (indexer queries) -> k_qsa_score (scores [query][block]) -> k_qsa_topk (a block a
// query: radix select; the picked block ids ascending + the tail) -> k_attn_sel (split attention over the list, chunks
// of 32 cells, QSA_NCH chunks always) -> k_attn_combine. A query's arithmetic depends only on its own list, so decode,
// forward_n and prefill groups give a token decode's bits (check-n), and the host-KV path gives the in-VRAM path's bits:
// only where a block's rows are read from differs.
//
// Host KV (G9_KV_HOST=1 or QwenOptions::kv_host): every attention layer's K / V rows (and the raw indexer keys) live in
// pinned host RAM, n_ctx rows. VRAM keeps per layer a ring of W = 2 H rows (the newest rows, written by k_attn_prep;
// rows [hc_, hc_ + H) are copied to the host once n_past >= hc_ + H + QSA_LAG) and a cache of S blocks (G9_KV_SLOTS)
// for the selected blocks below hc_: k_kvh_prep (one block: hit / miss per selected block, a slot for every miss,
// oldest first, skipping the slots this step uses) and k_kvh_fill (the misses' rows read from host RAM, zero-copy).
// The pooled indexer keys stay in VRAM (n_ctx / P rows a layer, 256 bytes a row).

#define QSA_NCH 65   // attention chunks of 32 cells a query: KB = 512 blocks of 4 + a tail of <= 3 cells
#define QSA_QT 8     // queries a score block
#define QSA_LAG 16   // host copy lag (rows past hc_ + H): MTP drafts rewrite rows up to n_past + NMAX

// indexer queries: per (head, token) rms(q_proj . x) q_norm, then the rotation of k_idx_pool at the token's position
// (text: all four M-RoPE components equal). Grid (heads, tokens), block DI (= 128).
__global__ void __launch_bounds__(128) k_idx_q(const float * __restrict__ qr, const float * __restrict__ qn, float * __restrict__ qo,
                                               int nh, float eps, RopeP rp, int p0, const int * img_pos, const int * d_gp = nullptr) {
    if (d_gp) p0 = d_gp[0] + d_gp[1];
    constexpr int DI = 128;
    __shared__ float sh[DI + 8];
    const int h = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int64_t o = ((int64_t) tk * nh + h) * DI;
    const float x = qr[o + t];
    float s = x * x;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = sh[DI] + sh[DI + 1];
    const float xn = rsqrtf(s / DI + eps) * x * qn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(img_pos ? img_pos + 4 * tk : nullptr, p0 + tk, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    qo[o + t] = r;
}

// scores of the visible blocks: sc[q][j] = sum_h relu(q_h . k_j) * scale for j < nv(q) = (t0 + q + 1) / P. Grid
// (blocks / 256, queries / QSA_QT), 256 threads: a thread a block (its key in registers), the queries from LDS. Every
// (query, block) is one thread's fixed loop, so a score does not depend on the launch.
template <int NH>
__global__ void __launch_bounds__(256) k_qsa_score(const float * __restrict__ qi, const __half * __restrict__ ip, float * __restrict__ sc,
                                                   int64_t ldsc, int nq, int t0, int P, float scale) {
    constexpr int DI = 128;
    __shared__ float qs[QSA_QT][NH * DI];
    const int qb = blockIdx.y * QSA_QT, j = blockIdx.x * 256 + threadIdx.x;
    const int nqt = min(QSA_QT, nq - qb);
    for (int i = threadIdx.x; i < nqt * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[(int64_t) qb * NH * DI + i];
    __syncthreads();
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    __half2 k2[DI / 2];
    const uint4 * kp = (const uint4 *) ip;
#pragma unroll
    for (int u = 0; u < DI / 8; ++u) {
        const uint4 w = kp[q4_ipu(j, u)];
        const __half2 * h2 = (const __half2 *) &w;
#pragma unroll
        for (int e = 0; e < 4; ++e) k2[4 * u + e] = h2[e];
    }
    for (int q = 0; q < nqt; ++q) {
        if (j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float d0 = 0.0f, d1 = 0.0f;
            const float * qh = qs[q] + h * DI;
#pragma unroll
            for (int e = 0; e < DI / 2; ++e) {
                const float2 f = __half22float2(k2[e]);
                d0 += qh[2 * e] * f.x;
                d1 += qh[2 * e + 1] * f.y;
            }
            s += fmaxf(d0 + d1, 0.0f);
        }
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}

// Coalesced QSA block scoring for decode / MTP verify (ng = 1..5): 16 threads per pooled block j
// (each reads one contiguous uint4 = 8 halfs = 16 B -> 1024 B contiguous per Wave64, ~22 VGPRs).
// G9_QSA_SC_C (default 0): 0 falls back to k_qsa_score.
template <int NH, int NT_MAX>
__global__ void __launch_bounds__(256) k_qsa_score_c(const float * __restrict__ qi, const __half * __restrict__ ip, float * __restrict__ sc,
                                                     int64_t ldsc, int nq, int t0, int P, float scale, const int * d_gp = nullptr) {
    if (d_gp) t0 = d_gp[0];
    constexpr int DI = 128;
    __shared__ float qs[NT_MAX][NH * DI];
    const int tid = threadIdx.x;
    for (int i = tid; i < nq * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[i];
    __syncthreads();
    const int sub = tid & 15, blk = tid >> 4;
    const int j = blockIdx.x * 16 + blk;
    if (j >= (t0 + nq) / P) return;   // uniform across the 16-lane subgroup
    const uint4 kw = ((const uint4 *) ip)[q4_ipu(j, sub)];   // piece-major keys (q4_ipu): piece sub of block j
    const __half2 * h2 = (const __half2 *) &kw;
    float2 f[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) f[e] = __half22float2(h2[e]);
    for (int q = 0; q < nq; ++q) {
        if (j >= (t0 + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float * qh = qs[q] + h * DI + 8 * sub;
            float d0 = qh[0] * f[0].x + qh[2] * f[1].x + qh[4] * f[2].x + qh[6] * f[3].x;
            float d1 = qh[1] * f[0].y + qh[3] * f[1].y + qh[5] * f[2].y + qh[7] * f[3].y;
            float d = d0 + d1;
            d += __shfl_xor(d, 1, 16);
            d += __shfl_xor(d, 2, 16);
            d += __shfl_xor(d, 4, 16);
            d += __shfl_xor(d, 8, 16);
            s += fmaxf(d, 0.0f);
        }
        if (sub == 0) sc[(int64_t) q * ldsc + j] = s * scale;
    }
}

// exclusive prefix count of f over the block (1024 threads, 16 waves); *tot: the block's count. wsum: 16 ints of LDS.
__device__ __forceinline__ int qsa_scan(bool f, int * wsum, int * tot) {
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    const unsigned long long b = __ballot(f);
    const int below = __popcll(b & ((1ull << lane) - 1ull));
    __syncthreads();
    if (lane == 0) wsum[w] = __popcll(b);
    __syncthreads();
    int off = 0, all = 0;
    for (int i = 0; i < 16; ++i) { const int v = wsum[i]; off += i < w ? v : 0; all += v; }
    *tot = all;
    return off + below;
}

// top KB blocks of query q (one block of 1024 threads a query): the KB-th largest score by a 3-pass radix select on the
// score bits (scores >= 0: the bits order as the values), then the picks in block order: every score above it and
// the highest-id ties. sel[q]: KB block ids ascending, then [KB] = picks, [KB + 1] = the tail block, [KB + 2] = tail cells.
__global__ void __launch_bounds__(1024) k_qsa_topk(const float * __restrict__ sc, int64_t ldsc, int t0, int P, int KB,
                                                   int * __restrict__ sel, int ldsel, const int * d_gp = nullptr) {
    if (d_gp) t0 = d_gp[0];
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int j = t; j < nv; j += 1024) {
            const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu;
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        // thread t owns the bins nb - per (t + 1) .. nb - per t - 1 (thread 0 the top ones); inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // prefix: the KB-th largest score's bits; take every larger score and the last `need` of the neq equal ones
    int base = 0, ebase = 0;
    for (int j0 = 0; j0 < nv; j0 += 1024) {
        const int j = j0 + t;
        bool gt = false, eq = false;
        if (j < nv) { const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu; gt = u > prefix; eq = u == prefix; }
        int teq, ttk;
        const int xe = qsa_scan(eq, wsum, &teq);
        const bool take = gt || (eq && ebase + xe >= neq - need);
        const int xt = qsa_scan(take, wsum, &ttk);
        if (take) out[base + xt] = j;
        base += ttk; ebase += teq;
    }
}

// G9_QSA_TK (default 0: no steady gain at 16K to 100K tokens): k_qsa_topk_r, k_qsa_topk's selection from one read of the row. A query a block of 256 threads,
// thread t holding scores t R .. t R + R - 1 in registers (nv <= 256 R): the same three radix passes over the same bins
// (the same KB-th score, the same tie rule), then the picks placed in block order by two block scans instead of two
// scans every 1024 scores. Same lists, so the same bits. G9_QSA_TK=2 (test): both kernels, the lists compared, the
// differing queries counted and printed at exit.
__device__ __forceinline__ int qsa_scan256(int v, int * wsum, int * tot) {   // exclusive prefix over 256 threads; *tot: the sum
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    int x = v;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 63) wsum[w] = x;
    __syncthreads();
    int off = 0, all = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int s = wsum[i]; off += i < w ? s : 0; all += s; }
    *tot = all;
    return off + x - v;
}

template <int R>
__global__ void __launch_bounds__(256) k_qsa_topk_r(const float * __restrict__ sc, int64_t ldsc, int t0, int P, int KB,
                                                    int * __restrict__ sel, int ldsel) {
    __shared__ int hist[2048], wsum[4], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 256) out[j] = j; return; }
    const int j0 = t * R;
    uint32_t u[R];
#pragma unroll
    for (int i = 0; i < R; i += 4) {   // rows are ldsc (a multiple of 64) floats: a float4 that starts below nv is inside
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j0 + i < nv) v = *(const float4 *) (row + j0 + i);
        u[i] = __float_as_uint(v.x) & 0x7fffffffu; u[i + 1] = __float_as_uint(v.y) & 0x7fffffffu;
        u[i + 2] = __float_as_uint(v.z) & 0x7fffffffu; u[i + 3] = __float_as_uint(v.w) & 0x7fffffffu;
    }
    const int nmine = max(0, min(R, nv - j0));
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 256;
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (i < nmine && (u[i] & mask) == prefix) atomicAdd(&hist[(u[i] >> sh) & (nb - 1)], 1);
        __syncthreads();
        // thread t owns the bins nb - per (t + 1) .. nb - per t - 1 (thread 0 the top ones); inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int tot;
        const int pex = qsa_scan256(L, wsum, &tot), pin = pex + L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // every score above the KB-th, and the last `need` of the neq equal ones (in block order)
    int ngt = 0, ne = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) if (i < nmine) { ngt += u[i] > prefix; ne += u[i] == prefix; }
    int teq, ttk;
    const int eb = qsa_scan256(ne, wsum, &teq), thr = neq - need;
    const int ntake = ngt + max(0, eb + ne - max(thr, eb));
    int base = qsa_scan256(ntake, wsum, &ttk);
    int k = eb;
#pragma unroll
    for (int i = 0; i < R; ++i)
        if (i < nmine) {
            const bool e = u[i] == prefix;
            if (u[i] > prefix || (e && k >= thr)) out[base++] = j0 + i;
            k += e;
        }
}

__global__ void k_qsa_sel_cmp(const int * __restrict__ a, const int * __restrict__ b, int ld, int n, int * __restrict__ bad) {
    const int q = blockIdx.x;
    int d = 0;
    for (int i = threadIdx.x; i < ld; i += blockDim.x) d |= a[(int64_t) q * ld + i] != b[(int64_t) q * ld + i];
    if (__syncthreads_or(d) && threadIdx.x == 0) atomicAdd(bad, 1);
    if (threadIdx.x == 0 && q == 0) atomicAdd(bad + 1, n);
}

static void qsa_topk_sel(hipStream_t st, int ng, const float * sc, int64_t ldsc, int t0, int P, int KB, int * sel, int ldsel);   // G9_QSA_FAST, below
// the top-k of ng queries (k_qsa_topk, or G9_QSA_TK's k_qsa_topk_r when the group's longest row fits)
static void qsa_topk_launch(hipStream_t st, const float * sc, int64_t ldsc, int t0, int ng, int P, int KB, int * sel, int ldsel) {
    static const int mode = getenv("G9_QSA_TK") ? atoi(getenv("G9_QSA_TK")) : 0;
    const int nvm = (t0 + ng) / P;
    auto fast = [&](int * o) {
        if (nvm <= 256 * 16) k_qsa_topk_r<16><<<ng, 256, 0, st>>>(sc, ldsc, t0, P, KB, o, ldsel);
        else if (nvm <= 256 * 32) k_qsa_topk_r<32><<<ng, 256, 0, st>>>(sc, ldsc, t0, P, KB, o, ldsel);
        else if (nvm <= 256 * 64) k_qsa_topk_r<64><<<ng, 256, 0, st>>>(sc, ldsc, t0, P, KB, o, ldsel);
        else k_qsa_topk_r<128><<<ng, 256, 0, st>>>(sc, ldsc, t0, P, KB, o, ldsel);
    };
    if (mode == 0 || ng < 8 || nvm > 256 * 128) {   // decode steps and short groups keep k_qsa_topk (G9_QSA_FAST: k_qsa_topk2)
    qsa_topk_sel(st, ng, sc, ldsc, t0, P, KB, sel, ldsel); return; }
    if (mode == 1) { fast(sel); return; }
    // mode 2: both, compared
    static int * chk = nullptr, * bad = nullptr, * badh = nullptr;   // counts on the card, copied to pinned host memory after each check
    static size_t cap = 0;
    if ((size_t) ng * ldsel > cap) {
        if (chk) (void) hipFree(chk);
        cap = (size_t) ng * ldsel;
        G9_CK(hipMalloc((void **) &chk, cap * 4));
    }
    if (!bad) {
        G9_CK(hipMalloc((void **) &bad, 8));
        G9_CK(hipMemset(bad, 0, 8));
        G9_CK(hipHostMalloc((void **) &badh, 8, hipHostMallocDefault));
        badh[0] = badh[1] = 0;
        atexit([] { fprintf(stderr, "qsa top-k check (G9_QSA_TK=2): %d of %d queries differ\n", badh[0], badh[1]); });
    }
    k_qsa_topk<<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    fast(chk);
    k_qsa_sel_cmp<<<ng, 256, 0, st>>>(sel, chk, ldsel, ng, bad);
    G9_CK(hipMemcpyAsync(badh, bad, 8, hipMemcpyDeviceToHost, st));
}

// split attention over a query's selected cells (k_attn_split's step of 32 keys, one step a chunk): block (kv head,
// chunk, query). Cell c of the list: entry c / 4 (a picked block, or the tail block for its first ntail cells), member
// c % 4. Row of block id: map null (in VRAM): id; else (host KV) id >= hcb: the ring (id % Wb), else the cache slot Wb +
// map[id]. Partials [chunk][rows][HD] + m / l, rows = queries x n_head (k_attn_combine's layout).
// TQ4_OPT: 0 = legacy, 1 = lossless FP32 K*Q + 4-wave coalesced v_perm_b32 V (default), 2 = v_dot4 K*Q + 4-wave V.
template <int G, int KV_MODE, int TQ4_OPT = 0>
__global__ void __launch_bounds__(256) k_attn_sel(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    constexpr int HD = 256, RB = KV_MODE == KV_TQ4 ? TQ4_RB : (KV_MODE == KV_Q8 ? 16 + HD : 2 * HD);
    constexpr bool TQ4_DOT4 = (KV_MODE == KV_TQ4 && TQ4_OPT == 2);
    constexpr bool TQ4_VFAST = (KV_MODE == KV_TQ4 && TQ4_OPT >= 1);
    __shared__ float qs[TQ4_DOT4 ? 4 : G][HD], sc[G][32], ml[G][2];
    __shared__ int qq8[TQ4_DOT4 ? G : 1][TQ4_DOT4 ? 64 : 1];
    __shared__ float qd[TQ4_DOT4 ? G : 1][TQ4_DOT4 ? 8 : 1];
    __shared__ int prow[32];
    const int kvh = blockIdx.x, ch = blockIdx.y, qq = blockIdx.z, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const float * qp = q + (int64_t) qq * n_head * HD;
    if constexpr (TQ4_DOT4) {
        // Quantize G=8 heads x 256 dims to Q8_0 in LDS (512 float4s across 256 threads = 2 iters, 8 lanes per 32-dim block).
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 256 + t;
            const int h = idx >> 6, g4 = idx & 63;
            const float4 xv = ((const float4 *) (qp + (kvh * G + h) * HD))[g4];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            auto q8c = [](float x) -> uint32_t {
                int v = (int) rintf(x);
                v = v < -127 ? -127 : (v > 127 ? 127 : v);
                return (uint32_t) (int8_t) v & 0xFFu;
            };
            qq8[h][g4] = (int) (q8c(xv.x * id) | (q8c(xv.y * id) << 8) | (q8c(xv.z * id) << 16) | (q8c(xv.w * id) << 24));
            if ((g4 & 7) == 0) qd[h][g4 >> 3] = d;
        }
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + i];
    }
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1;
        if (id >= 0) pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
        prow[t] = pr;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache row
    const int pr = prow[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;   // masked keys: row 0, a valid row
    if constexpr (KV_MODE == KV_F16) {
        const uint4 * k4 = (const uint4 *) kr;
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else if constexpr (KV_MODE == KV_Q8) {
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
    } else if constexpr (TQ4_DOT4) {
        const uint2 * kq = (const uint2 *) (kr + 8);
        const uint2 kw[2] = {kq[part8], kq[part8 + 8]};
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 2]), __half2float(ks[2 + (part8 >> 2)])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p0 = tq4_lut4_i8(kw[u].x & 0x0F0F0F0Fu);
            const int p1 = tq4_lut4_i8((kw[u].x >> 4) & 0x0F0F0F0Fu);
            const int p2 = tq4_lut4_i8(kw[u].y & 0x0F0F0F0Fu);
            const int p3 = tq4_lut4_i8((kw[u].y >> 4) & 0x0F0F0F0Fu);
            const int g0 = 32 * u + 4 * part8, b32 = 4 * u + (part8 >> 1);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const int4 yv = *(const int4 *) &qq8[h][g0];
                int dot = 0;
                dot = __builtin_amdgcn_sdot4(yv.x, p0, dot, false);
                dot = __builtin_amdgcn_sdot4(yv.y, p1, dot, false);
                dot = __builtin_amdgcn_sdot4(yv.z, p2, dot, false);
                dot = __builtin_amdgcn_sdot4(yv.w, p3, dot, false);
                s[h] = fmaf((float) dot, dd[u] * qd[h][b32], s[h]);
            }
        }
    } else {
        const uint2 * kq = (const uint2 *) (kr + 8);
        const uint2 kw[2] = {kq[part8], kq[part8 + 8]};
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 2]), __half2float(ks[2 + (part8 >> 2)])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p0 = (uint32_t) tq4_lut4_i8(kw[u].x & 0x0F0F0F0Fu);
            const uint32_t p1 = (uint32_t) tq4_lut4_i8((kw[u].x >> 4) & 0x0F0F0F0Fu);
            const uint32_t p2 = (uint32_t) tq4_lut4_i8(kw[u].y & 0x0F0F0F0Fu);
            const uint32_t p3 = (uint32_t) tq4_lut4_i8((kw[u].y >> 4) & 0x0F0F0F0Fu);
            const uint32_t pw[4] = {p0, p1, p2, p3};
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = pw[w];
                const float f0 = (float) (int8_t) (v & 0xFFu);
                const float f1 = (float) (int8_t) ((v >> 8) & 0xFFu);
                const float f2 = (float) (int8_t) ((v >> 16) & 0xFFu);
                const float f3 = (float) (int8_t) (v >> 24);
                const int i = 16 * (part8 + 8 * u) + 4 * w;
#pragma unroll
                for (int h = 0; h < G; ++h)
                    ps[h] += qs[h][i] * f0 + qs[h][i + 1] * f1 + qs[h][i + 2] * f2 + qs[h][i + 3] * f3;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * G) {   // the chunk's softmax statistics: half a wave a head
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    if constexpr (KV_MODE == KV_F16) {
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else if constexpr (KV_MODE == KV_Q8) {
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else if constexpr (TQ4_VFAST) {
        // 4 waves split the 32 keys (8 keys/wave); each lane owns 4 contiguous dims (coalesced 32-bit nibble load + 1 v_perm_b32).
        const int wave = t >> 6, lane = t & 63;
        const int wu = lane >> 1, nhi = (lane & 1) << 2, sb = lane >> 4;
        float acc4[G][4];
#pragma unroll
        for (int h = 0; h < G; ++h) acc4[h][0] = acc4[h][1] = acc4[h][2] = acc4[h][3] = 0.0f;
        const int kbase = wave * 8;
#pragma unroll 1
        for (int kk = 0; kk < 8; kk += 2) {
            const uint8_t * vr0 = V + (int64_t) max(prow[kbase + kk], 0) * rs + kvh * RB;
            const uint8_t * vr1 = V + (int64_t) max(prow[kbase + kk + 1], 0) * rs + kvh * RB;
            const uint32_t w0 = ((const uint32_t *) (vr0 + 8))[wu];
            const float    s0 = __half2float(((const __half *) vr0)[sb]);
            const uint32_t w1 = ((const uint32_t *) (vr1 + 8))[wu];
            const float    s1 = __half2float(((const __half *) vr1)[sb]);
            const uint32_t q0 = (uint32_t) tq4_lut4_i8((w0 >> nhi) & 0x0F0F0F0Fu);
            const uint32_t q1 = (uint32_t) tq4_lut4_i8((w1 >> nhi) & 0x0F0F0F0Fu);
            const float f00 = s0 * (float) (int8_t) (q0 & 0xFFu), f01 = s0 * (float) (int8_t) ((q0 >> 8) & 0xFFu);
            const float f02 = s0 * (float) (int8_t) ((q0 >> 16) & 0xFFu), f03 = s0 * (float) (int8_t) (q0 >> 24);
            const float f10 = s1 * (float) (int8_t) (q1 & 0xFFu), f11 = s1 * (float) (int8_t) ((q1 >> 8) & 0xFFu);
            const float f12 = s1 * (float) (int8_t) ((q1 >> 16) & 0xFFu), f13 = s1 * (float) (int8_t) (q1 >> 24);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float sw0 = sc[h][kbase + kk], sw1 = sc[h][kbase + kk + 1];
                acc4[h][0] = fmaf(sw1, f10, fmaf(sw0, f00, acc4[h][0]));
                acc4[h][1] = fmaf(sw1, f11, fmaf(sw0, f01, acc4[h][1]));
                acc4[h][2] = fmaf(sw1, f12, fmaf(sw0, f02, acc4[h][2]));
                acc4[h][3] = fmaf(sw1, f13, fmaf(sw0, f03, acc4[h][3]));
            }
        }
        const int nch = gridDim.y;
        float * pa = part + (int64_t) ch * rows * HD;
        float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
        const int r0 = qq * n_head + kvh * G;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            qs[wave][4 * lane + 0] = acc4[h][0];
            qs[wave][4 * lane + 1] = acc4[h][1];
            qs[wave][4 * lane + 2] = acc4[h][2];
            qs[wave][4 * lane + 3] = acc4[h][3];
            __syncthreads();
            pa[(int64_t) (r0 + h) * HD + t] = (qs[0][t] + qs[1][t]) + (qs[2][t] + qs[3][t]);
            __syncthreads();
        }
        if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
        return;
    } else {
        uint8_t vn[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vn[k] = (uint8_t) tq4_get_nibble(vr + 8, t); vs[k] = ((const __half *) vr)[t >> 6];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) tq4_nibble_i8(vn[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

// G9_ATTN_H (default 1; 0: k_attn_sel): k_attn_sel with GS of a KV head's G query heads a block, and the queries
// of a pass along y with the chunks along z. A head's arithmetic is k_attn_sel's, operation for operation (the heads never
// mix before the partials), and the partials keep their layout: the same bits. Half the heads a block halves its LDS (more
// blocks a CU) and its serial work; the queries of a verify pass, which select mostly the same blocks, now read a chunk's
// rows one after the other and find them in L2. Isolated at 79K, fp16 cache: 1 / 3 / 5 queries 31.5 -> 25.5, 58 -> 47,
// 81 -> 69 us with a cold L2 (bit-for-bit equal partials). Decode and verify passes only (up to 8 queries).
template <int G, bool Q8, int GS>
__global__ void __launch_bounds__(256) k_attn_sel_h(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD;
    __shared__ float qs[GS][HD], sc[GS][32], ml[GS][2];
    __shared__ int prow[32];
    const int kvh = blockIdx.x / (G / GS), hp = blockIdx.x % (G / GS), ch = blockIdx.z, qq = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < GS * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + hp * GS * HD + i];
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1;
        if (id >= 0) pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
        prow[t] = pr;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache row
    const int pr = prow[key];
    float s[GS];
#pragma unroll
    for (int h = 0; h < GS; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;   // masked keys: row 0, a valid row
    if constexpr (!Q8) {
        const uint4 * k4 = (const uint4 *) kr;
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < GS; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[GS];
#pragma unroll
            for (int h = 0; h < GS; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < GS; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < GS; ++h) s[h] += ps[h] * dd[u];
        }
    }
#pragma unroll
    for (int h = 0; h < GS; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < GS; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * GS) {   // the chunk's softmax statistics: half a wave a head
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[GS];
#pragma unroll
    for (int h = 0; h < GS; ++h) acc[h] = 0.0f;
    if constexpr (!Q8) {
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < GS; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < GS; ++h) acc[h] += sc[h][k] * v;
        }
    }
    const int nch = gridDim.z;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G + hp * GS;
#pragma unroll
    for (int h = 0; h < GS; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < GS) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

#include "qwen4_qsread.inc"

// k_qsa_topk with the row in registers (G9_QSA_FAST, below): the same picks in the same order.
// The picks are a set fixed by the scores (every score above the KB-th largest, then the highest-id ties), written
// ascending, so any exact select gives k_qsa_topk's bits. Thread t holds the cells t S .. t S + S - 1 (S = the row's
// length / 1024 rounded up to 4, at most QSA_TK2_C) in VGPRs: the row is read once instead of four times, and the picks
// are placed with one block scan instead of two for every 1024 cells (k_qsa_topk spends ~60 % of its time there).
// Rows of more than 1024 QSA_TK2_C blocks take k_qsa_topk.
#define QSA_TK2_C 32
template <bool AGG>
__global__ void __launch_bounds__(1024) k_qsa_topk2(const float * __restrict__ sc, int64_t ldsc, int t0, int P, int KB,
                                                    int * __restrict__ sel, int ldsel) {
    constexpr int C = QSA_TK2_C;
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    const int S = ((nv + 1023) / 1024 + 3) & ~3, j0 = t * S;   // this thread's cells j0 .. j0 + S - 1
    constexpr uint32_t NONE = 0xffffffffu;
    uint32_t u[C];
#pragma unroll
    for (int i = 0; i < C; i += 4) {
        if (i < S) {
            const int j = j0 + i;
            if (j + 3 < nv) {
                const float4 f = *(const float4 *) (row + j);
                u[i] = __float_as_uint(f.x) & 0x7fffffffu; u[i + 1] = __float_as_uint(f.y) & 0x7fffffffu;
                u[i + 2] = __float_as_uint(f.z) & 0x7fffffffu; u[i + 3] = __float_as_uint(f.w) & 0x7fffffffu;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) u[i + e] = j + e < nv ? __float_as_uint(row[j + e]) & 0x7fffffffu : NONE;
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[i + e] = NONE;
        }
    }
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < C; ++i)
            if (u[i] != NONE && (u[i] & mask) == prefix) {
                // AGG (prompt groups): the lanes in the first active lane's bin add once. Scores can crowd a few bins
                // (g9-gen's --depth fill puts all 24500 of a 98K row in one) and atomics on one LDS word serialize:
                // 105 -> 37 us a row there; on real rows it costs ~3 us, so decode and verify (1-7 queries) go without.
                if (!AGG) { atomicAdd(&hist[(u[i] >> sh) & (nb - 1)], 1); continue; }
                const int b = (u[i] >> sh) & (nb - 1), lb = __builtin_amdgcn_readfirstlane(b);
                const unsigned long long m = __ballot(b == lb);
                if (b != lb) atomicAdd(&hist[b], 1);
                else if (lane == __ffsll((long long) m) - 1) atomicAdd(&hist[lb], (int) __popcll(m));
            }
        __syncthreads();
        // as k_qsa_topk: thread t owns the bins nb - per (t + 1) .. nb - per t - 1; inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // prefix: the KB-th largest score's bits. Take every larger score and the last `need` of the neq equal ones (in j
    // order). Counts of this thread's larger (low 10 bits: fewer than KB <= 1023 in the whole row) and equal cells,
    // one exclusive scan over the block, then each pick's place: larger cells below it plus the ties taken below it.
    int gl = 0, el = 0;
#pragma unroll
    for (int i = 0; i < C; ++i) { gl += u[i] != NONE && u[i] > prefix; el += u[i] == prefix; }
    const int v = gl | el << 10;
    int x = v;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
    if (lane == 63) wsum[w] = x;
    __syncthreads();
    int off = 0;
    for (int i = 0; i < w; ++i) off += wsum[i];
    const int ex = x + off - v;
    int g = ex & 1023, e = ex >> 10;
    const int th = neq - need;   // ties of rank >= th are taken
#pragma unroll
    for (int i = 0; i < C; ++i) {
        if (u[i] == NONE) continue;
        if (u[i] > prefix) { out[g + max(0, e - th)] = j0 + i; ++g; }
        else if (u[i] == prefix) { if (e >= th) out[g + e - th] = j0 + i; ++e; }
    }
}

// G9_QSA_FAST (default 1; 0: as 2.2.2): the decode / verify selection with the same bits in fewer microseconds.
// Scores: k_qs_score (the prompt groups' kernel, the same sums in the same order) for 1 to 7 queries too, with the tile
// fitted to the query count, in place of k_qsa_score. Top-K: k_qsa_topk2. At 70K tokens and 3 queries a layer, 40 -> 19
// us and 48 -> 24 us (isolated, bit-for-bit equal outputs).
static bool qsa_fast() { static const bool on = !getenv("G9_QSA_FAST") || atoi(getenv("G9_QSA_FAST")) != 0; return on; }
static void qsa_score_small(hipStream_t st, const float * qi, const __half * ip, float * sc, int64_t ldsc, int ng, int t0, int P, float scale) {
    const int nbm = (t0 + ng) / P;
    if (ng == 1) k_qs_score<4, 1, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else if (ng == 2) k_qs_score<4, 2, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else if (ng == 5) k_qs_score<4, 5, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else k_qs_score<4, 4, 1><<<dim3((nbm + 63) / 64, (ng + 3) / 4), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
}
static void qsa_topk_sel(hipStream_t st, int ng, const float * sc, int64_t ldsc, int t0, int P, int KB, int * sel, int ldsel) {
    const bool fit = qsa_fast() && (t0 + ng) / P <= 1024 * QSA_TK2_C && ldsc % 4 == 0;
    if (fit && ng >= 8) k_qsa_topk2<true><<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else if (fit) k_qsa_topk2<false><<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else k_qsa_topk<<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
}
// G9_QSA_AUDIT=1 (testing only, slow): every selection step of a decode / verify / prompt group also runs 2.2.2's
// k_qsa_score and k_qsa_topk and counts the scores and list entries that differ in any bit; stderr every 2000 groups.
static bool qsa_audit() { static const bool on = getenv("G9_QSA_AUDIT") && atoi(getenv("G9_QSA_AUDIT")) != 0; return on; }
__global__ void k_qsa_cmp_sc(const float * a, const float * b, int64_t ld, int t0, int P, unsigned long long * bad) {
    const int q = blockIdx.x, nv = (t0 + q + 1) / P;
    int n = 0;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) n += __float_as_uint(a[q * ld + j]) != __float_as_uint(b[q * ld + j]);
    if (n) atomicAdd(bad, (unsigned long long) n);
}
__global__ void k_qsa_cmp_sel(const int * a, const int * b, int ld, int t0, int P, int KB, unsigned long long * bad) {
    const int q = blockIdx.x, nv = (t0 + q + 1) / P, m = min(nv, KB);
    int n = 0;
    for (int j = threadIdx.x; j < KB + 3; j += blockDim.x) if (j < m || j >= KB) n += a[q * ld + j] != b[q * ld + j];
    if (n) atomicAdd(bad, (unsigned long long) n);
}
struct QsaAudit {
    unsigned long long * cnt = nullptr;   // [0] scores, [1] list entries
    float * sc = nullptr; int * sel = nullptr;
    long calls = 0;
    void init() {
        if (cnt) return;
        G9_CK(hipMalloc(&cnt, 64)); G9_CK(hipMemset(cnt, 0, 64));
        G9_CK(hipMalloc(&sc, (size_t) 64 * 70000 * 4)); G9_CK(hipMalloc(&sel, (size_t) 64 * 4096 * 4));
    }
    void step(hipStream_t st) {
        if (++calls % 2000) return;
        unsigned long long h[2];
        G9_CK(hipMemcpyAsync(h, cnt, 16, hipMemcpyDeviceToHost, st)); G9_CK(hipStreamSynchronize(st));
        fprintf(stderr, "qsa audit: %ld groups: %llu scores, %llu list entries differ\n", calls, h[0], h[1]);
    }
};
static QsaAudit g_qsa_audit;

// host KV: the selected blocks below hcb of nq queries (one block of 1024 threads). Each distinct block once (need[id]
// = step marks it): a hit stamps its slot with step; a miss goes to the miss list. More distinct blocks than slots:
// st[3] = 1, nothing changed (the caller splits the queries). Then a slot for every miss: candidates from st[0] on,
// slots this step does not use (stamp != step), the old block's map entry dropped. st: [0] next candidate, [1] misses,
// [2] distinct blocks, [3] overflow. miss: ids [0, MM), slots [MM, 2 MM).
__global__ void __launch_bounds__(1024) k_kvh_prep(const int * __restrict__ sel, int ldsel, int KB, int nq, int * __restrict__ map,
        int * __restrict__ rev, int * __restrict__ stamp, int * __restrict__ need, int step, int hcb, int S, int * __restrict__ st,
        int * __restrict__ miss, int MM) {
    __shared__ int nm, nd, wsum[16];
    const int t = threadIdx.x;
    if (t == 0) { nm = 0; nd = 0; }
    __syncthreads();
    const int tot = nq * KB;
    for (int i = t; i < tot; i += 1024) {
        const int * ls = sel + (int64_t) (i / KB) * ldsel;
        const int e = i % KB;
        if (e >= ls[KB]) continue;
        const int id = ls[e];
        if (id >= hcb) continue;                              // in the ring
        if (atomicExch(&need[id], step) == step) continue;    // another entry has it
        atomicAdd(&nd, 1);
        const int s = map[id];
        if (s >= 0) stamp[s] = step;
        else { const int k = atomicAdd(&nm, 1); if (k < MM) miss[k] = id; }
    }
    __syncthreads();
    if (nd > S || nm > MM) { if (t == 0) { st[1] = 0; st[2] = nd; st[3] = 1; } return; }
    const int n = nm, rp = st[0];
    __syncthreads();
    int done = 0;
    for (int scanned = 0; done < n && scanned < S; scanned += 1024) {
        const int sl = (rp + scanned + t) % S;
        const bool ok = scanned + t < S && stamp[sl] != step;
        int tot2;
        const int m = done + qsa_scan(ok, wsum, &tot2);
        if (ok && m < n) {
            const int id = miss[m], old = rev[sl];
            if (old >= 0) map[old] = -1;
            rev[sl] = id; map[id] = sl; stamp[sl] = step; miss[MM + m] = sl;
            if (m == n - 1) st[0] = (sl + 1) % S;
        }
        done += tot2;
        __syncthreads();
    }
    if (t == 0) { st[1] = n; st[2] = nd; st[3] = 0; }
}

// host KV: copy the misses' rows (a block: 4 rows of every kv head, K and V) from host RAM into their cache slots.
// Grid any, 256 threads; blocks stride over st[1] misses.
__global__ void __launch_bounds__(256) k_kvh_fill(const uint8_t * __restrict__ hk, const uint8_t * __restrict__ hv, uint8_t * __restrict__ K,
        uint8_t * __restrict__ V, const int * __restrict__ st, const int * __restrict__ miss, int MM, int Wb, int BB) {
    const int n = st[1];
    for (int m = blockIdx.x; m < n; m += gridDim.x) {
        const int64_t src = (int64_t) miss[m] * BB, dst = (int64_t) (Wb + miss[MM + m]) * BB;
        for (int i = threadIdx.x; i < BB / 16; i += 256) {
            ((uint4 *) (K + dst))[i] = ((const uint4 *) (hk + src))[i];
            ((uint4 *) (V + dst))[i] = ((const uint4 *) (hv + src))[i];
        }
    }
}

// host KV: drop the cached blocks >= b0 (rewind) - their rows come from the ring again until they are copied back
__global__ void k_kvh_drop(int * __restrict__ map, int * __restrict__ rev, int S, int b0) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    const int id = rev[s];
    if (id >= b0) { map[id] = -1; rev[s] = -1; }
}

// ---------------------------------------------------------------- host side

bool Qwen35::qsa_kv_host_env() { const char * e = getenv("G9_KV_HOST"); return e && atoi(e) != 0; }

// ring rows a layer under host KV / Fold-KV QSA (H = half the ring: multiple of 64 for Fold-KV pages)
int Qwen35::qsa_half(const QwenOptions & o) {
    const int pc = getenv("G9_PCHUNK") ? atoi(getenv("G9_PCHUNK")) : o.prefill_chunk;
    const int run = std::max({pc, (int) NMAX, (int) BMAX}) + QSA_LAG;
    return std::max(2048, (run + 63) / 64 * 64);
}
int Qwen35::qsa_slots() { static const int s = getenv("G9_KV_SLOTS") ? std::max(4096, atoi(getenv("G9_KV_SLOTS"))) : 8192; return s; }
int Qwen35::qsa_group() { static const int g = getenv("G9_QSA_QG") ? std::max((int) NMAX, atoi(getenv("G9_QSA_QG"))) : 64; return g; }

// G9_QSA_RD: queries a launch of the prompt attention without partials (qwen4_qsread.inc); 0: k_attn_sel + k_attn_combine.
// G9_QSA_RD_Q8 (default 0): enable k_qs_e2_{q8,tq4} / k_qs_v2_{q8,tq4} for q8_0 / tq4 KV (0: fall back to k_attn_sel).
// For q8_0 / tq4 KV the default group is 256 so qpart_ stays inside the existing QSA_NCH * QG partial allocation (0 extra VRAM).
// Host KV keeps groups of QG (its cache slots are planned a group).
int Qwen35::qsa_read_group() const {
    static const char * ev = getenv("G9_QSA_RD");
    static const int g_env = ev ? std::max(0, atoi(ev)) : -1;
    static const bool q8_on = getenv("G9_QSA_RD_Q8") && !strcmp(getenv("G9_QSA_RD_Q8"), "1");
    if (kv_type_ != KV_F16 && !q8_on) return 0;
    const int g = g_env >= 0 ? g_env : (kv_type_ != KV_F16 ? 256 : 512);
    return g == 0 ? 0 : kvh_ ? qsa_group() : std::max(g, qsa_group());
}

bool Qwen35::qsa_host(const QwenConfig & c, const QwenOptions & o) { return qsa_active(c, o.n_ctx) && (o.kv_host || qsa_kv_host_env()); }

// rows of an attention layer's K / V buffers: n_ctx, or (host KV / Fold-KV QSA) the ring and the cache slots
size_t Qwen35::qsa_kv_rows(const QwenConfig & c, const QwenOptions & o, bool kv_fold) {
    if (!qsa_host(c, o) && !(c.qwen4 && kv_fold && qsa_active(c, o.n_ctx))) return (size_t) o.n_ctx;
    return (size_t) 2 * qsa_half(o) + (size_t) c.idx_pool * qsa_slots();
}

// constructor part (qwen4): the indexer cache, the selection buffers and the host / Fold-KV QSA archive
void Qwen35::qsa_init(const QwenOptions & o, size_t NB) {
    const QwenConfig & c = c_;
    const int nl = (int) kv_k_.size(), P = c.idx_pool, DI = c.idx_dim;
    qsa_on_ = qsa_active(c, o.n_ctx);
    kvh_fold_ = c.qwen4 && kv_fold_ && qsa_on_;
    kvh_ = qsa_host(c, o) || kvh_fold_;
    if (!qsa_on_ && (o.kv_host || qsa_kv_host_env()))
        fprintf(stderr, "qwen4: host KV off (context %d fits the dense-exact range, or G9_QSA=0)\n", o.n_ctx);
    if (qsa_on_) idx_on_ = true;
    if (!idx_on_) return;
    qsa_kb_ = c.idx_topk / P;
    qsa_H_ = kvh_ ? qsa_half(o) : 0;
    qsa_W_ = kvh_ ? 2 * qsa_H_ : o.n_ctx;
    qsa_S_ = kvh_ ? qsa_slots() : 0;
    const size_t nblk = (size_t) o.n_ctx / P + 1;
    for (int il = 0; il < nl; ++il)
        if (kv_k_[il].n) {
            DevScope ds(owner(il));
            ik_[il].alloc((size_t) (o.reader ? 1 : qsa_W_) * DI * 2);    // raw keys: a ring of qsa_W_ rows (n_ctx without host KV)
            ip_[il].alloc((o.reader ? 64 : q4_ip_rows(nblk)) * DI * 2);
        }
    if (!qsa_on_) return;
    if (c.idx_heads != 4 || DI != 128 || c.n_head / c.n_head_kv != 8 || c.head_dim != 256 || P != 4)
        throw std::runtime_error("qwen4: QSA kernels built for 4 indexer heads x 128, gqa 8, head dim 256, blocks of 4");
    const int QG = qsa_group();
    qsa_ldsc_ = (int64_t) ((nblk + 63) / 64 * 64);
    qsa_ldsel_ = qsa_kb_ + 4;
    qir_.alloc(NB * c.idx_heads * DI * 4);
    qiq_.alloc(NB * c.idx_heads * DI * 4);
    qsc_.alloc((size_t) QG * qsa_ldsc_ * 4);
    const int AG = qsa_read_group();
    qsel_.alloc((size_t) std::max(QG, AG) * qsa_ldsel_ * 4);
    qpart_.alloc(std::max((size_t) QSA_NCH * QG * c.n_head * (c.head_dim + 2) * 4, (size_t) AG * c.n_head * QS_ROW * 4));
    if (kv_type_ != KV_F16 && AG > 0) qq8_.alloc((size_t) AG * c.n_head * QS_Q8_ROW);
    if (!kvh_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t backing = kvh_alloc(o.reader ? 1 : o.n_ctx);
    kneed_.alloc(nblk * 4);
    kst_.alloc(16 * 4);
    kmiss_.alloc((size_t) 2 * QG * qsa_kb_ * 4);
    G9_CK(hipHostMalloc((void **) &kflag_, 16 * 4, hipHostMallocDefault));
    if (!split_) kvh_reset();   // layer split: reset() does it once both cards' streams and scratch exist
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!o.reader) {
        if (kvh_fold_)
            fprintf(stderr, "qwen4: Fold-KV v5 QSA in-VRAM archive: %.1f MB cold archive a slot (%d ctx, 0 B host RAM), VRAM ring %d rows + %d cached blocks a layer (%.2f s)\n",
                    backing / 1048576.0, o.n_ctx, qsa_W_, qsa_S_, s);
        else
            fprintf(stderr, "qwen4: host KV: %.1f GB host RAM a slot (%d ctx), VRAM ring %d rows + %d cached blocks a layer (%.2f s)\n",
                    backing / 1e9, o.n_ctx, qsa_W_, qsa_S_, s);
    }
}

// Pages of this process pinned for good, as buffers registered with one io_uring (no I/O is done with it): Linux skips
// pinned pages when it compacts memory, so the driver has no reason to stop the GPU. mlock does not do that: it only keeps
// pages from being swapped. Counts against the memlock limit. G9_KV_HOST_PIN=0: off.
struct PagePins {
    static constexpr unsigned NR = 16384;          // the most buffers a ring takes
    static constexpr size_t MAX = (size_t) 1 << 30;   // the largest buffer
    int fd = -1, err = 0;
    unsigned next = 0;
    std::mutex mu;
    PagePins() {
        if (getenv("G9_KV_HOST_PIN") && atoi(getenv("G9_KV_HOST_PIN")) == 0) return;
        io_uring_params q = {};
        fd = (int) syscall(SYS_io_uring_setup, 4, &q);
        if (fd < 0) { err = errno; return; }
        io_uring_rsrc_register g = {};
        g.nr = NR; g.flags = IORING_RSRC_REGISTER_SPARSE;
        if (syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS2, &g, (unsigned) sizeof g) < 0) { err = errno; ::close(fd); fd = -1; }
    }
    ~PagePins() { if (fd >= 0) ::close(fd); }
    // the first buffer number for [p, p + n), or -1: not pinned (err says why)
    int pin(void * p, size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        const unsigned k = (unsigned) ((n + MAX - 1) / MAX), at = next;
        if (fd < 0 || next + k > NR) return -1;
        for (unsigned i = 0; i < k; ++i) {
            iovec v = {(uint8_t *) p + (size_t) i * MAX, std::min(MAX, n - (size_t) i * MAX)};
            if (!set(at + i, v)) { err = errno; drop(at, i); return -1; }
        }
        next += k;
        return (int) at;
    }
    void unpin(int at, size_t n) { std::lock_guard<std::mutex> lk(mu); drop((unsigned) at, (unsigned) ((n + MAX - 1) / MAX)); }
private:
    bool set(unsigned i, const iovec & v) {
        io_uring_rsrc_update2 u = {};
        u.offset = i; u.data = (uint64_t) (uintptr_t) &v; u.nr = 1;
        return syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS_UPDATE, &u, (unsigned) sizeof u) == 1;
    }
    void drop(unsigned at, unsigned k) { const iovec none = {nullptr, 0}; for (unsigned i = 0; i < k; ++i) (void) set(at + i, none); }
};
static PagePins & page_pins() { static PagePins p; return p; }

// Host KV blocks: pinned driver memory while the pool for it has room, else pages of this process that the GPU may read,
// pinned when the system allows it (PagePins), else movable: Linux can move those, which stops the GPU for a moment.
struct KvhBlock { size_t n; int pin; };
static std::unordered_map<void *, KvhBlock> kvh_own_;   // the blocks outside the pool
static size_t kvh_mov_b_ = 0, kvh_pin_b_ = 0;           // of them: movable, pinned
static void * kvh_block(size_t n, bool both) {
    void * p = nullptr;
    const long long room = g9_pinned_room();
    static const bool force = getenv("G9_KV_HOST_MOVABLE") && atoi(getenv("G9_KV_HOST_MOVABLE"));
    if (!force && (room < 0 || room >= (long long) n + G9_PINNED_SPARE) &&
        hipHostMalloc(&p, n, both ? hipHostMallocPortable | hipHostMallocMapped : hipHostMallocDefault) == hipSuccess) return p;
    p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    const int pin = page_pins().pin(p, n);
    if (hipHostRegister(p, n, hipHostRegisterMapped | (both ? hipHostRegisterPortable : 0)) != hipSuccess) {
        if (pin >= 0) page_pins().unpin(pin, n);
        munmap(p, n);
        return nullptr;
    }
    kvh_own_[p] = {n, pin}; (pin >= 0 ? kvh_pin_b_ : kvh_mov_b_) += n;
    return p;
}
static void kvh_report() {   // once all slots have their rows
    if (kvh_pin_b_) fprintf(stderr, "qwen4: host KV: %.1f GB of it is outside the pool of pinned memory (half of the RAM, all cards and programs), pinned by the server itself\n", kvh_pin_b_ / 1e9);
    if (!kvh_mov_b_) return;
    const int e = page_pins().err;
    fprintf(stderr, "qwen4: host KV: %.1f GB of it is movable memory: the pool of pinned memory (half of the RAM, all cards and programs) is nearly full. "
        "Linux can move those pages, which pauses replies, at times for seconds. %s; a smaller --ctx or fewer slots fit the pool\n", kvh_mov_b_ / 1e9,
        e == ENOMEM ? "Start the container with --ulimit memlock=-1 and the server pins them itself"
        : e == EPERM || e == ENOSYS ? "The server could not pin them itself: io_uring is blocked here (--security-opt seccomp=unconfined, sysctl kernel.io_uring_disabled=0)"
        : "The server could not pin them itself");
}
static void kvh_free(void * p) {
    auto it = kvh_own_.find(p);
    if (it == kvh_own_.end()) { (void) hipHostFree(p); return; }
    const KvhBlock b = it->second;
    (void) hipHostUnregister(p);
    if (b.pin >= 0) page_pins().unpin(b.pin, b.n);
    munmap(p, b.n);
    (b.pin >= 0 ? kvh_pin_b_ : kvh_mov_b_) -= b.n;
    kvh_own_.erase(it);
}

size_t Qwen35::kvh_alloc(int n_ctx) {
    const QwenConfig & c = c_;
    const int nl = (int) kv_k_.size(), P = c.idx_pool, DI = c.idx_dim;
    const size_t nblk = (size_t) n_ctx / P + 1, rowb = (size_t) c.n_head_kv * kv_rb_;
    hk_.assign(nl, nullptr); hv_.assign(nl, nullptr); hik_.assign(nl, nullptr);
    hkd_.assign(nl, nullptr); hvd_.assign(nl, nullptr);
    kmap_.resize(nl); krev_.resize(nl); kstamp_.resize(nl);
    if (kvh_fold_) fold_kv_.resize(nl);
    size_t backing = 0;
    for (int il = 0; il < nl; ++il) {
        if (!kv_k_[il].n) continue;
        DevScope ds(owner(il));   // layer split: the layer's tables/archive on its card
        if (kvh_fold_) {
            fold_kv_[il] = std::make_unique<FoldKvCache>();
            if (!fold_kv_[il]->init(c.n_head, c.n_head_kv, c.head_dim, n_ctx, c.rope_dims, c.rope_base, /*skip_radar=*/true))
                throw std::runtime_error("qwen4: Fold-KV QSA in-VRAM archive OOM at ctx=" + std::to_string(n_ctx));
            backing += fold_kv_[il]->bytes();
        } else {
            auto hal = [&](size_t n) {
                void * p = kvh_block(n, split_);   // split: both cards read it
                if (!p) throw std::runtime_error("qwen4: host KV: no host memory left for the GPU after " + std::to_string(backing >> 20) + " MB: a smaller --ctx");
                backing += n;
                return (uint8_t *) p;
            };
            hk_[il] = hal((size_t) n_ctx * rowb); hv_[il] = hal((size_t) n_ctx * rowb); hik_[il] = hal((size_t) n_ctx * DI * 2);
            void * d = nullptr;
            G9_CK(hipHostGetDevicePointer(&d, hk_[il], 0)); hkd_[il] = (uint8_t *) d;
            G9_CK(hipHostGetDevicePointer(&d, hv_[il], 0)); hvd_[il] = (uint8_t *) d;
        }
        kmap_[il].alloc(nblk * 4); krev_[il].alloc((size_t) qsa_S_ * 4); kstamp_[il].alloc((size_t) qsa_S_ * 4);
        G9_CK(hipMemset(kmap_[il].p, 0xff, kmap_[il].n));
        G9_CK(hipMemset(krev_[il].p, 0xff, krev_[il].n));
        G9_CK(hipMemset(kstamp_[il].p, 0xff, kstamp_[il].n));
    }
    return backing;
}

void Qwen35::kvh_swap(SlotState & S) {
    std::swap(hk_, S.hk); std::swap(hv_, S.hv); std::swap(hik_, S.hik); std::swap(hkd_, S.hkd); std::swap(hvd_, S.hvd);
    std::swap(kmap_, S.kmap); std::swap(krev_, S.krev); std::swap(kstamp_, S.kstamp); std::swap(fold_kv_, S.fold_kv); std::swap(hc_, S.hc);
}

void Qwen35::qsa_free() {
    for (auto & S : park_) {   // the parked slots' host rows
        for (auto * p : S.hk) if (p) kvh_free(p);
        for (auto * p : S.hv) if (p) kvh_free(p);
        for (auto * p : S.hik) if (p) kvh_free(p);
        S.hk.clear(); S.hv.clear(); S.hik.clear();
    }
    for (auto * p : hk_) if (p) kvh_free(p);
    for (auto * p : hv_) if (p) kvh_free(p);
    for (auto * p : hik_) if (p) kvh_free(p);
    if (kflag_) (void) hipHostFree(kflag_);
    hk_.clear(); hv_.clear(); hik_.clear(); kflag_ = nullptr;
}

void Qwen35::kvh_reset() {
    if (!kvh_) return;
    hc_ = 0;
    if (kvh_fold_) for (auto & fk : fold_kv_) if (fk) fk->reset();
    for (size_t il = 0; il < kmap_.size(); ++il) {
        if (!kmap_[il].p) continue;
        hipStream_t s = lst((int) il);
        if (kvh_fold_ && fold_kv_[il]) fold_kv_[il]->qsa_wait(s);
        G9_CK(hipMemsetAsync(kmap_[il].p, 0xff, kmap_[il].n, s));
        G9_CK(hipMemsetAsync(krev_[il].p, 0xff, krev_[il].n, s));
        G9_CK(hipMemsetAsync(kstamp_[il].p, 0xff, kstamp_[il].n, s));
    }
    for (int side = 0; side < (split_ ? 2 : 1); ++side) {   // the scratch: each card's copy
        if (side) swap_side();
        G9_CK(hipMemsetAsync(kneed_.p, 0xff, kneed_.n, st_));
        G9_CK(hipMemsetAsync(kst_.p, 0, kst_.n, st_));
        if (side) swap_side();
    }
}

// host KV / Fold-KV QSA: flush ring rows [hc_, hc_ + H) of every attention layer once no pass rewrites them
void Qwen35::kvh_flush() {
    if (!kvh_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    while (n_past_ - hc_ >= qsa_H_ + QSA_LAG) {
        const size_t r = (size_t) (hc_ % qsa_W_);
        for (size_t il = 0; il < kv_k_.size(); ++il) {
            hipStream_t s = lst((int) il);
            if (kvh_fold_) {
                if (il >= fold_kv_.size() || !fold_kv_[il]) continue;
                DevScope ds(split_ ? owner((int) il) : -1);
                auto work=fold_kv_[il]->qsa_start(s);
                fold_kv_[il]->pack_pages_range(kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), hc_, qsa_H_, (int) r, work);
                fold_kv_[il]->qsa_finish(work);
            } else {
                if (!hk_[il]) continue;
                G9_CK(hipMemcpyAsync(hk_[il] + (size_t) hc_ * rowb, (uint8_t *) kv_k_[il].p + r * rowb, (size_t) qsa_H_ * rowb, hipMemcpyDeviceToHost, s));
                G9_CK(hipMemcpyAsync(hv_[il] + (size_t) hc_ * rowb, (uint8_t *) kv_v_[il].p + r * rowb, (size_t) qsa_H_ * rowb, hipMemcpyDeviceToHost, s));
                G9_CK(hipMemcpyAsync(hik_[il] + (size_t) hc_ * ib, (uint8_t *) ik_[il].p + r * ib, (size_t) qsa_H_ * ib, hipMemcpyDeviceToHost, s));
            }
        }
        hc_ += qsa_H_;
    }
}

// host KV / Fold-KV QSA: sequence cut back to n rows: restore ring from hc_new = n rounded down to H, drop cached blocks >= hc_new
int Qwen35::rows_to_flush() const { return kvh_ ? hc_ + qsa_H_ + QSA_LAG - n_past_ : INT_MAX; }

void Qwen35::kvh_rewind(int n) {
    if (!kvh_) return;
    const int hn = std::max(0, (n - QSA_LAG) / qsa_H_ * qsa_H_);
    if (hn >= hc_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    const size_t row_elems = (size_t) c_.n_head_kv * c_.head_dim;
    for (size_t il = 0; il < kv_k_.size(); ++il) {
        if (kvh_fold_ ? (il >= fold_kv_.size() || !fold_kv_[il]) : !hk_[il]) continue;
        hipStream_t s = lst((int) il);
        DevScope ds(split_ ? owner((int) il) : -1);   // the kernel launches on the layer's card
        // H divides W: a segment never wraps. Two segments at most (n < hn + H + LAG): a third would land on the first one's rows
        for (int r0 = hn; r0 < std::min(hc_, hn + qsa_W_); r0 += qsa_H_) {
            const size_t r = (size_t) (r0 % qsa_W_);
            if (kvh_fold_) {
                fold_kv_[il]->qsa_wait(s);
                fold_kv_[il]->unpack_pages_range(kv_k_[il].as<__half>() + r * row_elems, kv_v_[il].as<__half>() + r * row_elems, r0, qsa_H_, s);
            } else {
                G9_CK(hipMemcpyAsync((uint8_t *) kv_k_[il].p + r * rowb, hk_[il] + (size_t) r0 * rowb, (size_t) qsa_H_ * rowb, hipMemcpyHostToDevice, s));
                G9_CK(hipMemcpyAsync((uint8_t *) kv_v_[il].p + r * rowb, hv_[il] + (size_t) r0 * rowb, (size_t) qsa_H_ * rowb, hipMemcpyHostToDevice, s));
                G9_CK(hipMemcpyAsync((uint8_t *) ik_[il].p + r * ib, hik_[il] + (size_t) r0 * ib, (size_t) qsa_H_ * ib, hipMemcpyHostToDevice, s));
            }
        }
        k_kvh_drop<<<(qsa_S_ + 255) / 256, 256, 0, s>>>(kmap_[il].as<int>(), krev_[il].as<int>(), qsa_S_, hn / c_.idx_pool);
    }
    hc_ = hn;
    sync_both();
}

// bench_depth under QSA: n zero rows (K / V, raw and pooled indexer keys; host KV / Fold-KV: cold archive too)
void Qwen35::qsa_bench_depth(int n) {
    for (size_t il = 0; il < ik_.size(); ++il) if (ik_[il].p) G9_CK(hipMemsetAsync(ik_[il].p, 0, ik_[il].n, lst((int) il)));
    for (size_t il = 0; il < ip_.size(); ++il) if (ip_[il].p) G9_CK(hipMemsetAsync(ip_[il].p, 0, ip_[il].n, lst((int) il)));
    if (!kvh_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    sync_both();
    const int hc_target = std::max(0, (n - QSA_LAG) / qsa_H_ * qsa_H_);
    if (kvh_fold_) {
        kvh_reset();
        for (size_t il = 0; il < kv_k_.size(); ++il) {
            if (il >= fold_kv_.size() || !fold_kv_[il]) continue;
            hipStream_t s = lst((int) il);
            DevScope ds(split_ ? owner((int) il) : -1);
            G9_CK(hipMemsetAsync(kv_k_[il].p, 0, kv_k_[il].n, s));
            G9_CK(hipMemsetAsync(kv_v_[il].p, 0, kv_v_[il].n, s));
            for (int r0 = 0; r0 < hc_target; r0 += qsa_H_)
                fold_kv_[il]->pack_pages_range(kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), r0, qsa_H_, 0, s);
        }
        hc_ = hc_target;
        sync_both();
        return;
    }
    for (size_t il = 0; il < kv_k_.size(); ++il) {
        if (!hk_[il]) continue;
        memset(hk_[il], 0, (size_t) n * rowb); memset(hv_[il], 0, (size_t) n * rowb); memset(hik_[il], 0, (size_t) n * ib);
    }
    kvh_reset();
    hc_ = hc_target;
}

// host KV / Fold-KV QSA: the selected blocks of queries [a, a + n) of the current group into the cache. False: more distinct blocks
// than slots (nothing changed; the caller splits the queries). Checked on the host only when it can happen.
bool Qwen35::kvh_get(int il, int a, int n, bool pipeline) {
    const int KB = qsa_kb_, MM = qsa_group() * KB;
    const int * sel = qsel_.as<int>() + (size_t) a * qsa_ldsel_;
    ++kstep_;
    k_kvh_prep<<<1, 1024, 0, st_>>>(sel, qsa_ldsel_, KB, n, kmap_[il].as<int>(), krev_[il].as<int>(), kstamp_[il].as<int>(), kneed_.as<int>(),
                                    kstep_, hc_ / c_.idx_pool, qsa_S_, kst_.as<int>(), kmiss_.as<int>(), MM);
    if ((size_t) n * KB > (size_t) qsa_S_) {
        G9_CK(hipMemcpyAsync(kflag_, kst_.p, 16, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        if (kflag_[3]) return false;
    }
    if (kvh_fold_) {
        auto work=pipeline ? fold_kv_[il]->qsa_start(st_) : st_;
        fold_kv_[il]->unpack_qsa_blocks(kv_k_[il].as<__half>(), kv_v_[il].as<__half>(),
                                        kst_.as<int>(), kmiss_.as<int>(), MM, qsa_W_ / c_.idx_pool, c_.idx_pool, n * KB, work);
        if (pipeline) fold_kv_[il]->qsa_finish(work);
    } else {
        const int BB = c_.idx_pool * c_.n_head_kv * kv_rb_;
        k_kvh_fill<<<std::min(n * KB, 240), 256, 0, st_>>>(hkd_[il], hvd_[il], (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p, kst_.as<int>(),
                                                         kmiss_.as<int>(), MM, qsa_W_ / c_.idx_pool, BB);
    }
    return true;
}

// attention of queries [a, a + n) of the group whose lists are in qsel_ (rows q_ / gate_ / ao_ from token qt0 + a)
static bool attn_h() { static const bool on = !getenv("G9_ATTN_H") || atoi(getenv("G9_ATTN_H")) != 0; return on; }
void Qwen35::qsa_attn_q(int il, int qt0, int a, int n, bool r8, bool prepared) {
    const QwenConfig & c = c_;
    if (kvh_ && !prepared && !kvh_get(il, a, n)) {
        qsa_attn_q(il, qt0, a, n / 2);
        qsa_attn_q(il, qt0, a + n / 2, n - n / 2);
        return;
    }
    const int hd = c.head_dim, nh = c.n_head, rows = n * nh;
    const size_t qo = (size_t) (qt0 + a) * nh * hd;
    const int * sel = qsel_.as<int>() + (size_t) a * qsa_ldsel_;
    const int * map = kvh_ ? kmap_[il].as<int>() : nullptr;
    const int hcb = kvh_ ? hc_ / c.idx_pool : 0, Wb = kvh_ ? qsa_W_ / c.idx_pool : 1;
    if (qsa_read_group() >= n && n > NMAX) {
        float * e = qpart_.as<float>(), * ml = e + (size_t) rows * QS_KEYS, * wd = ml + (size_t) rows * QS_LDC * 2;
        const uint8_t * K = (const uint8_t *) kv_k_[il].p, * V = (const uint8_t *) kv_v_[il].p;
        if (kv_type_ == KV_TQ4) {
            static const bool dot4 = getenv("G9_QSA_Q8_DOT4") && !strcmp(getenv("G9_QSA_Q8_DOT4"), "1");
            if (dot4) {
                k_qs_q2q8<<<dim3(nh, n), 64, 0, st_>>>(q_.as<float>() + qo, (uint8_t *) qq8_.p, nh);
                k_qs_e2_tq4<1, true><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(qq8_.p, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
            } else {
                k_qs_e2_tq4<1, false><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
            }
            k_qs_w<<<rows, 64, 0, st_>>>(ml, wd);
            k_qs_v2_tq4<1><<<dim3(1, c.n_head_kv, n), 64, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
            return;
        }
        if (kvq8_) {
            static const bool dot4 = getenv("G9_QSA_Q8_DOT4") && !strcmp(getenv("G9_QSA_Q8_DOT4"), "1");
            if (dot4) {
                k_qs_q2q8<<<dim3(nh, n), 64, 0, st_>>>(q_.as<float>() + qo, (uint8_t *) qq8_.p, nh);
                k_qs_e2_q8<1, true><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(qq8_.p, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
            } else {
                k_qs_e2_q8<1, false><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
            }
            k_qs_w<<<rows, 64, 0, st_>>>(ml, wd);
            k_qs_v2_q8<2><<<dim3(1, c.n_head_kv, n), 128, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
            return;
        }
        static const bool pfa = !getenv("G9_PF_ATT") || atoi(getenv("G9_PF_ATT")) != 0;   // k_qs_e2 / k_qs_v2 (qwen4_qsread.inc), same bits
        if (pfa) k_qs_e2<1><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
        else
        k_qs_e<11><<<dim3(3, c.n_head_kv, n), 704, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
        k_qs_w<<<rows, 64, 0, st_>>>(ml, wd);
        static const bool vasm = !getenv("G9_QSV_ASM") || atoi(getenv("G9_QSV_ASM")) != 0;   // k_qs_v6, same bits
        if (pfa && vasm && !map && c.n_head_kv == 2 && qsa_kb_ % 8 == 0 && qsa_kb_ >= 8)
            k_qs_v6<<<dim3(1, c.n_head_kv, n), 128, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
        else if (pfa) k_qs_v2<2><<<dim3(1, c.n_head_kv, n), 128, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
        else
        k_qs_v<4><<<dim3(1, c.n_head_kv, n), 256, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
        return;
    }
    const dim3 gr(c.n_head_kv, QSA_NCH, n);
    const uint8_t * Kp = (const uint8_t *) kv_k_[il].p, * Vp = (const uint8_t *) kv_v_[il].p;
    static const int tq4_sel_fast = getenv("G9_QSA_TQ4_FAST") ? atoi(getenv("G9_QSA_TQ4_FAST")) : 0;
    if (kv_type_ == KV_TQ4) {
        if (tq4_sel_fast >= 2) k_attn_sel<8, KV_TQ4, 2><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                                             c.n_head_kv, rows, c.attn_scale, nh);
        else if (tq4_sel_fast == 1) k_attn_sel<8, KV_TQ4, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                                                  c.n_head_kv, rows, c.attn_scale, nh);
        else k_attn_sel<8, KV_TQ4, 0><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                           c.n_head_kv, rows, c.attn_scale, nh);
    }
    else if (kvq8_) k_attn_sel<8, KV_Q8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                              c.n_head_kv, rows, c.attn_scale, nh);
    else if (attn_h() && n <= 8) k_attn_sel_h<8, false, 4><<<dim3(c.n_head_kv * 2, n, QSA_NCH), 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                                                  qpart_.as<float>(), c.n_head_kv, rows, c.attn_scale, nh);
    else k_attn_sel<8, KV_F16><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                    c.n_head_kv, rows, c.attn_scale, nh);
    // Only a whole pass can publish q8_src_. Keep nondefault wide-row launch choices in attn_combine.
    if (r8 && (rows <= 48 || !getenv("G9_ATTN_CW"))) {
        q4_r8_combine(st_, qpart_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, rows, Q4R8Chunks{{QSA_NCH}}, 1, 0, kv_type_ == KV_TQ4);
        q8_src_ = ao_.as<float>();
    } else attn_combine(st_, qpart_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, QSA_NCH, rows, kv_type_ == KV_TQ4);
}

// layer_attn for the qwen4 attention layers once a token of the pass is past the dense-exact range (after the q / k / v
// matvecs). False: every token is in range (layer_attn's own path). Tokens before lim in a forward_n run decode()'s
// dense launch; a prefill chunk takes the selection for all its tokens (a token in range then selects every block).
bool Qwen35::q4_attn(int il, const int pos4[4], int nt, int pbase, bool r8) {
    const QwenConfig & c = c_;
    const int P = c.idx_pool, lim = c.idx_topk + P - 1;
    if (!qsa_on_ || pbase + nt <= lim) return false;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, R = qsa_W_;
    const size_t rowb = (size_t) nkv * kv_rb_;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const float * qn = Vv(L(il, "attn_q_norm.weight")), * kn = Vv(L(il, "attn_k_norm.weight"));
    auto prep = [&](int t0, int n) {   // tokens t0 .. t0 + n - 1 into ring rows (pbase + t0) % R ..
        const size_t r0 = (size_t) ((pbase + t0) % R);
        k_attn_prep<<<dim3(nh + nkv, n), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) t0 * 2 * nh * hd, kk_.as<float>() + (size_t) t0 * nkv * hd,
            vv_.as<float>() + (size_t) t0 * nkv * hd, qn, kn, q_.as<float>() + (size_t) t0 * nh * hd, gate_.as<float>() + (size_t) t0 * nh * hd,
            (uint8_t *) kv_k_[il].p + r0 * rowb, (uint8_t *) kv_v_[il].p + r0 * rowb, nh, nkv, hd, c.eps, rp,
            pos4[0] + t0, pos4[1] + t0, pos4[2] + t0, pos4[3] + t0, kv_type_, img_pos_ ? img_pos_ + 4 * t0 : nullptr);
    };
    const int n1 = std::min(nt, R - pbase % R);
    if (!r8) {   // R8 has already prepared the full, non-wrapping span in layer_attn
        prep(0, n1);
        if (n1 < nt) prep(n1, nt - n1);
    }
    if (mtp_fill_) return true;
    const int s0 = nt > NMAX ? 0 : std::max(0, lim - pbase);
    for (int tk = 0; tk < s0; ++tk) {   // decode()'s launch (layer_attn's per-token loop, gqa 8); rows 0 .. n_kv - 1 never wrap here
        const int n_kv = pbase + tk + 1;
        const size_t qo = (size_t) tk * nh * hd;
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
        if (kv_type_ == KV_TQ4) k_attn_split_tq4<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p,
                                                                         attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
        else if (kvq8_) k_attn_split_q8<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p,
                                                                attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
        else k_attn_split<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(),
                                                 n_kv, nkv, CH, c.attn_scale, nh);
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh, kv_type_ == KV_TQ4);
    }
    const int nq = nt - s0, NHI = c.idx_heads, DI = c.idx_dim;
    mv(L(il, "indexer.q_proj.weight"), xn_.as<float>() + (size_t) s0 * E, E, qir_.as<float>(), nq);   // BF16: mv_f32
    k_idx_q<<<dim3(NHI, nq), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, pos4[0] + s0, img_pos_ ? img_pos_ + 4 * s0 : nullptr, gpos_dev_);
    const int QG = qsa_group(), AG = std::max(QG, qsa_read_group());
    const float scale = 1.0f / sqrtf((float) DI);
    bool prefetched=false;
    for (int a0 = 0; a0 < nq; a0 += AG) {
    bool prepared=false;
    const int na = std::min(AG, nq - a0);
    for (int g0 = a0; g0 < a0 + na; g0 += QG) {
        const int ng = std::min(QG, a0 + na - g0), t0 = pbase + s0 + g0, nbm = gpos_dev_ ? gpos_nbm_ : ((t0 + ng) / P);
        static const bool sg = !getenv("G9_QSA_SC") || atoi(getenv("G9_QSA_SC")) != 0;   // 0: k_qsa_score for prompts too
        static const bool sgc = getenv("G9_QSA_SC_C") && !strcmp(getenv("G9_QSA_SC_C"), "1");   // 0: legacy k_qsa_score for decode
        auto score_group = [&](int g0, int ng, int t0, int nbm) {
            if (sg && ng >= 8)
                k_qs_score<4, 4, 1><<<dim3((nbm + 63) / 64, (ng + 3) / 4), 64, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                    ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
            else if ((gpos_dev_ || (sgc && nbm >= 256)) && ng >= 1 && ng <= 5)
                k_qsa_score_c<4, 5><<<dim3((nbm + 15) / 16, 1), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                    ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale, gpos_dev_);
            else if (sg && qsa_fast())
                qsa_score_small(st_, qiq_.as<float>() + (size_t) g0 * NHI * DI, ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
            else
                k_qsa_score<4><<<dim3((nbm + 255) / 256, (ng + QSA_QT - 1) / QSA_QT), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
        };
        if (!prefetched) score_group(g0,ng,t0,nbm);
        prefetched=false;
        if (gpos_dev_) k_qsa_topk<<<ng, 1024, 0, st_>>>(qsc_.as<float>(), qsa_ldsc_, t0, P, qsa_kb_, qsel_.as<int>() + (size_t) (g0 - a0) * qsa_ldsel_, qsa_ldsel_, gpos_dev_);
        else qsa_topk_launch(st_, qsc_.as<float>(), qsa_ldsc_, t0, ng, P, qsa_kb_, qsel_.as<int>() + (size_t) (g0 - a0) * qsa_ldsel_, qsa_ldsel_);
        if (qsa_audit() && qsa_fast() && !gpos_dev_ && (int64_t) ng * qsa_ldsc_ <= (int64_t) 64 * 70000 && ng * qsa_ldsel_ <= 64 * 4096) {
            QsaAudit & A = g_qsa_audit; A.init();
            k_qsa_score<4><<<dim3((nbm + 255) / 256, (ng + QSA_QT - 1) / QSA_QT), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                ip_[il].as<__half>(), A.sc, qsa_ldsc_, ng, t0, P, scale);
            k_qsa_cmp_sc<<<ng, 256, 0, st_>>>(qsc_.as<float>(), A.sc, qsa_ldsc_, t0, P, A.cnt);
            k_qsa_topk<<<ng, 1024, 0, st_>>>(qsc_.as<float>(), qsa_ldsc_, t0, P, qsa_kb_, A.sel, qsa_ldsel_);
            k_qsa_cmp_sel<<<ng, 256, 0, st_>>>(qsel_.as<int>() + (size_t) (g0 - a0) * qsa_ldsel_, A.sel, qsa_ldsel_, t0, P, qsa_kb_, A.cnt + 1);
            A.step(st_);
        }
        // Once top-k owns qsel_, qsc_ is free for the next group.
        // Leave qsel_, the miss list and cache map intact until attention finishes.
        if (kvh_fold_ && AG==QG && a0+AG<nq && !gpos_dev_ && !qsa_audit()) {
            prepared=kvh_get(il,0,na,true);
            if (prepared) {
                const int next=a0+AG, nnext=std::min(QG,nq-next), tnext=pbase+s0+next;
                score_group(next,nnext,tnext,(tnext+nnext)/P);
                prefetched=true;
                fold_kv_[il]->qsa_wait(st_);
            }
        }
    }
    qsa_attn_q(il, s0 + a0, 0, na, r8 && na == nt, prepared);
    }
    out_attn(il, nt);
    return true;
}
