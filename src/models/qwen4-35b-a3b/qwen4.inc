// qwen4exp (Qwen4-35B-A3B) kernels, included by qwen35.hip after the MoE kernels. Reference: llama.cpp
// src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, build_ple, graph_mtp, the indexer cache). DRAFT (qwen4-draft
// branch): not compiled or run yet; scratch/v11/qwen4-bringup.md has the test plan and the open questions.
//
// Layouts: the residual R holds hc streams of E floats a token, [t][s][i] (ggml [n_embd, hc, T]); per-stream weights
// (hc_*_norm, ple_norm_*, nextn.hnorm) are [s][i] (hc E floats).

// ---------------------------------------------------------------- hyper-connections

// xn[t][s] = rms(R[t][s]) * w[s] (ggml_rms_norm over one stream, then the [E, hc] gamma the converter folded to 1 + w).
// Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_hc_norm(const float * __restrict__ R, const float * __restrict__ w, float * __restrict__ y,
                                                int E, float eps) {
    __shared__ float sh[BS / 64];
    const int64_t r = ((int64_t) blockIdx.y * gridDim.x + blockIdx.x) * E;
    const float * xr = R + r, * wr = w + (int64_t) blockIdx.x * E;
    float s = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) s += xr[i] * xr[i];
    s = block_sum<BS>(s, sh);
    const float sc = rsqrtf(s / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) y[r + i] = sc * xr[i] * wr[i];
}

// li: the down_inject (or down) matvec, NL floats a token = rank lo rows then hc inject rows. Both scaled by 1 / hc
// (ggml_scale before the split); lo2 = silu(lo) (rank floats a token); inj (hc a token; null for the final mixers,
// which have no inject rows). Block t.
// isrc (not null): the unfused layout's inject rows, raw [t][hc] (hc_*_inject, fp32 rows, matvec), in place of li's rows rank ..
__global__ void k_hc_lo(const float * __restrict__ li, int NL, int rank, int hc, float * __restrict__ lo2, float * __restrict__ inj,
                        const float * __restrict__ isrc = nullptr) {
    const int t = blockIdx.x;
    const float sc = 1.0f / (float) hc;
    li += (int64_t) t * NL;
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
        const float v = li[j] * sc;
        lo2[(int64_t) t * rank + j] = v / (1.0f + expf(-v));
    }
    if (inj) for (int s = threadIdx.x; s < hc; s += blockDim.x) inj[t * hc + s] = (isrc ? isrc[t * hc + s] : li[rank + s]) * sc;
}

// block input x[t][i] = (sum over the streams, in order, of xn[t][s][i] sigmoid(g[t][s][i])) / hc (the unfused ggml
// path: the stream views added one by one, then ggml_scale); also as q8_1 rows (q; null: none). Grid ((E + 255) / 256,
// nt), block 256; E % 32 == 0 (whole 32-groups exit together for q8_1_store).
__global__ void k_hc_mix(const float * __restrict__ xn, const float * __restrict__ g, int E, int hc, float * __restrict__ x,
                         block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const int64_t b = (int64_t) t * hc * E + i;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float gg = g[b + (int64_t) s * E];
        a += xn[b + (int64_t) s * E] * (1.0f / (1.0f + expf(-gg)));
    }
    a *= 1.0f / (float) hc;
    x[(int64_t) t * E + i] = a;
    if (q) q8_1_store(a, q + (int64_t) t * (E / 32), i);
}

// build_hc_combine: R[t][s] += block_out[t] * 2 sigmoid(inj[t][s]). Grid ((E + 255) / 256, nt), block 256.
__global__ void k_hc_post(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float b = bo[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s])));
        R[((int64_t) t * hc + s) * E + i] += b * w;
    }
}

// MTP consumes just the final residual. Write each of its streams directly
// to the persistent draft buffer after the KV updates for all rows.
__global__ void k_hc_post_last(const float * __restrict__ residual, const float * __restrict__ block,
        const float * __restrict__ inj, float * __restrict__ dst, int E) {
    const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y;
    if (i >= E) return;
    const float w = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
    dst[s * E + i] = residual[s * E + i] + block[i] * w;
}

// the residual at the first layer: every stream a copy of the token's embedding row. Grid ((E + 255) / 256, nt).
__global__ void k_hc_bcast(const float * __restrict__ e, float * __restrict__ R, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float v = e[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) R[((int64_t) t * hc + s) * E + i] = v;
}

// MTP input (graph_mtp): row (t, s) of cat = [rms(e[t]) enorm ; rms(h[t][s]) hnorm[s]] (2 E floats), the eh_proj input of
// stream s. Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_mtp_cat(const float * __restrict__ e, const float * __restrict__ en, const float * __restrict__ h,
                                                const float * __restrict__ hn, float * __restrict__ cat, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const float * er = e + (int64_t) t * E, * hr = h + ((int64_t) t * hc + s) * E, * hw = hn + (int64_t) s * E;
    float * o = cat + ((int64_t) t * hc + s) * 2 * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += er[i] * er[i]; b += hr[i] * hr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) { o[i] = sa * er[i] * en[i]; o[E + i] = sb * hr[i] * hw[i]; }
}

// G9_MTP_HPOOL=1: k_mtp_cat with pre_fc_norm_hidden (nextn.hnorm, hc E weights) as ONE rms over all hc streams of token t
// (vLLM's qwen4_exp MTP: RMSNorm(hc E) on the flattened streams, then each stream through eh_proj's hidden half) instead
// of one rms a stream (llama.cpp graph_mtp). Only the drafts change: the verify decides every token. Block (s, t); each
// block sums the token's whole hc E row itself (no exchange between blocks).
template <int BS>
__global__ void __launch_bounds__(BS) k_mtp_cat_pool(const float * __restrict__ e, const float * __restrict__ en, const float * __restrict__ h,
                                                     const float * __restrict__ hn, float * __restrict__ cat, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const float * er = e + (int64_t) t * E, * ht = h + (int64_t) t * hc * E, * hr = ht + (int64_t) s * E, * hw = hn + (int64_t) s * E;
    float * o = cat + ((int64_t) t * hc + s) * 2 * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) a += er[i] * er[i];
    for (int i = threadIdx.x; i < hc * E; i += BS) b += ht[i] * ht[i];
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / (hc * E) + eps);
    for (int i = threadIdx.x; i < E; i += BS) { o[i] = sa * er[i] * en[i]; o[E + i] = sb * hr[i] * hw[i]; }
}

// ---------------------------------------------------------------- PLE (n-gram embedding, build_ple)

// block (s, t). key (hc E a token) and val (E a token): the ple_key / ple_value matvecs of the gathered n-gram rows.
// sc = sum_i (rms(key_s) nk_s)_i (rms(R_s) nq_s)_i / sqrt(E); g = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6)));
// pg[t][s] = g val[t] (the gated value); pn[t][s] = rms(pg[t][s]) ncv_s (the conv input)
template <int BS>
__global__ void __launch_bounds__(BS) k_ple_gate(const float * __restrict__ key, const float * __restrict__ val, const float * __restrict__ R,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ ncv, float * __restrict__ pg,
        float * __restrict__ pn, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    const float * kr = key + r, * xr = R + r, * vr = val + (int64_t) t * E;
    const float * wk = nk + (int64_t) s * E, * wq = nq + (int64_t) s * E, * wc = ncv + (int64_t) s * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += kr[i] * kr[i]; b += xr[i] * xr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) d += (sa * kr[i] * wk[i]) * (sb * xr[i] * wq[i]);
    d = block_sum<BS>(d, sh) * (1.0f / sqrtf((float) E));
    const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float sg = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
    const float g = 1.0f / (1.0f + expf(-(sg * mag)));
    float c = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { const float v = vr[i] * g; pg[r + i] = v; c += v * v; }
    c = block_sum<BS>(c, sh);
    const float scn = rsqrtf(c / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) pn[r + i] = scn * pg[r + i] * wc[i];
}

// depthwise causal conv over time (im2col + mul_mat in build_ple): channel c of C = hc E, kernel KC, dilation D;
// y[t] = sum_k w[c KC + k] x[t - (KC - 1 - k) D], x = pn (this chunk) or hist (the HN = (KC - 1) D rows before it, oldest
// first); R[t][c] += pg[t][c] + silu(y). One thread a channel, the chunk's tokens in order.
__global__ void k_ple_conv(const float * __restrict__ pn, const float * __restrict__ pg, const float * __restrict__ hist,
                           const float * __restrict__ w, float * __restrict__ R, int nt, int C, int KC, int D) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    for (int t = 0; t < nt; ++t) {
        float y = 0.0f;
        for (int k = 0; k < KC; ++k) {
            const int o = t - (KC - 1 - k) * D;
            const float x = o >= 0 ? pn[(int64_t) o * C + c] : hist[(int64_t) (HN + o) * C + c];
            y += w[(int64_t) c * KC + k] * x;
        }
        R[(int64_t) t * C + c] += pg[(int64_t) t * C + c] + y / (1.0f + expf(-y));
    }
}

// the conv history after a committed tokens: the last HN rows of [hist ; pn[0 .. a)] into ho (a different buffer: the
// per-slot pair ping-pongs)
__global__ void k_ple_hist(const float * __restrict__ hist, const float * __restrict__ pn, int a, int C, int HN, float * __restrict__ ho) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < HN; ++j) {
        const int src = a + j;
        ho[(int64_t) j * C + c] = src < HN ? hist[(int64_t) src * C + c] : pn[(int64_t) (src - HN) * C + c];
    }
}

// ---------------------------------------------------------------- QSA indexer cache (phase 2 groundwork)
// The indexer cache tracks the KV rows: raw keys k_proj . x (DI = 128 floats, f16) a row; every complete block of P rows
// gets a pooled key = rope(rms(mean of the P raw keys) * k_norm, position of the first member), f16. A block's pooled key
// is (re)computed whenever its last member is written, so rows rolled back after a rejected draft are recomputed, never
// kept (open question 4 of the plan, resolved this way).
// Pooled keys are stored piece-major: blocks in groups of 64, a group = 16 pieces x 64 blocks x 8 dims, so the
// 64 lanes of a scoring wave (a block each) read piece u of their blocks as one contiguous 1 KB, where the row-major
// table had each load touch 64 separate cache lines. Piece u of group g sits in slot (u + g) % 16, so waves of
// neighbouring groups do not all hit the same HBM channels at once. Only addresses change: every value and every sum
// is the same. Allocations and chat-resume copies are whole groups (q4_ip_rows). k_qs_score over 78K tokens, 512
// queries: 1587 -> 1140 us; prompt reads of 1-4K new tokens +0.8 % at 32K, +1.7 % at 64K, +2.5 % at 98K.
static __host__ __device__ __forceinline__ int64_t q4_ipo(int64_t j, int t) {   // half index of dim t of block j (DI 128)
    return (j >> 6) * 8192 + ((((t >> 3) + (int) (j >> 6)) & 15) << 9) + ((j & 63) << 3) + (t & 7);
}
static __host__ __device__ __forceinline__ int64_t q4_ipu(int64_t j, int u) {   // uint4 index of piece u of block j
    return (j >> 6) * 1024 + (((u + (int) (j >> 6)) & 15) << 6) + (j & 63);
}
static inline size_t q4_ip_rows(size_t n) { return (n + 63) / 64 * 64; }

// raw keys of nt tokens at rows pbase .. : f16, row r at r % R (host KV: a ring). Grid nt, block DI.
__global__ void k_idx_raw(const float * __restrict__ kr, __half * __restrict__ ik, int pbase, int DI, int R) {
    const int t = blockIdx.x, i = threadIdx.x;
    ik[(int64_t) ((pbase + t) % R) * DI + i] = __float2half(kr[(int64_t) t * DI + i]);
}

// pooled keys of blocks j0 .. j0 + gridDim.x - 1 (each complete: rows j P .. j P + P - 1 written). Block DI (= 128) threads.
// The position is the first row in the pool, from the image position table when present. The mean is a sum in
// member order, then / P (ggml_mean / pool_1d avg: to check against upstream's op, open question 6).
__global__ void __launch_bounds__(128) k_idx_pool(const __half * __restrict__ ik, const float * __restrict__ kn, __half * __restrict__ ip,
                                                  int j0, int P, int DI, float eps, RopeP rp, int pos_off, int R, const int * pool_pos) {
    __shared__ float sh[128 + 8];
    const int j = j0 + blockIdx.x, t = threadIdx.x;
    float m = 0.0f;
    for (int r = 0; r < P; ++r) m += __half2float(ik[(((int64_t) j * P + r) % R) * DI + t]);
    m *= 1.0f / (float) P;
    float s = m * m;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
    const float xn = rsqrtf(s / DI + eps) * m * kn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;   // text: all four M-RoPE components equal
    if (t < rp.n_dims) {   // k_attn_prep's rotation (only the first n_dims of the head rotate)
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(pool_pos ? pool_pos + 4 * j : nullptr, p0, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ip[q4_ipo(j, t)] = __float2half(r);
}

// ---------------------------------------------------------------- decode fast path (nt <= mv_cols_): fewer launches
// The mixer as 5 launches (was 8): k_hc_post_norm (the previous block's combine + this mixer's norm + its q8_1),
// down_inject split-K (mv_q8 ks partials), k_hc_lo2 (partial sum + scale + silu -> q8_1, inject), up, k_hc_mix.
// decode() and forward_n() both take it, so check-n stays bit-exact.

// block (s, t): R[t][s] += bo[t] * 2 sigmoid(inj[t][s]) (bo null: none), then xn = rms(R[t][s]) * w[s], fp32 and as
// q8_1 (the q8 row of a token is hc E wide, stream s at block s E / 32). E % BS == 0.
template <int BS>
__global__ void __launch_bounds__(BS) k_hc_post_norm(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ q, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    float * xr = R + r;
    const float * wr = w + (int64_t) s * E;
    float v[16];   // E / BS values a thread (E <= 16 BS)
    const int n = E / BS;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s]))) : 0.0f;
    float ss = 0.0f;
    for (int j = 0; j < n; ++j) {
        const int i = j * BS + threadIdx.x;
        float x = xr[i];
        if (bo) { x += bo[(int64_t) t * E + i] * wi; xr[i] = x; }
        v[j] = x; ss += x * x;
    }
    ss = block_sum<BS>(ss, sh);
    const float sc = rsqrtf(ss / E + eps);
    block_q8_1 * qr = q + ((int64_t) t * hc + s) * (E / 32);
    for (int j = 0; j < n; ++j) {
        const int i = j * BS + threadIdx.x;
        const float o = sc * v[j] * wr[i];
        y[r + i] = o;
        if (q) q8_1_store(o, qr, i);
    }
}

// block t, rank threads: lo = (sum of the ks partials, in order) / hc -> silu -> q8_1 (rank / 32 blocks a token);
// inject likewise (inj null: none). li partial p, token t, row j at li[p ps + t NL + j]. rank % 64 == 0.
__global__ void k_hc_lo2(const float * __restrict__ li, int ks, int64_t ps, int NL, int rank, int hc, block_q8_1 * __restrict__ q,
                         float * __restrict__ inj, const float * __restrict__ isrc = nullptr) {
    const int t = blockIdx.x, j = threadIdx.x;
    const float sc = 1.0f / (float) hc;
    const float * b = li + (int64_t) t * NL;
    float a = 0.0f;
    for (int p = 0; p < ks; ++p) a += b[p * ps + j];
    const float v = a * sc;
    q8_1_store(v / (1.0f + expf(-v)), q + (int64_t) t * (rank / 32), j);
    if (inj && j < hc) {
        float c = 0.0f;
        if (isrc) c = isrc[t * hc + j];   // unfused inject: one raw value (no split-K partials)
        else for (int p = 0; p < ks; ++p) c += b[p * ps + rank + j];
        inj[t * hc + j] = c * sc;
    }
}

// router logits, fp32 weights as raw rows [n][E] (ffn_gate_inp, not a v4 matrix for qwen4): out[t][n] = W[n] . x[t].
// A wave a row (lane k = lane + 64 j, then a shuffle tree). Grid (N / 4, nt), block 256.
__global__ void __launch_bounds__(256) k_router_f32(const float * __restrict__ W, const float * __restrict__ x, int E, int N, float * __restrict__ out) {
    const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64, t = blockIdx.y;
    if (n >= N) return;
    const float * wr = W + (int64_t) n * E, * xr = x + (int64_t) t * E;
    float a = 0.0f;
    for (int k = l; k < E; k += 64) a += wr[k] * xr[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
    if (l == 0) out[(int64_t) t * N + n] = a;
}

// Flash-Next (E = NV x 256, NV = 10): k_router_f32 with every float4 load of the row and of x issued before the sums
// (the runtime-bound scalar loop waited a memory round trip an iteration: 21-37 GB/s, ~7 ms a token for the router and
// the hc inject rows). Other sums than k_router_f32 (so Flash-Next only; Qwen4 / Inkling keep theirs bit for bit).
template <int NV>   // rows of E = nc x NV x 256 floats (the router: nc 1; the hc inject rows over all streams: nc = hc)
__global__ void __launch_bounds__(256) k_router_f32w(const float * __restrict__ W, const float * __restrict__ x, int E, int N, float * __restrict__ out) {
    const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64, t = blockIdx.y;
    if (n >= N) return;
    const float4 * w4 = (const float4 *) (W + (int64_t) n * E), * x4 = (const float4 *) (x + (int64_t) t * E);
    const int nc = E / (NV * 256);
    float a = 0.0f;
    for (int c = 0; c < nc; ++c, w4 += NV * 64, x4 += NV * 64) {
        float4 a4[NV], b4[NV];
#pragma unroll
        for (int k = 0; k < NV; ++k) { a4[k] = w4[k * 64 + l]; b4[k] = x4[k * 64 + l]; }
#pragma unroll
        for (int k = 0; k < NV; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
    if (l == 0) out[(int64_t) t * N + n] = a;
}

// out[t][n] = W[n] . x[t] for nt columns: the wide kernel when `wide` (Flash-Next: qwen4 && n_embd 2560, E % 2560 == 0; G9_ROUTER_WIDE=0
// turns it off) and both pointers are 16-byte aligned, else k_router_f32
static inline void router_f32(bool wide, const float * W, const float * x, int E, int N, float * out, int nt, hipStream_t st) {
    static const bool on = !getenv("G9_ROUTER_WIDE") || atoi(getenv("G9_ROUTER_WIDE")) != 0;
    if (on && wide && E % 2560 == 0 && ((uintptr_t) W | (uintptr_t) x) % 16 == 0)
        k_router_f32w<10><<<dim3((N + 3) / 4, nt), 256, 0, st>>>(W, x, E, N, out);
    else k_router_f32<<<dim3((N + 3) / 4, nt), 256, 0, st>>>(W, x, E, N, out);
}

// Flash-Next GSQ hc mixer, one launch for three (the hc inject router, the split-K sum, k_hc_lo), the same arithmetic:
// wave s < hc computes inject row s . hxn[t] as k_router_f32w<10> does; the rank lo rows are the ks partials summed in
// k_sum_parts' order; then k_hc_lo's silu and scaling. Block t, 256 threads (hc <= 4 waves); E % 2560 == 0.
__global__ void __launch_bounds__(256) k_hc_lo_fused(const float * __restrict__ part, int ks, int64_t ps, int NL, int rank, int hc,
        float * __restrict__ lo2, float * __restrict__ inj, const float * __restrict__ IW, const float * __restrict__ hxn, int E) {
    __shared__ float irow[4];
    const int t = blockIdx.x, w = threadIdx.x / 64, l = threadIdx.x % 64;
    constexpr int NV = 10;
    if (inj && w < hc) {
        const float4 * w4 = (const float4 *) (IW + (int64_t) w * E), * x4 = (const float4 *) (hxn + (int64_t) t * E);
        const int nc = E / (NV * 256);
        float a = 0.0f;
        for (int c = 0; c < nc; ++c, w4 += NV * 64, x4 += NV * 64) {
            float4 a4[NV], b4[NV];
#pragma unroll
            for (int k = 0; k < NV; ++k) { a4[k] = w4[k * 64 + l]; b4[k] = x4[k * 64 + l]; }
#pragma unroll
            for (int k = 0; k < NV; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (l == 0) irow[w] = a;
    }
    const float sc = 1.0f / (float) hc;
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < ks; ++k) a += part[k * ps + (int64_t) t * NL + j];
        const float v = a * sc;
        lo2[(int64_t) t * rank + j] = v / (1.0f + expf(-v));
    }
    __syncthreads();
    if (inj && threadIdx.x < hc) inj[t * hc + threadIdx.x] = irow[threadIdx.x] * sc;
}

// prefill chunks: the router logits as a tiled fp32 GEMM (64 experts x 64 tokens a block, k steps of 32; 4 x 4 a
// thread). Two-level sums (32-term tile partials); not bit-equal to k_router_f32 (prefill only, G9_ROUTER_GEMM=0 turns it off; E % 32 == 0).
template <int BN, int BT, bool PF>   // tile BN experts x BT tokens, 256 threads, (BN / 16) x (BT / 16) outputs a thread; PF: prefetch
__global__ void __launch_bounds__(256) k_router_gemm(const float * __restrict__ W, const float * __restrict__ x, int E, int N, int nt,
                                                     float * __restrict__ out) {
    constexpr int RN = BN / 16, RT = BT / 16;
    __shared__ float ws[32][BN + 1], xs[32][BT + 1];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    float acc[RN][RT] = {};
    // the next k tile is loaded into registers while this one is summed (a load, a barrier and a sum a tile left
    // every tile's global latency exposed); same values, same sums
    float rw[BN * 32 / 256], rx[BT * 32 / 256];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < BN * 32 / 256; ++u) {
            const int l = tid + 256 * u, r = l / 32, k = l % 32;
            rw[u] = n0 + r < N ? W[(int64_t) (n0 + r) * E + k0 + k] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < BT * 32 / 256; ++u) {
            const int l = tid + 256 * u, r = l / 32, k = l % 32;
            rx[u] = t0 + r < nt ? x[(int64_t) (t0 + r) * E + k0 + k] : 0.0f;
        }
    };
    if (PF) fetch(0);
    for (int k0 = 0; k0 < E; k0 += 32) {
        float tp[RN][RT] = {};   // two-level sum: 32-term tile partials, then the running sum
        if (!PF) fetch(k0);
#pragma unroll
        for (int u = 0; u < BN * 32 / 256; ++u) { const int l = tid + 256 * u; ws[l % 32][l / 32] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * 32 / 256; ++u) { const int l = tid + 256 * u; xs[l % 32][l / 32] = rx[u]; }
        __syncthreads();
        if (PF && k0 + 32 < E) fetch(k0 + 32);
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            float a[RN], c[RT];
#pragma unroll
            for (int i = 0; i < RN; ++i) a[i] = ws[k][tx + 16 * i];
#pragma unroll
            for (int j = 0; j < RT; ++j) c[j] = xs[k][ty + 16 * j];
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) tp[i][j] = fmaf(a[i], c[j], tp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < RN; ++i)
#pragma unroll
            for (int j = 0; j < RT; ++j) acc[i][j] += tp[i][j];
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int t = t0 + ty + 16 * j;
        if (t >= nt) continue;
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int n = n0 + tx + 16 * i;
            if (n < N) out[(int64_t) t * N + n] = acc[i][j];
        }
    }
}

// k_moe_route with the top K picked by K rounds of a block argmax (larger p first, equal p: lower id) in place of the
// O(n^2) rank count: the same ids, weights and order. n <= 256, K <= 32, block 256.
// BS: the block (256, or 512 for 512 experts); n <= BS
template <int BS>
__global__ void __launch_bounds__(BS) k_moe_route2(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    constexpr int NW = BS / 64;
    __shared__ float sh[NW], pw[32], rv[NW];
    __shared__ int pid[32], ri[NW];
    const int e = threadIdx.x, t = blockIdx.x;
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    const float l = e < n ? lg[e] : -INFINITY;
    const float mx = block_max<BS>(l, sh);
    const float ex = e < n ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<BS>(ex, sh));
    float key = e < n ? p : -INFINITY;
    for (int k = 0; k < K; ++k) {
        float bv = key; int bi = e < n ? e : 0x7fffffff;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        __syncthreads();
        if ((e & 63) == 0) { rv[e >> 6] = bv; ri[e >> 6] = bi; }
        __syncthreads();
        bv = rv[0]; bi = ri[0];
        for (int w = 1; w < NW; ++w) if (rv[w] > bv || (rv[w] == bv && ri[w] < bi)) { bv = rv[w]; bi = ri[w]; }
        if (e == bi) { pid[k] = e; pw[k] = p; key = -INFINITY; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
    if (ws) {
        x += (int64_t) t * E;
        float d = 0.0f;
        for (int i = e; i < E; i += BS) d += ws[i] * x[i];
        d = block_sum<BS>(d, sh);
        if (e == 0) sg[t] = 1.0f / (1.0f + expf(-d));
    }
}

#include "qwen4_dec.inc"

// ---------------------------------------------------------------- prompt chunks: the mixer's int8 GEMM inputs in place
// G9_HC_PQ (default 1; 0: as before). A prompt chunk's mixer ran k_hc_post_norm (R, and the norms hxn: hc E floats a
// token), then Gemm's k_qx read hxn back to make the down GEMM's int8 rows, k_hc_mix read hxn again with the gate, and
// k_qx read the mixer's output to make the next GEMM's int8 rows. Now k_hc_post_norm_pq writes the down GEMM's int8
// rows itself and each (token, stream)'s scale, and k_hc_mix_pq computes the norms again from R (sc v w, the same two
// products in the same order) and writes the next GEMM's int8 rows of its output. hxn is not written. The same values
// everywhere (k_qx's math; max and integer sums are order-free), so the same bits. Isolated, a 1968-token chunk:
// post_norm + k_qx + mix + k_qx 787 -> 576 us a mixer (two mixers a layer).

// k_qx's output (xq int8 [T][K], xd [T][K / 32], xs [T][K / 16]) for 8 consecutive values y = elements e .. e + 7 (e % 8
// == 0) of the flat [T][K] array, from the 4 lanes 4 b .. 4 b + 3 of a wave holding one 32-block: amax / 127, round(y / d),
// the two 16-sums times d (DPP quad_perm xor 1 / xor 2; all 4 lanes active)
static __device__ __forceinline__ void qx_store8(const float (&y)[8], int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xs, int64_t e) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, __int_as_float(q4_dppi<0xB1>(__float_as_int(amax))));
    amax = fmaxf(amax, __int_as_float(q4_dppi<0x4E>(__float_as_int(amax))));
    const float d = amax / 127.0f;
    uint32_t pk[2] = {0u, 0u};
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = amax == 0.0f ? 0 : (int) roundf(y[k] / d);
        sum += q;
        pk[k / 4] |= (uint32_t) (uint8_t) (int8_t) q << (8 * (k % 4));
    }
    sum += q4_dppi<0xB1>(sum);   // lanes 4 b, 4 b + 1: values 0 .. 15 of the block; 4 b + 2, 4 b + 3: 16 .. 31
    *(uint2 *) (xq + e) = make_uint2(pk[0], pk[1]);
    const int64_t b = e / 32;
    const int r = (int) ((e / 8) % 4);
    if (r == 0) { xd[b] = d; xs[2 * b] = d * (float) sum; }
    else if (r == 2) xs[2 * b + 1] = d * (float) sum;
}

// k_hc_post_norm (no q8_1) for E = NJ BS: the norms go out as the down GEMM's int8 rows (row t: K = hc E, stream s at
// s E; through LDS, 8 consecutive values a thread) and sc of (t, s) to scs[t hc + s], in place of y. The loops are
// unrolled (all loads first): the products and sums are k_hc_post_norm's, written out (fma where it contracts them).
// The norm weights, bo and inj load with x, before the block sum (they were loaded after it); same bits.
template <int BS, int NJ>
__global__ void __launch_bounds__(BS) k_hc_post_norm_pq(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, float * __restrict__ scs, int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xs,
        float eps) {
    constexpr int E = NJ * BS;
    __shared__ float sh[BS / 64];
    __shared__ float lo[E];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    float * xr = R + r;
    const float * wr = w + (int64_t) s * E;
    float v[NJ], wv[NJ], bv[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int i = j * BS + threadIdx.x;
        v[j] = xr[i]; wv[j] = wr[i];
        if (bo) bv[j] = bo[(int64_t) t * E + i];
    }
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s]))) : 0.0f;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int i = j * BS + threadIdx.x;
        float x = v[j];
        if (bo) { x = __fmaf_rn(bv[j], wi, x); xr[i] = x; }
        v[j] = x; ss = __fmaf_rn(x, x, ss);
    }
    ss = block_sum<BS>(ss, sh);
    const float sc = rsqrtf(ss / E + eps);
    if (threadIdx.x == 0) scs[t * hc + s] = sc;
#pragma unroll
    for (int j = 0; j < NJ; ++j) { const int i = j * BS + threadIdx.x; lo[i] = sc * v[j] * wv[j]; }
    __syncthreads();
    for (int c = threadIdx.x; c < E / 8; c += BS) {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = lo[c * 8 + k];
        qx_store8(y, xq, xd, xs, r + c * 8);
    }
}

// k_hc_mix with each norm computed again from R (k_hc_post_norm's sc v w), 8 consecutive elements a thread (each
// element's sums are its own, so the same bits), q8_1 as before and, xq non-null, the output's int8 rows (K = E) for
// the next GEMM on x. Grid (E / 2048, nt), block 256; E % 2048 == 0.
__global__ void __launch_bounds__(256) k_hc_mix_pq(const float * __restrict__ R, const float * __restrict__ scs, const float * __restrict__ w,
                            const float * __restrict__ g, int E, int hc, float * __restrict__ x, block_q8_1 * __restrict__ q,
                            int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xs) {
    const int i0 = (blockIdx.x * 256 + threadIdx.x) * 8, t = blockIdx.y;
    const int64_t b = (int64_t) t * hc * E + i0;
    float a[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float sc = scs[t * hc + s];
        const float4 * gp = (const float4 *) (g + b + (int64_t) s * E), * rp = (const float4 *) (R + b + (int64_t) s * E),
                     * wp = (const float4 *) (w + (int64_t) s * E + i0);
        const float4 g0 = gp[0], g1 = gp[1], r0 = rp[0], r1 = rp[1], w0 = wp[0], w1 = wp[1];
        const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}, rr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w},
                    ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float xn = sc * rr[k] * ww[k];
            a[k] = __fmaf_rn(xn, 1.0f / (1.0f + expf(-gg[k])), a[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] *= 1.0f / (float) hc;
    float4 * xo = (float4 *) (x + (int64_t) t * E + i0);
    xo[0] = make_float4(a[0], a[1], a[2], a[3]); xo[1] = make_float4(a[4], a[5], a[6], a[7]);
    q8_1_store8(a, q + (int64_t) t * (E / 32), i0 / 8);
    if (xq) qx_store8(a, xq, xd, xs, (int64_t) t * E + i0);
}
// k_hc_mix_pq4: k_hc_mix_pq for HC streams known at compile time, 4 consecutive elements a thread (512 threads a 2048-slice,
// grid (E / 2048, nt) as before): every stream's g, R and w load first (k_hc_mix_pq's loop over s loaded each stream's
// after the previous one's sums), then the same sums in the same order. A 32-block is on 8 lanes, so the quantizers
// take amax and the integer sums over 8 lanes (DPP xor 1 / xor 2, then xor 4); their formulas are q8_1_store8's and
// qx_store8's (d = amax / 127, q = round(y / d), ds = (d, d sum), xs = d times the 16-sums), and max and integer sums
// are order-free, so the same bits. 60 VGPRs. Isolated, 1999 tokens, hc 4: 300 -> 238 us.
template <int HC>
__global__ void __launch_bounds__(512) k_hc_mix_pq4(const float * __restrict__ R, const float * __restrict__ scs, const float * __restrict__ w,
                            const float * __restrict__ g, int E, float * __restrict__ x, block_q8_1 * __restrict__ q,
                            int8_t * __restrict__ xq, float * __restrict__ xd, float * __restrict__ xs) {
    constexpr int hc = HC;
    const int i0 = (blockIdx.x * 512 + threadIdx.x) * 4, t = blockIdx.y;
    const int64_t b = (int64_t) t * hc * E + i0;
    float4 G[HC], RR[HC], WW[HC];
    float scv[HC];
#pragma unroll
    for (int s = 0; s < hc; ++s) {
        G[s] = *(const float4 *) (g + b + (int64_t) s * E); RR[s] = *(const float4 *) (R + b + (int64_t) s * E);
        WW[s] = *(const float4 *) (w + (int64_t) s * E + i0); scv[s] = scs[t * hc + s];
    }
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < hc; ++s) {
        const float sc = scv[s];
        const float gg[4] = {G[s].x, G[s].y, G[s].z, G[s].w}, rr[4] = {RR[s].x, RR[s].y, RR[s].z, RR[s].w},
                    ww[4] = {WW[s].x, WW[s].y, WW[s].z, WW[s].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float xn = sc * rr[k] * ww[k];
            a[k] = __fmaf_rn(xn, 1.0f / (1.0f + expf(-gg[k])), a[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) a[k] *= 1.0f / (float) hc;
    *(float4 *) (x + (int64_t) t * E + i0) = make_float4(a[0], a[1], a[2], a[3]);
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) amax = fmaxf(amax, fabsf(a[k]));
    amax = fmaxf(amax, __int_as_float(q4_dppi<0xB1>(__float_as_int(amax))));
    amax = fmaxf(amax, __int_as_float(q4_dppi<0x4E>(__float_as_int(amax))));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    const float d = amax / 127.0f;
    uint32_t pk = 0u, pk8 = 0u;
    int sum = 0, sum8 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qi = amax == 0.0f ? 0 : (int) roundf(a[k] / d);    // qx_store8
        const int8_t q8 = amax == 0.0f ? 0 : roundf(a[k] / d);      // q8_1_store8
        sum += qi; sum8 += q8;
        pk |= (uint32_t) (uint8_t) (int8_t) qi << (8 * k);
        pk8 |= (uint32_t) (uint8_t) q8 << (8 * k);
    }
    const int l8 = threadIdx.x % 8;
    sum8 += q4_dppi<0xB1>(sum8); sum8 += q4_dppi<0x4E>(sum8); sum8 += __shfl_xor(sum8, 4, 64);
    block_q8_1 * qb = q + (int64_t) t * (E / 32) + i0 / 32;
    ((uint32_t *) qb->qs)[l8] = pk8;
    if (l8 == 0) qb->ds = make_half2(d, d * sum8);
    if (xq) {
        sum += q4_dppi<0xB1>(sum); sum += q4_dppi<0x4E>(sum);   // the 16-sum of lanes 4 h .. 4 h + 3
        const int64_t e = (int64_t) t * E + i0;
        *(uint32_t *) (xq + e) = pk;
        const int64_t bb = e / 32;
        if (l8 == 0) { xd[bb] = d; xs[2 * bb] = d * (float) sum; }
        else if (l8 == 4) xs[2 * bb + 1] = d * (float) sum;
    }
}
#include "qwen4_slots.inc"   // q4-slotsmax: decode_batch B > 1 kernels
#include "qwen4_r3.inc"      // small-width expert reuse (G9_R3_MOE)
#include "qwen4_r5.inc"      // dedicated route blocks and parallel top-8 (G9_R5_ROUTER)
#include "qwen4_r6.inc"      // one-card HC producers and consumers (G9_R6_HC)
#include "qwen4_r8.inc"      // attention tiny-kernel fusion (G9_R8_FUSE)
#include "qwen4_r9.inc"      // tile-major gate/up for short verifies (G9_R9_VER)
#include "qwen4_r11.inc"     // same-size packed K experts (G9_R11_PACK)
#include "qwen4_q6x.inc"     // stock-order all-Q6_K experts (G9_Q6_EXACT)
#include "qwen4_mixn.inc"    // the mixer for 2 .. 8 columns in one launch
#include "fn_route.inc"      // Flash-Next: router + route in one launch (G9_FN_ROUTE)
#include "fn_hc.inc"         // fn-hc: the Flash-Next GSQ one-column mixer in 2 launches (G9_FN_HC)
#include "fn_vhc.inc"        // fn-vhc: the same mixer for 2 .. 5 columns, weights read once (G9_FN_VHC)
#include "fn_hc1.inc"        // fn-hc1: the same mixer in one launch (G9_FN_HC1)
