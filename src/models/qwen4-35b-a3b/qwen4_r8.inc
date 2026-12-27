// Qwen4, one card, 1..5 consecutive positions. No new scratch or grid-wide waits.
static bool q4_r8_on() {
    static const char * const v = getenv("G9_R8_FUSE");
    static const bool on = v && !strcmp(v, "1");
    return on;
}

// The original pair launcher checks the type, packing and kernel availability.
// Equal cuts also give waves_for() the same logical shape on both sides.
static bool q4_r8_kv(const DevMat & k, const DevMat & v, const void * xq, float * ko, float * vo, hipStream_t st) {
    return k.L.cut == v.L.cut && k.L.K == Q4_E && k.L.N == 512 && k.L.n_mat == 1 && v.L.n_mat == 1 &&
           mv_q8_pair(k, xq, ko, v, xq, vo, st);
}

// Four equal jobs, one per half of K and V. Only bound the grid by the
// view: keep N=512 as the output stride and the tune key. At the default
// wave target both 8 and 4 row groups give S=8 before the same override.
// Q8 fastn and quad both use Fast<Q8_0>::block, including at NT=2..4.
static bool q4_r17_kv_cols(const DevMat & k, const DevMat & v, const void * xq, float * ko, float * vo, int nt, hipStream_t st) {
    static const bool custom_waves = getenv("G9_WAVES") != nullptr;
    auto ok = [](const V4Layout & a) {
        return a.type == GGML_TYPE_Q8_0 && !a.row && a.K == Q4_E && a.N == 512 && a.n_rg == 8 &&
               a.cut == 1 && a.n_mat == 1 && a.nsb_full == Q4_E / 64 && a.rem == 0;
    };
    if (custom_waves || !ok(k.L) || !ok(v.L)) return false;
    DevMat kl = k, vl = v;
    kl.L.n_rg = vl.L.n_rg = 4;
    DevMat kh = kl, vh = vl;
    kh.d += 4 * kl.L.rg_bytes;
    vh.d += 4 * vl.L.rg_bytes;
    const DevMat * jobs[] = {&kl, &kh, &vl, &vh};
    const void * inputs[] = {xq, xq, xq, xq};
    float * outputs[] = {ko, ko + 256, vo, vo + 256};
    if (!mv_q8_quad(jobs, inputs, outputs, st, nullptr, nt)) return false;
    static const int logged = fprintf(stderr, "qwen4: G9_R17_KV=1 dispatched\n");
    (void) logged;
    return true;
}

struct Q4R8Index {
    const float * kr;
    __half * ik;
    const float * kn;
    __half * ip;
    const int * pool_pos;
    int pbase, pos_off;
};

// One extra block per token writes the raw row. A closing row also owns the
// complete pool. Read only the old prefix from ik: new siblings in this grid
// can run in any order. Round each new member through half before adding it,
// including on replay after a rejected draft. In-VRAM KV only (no wrap).
__global__ void __launch_bounds__(256) k_q4_r8_prep(const float * qg, const float * kin, const float * vin,
        const float * qn, const float * kn, float * qout, float * gate, uint8_t * kc, uint8_t * vc,
        int nh, int nkv, int hd, float eps, RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * pp, Q4R8Index ix,
        const int * d_gp = nullptr) {
    if (d_gp) {
        const int pb = d_gp[0], po = d_gp[1];
        const int64_t rb = kv_row_bytes(q8, hd);
        kc += (size_t) pb * nkv * rb;
        vc += (size_t) pb * nkv * rb;
        p0 = p1 = p2 = p3 = pb + po;
        ix.pbase = pb;
        ix.pos_off = po;
    }
    if ((int) blockIdx.x < nh + nkv) {
        attn_prep_body(qg, kin, vin, qn, kn, qout, gate, kc, vc, nh, nkv, hd, eps, rp, p0, p1, p2, p3, q8, pp);
        return;
    }
    constexpr int DI = 128, P = 4;
    const int t = threadIdx.x, b = blockIdx.y, row = ix.pbase + b, j = row / P;
    if (t < DI) ix.ik[(int64_t) row * DI + t] = __float2half(ix.kr[b * DI + t]);
    if (row % P != P - 1) return;   // block-uniform

    // k_idx_pool's member order, wave tree, ascending wave sum and rotation.
    // The top two waves participate in both barriers, but never access a row.
    extern __shared__ float sh[];
    float m = 0.0f;
    if (t < DI) {
#pragma unroll
        for (int r = 0; r < P; ++r) {
            const int a = j * P + r;
            const __half x = a < ix.pbase ? ix.ik[(int64_t) a * DI + t] : __float2half(ix.kr[(a - ix.pbase) * DI + t]);
            m += __half2float(x);
        }
        m *= 1.0f / (float) P;
        float s = m * m;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if (t % 64 == 0) sh[DI + t / 64] = s;
    }
    __syncthreads();
    float xn = 0.0f;
    if (t < DI) {
        float s = 0.0f;
        for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
        xn = rsqrtf(s / DI + eps) * m * ix.kn[t];
        sh[t] = xn;
    }
    __syncthreads();
    if (t >= DI) return;
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(ix.pool_pos ? ix.pool_pos + 4 * j : nullptr, j * P + ix.pos_off, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ix.ip[(int64_t) j * DI + t] = __float2half(r);
}

// Text with FP16 KV: Q, K and the closing pool share one normalization
// and RoPE body. Layer-attn dispatch checks all dimensions and positions.
// Keep the original kernel for image positions and quantized KV.
__global__ void __launch_bounds__(256) k_q4_r19_prep(const float * qg, const float * kin, const float * vin,
        const float * qn, const float * kn, float * qout, float * gate, uint8_t * kc, uint8_t * vc,
        int, int, int, float eps, RopeP rp, int p0, int, int, int, int, const int *, Q4R8Index ix) {
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const bool index = h == 18, query = h < 16;
    const int row = ix.pbase + b, d = index ? 128 : 256;
    const int q = (b * 16 + h) * 256, k = (b * 2 + h - 16) * 256;
    float x = 0.0f;
    if (index) {
        if (t < 128) ix.ik[(int64_t) row * 128 + t] = __float2half(ix.kr[b * 128 + t]);
        if (row % 4 != 3) return;
        if (t < 128) {
#pragma unroll
            for (int a = row - 3; a <= row; ++a) {
                const __half v = a < ix.pbase ? ix.ik[(int64_t) a * 128 + t] : __float2half(ix.kr[(a - ix.pbase) * 128 + t]);
                x += __half2float(v);
            }
            x *= 0.25f;
        }
    } else x = query ? qg[2 * q + t] : kin[k + t];

    extern __shared__ float sh[];
    float ss = x * x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
    if ((t & 63) == 0) sh[256 + t / 64] = ss;
    __syncthreads();
    if (t < d) {
        ss = 0.0f;
        for (int i = 0; i < d / 64; ++i) ss += sh[256 + i];
        x = rsqrtf(ss / d + eps) * x * (index ? ix.kn[t] : query ? qn[t] : kn[t]);
        sh[t] = x;
    }
    __syncthreads();
    if (t >= d) return;
    if (t < rp.n_dims) {
        const int half = rp.n_dims / 2, i = t < half ? t : t - half;
        const int p = index ? row - 3 + ix.pos_off : p0 + b;
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        x = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (index) ix.ip[(int64_t) (row / 4) * 128 + t] = __float2half(x);
    else if (query) {
        qout[q + t] = x;
        gate[q + t] = qg[2 * q + 256 + t];
    } else {
        ((__half *) kc)[k + t] = __float2half(x);
        ((__half *) vc)[k + t] = __float2half(vin[k + t]);
    }
}

// Dense verify uses one partial buffer and chunk count per column. A single
// query or one QSA group uses z=0 with all of its rows packed together.
struct Q4R8Chunks { int n[5]; };
template <int QB, int GW, bool INV_FWHT = false>
__global__ void __launch_bounds__(QB * GW * 64) k_q4_r8_combine(const float * part, const float * gate, float * out,
        block_q8_1 * q, int rows, Q4R8Chunks chunks, int64_t ps) {
    const int b = blockIdx.z, h = blockIdx.x, by = blockIdx.y;
    const int base = b * rows * 256;
    const float v = attn_combine_body<QB, GW, INV_FWHT>(part + b * ps, gate + base, out + base, chunks.n[b], rows, h, by);
    if constexpr (INV_FWHT) {
        // QB=4: threads 0..255 (4 waves) hold the 256 inverse-rotated output dims in contiguous order.
        if (threadIdx.x < 256) {
            const int i = base + h * 256 + threadIdx.x;
            q8_1_store(v, q, i);
        }
    } else {
        // For QB=1, precisely wave 0 wrote this quarter. Each lane consumes its
        // own FP32 result and both 32-lane groups are complete (no LDS handoff).
        if (threadIdx.x < 64) {
            const int i = base + h * 256 + by * 64 + threadIdx.x;
            q8_1_store(v, q, i);
        }
    }
}

static void q4_r8_combine(hipStream_t st, const float * part, const float * gate, float * out, void * q,
                          int rows, Q4R8Chunks chunks, int nz = 1, int64_t ps = 0, bool inv_fwht = false) {
    if (inv_fwht) {
        const dim3 grid(rows, 1, nz);
        if (rows <= 48) k_q4_r8_combine<4, 4, true><<<grid, 1024, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
        else k_q4_r8_combine<4, 1, true><<<grid, 256, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
        return;
    }
    const dim3 grid(rows, 4, nz);
    if (rows <= 48) k_q4_r8_combine<1, 16, false><<<grid, 1024, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
    else k_q4_r8_combine<1, 4, false><<<grid, 256, 0, st>>>(part, gate, out, (block_q8_1 *) q, rows, chunks, ps);
}

// Dense Qwen4 FP16 only, 1..8 consecutive queries over the same KV rows.
// CH=32, so the first softmax step is also the last. Keep the final partial
// chunk's clamped loads and masks, and each column's own m/l offset.
__global__ void __launch_bounds__(256) k_q4_r20_split(const float * q, const __half * K, const __half * V,
        float * part, int ps, int n0, float scale) {
    const int b = blockIdx.z, ch = blockIdx.y, n = n0 + b, nch = (n + 31) >> 5;
    if (ch >= nch) return;
    attn_split_body<8, true, true>(q + b * 4096, K, V, part + b * ps, n, 2, 32, scale, 16, blockIdx.x, ch, nch);
}

// At most 64 chunks. Wave 0 replaces the two LDS trees. At offset o,
// lanes k < o read k+o, exactly the operands used by attn_combine_body.
// Broadcast only the root. Numerator groups stay c mod 16, even for nch<16.
template <int GW>
__global__ void __launch_bounds__(GW * 64) k_q4_r20_combine(const float * part, const float * gate,
        float * out, block_q8_1 * q, int ps, int n0) {
    static_assert(ATTN_CG == 16 && (GW == 4 || GW == 16));
    constexpr int MaxChunks = GW * 4;
    __shared__ float weight[MaxChunks], den, acc[16][64];
    __shared__ int live[MaxChunks];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int b = blockIdx.z, h = blockIdx.x, d = blockIdx.y * 64 + lane;
    const int nch = (n0 + b + 31) >> 5;
    const float * base = part + b * ps;
    if (wave == 0) {
        const float * pm = base + nch * 4096;
        float m = -INFINITY, l = 0.0f;
        if (lane < nch) {
            m = pm[(lane * 16 + h) * 2];
            l = pm[(lane * 16 + h) * 2 + 1];
        }
        int P = 1;
        while (P < nch) P <<= 1;
        float mx = m;
        for (int o = P >> 1; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float M = __shfl(mx, 0, 64);
        const bool ok = m != -INFINITY;
        const float w = ok ? expf(m - M) : 0.0f;
        if (lane < MaxChunks) { live[lane] = ok; weight[lane] = w; }
        float v = ok ? w * l : 0.0f;
        for (int o = P >> 1; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
        if (lane == 0) den = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16 / GW; ++j) {
        const int g = wave + j * GW;
        float num = 0.0f;
#pragma unroll
        for (int k = 0; k < MaxChunks / 16; ++k) {
            const int c = g + 16 * k;
            // Both the R8 and R17 numerators use v_fmac_f32.
            if (live[c]) num = fmaf(weight[c], base[c * 4096 + h * 256 + d], num);
        }
        acc[g][lane] = num;
    }
    __syncthreads();
    if (wave == 0) {
        float n = 0.0f;
#pragma unroll
        for (int g = 0; g < 16; ++g) n += acc[g][lane];
        const int i = b * 4096 + h * 256 + d;
        const float v = (n / den) * (1.0f / (1.0f + expf(-gate[i])));
        out[i] = v;
        q8_1_store(v, q, i);
    }
}
