// The R20 verification scan already keeps a tile's state live over nt.
// This full-head variant keeps its scan outputs in LDS for the gated post.
__global__ void __launch_bounds__(512) k_q4_resident_verify(
        int nt, const float *state, const float *qs, const float *ks, const float *vs,
        const float *gs, const float *z, const float *norm, float *out, block_q8_1 *quant,
        float eps, float scale) {
    constexpr int Heads = 32, KeyHeads = 16, SV = 128, ZStride = 12288, Max = 5;
    constexpr int Split = 16, Rows = SV / Split, Tile = 512 / Split, Passes = SV / Tile;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % KeyHeads, lane = t % Split;
    if (nt < 2 || nt > Max) return;
    __shared__ float q[Max][SV], k[Max][SV], v[Max][SV], g[Max][2], scan[Max][SV], sums[Max][2];

    float m[Passes][Rows];
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const float *row = state + (h * SV + pass * Tile + t / Split) * SV;
#pragma unroll
        for (int r = 0; r < Rows; ++r) m[pass][r] = row[r * Split + lane];
    }
    for (int i = t; i < nt * SV; i += 512) {
        const int tok = i / SV, ch = i % SV;
        const int off = (tok * KeyHeads + hk) * SV + ch;
        q[tok][ch] = qs[off];
        k[tok][ch] = ks[off];
        v[tok][ch] = vs[(tok * Heads + h) * SV + ch];
    }
    if (t < 2 * nt) g[t / 2][t % 2] = gs[((t / 2) * Heads + h) * 2 + t % 2];
    __syncthreads();

#pragma unroll 1
    for (int tok = 0; tok < nt; ++tok) {
        const float eg = expf(g[tok][0]), be = g[tok][1];
        float kr[Rows], qr[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            kr[r] = k[tok][r * Split + lane];
            qr[r] = q[tok][r * Split + lane];
        }
#pragma unroll
        for (int pass = 0; pass < Passes; ++pass) {
            const int col = pass * Tile + t / Split;
            float kv = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) kv = fmaf(m[pass][r], kr[r], kv);
            kv = row16_sum(kv);
            const float delta = be * fmaf(-eg, kv, v[tok][col]);
            float at = 0.f;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                // Gfx906 R20 control: delta*k rounds before eg*m is fused.
                m[pass][r] = fmaf(eg, m[pass][r], delta * kr[r]);
                at = fmaf(m[pass][r], qr[r], at);
            }
            at = row16_sum(at);
            if (lane == 0) scan[tok][col] = at * scale;
        }
    }
    __syncthreads();

    for (int i = t; i < nt * SV; i += 512) {
        const int tok = i / SV, col = i % SV;
        const float value = scan[tok][col];
        float s = value * value;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) sums[tok][col / 64] = s;
    }
    __syncthreads();

    for (int i = t; i < nt * SV; i += 512) {
        const int tok = i / SV, col = i % SV;
        const float ss = (0.f + sums[tok][0]) + sums[tok][1];
        const float sc = rsqrtf(ss / SV + eps);
        const float zz = z[tok * ZStride + h * SV + col];
        const float yi = (sc * scan[tok][col] * norm[col]) * (1.f / (1.f + expf(-zz)));
        const int dst = (tok * Heads + h) * SV + col;
        out[dst] = yi;
        float amax = fabsf(yi);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float d = amax / 127.f;
        const int8_t qi = amax == 0.f ? 0 : roundf(yi / d);
        int sum = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        quant[dst / 32].qs[dst % 32] = qi;
        if (dst % 32 == 0) quant[dst / 32].ds = make_half2(d, d * sum);
    }
}
