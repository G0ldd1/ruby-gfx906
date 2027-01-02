#pragma once

// RMS norm of rows as short as an attention head (Gemma 4's Q, K and V) on gfx906, times m[D] when m is given. ggml takes a
// block of 32 threads a row: a picture of 8000 patches is 130 000 blocks, and the card spends the time starting them.
// Here a thread takes a row. x: [C][R][D], strides in elements; dst is contiguous. Grid (ceil(R C/256)).
template <int D>
__launch_bounds__(256)
static __global__ void k_g906_vit_rms(
        const float * __restrict__ x, const float * __restrict__ m, float * __restrict__ dst,
        const int64_t x_row, const int64_t x_channel, const int R, const int C, const float eps) {
    const int i = blockIdx.x*256 + threadIdx.x;
    if (i >= R*C) {
        return;
    }
    const float4 * s = (const float4 *) (x + (int64_t) (i/R)*x_channel + (int64_t) (i%R)*x_row);
    float4       * d = (float4 *) (dst + (int64_t) i*D);
    float4 v[D/4];
#pragma unroll
    for (int k = 0; k < D/4; ++k) {
        v[k] = s[k];
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < D/4; ++k) {
        sum += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
    }
    const float f = rsqrtf(sum/D + eps);
    const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
#pragma unroll
    for (int k = 0; k < D/4; ++k) {
        const float4 g = m ? ((const float4 *) m)[k] : one;
        d[k] = make_float4(v[k].x*f*g.x, v[k].y*f*g.y, v[k].z*f*g.z, v[k].w*f*g.w);
    }
}
