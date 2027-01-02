// One lane owns both projected rows of this channel. Keep the two raw
// projections for GDN commit. The speculative pass only writes scratch.
static __device__ __forceinline__ void r22_w2_prepare(
        unsigned ch, float first, float second, const float *history,
        const float *conv, float *prepared) {
    constexpr int Channels = 8192;
    if (ch >= Channels) return;  // z stays in the original projection
    const float *old = history + ch * 3, *weights = conv + ch * 4;
    const float window[5] = {old[0], old[1], old[2], first, second};
#pragma unroll
    for (int token = 0; token < 2; ++token) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) s += window[token + k] * weights[k];
        prepared[token * Channels + ch] = s / (1.f + expf(-s));
    }
}
