// The image encoder's gfx906 kernels (ggml-cuda/g906-vit-attn.cuh, -mm.cuh, -norm.cuh) run on the CPU: every thread of a block
// is a fiber, a barrier waits for the whole block, a shuffle for its wave. Each result is compared with the same sums in
// fp64. This checks indices, edges and ends of a matrix, and the size of the rounding; not speed, and not what the card's
// own instructions do with fp16 subnormals (tools/g9-vision-ops does that on a card).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <ucontext.h>
#include <vector>

using std::min;
using std::max;

#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

struct float4 { float x, y, z, w; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

struct Dim3 { int x = 0, y = 0, z = 0; };
static Dim3 blockIdx, threadIdx;

namespace sim {
constexpr int LANES = 256, WAVE = 64;
constexpr size_t STACK = 256 << 10;
struct Fiber { ucontext_t c; std::vector<char> stack; bool done = false; unsigned shuffles = 0; };
static std::vector<Fiber> fibers(LANES);
static ucontext_t main_ctx;
static int cur = 0, waiting = 0;
static unsigned barriers = 0;
static uint32_t lanes[LANES / WAVE][2][WAVE];
static int given[LANES / WAVE][2];
static unsigned ready[LANES / WAVE];
static const std::function<void()> * body = nullptr;

static void yield() { swapcontext(&fibers[cur].c, &main_ctx); }
static void barrier() {
    const unsigned e = barriers;
    if (++waiting == LANES) { waiting = 0; ++barriers; }
    while (barriers == e) yield();
}
static float shuffle(float v, int mask) {
    const int w = cur / WAVE, l = cur % WAVE;
    const unsigned e = fibers[cur].shuffles++, p = e & 1;
    memcpy(&lanes[w][p][l], &v, 4);
    if (++given[w][p] == WAVE) { given[w][p] = 0; ready[w] = e + 1; }
    while ((int) (ready[w] - e) <= 0) yield();
    memcpy(&v, &lanes[w][p][l ^ mask], 4);
    return v;
}
static void entry() {
    (*body)();
    fibers[cur].done = true;
    yield();
}
static void launch(int gx, int gy, const std::function<void()> & f) {
    body = &f;
    for (int y = 0; y < gy; ++y) for (int x = 0; x < gx; ++x) {
        blockIdx = {x, y, 0};
        waiting = 0;
        memset(given, 0, sizeof(given));
        memset(ready, 0, sizeof(ready));
        for (auto & b : fibers) {
            b.stack.resize(STACK);
            getcontext(&b.c);
            b.c.uc_stack.ss_sp = b.stack.data();
            b.c.uc_stack.ss_size = STACK;
            b.c.uc_link = nullptr;
            b.done = false;
            b.shuffles = 0;
            makecontext(&b.c, entry, 0);
        }
        for (int left = LANES; left > 0;) for (int i = 0; i < LANES; ++i) if (!fibers[i].done) {
            cur = i;
            threadIdx.x = i;
            swapcontext(&main_ctx, &fibers[i].c);
            left -= fibers[i].done;
        }
    }
}
} // namespace sim

static void  __syncthreads() { sim::barrier(); }
static float __shfl_xor(float v, int mask, int) { return sim::shuffle(v, mask); }

#include "g906-vit-attn.cuh"
#include "g906-vit-mm.cuh"
#include "g906-vit-norm.cuh"

static std::mt19937 rng(1);
static std::vector<float> normals(size_t n, float sd) {
    std::normal_distribution<float> d(0, sd);
    std::vector<float> v(n);
    for (auto & x : v) x = d(rng);
    return v;
}

static int fails = 0;
static void report(const char * name, double err, double bound, bool clean) {
    const bool ok = err <= bound && clean;
    fails += !ok;
    printf("%s %s: relative error %.2e (at most %.0e)%s\n", ok ? "PASS" : "FAIL", name, err, bound, clean ? "" : ", wrote outside its result");
}

// sharp: what the scores are multiplied by; large = one key takes most of the weight, small = all keys count
template <int D>
static void attention(int N, int H, float sharp) {
    const int pad = 2;   // a gap between rows, as in the encoder's qkv tensor
    const int64_t row = D + pad, head = row * N;
    auto q = normals(head * H, 1), kf = normals(head * H, 1), vf = normals(head * H, 3);
    std::vector<_Float16> k(kf.begin(), kf.end()), v(vf.begin(), vf.end());
    const float scale = sharp / std::sqrt((float) D), mark = 1234.5f;
    std::vector<float> out((size_t) N * H * D + 64, mark);
    sim::launch((N + 63) / 64, H, [&] { k_g906_vit_attn<D>(q.data(), k.data(), v.data(), out.data(), row, head, row, head, row, head, N, H, scale); });
    double e = 0, r = 0;
    std::vector<double> s(N), want(D);
    for (int h = 0; h < H; ++h) for (int t = 0; t < N; ++t) {
        double top = -1e300, z = 0;
        for (int j = 0; j < N; ++j) {
            s[j] = 0;
            for (int d = 0; d < D; ++d) s[j] += (double) (_Float16) (q[h * head + t * row + d] * scale) * (double) k[h * head + j * row + d];
            top = std::max(top, s[j]);
        }
        std::fill(want.begin(), want.end(), 0.0);
        for (int j = 0; j < N; ++j) {
            const double w = std::exp(s[j] - top);
            z += w;
            for (int d = 0; d < D; ++d) want[d] += w * (double) v[h * head + j * row + d];
        }
        for (int d = 0; d < D; ++d) {
            const double x = want[d] / z, g = out[((size_t) t * H + h) * D + d];
            e += (g - x) * (g - x);
            r += x * x;
        }
    }
    bool clean = true;
    for (int i = 0; i < 64; ++i) clean &= out[(size_t) N * H * D + i] == mark;
    char name[96];
    snprintf(name, sizeof(name), "attention, head %d, %d tokens, %d heads, scores x %g", D, N, H, sharp);
    report(name, std::sqrt(e / r), 2e-3, clean);   // the weights are rounded to fp16: 2^-12 each
}

template <bool BF16>
static void product(int K, int M, int N) {
    const int64_t wr = K + 8, xr = K + 3, dr = M + 5;
    auto wf = normals(wr * M, 0.02f), x = normals(xr * N, 1);
    std::vector<uint16_t> w(wf.size());
    std::vector<double> wd(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) {
        if (BF16) { uint32_t u; memcpy(&u, &wf[i], 4); w[i] = u >> 16; u &= 0xffff0000u; float f; memcpy(&f, &u, 4); wd[i] = f; }
        else { const _Float16 h = (_Float16) wf[i]; memcpy(&w[i], &h, 2); wd[i] = h; }
    }
    // what lies between the rows must not be read into a sum
    const uint16_t nan16 = BF16 ? 0x7fc0 : 0x7e00;
    for (int m = 0; m < M; ++m) for (int k = K; k < wr; ++k) w[m * wr + k] = nan16;
    for (int n = 0; n < N; ++n) for (int k = K; k < xr; ++k) x[n * xr + k] = std::numeric_limits<float>::quiet_NaN();
    const float mark = 1234.5f;
    std::vector<float> out(dr * N, mark);
    sim::launch((M + 63) / 64, (N + 63) / 64, [&] { k_g906_vit_mm<BF16>(w.data(), x.data(), out.data(), wr, xr, dr, K, M, N); });
    double e = 0, r = 0;
    bool clean = true;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += wd[m * wr + k] * (double) (_Float16) x[n * xr + k];
            const double d = out[n * dr + m] - s;
            e += d * d;
            r += s * s;
        }
        for (int m = M; m < dr; ++m) clean &= out[n * dr + m] == mark;
    }
    char name[96];
    snprintf(name, sizeof(name), "product, %s, %d x %d x %d", BF16 ? "bf16" : "fp16", K, M, N);
    report(name, std::sqrt(e / r), 2e-6, clean && !std::isnan(e));
}

template <int D>
static void norm(int R, int C, bool scaled) {
    const int64_t row = D + 4, channel = row * R + 8;
    const auto x = normals(channel * C, 2), m = normals(D, 1);
    const float mark = 1234.5f, eps = 1e-6f;
    std::vector<float> out((size_t) D * R * C + 64, mark);
    sim::launch((R * C + 255) / 256, 1, [&] { k_g906_vit_rms<D>(x.data(), scaled ? m.data() : nullptr, out.data(), row, channel, R, C, eps); });
    double e = 0, r = 0;
    for (int c = 0; c < C; ++c) for (int i = 0; i < R; ++i) {
        const float * a = &x[c * channel + i * row];
        double s = 0;
        for (int d = 0; d < D; ++d) s += (double) a[d] * a[d];
        for (int d = 0; d < D; ++d) {
            const double w = a[d] / std::sqrt(s / D + eps) * (scaled ? m[d] : 1.0f), g = out[((size_t) c * R + i) * D + d] - w;
            e += g * g;
            r += w * w;
        }
    }
    bool clean = true;
    for (int i = 0; i < 64; ++i) clean &= out[(size_t) D * R * C + i] == mark;
    char name[96];
    snprintf(name, sizeof(name), "rms norm, rows of %d, %d x %d%s", D, R, C, scaled ? ", scaled" : "");
    report(name, std::sqrt(e / r), 3e-7, clean);
}

int main() {
    for (float sharp : {0.1f, 1.0f, 12.0f}) {
        attention<72>(64, 2, sharp);
        attention<72>(150, 3, sharp);
        attention<64>(129, 2, sharp);
    }
    attention<72>(321, 1, 1);
    attention<64>(256, 1, 1);
    product<false>(1152, 130, 70);
    product<false>(4304, 64, 65);
    product<false>(4304, 129, 64);
    product<false>(72, 256, 129);
    product<true>(1096, 100, 64);
    norm<72>(16, 97, true);
    norm<72>(16, 32, false);
    norm<64>(16, 21, true);
    printf("vit-kernels: %s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}
