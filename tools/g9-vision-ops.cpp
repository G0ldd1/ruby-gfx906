// g9-vision-ops [--quick]: the image encoder's gfx906 kernels on a card (ggml-cuda/g906-vit*.cuh), without a model.
// Every size runs with them (G9_VISION_ATTN=1, G9_VISION_MM=2, G9_VISION_NORM=1) and without (0), on the same random tensors. One line a size: the
// relative error of both against fp64, and the time of both (median, the card waited for). PASS: the kernel asked for ran every
// time and the other never did (ggml-cuda counts its launches), and the new kernel's error is under the bound or the other's.
// Graph recording is off here: two graphs at the same addresses look the same to ggml-cuda, which would replay the first one. The last cases hold fp16 subnormals and large values.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static std::mt19937 rng(1);
static std::vector<float> normals(size_t n, float sd) {
    std::normal_distribution<float> d(0, sd);
    std::vector<float> v(n);
    for (auto & x : v) x = d(rng);
    return v;
}
static std::vector<char> pack(const std::vector<float> & x, ggml_type t) {
    std::vector<char> b(x.size() * ggml_type_size(t));
    if (t == GGML_TYPE_F32) memcpy(b.data(), x.data(), b.size());
    else if (t == GGML_TYPE_F16) ggml_fp32_to_fp16_row(x.data(), (ggml_fp16_t *) b.data(), x.size());
    else ggml_fp32_to_bf16_row(x.data(), (ggml_bf16_t *) b.data(), x.size());
    return b;
}
static std::vector<float> rounded(const std::vector<float> & x, ggml_type t) {
    std::vector<float> y(x.size());
    const auto b = pack(x, t);
    if (t == GGML_TYPE_F32) y = x;
    else if (t == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) b.data(), y.data(), y.size());
    else ggml_bf16_to_fp32_row((const ggml_bf16_t *) b.data(), y.data(), y.size());
    return y;
}

static ggml_backend_t card = nullptr;
static int64_t (*launches)(int) = nullptr;   // 0: attention, 1: products, 2: norms
struct Input { ggml_type type; std::vector<int64_t> ne; const std::vector<float> * x; };

// one operation on the card -> its result and its median time
static std::vector<float> compute(const std::vector<Input> & in, const std::function<ggml_tensor *(ggml_context *, std::vector<ggml_tensor *> &)> & op,
                                  int runs, double & ms) {
    ggml_context * c = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true});
    std::vector<ggml_tensor *> t;
    for (auto & i : in) t.push_back(ggml_new_tensor(c, i.type, (int) i.ne.size(), i.ne.data()));
    ggml_tensor * o = op(c, t);
    ggml_cgraph * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, card);
    if (!b) throw std::runtime_error("out of VRAM");
    for (size_t k = 0; k < in.size(); ++k) {
        const auto d = pack(*in[k].x, in[k].type);
        ggml_backend_tensor_set(t[k], d.data(), 0, d.size());
    }
    std::vector<double> v;
    for (int r = 0; r <= runs; ++r) {
        ggml_backend_synchronize(card);
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(card, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");   // waits for the card
        if (r) v.push_back((ggml_time_us() - t0) / 1e3);   // the first run loads the kernel
    }
    std::sort(v.begin(), v.end());
    ms = v[v.size() / 2];
    std::vector<float> y(ggml_nelements(o));
    ggml_backend_tensor_get(o, y.data(), 0, y.size() * 4);
    ggml_backend_buffer_free(b);
    ggml_free(c);
    return y;
}

static int fails = 0;
static int64_t ran[2];   // launches of the new kernels in the last size's two measurements: without, with
static void line(const std::string & name, double e1, double e0, double bound, double t1, double t0, int runs) {
    const bool path = ran[0] == 0 && ran[1] == runs + 1;
    const bool ok = path && (e1 <= bound || e1 <= e0);   // a NaN fails both
    fails += !ok;
    printf("%s %-58s error %.2e (ggml's %.2e)   %8.3f ms (ggml's %8.3f, %.2fx)   %s\n", ok ? "PASS" : "FAIL", name.c_str(), e1, e0, t1, t0, t0 / t1,
           path ? "g906 kernel" : ("WRONG KERNEL: " + std::to_string(ran[1]) + " of " + std::to_string(runs + 1) + " launches, " + std::to_string(ran[0]) + " when off").c_str());
    fflush(stdout);
}
static void use(bool on) {
    setenv("G9_VISION_ATTN", on ? "1" : "0", 1);
    setenv("G9_VISION_MM", on ? "2" : "0", 1);
    setenv("G9_VISION_NORM", on ? "1" : "0", 1);
}

// checked against fp64 on a sample of rows: the whole product of a large picture takes minutes on a CPU
static void product(const char * what, ggml_type type, int K, int M, int N, float wsd, float xsd, int runs) {
    const auto w = normals((size_t) K * M, wsd), x = normals((size_t) K * N, xsd);
    const auto wr = rounded(w, type), xr = rounded(x, type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);
    std::vector<float> y[2];
    double ms[2], err[2];
    for (int on = 0; on < 2; ++on) {
        use(on);
        const int64_t n0 = launches(1);
        y[on] = compute({{type, {K, M}, &w}, {GGML_TYPE_F32, {K, N}, &x}},
                        [](ggml_context * c, std::vector<ggml_tensor *> & t) { return ggml_mul_mat(c, t[0], t[1]); }, runs, ms[on]);
        ran[on] = launches(1) - n0;
    }
    double e[2] = {0, 0}, r = 0;
    const int step = std::max(1, (int) ((int64_t) M * N / 20000) | 1);   // odd: walks all rows of a block
    for (int64_t i = 0; i < (int64_t) M * N; i += step) {
        const int64_t n = i / M, m = i % M;
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double) wr[m * K + k] * (double) xr[n * K + k];
        r += s * s;
        for (int on = 0; on < 2; ++on) { const double d = y[on][i] - s; e[on] += d * d; }
    }
    for (int on = 0; on < 2; ++on) err[on] = std::sqrt(e[on] / r);
    char name[128];
    snprintf(name, sizeof(name), "product %s [%d x %d] x [%d]%s", ggml_type_name(type), K, M, N, what);
    line(name, err[1], err[0], type == GGML_TYPE_BF16 ? 3e-4 : 3e-6, ms[1], ms[0], runs);
}

static void attention(int D, int N, int H, float sharp, int runs) {
    const size_t n = (size_t) D * N * H;
    const auto q = normals(n, 1), k = normals(n, 1), v = normals(n, 3);
    const auto qr = rounded(q, GGML_TYPE_F16), kr = rounded(k, GGML_TYPE_F16), vr = rounded(v, GGML_TYPE_F16);
    const float scale = sharp / std::sqrt((float) D);
    std::vector<float> y[2];
    double ms[2], err[2], e[2] = {0, 0}, r = 0;
    for (int on = 0; on < 2; ++on) {
        use(on);
        const int64_t n0 = launches(0);
        y[on] = compute({{GGML_TYPE_F32, {D, N, H}, &q}, {GGML_TYPE_F16, {D, N, H}, &k}, {GGML_TYPE_F16, {D, N, H}, &v}},
                        [&](ggml_context * c, std::vector<ggml_tensor *> & t) { return ggml_flash_attn_ext(c, t[0], t[1], t[2], nullptr, scale, 0, 0); }, runs, ms[on]);
        ran[on] = launches(0) - n0;
    }
    std::vector<double> s(N), want(D);
    const int step = std::max(1, N * H / 300) | 1;
    for (int i = 0; i < N * H; i += step) {
        const int h = i / N, t = i % N;
        const size_t at = (size_t) h * N * D;
        double top = -1e300, z = 0;
        for (int j = 0; j < N; ++j) {
            s[j] = 0;
            for (int d = 0; d < D; ++d) s[j] += (double) qr[at + (size_t) t * D + d] * kr[at + (size_t) j * D + d];
            s[j] *= scale;
            top = std::max(top, s[j]);
        }
        std::fill(want.begin(), want.end(), 0.0);
        for (int j = 0; j < N; ++j) {
            const double p = std::exp(s[j] - top);
            z += p;
            for (int d = 0; d < D; ++d) want[d] += p * vr[at + (size_t) j * D + d];
        }
        for (int d = 0; d < D; ++d) {
            const double x = want[d] / z;
            r += x * x;
            for (int on = 0; on < 2; ++on) { const double g = y[on][((size_t) t * H + h) * D + d] - x; e[on] += g * g; }
        }
    }
    for (int on = 0; on < 2; ++on) err[on] = std::sqrt(e[on] / r);
    char name[128];
    snprintf(name, sizeof(name), "attention head %d, %d tokens, %d heads, scores x %g", D, N, H, sharp);
    line(name, err[1], err[0], 2e-3, ms[1], ms[0], runs);
}

static void norm(int D, int H, int N, bool scaled, int runs) {
    const auto x = normals((size_t) D * H * N, 2), m = normals(D, 1);
    const float eps = 1e-6f;
    std::vector<float> y[2];
    double ms[2], err[2], e[2] = {0, 0}, r = 0;
    for (int on = 0; on < 2; ++on) {
        use(on);
        const int64_t n0 = launches(2);
        y[on] = compute({{GGML_TYPE_F32, {D, H, N}, &x}, {GGML_TYPE_F32, {D}, &m}}, [&](ggml_context * c, std::vector<ggml_tensor *> & t) {
            ggml_tensor * n = ggml_rms_norm(c, t[0], eps);
            return scaled ? ggml_mul(c, n, t[1]) : n;
        }, runs, ms[on]);
        ran[on] = launches(2) - n0;
    }
    for (size_t i = 0; i < x.size(); i += D) {
        double s = 0;
        for (int d = 0; d < D; ++d) s += (double) x[i + d] * x[i + d];
        for (int d = 0; d < D; ++d) {
            const double w = x[i + d] / std::sqrt(s / D + eps) * (scaled ? m[d] : 1.0f);
            r += w * w;
            for (int on = 0; on < 2; ++on) { const double g = y[on][i + d] - w; e[on] += g * g; }
        }
    }
    for (int on = 0; on < 2; ++on) err[on] = std::sqrt(e[on] / r);
    char name[128];
    snprintf(name, sizeof(name), "rms norm [%d %d %d]%s", D, H, N, scaled ? " x weights" : "");
    line(name, err[1], err[0], 3e-7, ms[1], ms[0], runs);
}

int main(int argc, char ** argv) {
    try {
        setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
        const bool quick = argc > 1 && !strcmp(argv[1], "--quick");
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
        if (!dev) { fprintf(stderr, "g9-vision-ops: no card (ROCm0), or a build without -DGGML_HIP=ON\n"); return 2; }
        card = ggml_backend_dev_init(dev, nullptr);
        if (!card) { fprintf(stderr, "g9-vision-ops: the card did not start\n"); return 2; }
        launches = (int64_t (*)(int)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "g9_vit_launches");
        if (!launches) { fprintf(stderr, "g9-vision-ops: this build does not count launches\n"); return 2; }
        const int runs = quick ? 3 : 7;
        for (int N : quick ? std::vector<int>{1200} : std::vector<int>{96, 400, 784, 1200, 2816, 5184, 10080}) {
            attention(72, N, 16, 1, runs);
            product("", GGML_TYPE_F16, 1152, 3456, N, 0.02f, 1, runs);
            product("", GGML_TYPE_F16, 1152, 1152, N, 0.02f, 1, runs);
            product("", GGML_TYPE_F16, 1152, 4304, N, 0.02f, 1, runs);
            product("", GGML_TYPE_F16, 4304, 1152, N, 0.02f, 1, runs);
        }
        for (int N : quick ? std::vector<int>{} : std::vector<int>{1025, 4097}) attention(64, N, 16, 1, runs);
        attention(72, 1333, 16, 0.1f, runs);
        attention(72, 1333, 16, 12, runs);
        product("", GGML_TYPE_F16, 4608, 4608, 300, 0.02f, 1, runs);
        product("", GGML_TYPE_BF16, 1152, 4304, 1200, 0.02f, 1, runs);
        product(", weights under 6e-5", GGML_TYPE_F16, 1152, 1152, 1200, 2e-5f, 1, runs);
        product(", inputs to 2e4", GGML_TYPE_F16, 1152, 1152, 1200, 0.02f, 5e3f, runs);
        for (int N : quick ? std::vector<int>{1201} : std::vector<int>{96, 693, 1989, 8280}) {
            norm(72, 16, N, true, runs);
            norm(72, 16, N, false, runs);
        }
        norm(64, 16, 1201, true, runs);
        ggml_backend_free(card);
        printf("g9-vision-ops: %s\n", fails ? "FAILED" : "all passed");
        return fails != 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-vision-ops: %s\n", e.what());
        return 2;
    }
}
