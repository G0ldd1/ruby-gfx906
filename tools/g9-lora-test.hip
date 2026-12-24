// GPU + loader unit test for runtime LoRA (src/core/lora.cpp + src/kernels/lora.hip).
// Verifies:
//   1) Decode kernels (nt = 1, 2, 3, 5, 8) vs CPU FP64 reference (packed & strided ldy, n_limit < N, extreme scales).
//   2) Bit-for-bit identity between nt = 1 and nt = 5 per column (required by g9-gen --check-n).
//   3) Prefill chunked FP16 rocBLAS GEMM (nt = 16, 64, 300) vs CPU FP64 reference (packed & strided ldy).
#include "lora.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

static void cpu_ref(int nt, int K, int N, int R, int ldx, int ldy, int n_eff,
                    const float * x, const float * A, const float * B, float scale, float * y) {
    std::vector<double> h((size_t) R);
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < R; ++r) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) A[(size_t) r * K + k] * (double) x[(size_t) t * ldx + k];
            h[r] = s * (double) scale;
        }
        for (int n = 0; n < n_eff; ++n) {
            double s = 0.0;
            for (int r = 0; r < R; ++r) s += (double) B[(size_t) n * R + r] * h[r];
            y[(size_t) t * ldy + n] = (float) ((double) y[(size_t) t * ldy + n] + s);
        }
    }
}

static bool test_case(const char * tag, int K, int N, int R, int nt, int ldx, int ldy, int n_limit,
                      float scale, float a_mag, float b_mag, hipStream_t st, float tol) {
    std::mt19937 rng(42 + K + N + R + nt);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A((size_t) R * K), B((size_t) N * R);
    for (auto & v : A) v = dist(rng) * a_mag;
    for (auto & v : B) v = dist(rng) * b_mag;

    std::vector<float> x((size_t) nt * ldx), y0((size_t) nt * ldy);
    const float y_mag = (a_mag * b_mag < 1e-6f) ? (a_mag * b_mag * 10.0f) : 0.5f;
    for (auto & v : x) v = dist(rng);
    for (auto & v : y0) v = dist(rng) * y_mag;

    LoraSet ls;
    ls.load_test_mat("test.w", K, N, R, A.data(), B.data(), scale);
    const LoraMat * lm = ls.find("test.w");
    LoraScratch sc;
    sc.prealloc(R, 8);

    DevBuf dx(x.size() * 4), dy(y0.size() * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dy.p, y0.data(), y0.size() * 4, hipMemcpyHostToDevice));

    sc.apply(*lm, dx.as<float>(), ldx, dy.as<float>(), ldy, nt, st, n_limit);
    std::vector<float> got(y0.size());
    G9_CK(hipMemcpyAsync(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));

    std::vector<float> ref = y0;
    const int n_eff = (n_limit > 0 && n_limit < N) ? n_limit : N;
    cpu_ref(nt, K, N, R, ldx, ldy, n_eff, x.data(), A.data(), B.data(), scale, ref.data());

    double max_abs = 0.0, max_ref = 0.0;
    for (int t = 0; t < nt; ++t) {
        for (int n = 0; n < ldy; ++n) {
            const float g = got[(size_t) t * ldy + n];
            const float r = ref[(size_t) t * ldy + n];
            if (n >= n_eff) {
                if (g != r) {
                    fprintf(stderr, "FAIL %s: untouched tail modified at t=%d n=%d (%g vs %g)\n", tag, t, n, g, r);
                    return false;
                }
                continue;
            }
            max_abs = std::max(max_abs, (double) std::fabs(g - r));
            max_ref = std::max(max_ref, (double) std::fabs(r - y0[(size_t) t * ldy + n]));
        }
    }
    const double rel = max_ref > 1e-12 ? max_abs / max_ref : max_abs;
    const bool ok = rel <= tol;
    fprintf(stderr, "[%s] %-26s K=%4d N=%4d R=%3d nt=%3d ldy=%4d n_eff=%4d | max_abs=%.3e rel=%.3e (tol=%.1e)\n",
            ok ? "PASS" : "FAIL", tag, K, N, R, nt, ldy, n_eff, max_abs, rel, tol);
    return ok;
}

static bool test_check_n_bitexact(hipStream_t st) {
    const int K = 2048, N = 8192, R = 32, nt = 5;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> A((size_t) R * K), B((size_t) N * R), x((size_t) nt * K), y0((size_t) nt * N);
    for (auto & v : A) v = dist(rng) * 0.05f;
    for (auto & v : B) v = dist(rng) * 0.02f;
    for (auto & v : x) v = dist(rng);
    for (auto & v : y0) v = dist(rng);

    LoraSet ls;
    ls.load_test_mat("q", K, N, R, A.data(), B.data(), 2.0f);
    const LoraMat * lm = ls.find("q");
    LoraScratch sc;
    sc.prealloc(R, 8);

    DevBuf dx(x.size() * 4), dy_n(y0.size() * 4), dy_1(y0.size() * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dy_n.p, y0.data(), y0.size() * 4, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(dy_1.p, y0.data(), y0.size() * 4, hipMemcpyHostToDevice));

    sc.apply(*lm, dx.as<float>(), K, dy_n.as<float>(), N, nt, st);
    for (int t = 0; t < nt; ++t)
        sc.apply(*lm, dx.as<float>() + (size_t) t * K, K, dy_1.as<float>() + (size_t) t * N, N, 1, st);

    std::vector<float> gn(y0.size()), g1(y0.size());
    G9_CK(hipMemcpyAsync(gn.data(), dy_n.p, gn.size() * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(g1.data(), dy_1.p, g1.size() * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));

    int diff_bits = 0;
    for (size_t i = 0; i < gn.size(); ++i)
        if (memcmp(&gn[i], &g1[i], 4) != 0) ++diff_bits;
    const bool ok = diff_bits == 0;
    fprintf(stderr, "[%s] check-n bit-exact (nt=5 vs 5x nt=1): diff_bits=%d\n", ok ? "PASS" : "FAIL", diff_bits);
    return ok;
}

int main() {
    hipStream_t st = nullptr;
    G9_CK(hipStreamCreate(&st));
    bool ok = true;
    ok &= test_case("dec_nt1_qproj",       2048, 8192, 32,   1, 2048, 8192,    0, 2.0f,  0.05f, 0.02f, st, 2e-3f);
    ok &= test_case("dec_nt5_kvproj",      2048,  512, 32,   5, 2048,  512,    0, 2.0f,  0.05f, 0.02f, st, 2e-3f);
    ok &= test_case("dec_nt8_oproj",       4096, 2048, 64,   8, 4096, 2048,    0, 1.0f,  0.05f, 0.02f, st, 2e-3f);
    ok &= test_case("dec_strided_qkvz",    2048, 4096, 16,   3, 2048, 12288,   0, 1.5f,  0.05f, 0.02f, st, 2e-3f);
    ok &= test_case("dec_nlimit_draft",    2048, 4096, 16,   2, 2048, 4096, 1024, 1.0f,  0.05f, 0.02f, st, 2e-3f);
    ok &= test_case("dec_tiny_b_1e-6",     2048,  512, 32,   1, 2048,  512,    0, 2.0f,  1e-5f, 1e-6f, st, 2e-3f);
    ok &= test_case("pf_nt16_qproj",       2048, 8192, 32,  16, 2048, 8192,    0, 2.0f,  0.05f, 0.02f, st, 5e-3f);
    ok &= test_case("pf_nt300_chunked",    2048, 2048, 32, 300, 2048, 2048,    0, 2.0f,  0.05f, 0.02f, st, 5e-3f);
    ok &= test_case("pf_nt64_strided",     2048, 4096, 16,  64, 2048, 12288,   0, 1.5f,  0.05f, 0.02f, st, 5e-3f);
    ok &= test_case("pf_tiny_b_1e-6",      2048,  512, 32,  32, 2048,  512,    0, 2.0f,  1e-5f, 1e-6f, st, 5e-3f);
    ok &= test_check_n_bitexact(st);
    G9_CK(hipStreamDestroy(st));
    fprintf(stderr, "G9_LORA_TEST: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
