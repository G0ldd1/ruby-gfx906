// g9-cttest: the CPU expert tier's math (src/core/cpu_expert.h), no GPU and no model file.
//   test (default): for every type, a synthetic expert (gate / up [F][E], down [E][F], quantised by ggml) in the layout the
//        engine gives a MoE tensor; cx_expert vs a double-precision reference on ggml's dequant (nmse < 5e-3: x and h are
//        quantised to the vec_dot type), and bit-identical to cx_expert on the raw GGUF rows (ROW layout) where ROW exists
//   --bench T: a decode step's CPU work (S experts: gate + up rows in tasks of 64, SwiGLU, down rows in tasks of 128, as
//        qwen4_cputier.inc) on a pool of T threads over 64 distinct experts (past the L3), per type: ms a step, ms an
//        expert, GB/s of weights read. Run it with nice and at most the cores you may use.
//   g9-cttest [--e 2560] [--f 512] [--bench T] [--s 1,4,8,16] [--reps 200] [TYPE...]
#include "cpu_expert.h"
#include "repack.h"
#include "mv.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <strings.h>
#include <thread>
#include <vector>

using namespace g9;

static const ggml_type TYPES[] = {
    GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ1_S,
    GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
};

struct Pool {   // persistent workers; run(n, f): f(0..n-1) spread over them, returns when all are done
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, dn;
    std::function<void(int)> fn;
    std::atomic<int> next{0};
    int cnt = 0, left = 0;
    uint64_t gen = 0;
    bool stop = false;
    explicit Pool(int n) {
        for (int i = 0; i < n; ++i) th.emplace_back([this] {
            uint64_t seen = 0;
            for (;;) {
                { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return stop || gen != seen; }); if (stop) return; seen = gen; }
                int k, mine = 0;
                while ((k = next.fetch_add(1)) < cnt) { fn(k); ++mine; }
                std::lock_guard<std::mutex> l(mu);
                if ((left -= mine) == 0) dn.notify_all();
            }
        });
    }
    ~Pool() { { std::lock_guard<std::mutex> l(mu); stop = true; } cv.notify_all(); for (auto & t : th) t.join(); }
    void run(int n, std::function<void(int)> f) {
        if (!n) return;
        std::unique_lock<std::mutex> l(mu);
        fn = std::move(f); cnt = left = n; next.store(0); ++gen;
        cv.notify_all();
        dn.wait(l, [&] { return left == 0; });
    }
};

struct Mat {   // NM experts of one matrix: GGUF bytes, the engine's layout, ggml's dequant
    V4Layout L, Lraw;
    bool has_raw = false;
    std::vector<uint8_t> raw, pk;
    std::vector<float> deq;
    const uint8_t * e(int i) const { return pk.data() + (size_t) i * L.mat_bytes; }
    const uint8_t * r(int i) const { return raw.data() + (size_t) i * Lraw.mat_bytes; }
};

static bool make(Mat & m, ggml_type t, int64_t K, int64_t N, int NM, std::mt19937 & rng, bool deq) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t rs = ggml_row_size(t, K);
    std::vector<float> wf((size_t) NM * N * K);
    for (auto & v : wf) v = nd(rng) * 0.02f;
    m.raw.assign((size_t) NM * N * rs, 0);
    std::vector<float> imat(K, 1.f);
    ggml_quantize_init(t);
    ggml_quantize_chunk(t, wf.data(), m.raw.data(), 0, NM * N, K, ggml_quantize_requires_imatrix(t) ? imat.data() : nullptr);
    try { m.L = pick_layout(t, K, N, NM); } catch (std::exception &) { return false; }
    m.pk.assign(m.L.bytes + 256, 0);
    v4_pack(m.L, m.raw.data(), m.pk.data());
    m.has_raw = row_possible(t, K, NM);
    if (m.has_raw) { m.Lraw = row_layout(t, K, N, NM); m.has_raw = m.Lraw.mat_bytes == (size_t) N * rs; }
    if (deq) {
        m.deq.resize((size_t) NM * N * K);
        for (int64_t r = 0; r < NM * N; ++r) ggml_get_type_traits(t)->to_float(m.raw.data() + (size_t) r * rs, m.deq.data() + (size_t) r * K, K);
    }
    return true;
}

int main(int argc, char ** argv) {
    int64_t E = 2560, F = 512;
    int bench = 0, reps = 200;
    std::vector<int> S = {1, 4, 8, 16};
    std::vector<ggml_type> types;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--e")) E = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--f")) F = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--s")) { S.clear(); for (char * p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) S.push_back(atoi(p)); }
        else {
            bool f = false;
            for (ggml_type t : TYPES) if (!strcasecmp(argv[i], ggml_type_name(t))) { types.push_back(t); f = true; }
            if (!f) { fprintf(stderr, "unknown type %s\n", argv[i]); return 2; }
        }
    }
    if (types.empty()) types.assign(std::begin(TYPES), std::end(TYPES));
    ggml_cpu_init();
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(E);
    for (auto & v : x) v = nd(rng);

    if (!bench) {
        int bad = 0;
        printf("%-8s %-4s %-4s %-4s | %-14s | %s\n", "type", "g/u", "down", "", "nmse vs ref", "raw rows");
        for (ggml_type t : types) {
            const int NM = 2;
            Mat g, u, d;
            if (!make(g, t, E, F, NM, rng, true) || !make(u, t, E, F, NM, rng, true) || !make(d, t, F, E, NM, rng, true)) {
                printf("%-8s no layout for these shapes: skipped\n", ggml_type_name(t)); continue;
            }
            if (!cx_supported(g.L) || !cx_supported(d.L)) { printf("%-8s not on the CPU tier (no vec_dot / R4)\n", ggml_type_name(t)); continue; }
            double e2 = 0, s2 = 0;
            bool same = true;
            for (int ex = 0; ex < NM; ++ex) {
                std::vector<float> o(E), o2(E);
                cx_expert(g.L, u.L, d.L, g.e(ex), u.e(ex), d.e(ex), x.data(), o.data());
                std::vector<double> h(F);
                for (int64_t f = 0; f < F; ++f) {
                    double a = 0, b = 0;
                    const float * wg = g.deq.data() + ((size_t) ex * F + f) * E, * wu = u.deq.data() + ((size_t) ex * F + f) * E;
                    for (int64_t k = 0; k < E; ++k) { a += (double) wg[k] * x[k]; b += (double) wu[k] * x[k]; }
                    h[f] = a / (1.0 + exp(-a)) * b;
                }
                for (int64_t r = 0; r < E; ++r) {
                    double a = 0;
                    const float * wd = d.deq.data() + ((size_t) ex * E + r) * F;
                    for (int64_t f = 0; f < F; ++f) a += (double) wd[f] * h[f];
                    e2 += (o[r] - a) * (o[r] - a); s2 += a * a;
                }
                if (g.has_raw && u.has_raw && d.has_raw) {
                    cx_expert(g.Lraw, u.Lraw, d.Lraw, g.r(ex), u.r(ex), d.r(ex), x.data(), o2.data());
                    same = same && !memcmp(o.data(), o2.data(), E * 4);
                }
            }
            const double nm = s2 > 0 ? e2 / s2 : INFINITY;
            const bool ok = std::isfinite(nm) && nm < 5e-3 && same;
            bad += !ok;
            const char * lay = g.L.r4 ? "r4" : g.L.row ? "row" : "v4";
            printf("%-8s %-4s %-4s %-4s | %s %.1e | %s\n", ggml_type_name(t), lay, d.L.row ? "row" : "v4", "", nm < 5e-3 ? "ok  " : "FAIL",
                   nm, !(g.has_raw && u.has_raw && d.has_raw) ? "-" : same ? "identical" : "FAIL (differ)");
        }
        printf("%s: %d failed\n", bad ? "FAIL" : "PASS", bad);
        return bad ? 1 : 0;
    }

    // bench: NX distinct experts a type (one layer's worth is far more; 64 x ~1.5 MB is past the 2950X's 32 MB L3)
    const int NX = 64;
    Pool pool(bench);
    printf("bench: %d threads, E %lld, F %lld, %d distinct experts, %d steps a cell\n", bench, (long long) E, (long long) F, NX, reps);
    printf("%-8s %-6s | %s\n", "type", "MB/exp", "S: ms a step / ms an expert / GB/s");
    for (ggml_type t : types) {
        Mat g, u, d;
        if (!make(g, t, E, F, NX, rng, false) || !make(u, t, E, F, NX, rng, false) || !make(d, t, F, E, NX, rng, false)) continue;
        if (!cx_supported(g.L) || !cx_supported(d.L)) continue;
        const double mb = (double) (g.L.mat_bytes + u.L.mat_bytes + d.L.mat_bytes) / 1e6;
        printf("%-8s %-6.2f |", ggml_type_name(t), mb);
        std::vector<uint8_t> qx(cx_qx_bytes(g.L, u.L));
        cx_quant_x(g.L, u.L, x.data(), qx.data());
        for (int s : S) {
            std::vector<float> gu((size_t) s * 2 * F), out((size_t) s * E);
            std::vector<uint8_t> qh((size_t) s * cx_qh_bytes(d.L));
            const int RC1 = 64, n1 = (int) ((F + RC1 - 1) / RC1), RC2 = 128, n2 = (int) ((E + RC2 - 1) / RC2);
            int base = 0;
            auto step = [&]() {
                pool.run(s * 2 * n1, [&](int k) {
                    const int i = k / (2 * n1), j = (k / n1) % 2, r0 = (k % n1) * RC1, r1 = std::min<int>((int) F, r0 + RC1), ex = (base + i) % NX;
                    cx_rows(j ? u.L : g.L, j ? u.e(ex) : g.e(ex), r0, r1, qx.data() + (j ? cx_qx_up(g.L) : 0), gu.data() + ((size_t) i * 2 + j) * F);
                });
                for (int i = 0; i < s; ++i) cx_swiglu_q(d.L, gu.data() + (size_t) i * 2 * F, gu.data() + (size_t) i * 2 * F + F, qh.data() + (size_t) i * cx_qh_bytes(d.L));
                pool.run(s * n2, [&](int k) {
                    const int i = k / n2, r0 = (k % n2) * RC2, r1 = std::min<int>((int) E, r0 + RC2), ex = (base + i) % NX;
                    cx_rows(d.L, d.e(ex), r0, r1, qh.data() + (size_t) i * cx_qh_bytes(d.L), out.data() + (size_t) i * E);
                });
                base = (base + s) % NX;
            };
            for (int w = 0; w < 10; ++w) step();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) step();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            printf("  %d: %.3f / %.3f / %.1f", s, ms, ms / s, mb * s / ms);
        }
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
