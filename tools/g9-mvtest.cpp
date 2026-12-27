// g9-mvtest MODEL.gguf [--all] [--nt N] [--match SUBSTR]: v4 matvecs on real tensors vs ggml's reference dequant (fp64).
//   nmse_q8: against the same q8_1 activations the kernel sees (kernel arithmetic; should be ~1e-12)
//   nmse_fp: against full-precision activations (the q8 activation error; llama.cpp's test limit is 5e-4)
// Default: the first tensor of every (type, shape); --all: every matrix. Only the tensors the model code runs as matrices
// (qwen35_is_mat / inkling_is_mat): routers, hyper-connection mixers and the like are not matvec weights.
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "glimmer.h"
#include "repack.h"
#include "mv.h"
#include "device.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <set>
#include <vector>
#include <string>
#include <algorithm>

using namespace g9;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-mvtest MODEL.gguf [--all] [--nt N] [--match S]\n"); return 1; }
    bool all = false; int NT = 1; std::string match;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--all")) all = true;
        else if (!strcmp(argv[i], "--nt")) NT = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--match")) match = argv[++i];
        else if (!strcmp(argv[i], "--multi")) mv_set_multi(true);   // pick_layout as with MTP on (the "pick" column)
    }
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    const bool qwen = mc.arch == Arch::QWEN35, glim = mc.arch == Arch::GLIMMER;
    printf("%s (nt %d)\n%-40s %-8s %14s %10s %10s %8s %8s\n", f.path().c_str(), NT, "tensor", "type", "shape", "nmse_q8", "nmse_fp", "us", "GB/s");
    std::set<std::string> seen;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    int bad = 0, n = 0;
    for (auto & t : f.tensors()) {
        if (t.n_dims < 2 || !v4_supported(t.type)) continue;
        if (!(qwen ? qwen35_is_mat(t, mc.qwen.qwen4) : glim ? glimmer_is_mat(t) : inkling_is_mat(t))) continue;
        if (t.name.find("conv1d") != std::string::npos || t.name.find("_conv.") != std::string::npos) continue;   // not matmul weights
        if (!match.empty() && t.name.find(match) == std::string::npos) continue;
        const std::string key = std::string(type_name(t.type)) + std::to_string(t.ne[0]) + "x" + std::to_string(t.ne[1]);
        if (!all && !seen.insert(key).second) continue;
        const int64_t K = t.ne[0], N = t.ne[1], nmat = t.ne[2] * t.ne[3];
        if (K % 32) { printf("%-40s skip K %% 32\n", t.name.c_str()); continue; }
        V4Layout L = v4_layout(t.type, K, N, nmat);
        const int64_t m = nmat > 1 ? (int64_t) (rng() % nmat) : 0;   // one expert
        std::vector<uint8_t> pk(L.bytes);
        v4_pack(L, f.data(t), pk.data());
        DevBuf dw(L.bytes);
        G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
        DevMat W{L, dw.as<uint8_t>()};
        // heavy-tailed activations, like a real residual stream
        std::vector<float> x((size_t) NT * K);
        for (auto & v : x) v = nd(rng) * (ud(rng) < 0.01f ? 20.f : 1.f);
        DevBuf dx(x.size() * 4), dq(q8_bytes(K) * NT), dout((size_t) NT * N * 4);
        G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> xq((size_t) NT * K);
        if (W.quant()) {
            quantize_q8_1(dx.as<float>(), dq.p, K, NT, st);
            std::vector<uint8_t> q(q8_bytes(K) * NT);
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(q.data(), dq.p, q.size(), hipMemcpyDeviceToHost));
            for (int64_t b = 0; b < (int64_t) NT * K / 32; ++b) {
                uint16_t dh; memcpy(&dh, &q[b * 36], 2);
                const float d = h2f(dh);
                for (int i = 0; i < 32; ++i) xq[b * 32 + i] = d * (int8_t) q[b * 36 + 4 + i];
            }
        } else {
            xq = x;
        }
        auto run = [&]() {
            if (W.quant()) mv_q8(W, m, dq.p, K / 32, dout.as<float>(), N, NT, st);
            else mv_f32(W, m, dx.as<float>(), K, dout.as<float>(), N, NT, st);
        };
        run();
        G9_CK(hipStreamSynchronize(st));
        std::vector<float> out((size_t) NT * N);
        G9_CK(hipMemcpy(out.data(), dout.p, out.size() * 4, hipMemcpyDeviceToHost));
        // CPU reference with ggml's dequantiser
        const auto * tr = ggml_get_type_traits(t.type);
        const size_t rb = ggml_row_size(t.type, K);
        double eq = 0, sq = 0, ef = 0, sf = 0;
        std::vector<float> row(K);
        for (int64_t r = 0; r < N; ++r) {
            tr->to_float(f.data(t) + (size_t) (m * N + r) * rb, row.data(), K);
            for (int tt = 0; tt < NT; ++tt) {
                double a = 0, b = 0;
                for (int64_t k = 0; k < K; ++k) { a += (double) row[k] * xq[tt * K + k]; b += (double) row[k] * x[tt * K + k]; }
                const double o = out[(size_t) tt * N + r];
                eq += (o - a) * (o - a); sq += a * a; ef += (o - b) * (o - b); sf += b * b;
            }
        }
        const double nq = eq / std::max(sq, 1e-30), nf = ef / std::max(sf, 1e-30);
        // timing (weights are warm in L2 only when small); the generic baseline for comparison, and bit-identity
        auto timeit = [&]() {   // warm-up, then the best of 5 trials of 20 (clocks ramp; other work on the card)
            const int reps = 20;
            for (int i = 0; i < 10; ++i) run();
            double best = 1e30;
            for (int trial = 0; trial < 5; ++trial) {
                G9_CK(hipEventRecord(e0, st));
                for (int i = 0; i < reps; ++i) run();
                G9_CK(hipEventRecord(e1, st));
                G9_CK(hipEventSynchronize(e1));
                float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms * 1e3 / reps);
            }
            return best;
        };
        const double us = timeit(), gbs = (double) (rb * N) / (us * 1e-6) / 1e9;
        mv_force_generic(true);
        run();
        G9_CK(hipStreamSynchronize(st));
        std::vector<float> outg((size_t) NT * N);
        G9_CK(hipMemcpy(outg.data(), dout.p, outg.size() * 4, hipMemcpyDeviceToHost));
        const double usg = timeit();
        mv_force_generic(false);
        int64_t diff = 0;
        for (size_t i = 0; i < out.size(); ++i) diff += memcmp(&out[i], &outg[i], 4) != 0;
        // the ROW layout (the fork's kernel), same activations
        double rgbs = 0, rq = 0;
        const bool rowp = W.quant() && row_possible(t.type, K, nmat);
        if (rowp) {
            V4Layout LR = row_layout(t.type, K, N, nmat);
            DevBuf dr(LR.bytes + 256);
            G9_CK(hipMemcpy(dr.p, f.data(t), LR.bytes, hipMemcpyHostToDevice));
            DevMat WR{LR, dr.as<uint8_t>()};
            auto runr = [&]() { mv_q8(WR, 0, dq.p, K / 32, dout.as<float>(), N, NT, st); };
            runr();
            G9_CK(hipStreamSynchronize(st));
            std::vector<float> outr((size_t) NT * N);
            G9_CK(hipMemcpy(outr.data(), dout.p, outr.size() * 4, hipMemcpyDeviceToHost));
            double e = 0, ss = 0;
            for (int64_t r = 0; r < N; ++r) {
                tr->to_float(f.data(t) + (size_t) r * rb, row.data(), K);
                for (int tt = 0; tt < NT; ++tt) {
                    double a = 0;
                    for (int64_t k = 0; k < K; ++k) a += (double) row[k] * xq[tt * K + k];
                    const double o = outr[(size_t) tt * N + r];
                    e += (o - a) * (o - a); ss += a * a;
                }
            }
            rq = e / std::max(ss, 1e-30);
            const int reps = 20;
            for (int i = 0; i < 10; ++i) runr();
            double best = 1e30;
            for (int trial = 0; trial < 5; ++trial) {
                G9_CK(hipEventRecord(e0, st));
                for (int i = 0; i < reps; ++i) runr();
                G9_CK(hipEventRecord(e1, st));
                G9_CK(hipEventSynchronize(e1));
                float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms * 1e3 / reps);
            }
            rgbs = (double) (rb * N) / (best * 1e-6) / 1e9;
        }
        // ROW + R4 repack (ruby), same activations; GB/s counted on the GGUF bytes (as the other columns)
        double r4gbs = 0, r4q = 0;
        if (rowp && r4_type(t.type)) {
            V4Layout L4 = row4_layout(t.type, K, N, nmat);
            std::vector<uint8_t> h4(L4.bytes);
            v4_pack(L4, f.data(t), h4.data());
            DevBuf d4(L4.bytes + 256);
            G9_CK(hipMemcpy(d4.p, h4.data(), L4.bytes, hipMemcpyHostToDevice));
            DevMat W4{L4, d4.as<uint8_t>()};
            auto run4 = [&]() { mv_q8(W4, 0, dq.p, K / 32, dout.as<float>(), N, NT, st); };
            run4();
            G9_CK(hipStreamSynchronize(st));
            std::vector<float> out4((size_t) NT * N);
            G9_CK(hipMemcpy(out4.data(), dout.p, out4.size() * 4, hipMemcpyDeviceToHost));
            double e = 0, ss = 0;
            for (int64_t r = 0; r < N; ++r) {
                tr->to_float(f.data(t) + (size_t) r * rb, row.data(), K);
                for (int tt = 0; tt < NT; ++tt) {
                    double a = 0;
                    for (int64_t k = 0; k < K; ++k) a += (double) row[k] * xq[tt * K + k];
                    const double o = out4[(size_t) tt * N + r];
                    e += (o - a) * (o - a); ss += a * a;
                }
            }
            r4q = e / std::max(ss, 1e-30);
            for (int i = 0; i < 10; ++i) run4();
            double best = 1e30;
            for (int trial = 0; trial < 5; ++trial) {
                G9_CK(hipEventRecord(e0, st));
                for (int i = 0; i < 20; ++i) run4();
                G9_CK(hipEventRecord(e1, st));
                G9_CK(hipEventSynchronize(e1));
                float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms * 1e3 / 20);
            }
            r4gbs = (double) (rb * N) / (best * 1e-6) / 1e9;
        }
        const bool ok = nq < 1e-6 && nf < 5e-4 && diff == 0 && (!rowp || rq < 1e-6) && (r4gbs == 0 || r4q < 1e-6);   // IQ1_S/IQ2/IQ3_XXS: vecdotq rounds scales in integers (llama.cpp GPU math), ~1e-7
        bad += !ok; ++n;
        char shape[64]; snprintf(shape, sizeof shape, "%lldx%lld%s", (long long) K, (long long) N, nmat > 1 ? "xE" : "");
        char rs[128] = "";
        if (rowp) snprintf(rs, sizeof rs, "  row %7.1f GB/s (nmse %.1e)", rgbs, rq);
        if (r4gbs > 0) snprintf(rs + strlen(rs), sizeof rs - strlen(rs), "  r4 %7.1f GB/s (nmse %.1e)", r4gbs, r4q);
        const V4Layout LP = pick_layout(t.type, K, N, nmat);   // the layout the engine loads this matrix in
        printf("%-40s %-8s %14s %10.2e %10.2e %8.1f %8.1f  generic %7.1f GB/s%s  pick %s  %s%s\n", t.name.c_str(), type_name(t.type), shape, nq, nf, us, gbs,
               (double) (rb * N) / (usg * 1e-6) / 1e9, rs, LP.row ? (LP.r4 ? "r4" : "row") : "v4", diff ? "NOT BIT-IDENTICAL " : "", ok ? "" : "<-- FAIL");
        fflush(stdout);
    }
    printf("MVTEST %s (%d tensors, %d failed)\n", bad ? "FAIL" : "PASS", n, bad);
    return bad ? 1 : 0;
}
