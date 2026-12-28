// g9-vbench MODEL.gguf [-f TEXT] [--ctx N] [--reps N] [--check] [--widths 1,2,..]: one chat's check passes (Qwen35::forward_n) at
// 1 .. NMAX columns: ms a pass (the widths taken in turn, so drift hits all of them alike; median of --reps).
// --check: every column's logits at every width against decode()'s, bit for bit.
#include "config.h"
#include "device.h"
#include "gguf_file.h"
#include "qwen35.h"
#include "text.h"
#include "mv.h"
#include "repack.h"
#include <map>
#include <random>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
using namespace g9;

// --mv: the first matrix of every (type, shape) in the layout the engine gives it, at every width: us, GB/s of the bytes
// read, with the wide kernels off and on in turn (best of 6 rounds of 10), each column against the one-column result
static int bench_mv(const GGUFFile & f, const ModelConfig & mc, const std::vector<int> & W, const std::string & match) {
    std::map<std::string, std::pair<const TensorInfo *, int>> seen; std::vector<std::string> order;
    for (auto & t : f.tensors()) {
        if (t.n_dims < 2 || !v4_supported(t.type) || !qwen35_is_mat(t, mc.qwen.qwen4) || t.ne[2] * t.ne[3] > 1 || t.ne[0] % 32 || t.ne[1] <= 64) continue;
        if (t.name.find("conv1d") != std::string::npos || t.name.find("token_embd") != std::string::npos) continue;
        const std::string k = std::string(type_name(t.type)) + " " + std::to_string(t.ne[0]) + "x" + std::to_string(t.ne[1]);
        if (!match.empty() && k.find(match) == std::string::npos) continue;
        auto & e = seen[k]; if (!e.first) { e.first = &t; order.push_back(k); } ++e.second;
    }
    hipStream_t st; G9_CK(hipStreamCreate(&st)); hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    const int NM = 8; int bad = 0; std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<double> tot0(9), tot1(9);
    for (auto & k : order) {
        const TensorInfo & t = *seen[k].first; const int64_t K = t.ne[0], N = t.ne[1]; const int cnt = seen[k].second;
        const V4Layout L = pick_layout(t.type, K, N, 1);
        std::vector<uint8_t> h(L.bytes); v4_pack(L, f.data(t), h.data());
        DevBuf dw(L.bytes + 256); G9_CK(hipMemcpy(dw.p, h.data(), L.bytes, hipMemcpyHostToDevice)); DevMat M{L, dw.as<uint8_t>()};
        std::vector<float> x((size_t) NM * K); for (auto & v : x) v = nd(rng) * (rng() % 100 ? 1.f : 20.f);
        const int ks = mv_splits(M); if (ks > 1) printf("(ks %d) ", ks);
        DevBuf dx(x.size() * 4), dq(K / 32 * 36 * NM), dy((size_t) NM * N * 4 * 16); G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        quantize_q8_1(dx.as<float>(), dq.p, K, NM, st);
        std::vector<float> ref((size_t) NM * N), o(ref.size());
        for (int c = 0; c < NM; ++c) mv_q8(M, 0, dq.as<uint8_t>() + c * K / 32 * 36, K / 32, dy.as<float>() + c * N, N, 1, st);
        G9_CK(hipStreamSynchronize(st)); G9_CK(hipMemcpy(ref.data(), dy.p, ref.size() * 4, hipMemcpyDeviceToHost));
        printf("%-20s %-3s n %3d %6.1f MB |", k.c_str(), L.row ? (L.r4 ? "r4" : "row") : "v4", cnt, L.bytes / 1e6);
        for (int w : W) {
            double best[2] = {1e30, 1e30}; bool same = true;
            for (int r = 0; r < 6; ++r)
                for (int on = 0; on < 2; ++on) {
                    if (on == 1 && w < 2) continue;
                    mv_set_wide(on);
                    mv_q8(M, 0, dq.p, K / 32, dy.as<float>(), N, w, st);
                    if (r == 0) {
                        G9_CK(hipStreamSynchronize(st)); G9_CK(hipMemcpy(o.data(), dy.p, (size_t) w * N * 4, hipMemcpyDeviceToHost));
                        same = same && !memcmp(o.data(), ref.data(), (size_t) w * N * 4);
                        for (int i = 0; i < 5; ++i) mv_q8(M, 0, dq.p, K / 32, dy.as<float>(), N, w, st);
                    }
                    G9_CK(hipEventRecord(e0, st));
                    for (int i = 0; i < 10; ++i) mv_q8(M, 0, dq.p, K / 32, dy.as<float>(), N, w, st);
                    G9_CK(hipEventRecord(e1, st)); G9_CK(hipEventSynchronize(e1));
                    float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1)); best[on] = std::min(best[on], ms * 100.0);
                }
            mv_set_wide(true);
            if (w < 2) best[1] = best[0];
            tot0[w] += best[0] * cnt; tot1[w] += best[1] * cnt; bad += !same;
            if (w < 2) printf(" %d: %.0f", w, best[0]); else printf(" %d: %.0f>%.0f", w, best[0], best[1]);
            if (!same) printf(" DIFFERS");
        }
        printf(" us\n"); fflush(stdout);
    }
    for (int w : W) printf("all matrices, width %d: %.2f ms, wide kernels %.2f ms\n", w, tot0[w] / 1e3, tot1[w] / 1e3);
    return bad ? 1 : 0;
}
static int run(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-vbench MODEL.gguf [-f TEXT] [--ctx N] [--reps N] [--check] [--widths 1,2,..]\n"); return 1; }
    std::string file, ws = "1,2,3,4,5,6,7,8"; int ctx = 4096, reps = 15; bool check = false, mv = false; std::string match;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-f") file = argv[++i]; else if (a == "--ctx") ctx = atoi(argv[++i]); else if (a == "--reps") reps = atoi(argv[++i]);
        else if (a == "--check") check = true; else if (a == "--mv") mv = true; else if (a == "--match") match = argv[++i]; else if (a == "--widths") ws = argv[++i];
    }
    std::vector<int> W; { std::stringstream s(ws); std::string t; while (std::getline(s, t, (char) 44)) W.push_back(std::clamp(atoi(t.c_str()), 1, (int) Qwen35::NMAX)); }
    GGUFFile f; f.open(argv[1]);
    const ModelConfig mc = load_config_or_exit(f, "g9-vbench");
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-vbench: qwen35 models only (this file is %s)\n", f.arch().c_str()); return 1; }
    if (mv) return bench_mv(f, mc, W, match);
    Text tx(argv[1]);
    std::ifstream fi(file); std::stringstream ss; ss << fi.rdbuf();
    std::vector<int32_t> T = tx.tokenize(file.empty() ? std::string("The quick brown fox jumps over the lazy dog. ") : ss.str(), true, true);
    const std::vector<int32_t> T0 = T;
    while ((int) T.size() < 256) T.insert(T.end(), T0.begin(), T0.end());
    QwenOptions o; o.n_ctx = ctx; o.load_mtp = true;
    Qwen35 m(f, mc.qwen, o);
    const int V = m.n_vocab();
    if (check) {
        const int P = 64, N = 48; std::vector<float> row(V); int bad = 0;
        std::vector<std::vector<float>> la;
        m.prefill(T.data(), P, false);
        for (int i = 0; i < N; ++i) { m.decode(T[P + i]); m.logits_to_host(row.data()); la.push_back(row); }
        for (int w : W) {
            int b = 0, cols = 0, it = 0;
            m.reset(); m.prefill(T.data(), P, false);
            for (int s = 0; s < N;) {
                const int n = std::min(w, N - s);
                m.forward_n(&T[P + s], n);
                G9_CK(hipStreamSynchronize(m.stream()));
                for (int i = 0; i < n; ++i) { m.row_to_host(m.logits_n(i), row.data()); b += memcmp(row.data(), la[s + i].data(), V * 4) != 0; ++cols; }
                const int a = (it++ & 1) ? std::max(1, n / 2) : n;
                m.commit(a); s += a;
            }
            printf("check width %d: %d of %d columns differ -> %s\n", w, b, cols, b ? "FAIL" : "PASS"); bad += b;
        }
        return bad ? 1 : 0;
    }
    m.prefill(T.data(), 256 - 1, false);
    std::vector<std::vector<double>> ms(W.size());
    for (int r = -2; r < reps; ++r)
        for (size_t k = 0; k < W.size(); ++k) {
            G9_CK(hipStreamSynchronize(m.stream()));
            const auto a = std::chrono::steady_clock::now();
            m.forward_n(&T[16 + (r + 2) % 64], W[k]);
            G9_CK(hipStreamSynchronize(m.stream()));
            if (r >= 0) ms[k].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            m.commit(1);
        }
    for (size_t k = 0; k < W.size(); ++k) {
        std::sort(ms[k].begin(), ms[k].end());
        printf("width %d: %.2f ms a pass (median of %d; min %.2f)\n", W[k], ms[k][ms[k].size() / 2], reps, ms[k][0]);
    }
    return 0;
}


// Nothing in this tool may end the process with an uncaught exception: a file it cannot run is a clean exit 1.
int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-vbench: %s\n", e.what());
        return 1;
    }
}
