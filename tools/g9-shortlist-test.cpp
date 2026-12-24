// g9-shortlist-test MODEL.gguf [--trials N] [--noise F]: the draft head's shortlist (draft_short.h, G9_DRAFT_SHORTLIST) alone, on the
// file's lm head, against the whole head. For the full vocabulary and a 98304-id cut:
//   exact:  every kept row's logit against the whole head's (largest difference over the logits' rms)
//   rows:   the rows kept against the same selection computed on the host (the first inputs)
//   best:   how often the whole head's best / second row is kept. The inputs are made up (a row of the matrix + noise), so this
//           is a check of the kernels, not the survival on real text
//   time:   microseconds a head, each from its q8_1 input, best of 5 x 50 launches
// Exit 1 on a wrong logit or row.
#include "gguf_file.h"
#include "model.h"
#include "repack.h"
#include "mv.h"
#include "device.h"
#include "draft_short.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

// draft_short.hip's selection on the host
static std::vector<int> host_ids(const std::vector<uint32_t> & tab, int V, int K, const std::vector<float> & x, int cut, int t0, int tail) {
    const int nw = K / 32;
    float m = 0, s = 0;
    for (float v : x) { m = std::max(m, std::fabs(v)); s += v * v; }
    m = std::min(m, 5.0f * std::sqrt(s / (float) K));
    std::vector<int> q((size_t) K);
    for (int i = 0; i < K; ++i) q[i] = std::clamp((int) std::rint(x[i] * (7.0f / m)), -8, 7);
    std::vector<int> ids;
    for (int g = 0; g < cut + tail; ++g) {
        const int r0 = (g < cut ? g : g - cut + t0) * DraftShort::RUN;
        std::vector<std::pair<float, int>> v;
        for (int r = r0; r < r0 + DraftShort::RUN; ++r) {
            int a = 0;
            for (int w = 0; w < nw; ++w) {
                const uint32_t b = tab[(size_t) w * V + r];
                for (int i = 0; i < 32; ++i) a += b >> i & 1 ? q[w * 32 + i] : -q[w * 32 + i];
            }
            float sc; memcpy(&sc, &tab[(size_t) nw * V + r], 4);
            v.push_back({-sc * (float) a, r});
        }
        std::partial_sort(v.begin(), v.begin() + DraftShort::KEEP, v.end());
        for (int k = 0; k < DraftShort::KEEP; ++k) ids.push_back(v[k].second);
    }
    return ids;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-shortlist-test MODEL.gguf [--trials N] [--noise F]\n"); return 1; }
    int trials = 64; float noise = 1.0f;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--trials")) trials = std::max(1, atoi(argv[i + 1]));
        else if (!strcmp(argv[i], "--noise")) noise = (float) atof(argv[i + 1]);
    }
    GGUFFile f;
    f.open(argv[1]);
    const TensorInfo * tp = f.find("output.weight");
    if (!tp) tp = f.find("token_embd.weight");
    if (!tp) { fprintf(stderr, "no lm head in %s\n", argv[1]); return 1; }
    const TensorInfo & t = *tp;
    const int K = (int) t.ne[0], V = (int) t.ne[1];
    const V4Layout L = weight_layout(t);
    std::vector<uint8_t> pk(L.bytes);
    v4_pack(L, f.data(t), pk.data());
    DevBuf dw(L.bytes + 256);
    G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
    const DevMat W{L, dw.as<uint8_t>()};
    printf("%s: %s %s %d x %d, %s layout\n", f.path().c_str(), t.name.c_str(), type_name(t.type), V, K, L.row ? "row" : "v4");
    if (!draft_short_ok(W)) { printf("not an lm head the shortlist takes\n"); return 1; }
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    DraftShort S;
    draft_short_build(S, t.type, K, V, f.data(t), st);
    printf("sign table: %.1f MiB\n", S.tab.n / 1048576.0);
    std::vector<uint32_t> tab(S.tab.n / 4);
    G9_CK(hipMemcpy(tab.data(), S.tab.p, S.tab.n, hipMemcpyDeviceToHost));
    DevBuf dx((size_t) K * 4), dq(q8_bytes(K)), df((size_t) V * 4), ds((size_t) V * 4);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto to_float = ggml_get_type_traits(t.type)->to_float;
    const size_t rb = ggml_row_size(t.type, K);
    int bad = 0;
    for (int cut : {V / DraftShort::RUN, std::min(V, 98304) / DraftShort::RUN}) {
        const int G = V / DraftShort::RUN, tail = cut < G ? 2 : 0, t0 = G - 2;
        double worst = 0; int64_t bits = 0, rows = 0; int lost1 = 0, lost2 = 0, wrong = 0, seen = 0, n = 0;
        for (int tr = 0; tr < trials; ++tr) {
            std::vector<float> x((size_t) K);
            to_float(f.data(t) + (size_t) (rng() % (cut * DraftShort::RUN)) * rb, x.data(), K);
            double e = 0;
            for (float v : x) e += (double) v * v;
            const float r = (float) std::sqrt(e / K);
            for (auto & v : x) v += noise * 4.0f * r * nd(rng);
            G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
            quantize_q8_1(dx.as<float>(), dq.p, K, 1, st);
            mv_q8(W, 0, dq.p, K / 32, df.as<float>(), V, 1, st);
            n = draft_short(S, W, dx.as<float>(), dq.p, cut, t0, tail, ds.as<float>(), st);
            G9_CK(hipStreamSynchronize(st));
            std::vector<float> full((size_t) V), sh((size_t) n);
            std::vector<int> ids((size_t) n);
            G9_CK(hipMemcpy(full.data(), df.p, full.size() * 4, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(sh.data(), ds.p, sh.size() * 4, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(ids.data(), S.ids.p, ids.size() * 4, hipMemcpyDeviceToHost));
            double sq = 0;
            for (float v : full) sq += (double) v * v;
            const double rms = std::sqrt(sq / V);
            int b1 = -1, b2 = -1;
            for (int i = 0; i < V; ++i) {
                if (i >= cut * DraftShort::RUN && (!tail || i < t0 * DraftShort::RUN)) continue;
                if (b1 < 0 || full[i] > full[b1]) { b2 = b1; b1 = i; } else if (b2 < 0 || full[i] > full[b2]) b2 = i;
            }
            bool h1 = false, h2 = false;
            for (int i = 0; i < n; ++i) {
                const int id = ids[i];
                if (id < 0 || id >= V) { ++wrong; continue; }
                const double d = std::fabs((double) sh[i] - full[id]) / rms;
                worst = std::max(worst, d == d ? d : 1e9);
                bits += memcmp(&sh[i], &full[id], 4) != 0; ++rows;
                h1 |= id == b1; h2 |= id == b2;
            }
            lost1 += !h1; lost2 += !h2;
            if (tr < 4) {   // a host rounding of max |x| or the rms may differ in the last bit: count, and allow a few
                const auto want = host_ids(tab, V, K, x, cut, t0, tail);
                for (int i = 0; i < n; ++i) wrong += want[i] != ids[i];
                seen += n;
            }
        }
        const bool ok = worst < 1e-3 && wrong * 100 <= seen;
        bad += !ok;
        auto timeit = [&](auto run) {
            for (int i = 0; i < 20; ++i) run();
            double best = 1e30;
            for (int k = 0; k < 5; ++k) {
                G9_CK(hipEventRecord(e0, st));
                for (int i = 0; i < 50; ++i) run();
                G9_CK(hipEventRecord(e1, st));
                G9_CK(hipEventSynchronize(e1));
                float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms * 1e3 / 50);
            }
            return best;
        };
        DevMat C = W;   // the head cut to its first rows, as draft_head
        C.L.N = (int64_t) cut * DraftShort::RUN; C.L.n_rg = C.L.N / 64; C.L.mat_bytes = L.row ? L.row_bytes * C.L.N : L.rg_bytes * C.L.n_rg; C.L.bytes = C.L.mat_bytes;
        const double us = timeit([&] { mv_q8(C, 0, dq.p, K / 32, df.as<float>(), C.L.N, 1, st); });
        const double uss = timeit([&] { (void) draft_short(S, W, dx.as<float>(), dq.p, cut, t0, tail, ds.as<float>(), st); });
        printf("%-4s ids %6d: %4d rows kept; exact: largest difference %.1e rms, %lld of %lld not the same bits; rows: %d of %d not the host's; "
               "best lost %d, second lost %d of %d; whole head %.1f us, shortlist %.1f us\n",
               ok ? "ok" : "FAIL", cut * DraftShort::RUN, n, worst, (long long) bits, (long long) rows, wrong, seen, lost1, lost2, trials, us, uss);
    }
    return bad ? 1 : 0;
}
