// Muse Glimmer 1.5 on the GPU: the sliding-window ring, rewinds, checkpoints and ConvArchive.
//
//   test_glimmer_state MODEL.gguf [DFLASH.gguf] [--n LEN (6500)] [--only PART[:DEPTH,..]] [--widths 1,2,..]     (G9_TSPLIT=0,1 or one card, as g9-gen)
//
// --only: one part (ring, prefill, rewind, ckpt, archive), and of ring / prefill / ckpt some depths (--widths: the columns of ring).
// Run deep parts with G9_PCHUNK=256 (a ring of 2303 rows wraps sooner than one of 2559 / 3071).
//
//   ring:     decode() and forward_n() of several widths at depths below, across and past the ring's wrap: verify columns = decode
//   prefill:  tokens read as a chunk = the same tokens decoded, at depths around the wrap (KLD; both paths round differently)
//   rewind:   min_rewind() / rewind_floor() after a wrap, and a rewind by the ring gives the first pass's logits again
//   ckpt:     state_regions() saved at n, the state read on past the window, restored: the same logits and drafts as before, and
//             the same again after 200 more tokens
//   archive:  the same through ConvArchive (state + global rows) after another conversation overwrote everything
#include "glimmer.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "ckpt.h"
#include "config.h"
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace g9;
static int g_fail = 0;
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }
using Rows = std::vector<std::vector<float>>;

// between steps: wait while a card is warm (G9_TEST_COOL: HBM / junction C to stop at, default 66; back on 12 below)
static void cool() {
    static const int lim = getenv("G9_TEST_COOL") ? atoi(getenv("G9_TEST_COOL")) : 66;
    auto hottest = [] {
        int m = 0;
        for (int c = 0; c < 8; ++c)
            for (int h = 0; h < 16; ++h)
                for (int t = 2; t <= 3; ++t) {
                    const std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/hwmon/hwmon" + std::to_string(h) + "/temp" + std::to_string(t) + "_input";
                    if (FILE * f = fopen(p.c_str(), "r")) { int v = 0; if (fscanf(f, "%d", &v) == 1) m = std::max(m, v / 1000); fclose(f); }
                }
        return m;
    };
    if (lim <= 0 || hottest() < lim) return;
    for (int i = 0; i < 600 && hottest() >= lim - 12; ++i) std::this_thread::sleep_for(std::chrono::seconds(1));
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_glimmer_state MODEL.gguf [DFLASH.gguf] [--n LEN]\n"); return 2; }
    std::string dfl, only;
    int LEN = 6500;
    std::vector<int> only_d, widths = {1, 2, 5, 8, 9, 16, 17, 24};
    auto list = [](const char * p) { std::vector<int> v; for (std::string s = std::string(p) + ","; !s.empty(); s.erase(0, s.find(',') + 1)) v.push_back(atoi(s.c_str())); return v; };
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) LEN = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--widths") && i + 1 < argc) widths = list(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            only = argv[++i];
            const size_t c = only.find(':');
            if (c != std::string::npos) {
                only_d = list(only.c_str() + c + 1);
                only.resize(c);
            }
        }
        else dfl = argv[i];
    }
    auto part = [&](const char * p) { return only.empty() || only == p; };
    auto depths = [&](std::vector<int> all) { return only_d.empty() ? all : only_d; };
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    GlimmerOptions go;
    go.n_ctx = LEN + 600;
    Glimmer m(f, mc.glim, go);
    G9_CK(hipSetDevice(m.home_device()));
    const int V = m.n_vocab(), W = m.swa_rows();
    // text-like tokens: a phrase book, repeated with changes
    std::vector<int32_t> T(LEN + 600);
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (size_t i = 0; i < T.size(); ++i) T[i] = i > 300 && rnd() % 8 ? T[i - 200 - (i / 1000) % 3] : 1000 + (int32_t) (rnd() % 60000);

    std::unique_ptr<DFlash2Drafter> dft;
    DFlash2Ctx dc;
    if (!dfl.empty()) {
        DFlash2Target tg;
        tg.embed = DFlash2Target::embed_from(f, f.at("token_embd.weight"));
        tg.lm_head = [&m](const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_raw(h, hq8, rows, lg, ld, st); };
        if (m.tsplit() && m.lm_split()) {
            tg.peer.dev0 = m.home_device(); tg.peer.dev1 = m.peer_device(); tg.peer.st1 = m.peer_stream();
            tg.peer.lm_split = true;
            tg.peer.v_loc0 = m.v_loc_rank(0); tg.peer.v_loc1 = m.v_loc_rank(1); tg.peer.v_off1 = m.v_off_rank(1);
            tg.peer.tap_max_rows = m.tap_max_rows();
            tg.peer.ts_sum = [&m](int r, float * x, size_t n, hipStream_t s) { m.ts_sum_ext(r, x, n, s); };
            tg.peer.ts_exec = [&m](const std::function<void()> & f0, const std::function<void()> & f1) { m.ts_exec(f0, f1); };
            tg.peer.lm_head_local = [&m](int r, const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t s) {
                m.lm_head_local_rank(r, h, hq8, rows, lg, ld, s);
            };
            tg.peer.tap_buffer_rank = [&m](int r) { return m.tap_buffer_rank(r); };
        }
        dft = std::make_unique<DFlash2Drafter>(dfl, V, tg, m.stream());
        dft->set_gemm(m.gemm_ptr());
        dft->alloc_ctx(dc);
        dc.reset();
        if (dft->tsplit()) m.set_tap_both(true);
        m.set_tap_layers(std::vector<int>(dft->taps(), dft->taps() + dfl2::NTAP));
        if (dft->tsplit())
            m.set_on_tap_rank([&](int rank, const float * rows, int n, int p) { dft->ingest_rank(rank, dc, rows, n, p); });
        else
            m.on_tap = [&](const float * rows, int n, int p) { dft->ingest(dc, rows, n, p); };
    }
    printf("%s, %s: window ring of %d rows, %d tokens\n", argv[1], m.tsplit() ? "tensor split" : "one card", W, LEN);

    auto rewind = [&](int n) { m.set_n_past(n); if (dft) DFlash2Drafter::trim(dc, n); };
    auto dec = [&](int at, int n) {
        Rows r;
        for (int i = 0; i < n; ++i) { m.decode(T[at + i]); r.emplace_back(V); m.logits_to_host(r.back().data()); }
        return r;
    };
    auto ver = [&](int at, int n) {
        Rows r;
        m.forward_n(&T[at], n);
        for (int i = 0; i < n; ++i) { r.emplace_back(V); m.row_to_host(m.logits_n(i), r.back().data()); }
        m.commit(0);
        return r;
    };
    auto diff = [&](const Rows & a, const Rows & b) { int d = a.size() != b.size(); for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += memcmp(a[i].data(), b[i].data(), (size_t) V * 4) != 0; return d; };

    // ---- ring wrap: verify columns = decode, min_rewind() / rewind_floor() around the wrap
    if (part("ring")) {
        int bad_c = 0;
        bool okr = true;
        m.reset(); dc.reset();
        int at = 0;
        for (int d : depths({70, W - 30, W + 5, 2 * W - 12, LEN - 40})) {
            if (d <= at || d + 40 > LEN) continue;
            cool(); m.prefill(&T[at], d - at); at = d;
            for (int n : widths) {
                cool();
                const Rows a = n > 1 ? ver(d, n) : dec(d, 1); rewind(d);
                const Rows c = dec(d, n); rewind(d);
                bad_c += diff(a, c);
            }
            if (d > W) okr = okr && m.min_rewind() > 0 && m.rewind_floor(m.min_rewind()) == m.min_rewind() && m.rewind_floor(m.min_rewind() - 1) == 0;
            else okr = okr && m.min_rewind() == 0;
        }
        check(bad_c == 0, "verify columns = decode across ring wrap, by bits (" + std::to_string(bad_c) + " rows differ)");
        check(okr, "min_rewind() and rewind_floor() around the wrap");
    }
    if (part("prefill")) {
        m.reset(); dc.reset();
        int p = 0;
        for (int d : depths({W - 1024, W - 20, W + 5, 2 * W - 20, LEN - 60})) {
            if (d <= p || d + 48 > LEN) continue;
            cool(); m.prefill(&T[p], d - p); p = d;
            const Rows a = dec(d, 48); rewind(d);
            std::vector<float> b((size_t) 48 * V);
            m.prefill(&T[d], 48, b.data()); rewind(d);
            double sum = 0, mx = 0;
            int same = 0;
            for (int i = 0; i < 48; ++i) {
                const float * x = a[i].data(), * y = &b[(size_t) i * V];
                double lx = 0, ly = 0, k = 0;
                const float mx_x = *std::max_element(x, x + V), mx_y = *std::max_element(y, y + V);
                for (int v = 0; v < V; ++v) { lx += std::exp((double) x[v] - mx_x); ly += std::exp((double) y[v] - mx_y); }
                for (int v = 0; v < V; ++v) {
                    const double px = std::exp((double) x[v] - mx_x) / lx;
                    if (px > 0) k += px * (((double) x[v] - mx_x - std::log(lx)) - ((double) y[v] - mx_y - std::log(ly)));
                }
                sum += k; mx = std::max(mx, k);
                same += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y;
            }
            check(sum / 48 < 5e-3, "prefill of 48 tokens at " + std::to_string(d) + " (ring of " + std::to_string(W) + "): KLD against decode mean " + std::to_string(sum / 48) +
                  " max " + std::to_string(mx) + ", top-1 the same " + std::to_string(same) + " / 48");
        }
    }
    if (part("rewind")) {
        cool(); m.reset(); dc.reset();
        const int n = W + 100, more = m.pchunk() * 6 / 10;   // inside the ring's slack (a chunk)
        m.prefill(T.data(), n);
        const Rows a = dec(n, 4);
        m.prefill(&T[n + 4], more);
        const int lo = m.min_rewind();
        check(lo > 0 && lo <= n, "min_rewind() " + std::to_string(lo) + " after " + std::to_string(m.n_past()) + " tokens");
        rewind(n);
        check(diff(a, dec(n, 4)) == 0, "a rewind of " + std::to_string(more + 4) + " tokens inside a wrapped ring: the same logits");
        bool threw = false;
        try { m.set_n_past(std::max(1, lo - 1)); } catch (const std::exception &) { threw = true; }
        check(threw || m.min_rewind() == 0, "a rewind below min_rewind() throws");
    }
    // ---- checkpoints and ConvArchive
    if (part("ckpt") || part("archive")) {
        auto regs = m.state_regions(0);
        if (dft) regs.push_back({dc.ring.p, dc.ring.n});
        const size_t n0 = regs.size();
        for (auto & x : m.state_regions(1)) regs.push_back(x);
        if (dft && dft->tsplit()) regs.push_back({dc.ring1.p, dc.ring1.n});
        CheckpointStore ck(regs, 0, (size_t) 4 << 30);
        printf("  a checkpoint: %.0f MB\n", ck.bytes_per_checkpoint() / 1048576.0);
        const auto ident = [](const std::vector<int32_t> &, const std::string &) { return true; };
        for (int n : part("ckpt") ? depths({1500, W + 333}) : std::vector<int>{}) {
            cool(); m.reset(); dc.reset();
            m.prefill(T.data(), n);
            const std::vector<int32_t> pre(T.begin(), T.begin() + n);
            const auto bd = dc.bounds();
            const auto t0 = std::chrono::steady_clock::now();
            ck.save(pre, m.stream());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            int32_t d0[dfl2::P], d1[dfl2::P];
            const int k0 = dft ? dft->draft(dc, T[n], n, d0) : 0;
            const Rows a = dec(n, 6);
            rewind(n);
            const Rows b = (m.prefill(&T[n], 200), dec(n + 200, 3));
            cool();
            int p = n + 203;
            while (p < LEN && m.rewind_floor(n) != 0) { const int k = std::min(256, LEN - p); m.prefill(&T[p], k); p += k; }
            cool();
            check(m.rewind_floor(n) == 0, "length " + std::to_string(n) + " is past the ring's reach after " + std::to_string(p) + " tokens");
            const auto t1 = std::chrono::steady_clock::now();
            const size_t r = ck.restore_longest(T, m.stream(), ident);
            m.set_restored((int) r); dc.set_bounds(bd);
            const double mr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            const int k1 = dft ? dft->draft(dc, T[n], n, d1) : 0;
            check((int) r == n && diff(a, dec(n, 6)) == 0, "checkpoint at " + std::to_string(n) + ": the same logits (saved in " + std::to_string((int) ms) + " ms, back in " + std::to_string((int) mr) + " ms)");
            if (dft) check(k0 == k1 && !memcmp(d0, d1, (size_t) k0 * 4), "checkpoint at " + std::to_string(n) + ": the same drafts");
            rewind(n);
            m.prefill(&T[n], 200);
            check(diff(b, dec(n + 200, 3)) == 0, "checkpoint at " + std::to_string(n) + " + 200 tokens = the fresh read of them");
        }
        if (part("archive")) {
            const int n = W + 100;
            const int ranks = m.tsplit() ? 2 : 1;
            std::unique_ptr<ConvArchive> ar[2];
            std::vector<StateRegion> own[2] = {{regs.begin(), regs.begin() + n0}, {regs.begin() + n0, regs.end()}};
            hipStream_t st[2] = {m.stream(), m.peer_stream()};
            m.reset(); dc.reset();
            m.prefill(T.data(), n);
            const auto bd = dc.bounds();
            ConvArchive::Ref ref[2];
            bool ok = true;
            for (int k = 0; k < ranks; ++k) {
                size_t b = 0;
                for (auto & x : own[k]) b += x.bytes;
                ar[k] = std::make_unique<ConvArchive>((size_t) 4 << 30, b);
                ok = ok && ar[k]->put(std::vector<int32_t>(T.begin(), T.begin() + n), m.seq_regions(k, n), {{(size_t) n, nullptr, false}}, st[k], own[k]);
            }
            const Rows a = dec(n, 6);
            std::vector<int32_t> B(T.rbegin(), T.rbegin() + std::min(LEN, 1200));
            m.reset(); dc.reset();
            cool(); m.prefill(B.data(), (int) B.size()); cool();
            for (int k = 0; k < ranks; ++k) {
                ok = ok && ar[k]->find(T, T.size() - 1, ref[k]) == (size_t) n;
                if (ok) ar[k]->load(ref[k], m.seq_regions(k, n), own[k], st[k]);
            }
            m.set_restored(n); dc.set_bounds(bd);
            check(ok && diff(a, dec(n, 6)) == 0, "archive: a conversation of " + std::to_string(n) + " tokens back after another one, the same logits");
        }
    }
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
