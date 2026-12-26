// g9-inkbatch-test MODEL.gguf [--slots S] [-n N] [--ctx C] [--speed-only | --check-only] [--write-logits FILE | --check-logits FILE]: Inkling slots and decode_batch on the GPU.
// 1. identity: S chat prompts, each greedy N tokens alone on its own slot (decode); then the same prompts again with
//    every step a decode_batch of all S slots, fed the solo run's tokens (teacher-forced, so positions match): per step
//    and slot KL(solo || batch) of the softmax, top-1 agreement, max |logit diff|. Then a free greedy batched run: the
//    first token where each slot's text leaves its solo text (none: identical).
// 2. speed: greedy (device top-1) at B = 1 (the single decode), 2, 4, .. S slots: aggregate and per-slot tok/s.
#include "gguf_file.h"
#include "config.h"
#include "fit.h"
#include "inkling.h"
#include "text.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>

using namespace g9;
using clk = std::chrono::steady_clock;

static int amax(const std::vector<float> & v) {
    int b = 0;
    for (int i = 1; i < (int) v.size(); ++i) if (v[i] > v[b]) b = i;
    return b;
}
static double kl(const std::vector<float> & p, const std::vector<float> & q) {   // KL(softmax p || softmax q)
    double mp = -1e30, mq = -1e30;
    for (size_t i = 0; i < p.size(); ++i) { mp = std::max(mp, (double) p[i]); mq = std::max(mq, (double) q[i]); }
    double zp = 0, zq = 0;
    for (size_t i = 0; i < p.size(); ++i) { zp += std::exp(p[i] - mp); zq += std::exp(q[i] - mq); }
    const double lp = mp + std::log(zp), lq = mq + std::log(zq);
    double k = 0;
    for (size_t i = 0; i < p.size(); ++i) { const double a = p[i] - lp; k += std::exp(a) * (a - (q[i] - lq)); }
    return k;
}

// Exercise each row count up to --slots, including the exact pinned buffer limit at 8 x 64.
// The device produces the rows, then we replace them with known ties and out-of-range padding.
static bool check_topk(Inkling & m) {
    const int S = m.n_slots(), V = m.n_vocab(), stride = m.n_vocab_padded();
    const int cap = std::min(64, V);
    std::vector<float> rows((size_t) S * stride);
    std::vector<std::vector<int>> expected(S);
    std::vector<int> sl(S), token(S), order(V);
    for (int b = 0; b < S; ++b) {
        sl[b] = S - 1 - b;
        token[b] = b % V;
        float * row = rows.data() + (size_t) b * stride;
        for (int i = 0; i < V; ++i) {
            order[i] = i;
            row[i] = b == 0 ? 1.0f : (float) ((i * (2 * b + 1) + b) % 4095);
        }
        if (b) row[V - b] = 10000.0f + b;
        std::fill(row + V, row + stride, 1e9f);
        std::partial_sort(order.begin(), order.begin() + cap, order.end(), [row](int i, int j) {
            return row[i] == row[j] ? i < j : row[i] > row[j];
        });
        expected[b].assign(order.begin(), order.begin() + cap);
    }
    std::vector<int32_t> ids(S * cap + 1);
    std::vector<float> vals(S * cap + 1);
    for (int B = 1; B <= S; ++B) {
        for (int b = 0; b < B; ++b) { m.use_slot(sl[b]); m.reset(); }
        const float * dst = m.decode_batch(sl.data(), token.data(), B);
        G9_CK(hipMemcpyAsync(const_cast<float *>(dst), rows.data(), (size_t) B * stride * sizeof(float), hipMemcpyHostToDevice, m.stream()));
        for (int K = 1; K <= cap; ++K) {
            ids[B * K] = -1;
            vals[B * K] = -1.0f;
            m.topk_rows(B, K, ids.data(), vals.data());
            if (ids[B * K] != -1 || vals[B * K] != -1.0f) {
                fprintf(stderr, "topk overrun B=%d K=%d\n", B, K);
                return false;
            }
            for (int b = 0; b < B; ++b) for (int j = 0; j < K; ++j) {
                const int id = expected[b][j], i = b * K + j;
                if (ids[i] != id || vals[i] != rows[(size_t) b * stride + id]) {
                    fprintf(stderr, "topk B=%d K=%d row=%d rank=%d got %d expected %d\n", B, K, b, j, ids[i], id);
                    return false;
                }
            }
        }
    }
    printf("topk: PASS all %d row counts x %d K values (ties, padding, bounds)\n", S, cap);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-inkbatch-test MODEL.gguf [--slots S] [-n N] [--ctx C] [--speed-only | --check-only] [--write-logits FILE | --check-logits FILE]\n"); return 1; }
    int S = 4, N = 64, ctx = 4096;
    bool speed_only = false, check_only = false;
    const char * reference = nullptr;
    bool write_ref = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--slots") S = atoi(argv[++i]);
        else if (a == "-n") N = atoi(argv[++i]);
        else if (a == "--ctx") ctx = atoi(argv[++i]);
        else if (a == "--speed-only") speed_only = true;
        else if (a == "--check-only") check_only = true;
        else if (a == "--write-logits" || a == "--check-logits") {
            if (reference || i+1 >= argc) { fprintf(stderr, "expected one reference path\n"); return 1; }
            reference = argv[++i];
            write_ref = a == "--write-logits";
        } else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 1; }
    }
    if (check_only && (speed_only || N < 1 || S < 1 || S > 8)) {
        fprintf(stderr, "--check-only requires 1..8 slots, positive steps and no --speed-only\n");
        return 1;
    }
    if (reference && (speed_only || N < 1)) { fprintf(stderr, "logit comparison needs decode steps\n"); return 1; }
    const char * Q[8] = {"Write a haiku about the sea.", "Explain how a hash map works, briefly.", "List three prime numbers above 100.",
                         "What is the capital of Australia, and why not Sydney?", "Translate 'good morning' into French and German.",
                         "Give a one-line Python function that reverses a string.", "Describe the colour blue to someone who cannot see.",
                         "Why is the sky dark at night?"};
    Text tx(argv[1]);
    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config(f);
    if (mc.arch != Arch::INKLING) { fprintf(stderr, "not an Inkling model\n"); return 1; }
    InkOptions io; io.n_ctx = ctx; io.n_slots = S;
    if (check_only) vram_limit_from_env();
    Inkling m(f, mc.ink, io);
    if (check_only) print_vram_use("g9-inkbatch-test");
    S = m.n_slots();
    const int V = m.n_vocab();
    std::vector<std::vector<int32_t>> P(S);
    for (int s = 0; s < S; ++s) P[s] = tx.chat_tokens({{"user", Q[s % 8]}}, true, false, nullptr);
    auto prefill = [&](int s) {
        m.use_slot(s); m.reset();
        const auto & T = P[s];
        for (size_t a = 0; a < T.size();) { const int k = std::min((int) (T.size() - a), m.n_ubatch()); m.forward(&T[a], k, false); a += k; }
    };
    // Compare the same paths across builds. A change common to solo and batch can
    // otherwise pass both the within-build comparison and greedy text checks.
    FILE * ref = reference ? fopen(reference, write_ref ? "wbx" : "rb") : nullptr;
    if (reference && !ref) { perror(reference); return 1; }
    const int32_t dims[] = {1, S, N, V, ctx};
    int32_t saved[5];
    if (ref && (write_ref ? fwrite(dims, sizeof dims, 1, ref) != 1 :
                fread(saved, sizeof saved, 1, ref) != 1 || memcmp(saved, dims, sizeof dims))) {
        fprintf(stderr, "bad logit file or incompatible shape\n"); fclose(ref); return 1;
    }
    std::vector<float> expected(ref && !write_ref ? V : 0);
    auto compare = [&](const std::vector<float> & row, const char * path, int slot, int step) {
        if (!ref) return true;
        for (float x : row) if (!std::isfinite(x)) { fprintf(stderr, "nonfinite logit\n"); return false; }
        if (write_ref) return fwrite(row.data(), sizeof(float), V, ref) == (size_t) V;
        if (fread(expected.data(), sizeof(float), V, ref) != (size_t) V) { fprintf(stderr, "short logit file\n"); return false; }
        for (int i = 0; i < V; ++i) if (memcmp(&expected[i], &row[i], sizeof(float))) {
            fprintf(stderr, "%s slot %d step %d logit %d: expected %a, got %a\n", path, slot, step, i, expected[i], row[i]);
            return false;
        }
        return true;
    };
    int fails = 0;
    if (!speed_only) {
        // solo
        std::vector<std::vector<int32_t>> tok(S);
        std::vector<std::vector<std::vector<float>>> lg(S);
        std::vector<float> row(V);
        for (int s = 0; s < S; ++s) {
            prefill(s);
            m.logits_to_host(row.data());
            for (int i = 0; i < N; ++i) {
                const int y = amax(row);
                tok[s].push_back(y);
                m.decode(y);
                m.logits_to_host(row.data());
                if (!compare(row, "solo", s, i)) { fclose(ref); return 1; }
                lg[s].push_back(row);
            }
        }
        // teacher-forced batch: step i feeds tok[s][i] to every slot (the solo run's logits lg[s][i] follow it)
        for (int s = 0; s < S; ++s) prefill(s);
        std::vector<int> sl(S), tk(S);
        for (int s = 0; s < S; ++s) sl[s] = s;
        double ksum = 0, kmax = 0, dmax = 0;
        int agree = 0, tot = 0;
        for (int i = 0; i < N; ++i) {
            for (int s = 0; s < S; ++s) tk[s] = tok[s][i];
            m.decode_batch(sl.data(), tk.data(), S);
            for (int s = 0; s < S; ++s) {
                m.logits_to_host(row.data(), s);
                if (!compare(row, "batch", s, i)) { fclose(ref); return 1; }
                const double k = kl(lg[s][i], row);
                ksum += k; kmax = std::max(kmax, k);
                for (int v = 0; v < V; ++v) dmax = std::max(dmax, (double) std::fabs(row[v] - lg[s][i][v]));
                agree += amax(row) == amax(lg[s][i]); ++tot;
            }
        }
        printf("teacher-forced batch of %d vs solo, %d steps: mean KL %.3g, max KL %.3g, top-1 same %d / %d, max |logit diff| %.4g\n", S, N,
               ksum / tot, kmax, agree, tot, dmax);
        for (int s = 0; s < S; ++s) if (m.n_past_of(s) != (int) P[s].size() + N) { printf("FAIL slot %d n_past %d\n", s, m.n_past_of(s)); ++fails; }
        if (ref) {
            const bool extra = !write_ref && (fgetc(ref) != EOF || ferror(ref));
            if (fclose(ref) || extra) { fprintf(stderr, "logit file length or I/O error\n"); return 1; }
            printf("logits: %s %lld float values\n", write_ref ? "wrote" : "matched", 2LL * S * N * V);
        }
        // free greedy batch
        for (int s = 0; s < S; ++s) prefill(s);
        std::vector<int32_t> ids(S); std::vector<float> vals(S);
        std::vector<std::vector<int32_t>> bt(S);
        for (int s = 0; s < S; ++s) tk[s] = tok[s][0];
        for (int i = 0; i < N; ++i) {
            for (int s = 0; s < S; ++s) bt[s].push_back(tk[s]);
            if (i + 1 == N) break;
            m.decode_batch(sl.data(), tk.data(), S);
            m.topk_rows(S, 1, ids.data(), vals.data());
            for (int s = 0; s < S; ++s) tk[s] = ids[s];
        }
        for (int s = 0; s < S; ++s) {
            int d = -1;
            for (int i = 0; i < N; ++i) if (bt[s][i] != tok[s][i]) { d = i; break; }
            std::string a, b;
            for (int i = 0; i < N; ++i) { a += tx.piece(tok[s][i]); b += tx.piece(bt[s][i]); }
            if (d < 0) printf("slot %d: free greedy batch text IDENTICAL to solo (%d tokens, %zu bytes)\n", s, N, a.size());
            else printf("slot %d: free greedy batch leaves solo at token %d of %d\n", s, d, N);
        }
        // B = 1 through decode_batch is the single decode: bit-identical
        prefill(0);
        m.logits_to_host(row.data());
        { int s0 = 0, y = tok[0][0]; m.decode_batch(&s0, &y, 1); std::vector<float> r1(V); m.logits_to_host(r1.data());
          const bool same = memcmp(r1.data(), lg[0][0].data(), (size_t) V * 4) == 0;
          printf("decode_batch B=1 vs decode: %s\n", same ? "bit-identical" : "DIFFERS");
          if (!same) ++fails; }
    }
    if (!speed_only && !check_topk(m)) ++fails;
    if (check_only) {
        printf("%s\n", fails ? "FAIL" : "done");
        return fails ? 1 : 0;
    }
    // speed: greedy, device top-1, B columns
    const int NS = std::max(N, 128);
    for (int B : {1, 2, 4, 8}) {
        if (B > S) break;
        for (int s = 0; s < B; ++s) prefill(s);
        std::vector<int> sl(B), tk(B);
        std::vector<int32_t> ids(B); std::vector<float> vals(B);
        for (int s = 0; s < B; ++s) { sl[s] = s; tk[s] = 1000 + 37 * s; }
        for (int w = 0; w < 4; ++w) { m.decode_batch(sl.data(), tk.data(), B); m.topk_rows(B, 1, ids.data(), vals.data()); }   // warm (graph capture)
        G9_CK(hipDeviceSynchronize());
        const auto t0 = clk::now();
        for (int i = 0; i < NS; ++i) {
            m.decode_batch(sl.data(), tk.data(), B);
            if (B == 1) m.topk_to_host(1, ids.data(), vals.data()); else m.topk_rows(B, 1, ids.data(), vals.data());
            for (int s = 0; s < B; ++s) tk[s] = ids[s];
        }
        const double dt = std::chrono::duration<double>(clk::now() - t0).count();
        printf("speed B=%d: %d steps %.3f s, %.1f tok/s aggregate, %.1f tok/s a slot\n", B, NS, dt, B * NS / dt, NS / dt);
    }
    printf("%s\n", fails ? "FAIL" : "done");
    return fails ? 1 : 0;
}
