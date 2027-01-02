// g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--show-prompt]
// Generate text with our engine (plain decode graph). --chat wraps PROMPT as a user turn with the model's template.
// Prints prefill and decode speed (prefill is token-at-a-time until the prefill GEMM lands).
#include "gguf_file.h"
#include "adapter.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "../src/models/nemotron-cascade3/cascade.h"
#include "gemma4.h"
#include "flint.h"
#include "flint_spec.h"
#include "glimmer.h"
#include "glimmer_chat.h"
#include "g9-accept.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include <sys/stat.h>
#include "text.h"
#include "fit.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "pipe_groups.h"
#include "suffix_ctl.h"
#include "dfl_ctl.h"
#include "vision.h"
#include "chat.h"
#include "nemochonk.h"
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdlib>

using namespace g9;
using clk = std::chrono::steady_clock;

// --check-pf: decode() logits of every prompt position vs the batched prefill's (Qwen: prefill(all_logits); Inkling:
// forward(all) chunks): mean / max KLD(decode || prefill) and the same-top-1 share. Different arithmetic (fp16 GEMM vs
// q8_1 matvecs), so not bit for bit: a broken prefill kernel shows as a KLD far above the calibrated level.
static int check_pf(const std::vector<std::vector<float>> & la, const std::vector<float> & all, int V) {
    double s = 0, mx = 0; int same = 0;
    const int P = (int) la.size();
    for (int j = 0; j < P; ++j) {
        const float * a = la[j].data(), * b = all.data() + (size_t) j * V;
        double ma = -1e30, mb = -1e30; int ia = 0, ib = 0;
        for (int v = 0; v < V; ++v) { if (a[v] > ma) { ma = a[v]; ia = v; } if (b[v] > mb) { mb = b[v]; ib = v; } }
        double za = 0, zb = 0;
        for (int v = 0; v < V; ++v) { za += std::exp(a[v] - ma); zb += std::exp(b[v] - mb); }
        const double la_ = std::log(za), lb_ = std::log(zb);
        double k = 0;
        for (int v = 0; v < V; ++v) {
            const double pa = a[v] - ma - la_, pb = b[v] - mb - lb_;
            k += std::exp(pa) * (pa - pb);
        }
        if (!std::isfinite(k)) k = 1e30;
        s += k; mx = std::max(mx, k); same += ia == ib;
    }
    const double mean = P ? s / P : 1e30, top = P ? 100.0 * same / P : 0;
    // a sanity check, not a quality gate: decode (mv, f32 activations) and batched prefill (MMQ, q8_1 activations) differ by
    // quantisation noise (Qwen4 UD-Q4_K_XL unsliced: mean 0.031, same top 89.8 %; a 20-layer Qwen3.8 slice: 0.10, 67.7 %).
    // A wrong layout or a broken kernel gives garbage, far past these bounds. Quality is the KLD gate in tests/.
    const bool ok = P > 0 && mean <= 0.25 && top >= 50.0;
    printf("check-pf: %d positions, mean KLD %.6f, max %.6f, same top %.1f %% -> %s\n", P, mean, mx, top, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static bool g_kv_sum = false;     // --kv-sum: Glimmer, the prompt read as a server reads it, then a hash of the caches and the logits
static int g_kv_split = 0;        // --kv-split K: --kv-sum with the first K tokens read by plain prefill() calls of a chunk each (a cached prefix)
static int g_check_multi = 0;   // --check-multi S: Glimmer's forward_multi over S sequences vs decode() of each alone
static bool g_check_copy = false;   // --check-copy: Glimmer's copy_seq, a prefix from another sequence, vs that sequence

// A token's piece is raw bytes: a piece can end inside a multi-byte character, and a model can emit bytes that are no
// character at all. The completion is therefore joined first and validated as a whole, and any invalid or unfinished
// sequence becomes U+FFFD - the handling the server applies to generated text (g9-server.cpp: utf8_ok holds back an
// unfinished tail while more tokens can still arrive; here nothing more can arrive, so an unfinished tail is invalid).
static std::string utf8_replaced(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        size_t need = 0;
        if (c < 0x80) need = 1;
        else if ((c >> 5) == 6) need = 2;
        else if ((c >> 4) == 14) need = 3;
        else if ((c >> 3) == 30) need = 4;
        bool ok = need != 0 && i + need <= s.size();
        for (size_t j = 1; ok && j < need; ++j) ok = ((unsigned char) s[i + j] & 0xC0) == 0x80;
        if (ok && need == 3) ok = !((c == 0xE0 && (unsigned char) s[i + 1] < 0xA0) ||   // overlong
                                    (c == 0xED && (unsigned char) s[i + 1] >= 0xA0));   // a surrogate half
        if (ok && need == 4) ok = !((c == 0xF0 && (unsigned char) s[i + 1] < 0x90) ||   // overlong
                                    (c == 0xF4 && (unsigned char) s[i + 1] >= 0x90));   // past U+10FFFF
        if (ok) { out.append(s, i, need); i += need; }
        else { out += "\xEF\xBF\xBD"; ++i; }   // U+FFFD for each byte of a sequence that is not one
    }
    return out;
}


// the tokens after the latest earlier occurrence of the last k (4 .. 2) tokens of h, at most nmax (prompt lookup)
static int glimmer_lookup(const std::vector<int32_t> & h, int32_t * out, int nmax) {
    const int n = (int) h.size();
    for (int k = std::min(4, n - 1); k >= 2; --k)
        for (int i = n - k - 1; i >= 0; --i) {
            int q = 0;
            while (q < k && h[i + q] == h[n - k + q]) ++q;
            if (q < k) continue;
            int c = 0;
            while (c < nmax && i + k + c < n) { out[c] = h[i + k + c]; ++c; }
            if (c > 0) return c;
        }
    return 0;
}

// Muse Glimmer: plain decode (sampler), --lookup and / or --dflash-file F (greedy: prompt-lookup drafts, else DFlash-2's,
// verified by forward_n; the text is plain greedy decoding's), --check-n (forward_n columns vs decode, bit for bit),
// --check-pf (decode vs batched prefill, KLD), --check-multi S (forward_multi's columns vs decode of each of S sequences
// alone, bit for bit), --check-copy (a prefix copied from another sequence: its rows and the logits behind it, bit for bit),
// --kv-sum (the prompt read as a server reads it, then hashes of both ranks' K / V and of the logits: two ways of reading
// that give the same state print the same line), --pp N (prefill bench).
static int run_glimmer(GGUFFile & f, const GlimmerConfig & gc, Text & tx, const std::vector<int32_t> & toks, const std::string & prompt,
                       const char * path, bool chat, bool pfile, int n_gen, int n_ctx, SamplerParams sp, bool check_n, bool check_pf_, int pp,
                       bool lookup, const std::string & dflash, int dfl_n_max, GlimmerKvMode kv, bool unsupported) {
    if (unsupported) { fprintf(stderr, "g9-gen: Muse Glimmer runs plain decode, --lookup, --dflash-file, --check-n, --check-pf and --pp (no --batch, --depth, --image)\n"); return 1; }
    auto is_end = [](int32_t t) { return t == glimmer::tok::kEot || t == glimmer::tok::kEos; };
    try {
        GlimmerOptions go;
        go.kv = kv;
        go.n_ctx = std::max(n_ctx, (int) toks.size() + n_gen + Glimmer::NMAX);
        if (pp > 0) go.n_ctx = std::max(go.n_ctx, pp + 64);
        if (!dflash.empty()) {   // the drafter beside the model on the home card
            struct stat sd;
            if (stat(dflash.c_str(), &sd) != 0) { fprintf(stderr, "g9-gen: cannot read %s\n", dflash.c_str()); return 1; }
            fit_extra = (size_t) sd.st_size + DFlash2Drafter::scratch_bytes(gc.n_vocab) + DFlash2Ctx::bytes() + ((size_t) 64 << 20);
        }
        if (g_check_multi > 0) { go.n_slots = std::max(1, std::min(8, g_check_multi)); go.n_batch = Glimmer::BMAX; }
        if (g_check_copy) go.n_slots = 2;
        go.n_ctx = fit_glimmer_ctx(f, gc, go.prefill_chunk, dflash.empty() ? 0 : dfl2::NTAP, go.n_ctx, true, path, go.n_slots, (int) go.kv);
        Glimmer m(f, gc, go);
        G9_CK(hipSetDevice(m.home_device()));
        std::unique_ptr<DFlash2Drafter> dft;
        DFlash2Ctx dctx;
        bool defer_tap = false;
        if (!dflash.empty()) {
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
            DFlash2Drafter::Opts op;
            op.n_max = std::max(1, std::min(dfl2::P, dfl_n_max));
            dft = std::make_unique<DFlash2Drafter>(dflash, m.n_vocab(), tg, m.stream(), op);
            if (!getenv("G9_DFL_GEMM") || atoi(getenv("G9_DFL_GEMM")) != 0) dft->set_gemm(m.gemm_ptr());
            if (dft->tsplit()) m.set_tap_both(true);
            m.set_tap_layers(std::vector<int>(dft->taps(), dft->taps() + dfl2::NTAP));
            if (dft->tsplit())
                m.set_on_tap_rank([&](int rank, const float * rows, int n, int pos0) { if (!defer_tap) dft->ingest_rank(rank, dctx, rows, n, pos0); });
            else
                m.on_tap = [&](const float * rows, int n, int pos0) { if (!defer_tap) dft->ingest(dctx, rows, n, pos0); };
            fprintf(stderr, "g9-gen: DFlash-2 drafter %s, up to %d drafts a cycle\n", dflash.c_str(), op.n_max);
        }
        print_vram_use("g9-gen");
        const int V = m.n_vocab();
        if (pp > 0) {   // prefill bench: random tokens, a warm-up then 2 timed runs
            std::vector<int32_t> r(pp);
            uint32_t s = 12345;
            for (auto & t : r) { s = s * 1664525u + 1013904223u; t = (int32_t) (s % 100000u) + 1000; }
            for (int it = 0; it < 3; ++it) {
                m.reset();
                auto t0 = clk::now();
                m.prefill(r.data(), pp);
                G9_CK(hipStreamSynchronize(m.stream()));
                const double dt = std::chrono::duration<double>(clk::now() - t0).count();
                if (it) fprintf(stderr, "pp %d: %.2f s (%.1f tok/s)\n", pp, dt, pp / dt);
            }
            return 0;
        }
        if (g_kv_sum) {   // two ways of reading (G9_GL_PF_PIPE, G9_PCHUNK ..) gave the same state: the same hashes
            const int P = (int) toks.size(), ch = m.pchunk();
            if (P < 2) { fprintf(stderr, "g9-gen: --kv-sum needs a prompt of 2+ tokens\n"); return 1; }
            const auto t0 = clk::now();
            const int K = std::max(0, std::min(g_kv_split, P - 1));
            for (int a = 0; a < K; a += ch) m.prefill(toks.data() + a, std::min(ch, K - a));
            for (int a = K; a < P - 1; a += ch) {
                const int cnt = std::min(ch, P - 1 - a);
                m.prefill_more(toks.data() + a, cnt, P - 1 - a - cnt);
            }
            m.prefill(&toks[(size_t) P - 1], 1);
            std::vector<float> row(V);
            m.logits_to_host(row.data());
            const double sec = std::chrono::duration<double>(clk::now() - t0).count();
            auto fnv = [](uint64_t h, const void * p, size_t n) {
                const unsigned char * b = (const unsigned char *) p;
                for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
                return h;
            };
            uint64_t hk[2] = {1469598103934665603ull, 1469598103934665603ull};
            size_t nb = 0;
            std::vector<char> buf;
            for (int rk = 0; rk < 2; ++rk) {
                std::vector<StateRegion> rg = m.seq_regions(rk, m.n_past());
                for (auto & x : m.state_regions(rk)) rg.push_back(x);
                for (auto & x : rg) {
                    buf.resize(x.bytes);
                    hipStream_t st = x.s ? x.s : rk == 1 && m.peer_stream() ? m.peer_stream() : m.stream();
                    G9_CK(hipMemcpyAsync(buf.data(), x.dev, x.bytes, hipMemcpyDeviceToHost, st));
                    G9_CK(hipStreamSynchronize(st));
                    hk[rk] = fnv(hk[rk], buf.data(), x.bytes);
                    nb += x.bytes;
                }
            }
            const uint64_t hl = fnv(1469598103934665603ull, row.data(), (size_t) V * 4);
            printf("kv-sum: %d tokens in %.2f s (%.1f tok/s); K and V %016llx %016llx (%.1f MB), logits %016llx, next token %d%s\n", P, sec, P / sec,
                   (unsigned long long) hk[0], (unsigned long long) hk[1], nb / 1e6, (unsigned long long) hl,
                   (int) (std::max_element(row.begin(), row.end()) - row.begin()), m.pf_pipe() ? " [pipeline]" : "");
            return 0;
        }
        if (g_check_multi > 0) {
            // Each sequence holds another prefix of the prompt and goes on greedily by decode() for K tokens: the reference rows.
            // Back at its prefix, the same tokens run as columns of forward_multi beside the other sequences' columns, in several
            // layouts (even, uneven and reversed, wide, one sequence alone, after a partial commit).
            const int S = m.n_slots(), K = std::max(2, std::min(16, n_gen));
            if ((int) toks.size() < 4 * S + 2) { fprintf(stderr, "g9-gen: --check-multi needs a prompt of %d+ tokens\n", 4 * S + 2); return 1; }
            if (!m.multi_exact()) fprintf(stderr, "check-multi: note: layout or W4/verify settings may change matvecs across widths: differences are expected\n");
            std::vector<int> base(S);
            std::vector<std::vector<int32_t>> seq(S);
            std::vector<std::vector<std::vector<float>>> dl(S);
            std::vector<float> row(V);
            for (int sl = 0; sl < S; ++sl) {
                const int len = (int) toks.size() - 1 - 3 * sl;
                m.select(sl);
                m.prefill(toks.data(), len);
                base[sl] = m.n_past();
                seq[sl].push_back(toks[len]);
                for (int i = 0; i < K; ++i) {
                    m.decode(seq[sl].back());
                    m.logits_to_host(row.data());
                    dl[sl].push_back(row);
                    seq[sl].push_back((int32_t) (std::max_element(row.begin(), row.end()) - row.begin()));
                }
                m.set_n_past(base[sl]);
            }
            m.select(0);
            int bad = 0, cols = 0, passes = 0;
            double md = 0;
            // one pass: segment i = n[i] tokens of sequence order[i] from its offset off[]; compares; commits keep[i]
            auto run = [&](const std::vector<int> & order, const std::vector<int> & n, std::vector<int> & off, const std::vector<int> & keep) {
                std::vector<Glimmer::MultiSeg> sg;
                std::vector<int32_t> in;
                for (size_t i = 0; i < order.size(); ++i) {
                    sg.push_back({order[i], n[i]});
                    for (int j = 0; j < n[i]; ++j) in.push_back(seq[order[i]][off[order[i]] + j]);
                }
                m.forward_multi(sg.data(), (int) sg.size(), in.data());
                int c = 0;
                for (size_t i = 0; i < order.size(); ++i)
                    for (int j = 0; j < n[i]; ++j, ++c) {
                        m.row_to_host(m.logits_n(c), row.data());
                        const std::vector<float> & ref = dl[order[i]][off[order[i]] + j];
                        if (memcmp(row.data(), ref.data(), (size_t) V * 4)) {
                            ++bad;
                            double d = 0;
                            for (int v = 0; v < V; ++v) d = std::max(d, (double) fabsf(row[v] - ref[v]));
                            md = std::max(md, d);
                            fprintf(stderr, "pass %d column %d (sequence %d, token %d): DIFFERS (max |diff| %.3g)\n", passes, c, order[i], off[order[i]] + j, d);
                        }
                        ++cols;
                    }
                std::vector<int32_t> am(c);
                m.argmax_rows(c, am.data());
                c = 0;
                for (size_t i = 0; i < order.size(); ++i)
                    for (int j = 0; j < n[i]; ++j, ++c)
                        if (am[c] != seq[order[i]][off[order[i]] + j + 1]) { ++bad; fprintf(stderr, "pass %d column %d: argmax_rows differs\n", passes, c); }
                m.commit_multi(keep.data());
                for (size_t i = 0; i < order.size(); ++i) off[order[i]] += keep[i];
                ++passes;
            };
            std::vector<int> zero(S, 0), off(S, 0), ord(S), rev(S), nk(S), nu(S), nw(S);
            for (int sl = 0; sl < S; ++sl) {
                ord[sl] = sl; rev[sl] = S - 1 - sl;
                nk[sl] = std::min(K, GLW4_NT / S > 0 ? GLW4_NT / S : 1); nu[sl] = 1 + (rev[sl] * 5 + 2) % K; nw[sl] = std::min(K, m.multi_max() / S);
            }
            run(ord, nk, off, zero);                 // up to 16 columns in all: one k_gl_w4 launch
            run(rev, nu, off, zero);                 // uneven, the sequences in another order
            run(ord, nw, off, zero);                 // as wide as it goes
            run({ord[S - 1]}, {K}, off, {0});        // one sequence alone
            // a partial commit, then the rest from there (the rows of the kept columns are read as keys)
            std::vector<int> part(S), rest(S);
            for (int sl = 0; sl < S; ++sl) { part[sl] = std::min(nw[sl], 1 + sl % (K - 1)); rest[S - 1 - sl] = std::min(K - part[sl], m.multi_max() / S); }
            run(ord, nw, off, part);
            run(rev, rest, off, zero);
            for (int sl = 0; sl < S; ++sl)           // every sequence's count is what was kept
                if (m.n_past_of(sl) != base[sl] + off[sl]) { ++bad; fprintf(stderr, "sequence %d: n_past %d, expected %d\n", sl, m.n_past_of(sl), base[sl] + off[sl]); }
            fprintf(stderr, "check-multi: %d sequences, %d passes, %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n",
                    S, passes, bad, cols, md, bad ? "FAIL" : "PASS");
            return bad ? 2 : 0;
        }
        if (g_check_copy) {
            // Sequence 0 reads the prompt up to a cut and goes on by decode() over its last K tokens: the reference rows.
            // Sequence 1 then takes the prefix from it (copy_seq; sequence 0 is K tokens further by then, so its rings are taken
            // as they are and wound back) and decodes the same K tokens. The global layers' rows [0, cut) must be sequence 0's
            // bytes on every card, and every logit row behind them too.
            const int N = (int) toks.size(), K = std::max(2, std::min({16, n_gen, N / 2}));
            if (N < 8) { fprintf(stderr, "g9-gen: --check-copy needs a prompt of 8+ tokens\n"); return 1; }
            const int cut = N - K;
            std::vector<float> row(V);
            std::vector<std::vector<float>> ref;
            m.select(0);
            m.prefill(toks.data(), cut);
            for (int i = cut; i < N; ++i) { m.decode(toks[i]); m.logits_to_host(row.data()); ref.push_back(row); }
            if (cut < m.min_rewind()) { fprintf(stderr, "check-copy: the sliding-window rings cannot go back %d tokens here: use a smaller -n\n", K); return 1; }
            auto rows_of = [&](int sl) {   // rows [0, cut) of the global layers, card by card
                std::vector<uint8_t> h;
                m.select(sl);
                for (int k = 0; k < 2; ++k) {
                    const hipStream_t st = k ? m.peer_stream() : m.stream();
                    size_t at = h.size(), all = 0;
                    const auto rg = m.seq_regions(k, cut);
                    for (auto & r : rg) all += r.bytes;
                    h.resize(at + all);
                    for (auto & r : rg) { G9_CK(hipMemcpyAsync(h.data() + at, r.dev, r.bytes, hipMemcpyDeviceToHost, st)); at += r.bytes; }
                    if (all) G9_CK(hipStreamSynchronize(st));
                }
                return h;
            };
            m.select(1);
            const auto t0 = clk::now();
            m.copy_seq(0, cut);
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            int bad = 0;
            double md = 0;
            if (m.n_past() != cut || m.n_past_of(0) != N) { ++bad; fprintf(stderr, "check-copy: n_past %d and %d, expected %d and %d\n", m.n_past(), m.n_past_of(0), cut, N); }
            const std::vector<uint8_t> r0 = rows_of(0), r1 = rows_of(1);   // select(1) last: sequence 1 goes on
            size_t rows_bad = 0;
            for (size_t i = 0; i < r0.size(); ++i) rows_bad += r0[i] != r1[i];
            if (r0.empty() || r0.size() != r1.size() || rows_bad) { ++bad; fprintf(stderr, "check-copy: %zu of %zu bytes of the copied rows DIFFER\n", rows_bad, r0.size()); }
            for (int i = cut; i < N; ++i) {
                m.decode(toks[i]);
                m.logits_to_host(row.data());
                const std::vector<float> & rf = ref[(size_t) (i - cut)];
                if (memcmp(row.data(), rf.data(), (size_t) V * 4)) {
                    ++bad;
                    double d = 0;
                    for (int v = 0; v < V; ++v) d = std::max(d, (double) fabsf(row[v] - rf[v]));
                    md = std::max(md, d);
                    fprintf(stderr, "check-copy: token %d: logits DIFFER (max |diff| %.3g)\n", i, d);
                }
            }
            fprintf(stderr, "check-copy: %d tokens copied in %.1f ms (%.0f MB of rows), then %d decoded: %zu row bytes and %d logit rows compared, max |diff| %.3g -> %s\n",
                    cut, ms, r0.size() / 1048576.0, K, r0.size(), K, md, bad ? "FAIL" : "PASS");
            return bad ? 2 : 0;
        }
        if (check_pf_) {
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all(toks.size() * (size_t) V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            m.prefill(toks.data(), (int) toks.size(), all.data());
            return check_pf(la, all, V);
        }
        if (check_n) {   // after the prompt: n greedy tokens by decode(), then the same tokens as one forward_n, logits compared
            const int n = std::min(Glimmer::NMAX, std::max(2, n_gen));
            if (toks.size() < 2) { fprintf(stderr, "g9-gen: --check-n needs a prompt of 2+ tokens\n"); return 1; }
            m.prefill(toks.data(), (int) toks.size() - 1);
            const int base = m.n_past();
            std::vector<int32_t> seq{toks.back()};
            std::vector<std::vector<float>> dl;
            std::vector<float> row(V);
            for (int i = 0; i < n; ++i) {
                m.decode(seq.back());
                m.logits_to_host(row.data());
                dl.push_back(row);
                seq.push_back((int32_t) (std::max_element(row.begin(), row.end()) - row.begin()));
            }
            m.set_n_past(base);
            m.forward_n(seq.data(), n);
            int bad = 0;
            for (int i = 0; i < n; ++i) {
                m.row_to_host(m.logits_n(i), row.data());
                const bool same = !memcmp(row.data(), dl[i].data(), (size_t) V * 4);
                double md = 0;
                for (int v = 0; v < V; ++v) md = std::max(md, (double) fabsf(row[v] - dl[i][v]));
                if (!same) ++bad;
                fprintf(stderr, "column %2d: %s (max |diff| %.3g)\n", i, same ? "bit-identical" : "DIFFERS", md);
            }
            fprintf(stderr, "check-n: %d of %d columns differ\n", bad, n);
            return bad ? 2 : 0;
        }
        Sampler smp(sp, V);
        const int tkK = smp.topk_needed();
        std::vector<float> lg(tkK > 0 ? 0 : V);
        std::vector<int32_t> ki(tkK > 0 ? tkK : 0);
        std::vector<float> kv(tkK > 0 ? tkK : 0);
        auto t0 = clk::now();
        const int ntok = (int) toks.size();
        if (dft && ntok > dfl2::CAP) {
            const int ch = m.pchunk();
            for (int a = 0; a < ntok; a += ch) {
                const int cnt = std::min(ch, ntok - a);
                m.set_tap_enabled(a + cnt > ntok - dfl2::CAP);
                m.prefill(toks.data() + a, cnt);
            }
            m.set_tap_enabled(true);
        } else {
            m.prefill(toks.data(), ntok);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        int32_t first_tok = -1;
        if (tkK == 1) m.argmax_rows(1, &first_tok);
        else if (tkK > 1) { m.topk_rows(m.logits_n(0), 1, tkK, ki.data(), kv.data()); first_tok = smp.sample_topk(ki.data(), kv.data(), tkK); }
        else { m.logits_to_host(lg.data()); first_tok = smp.sample(lg.data()); }
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        long cycles = 0, drafted = 0, accepted = 0, c_lk = 0, c_dfl = 0, a_lk = 0, a_dfl = 0;
        double dfl_ms = 0;
        if (lookup || dft) {   // greedy: pending token + drafts (lookup first, else DFlash-2) through forward_n; keep the agreed ones
            std::vector<int32_t> hist(toks.begin(), toks.end());
            int32_t pend = first_tok;
            std::vector<int32_t> in(Glimmer::NMAX), ids(Glimmer::NMAX);
            int32_t dd[dfl2::P];
            while (n < n_gen && !is_end(pend)) {
                printf("%s", tx.piece(pend).c_str()); fflush(stdout); ++n;
                hist.push_back(pend);
                const int room = std::min({Glimmer::NMAX - 1, n_gen - n, m.n_ctx() - m.n_past() - 2});
                in[0] = pend;
                int nd = room > 0 && lookup ? glimmer_lookup(hist, in.data() + 1, room) : 0, src = nd > 0 ? 1 : 0;
                if (nd == 0 && dft && room > 0 && dctx.hi == m.n_past()) {
                    const auto ta = clk::now();
                    nd = std::min(room, dft->draft(dctx, pend, m.n_past(), dd, nullptr, room));
                    dfl_ms += std::chrono::duration<double, std::milli>(clk::now() - ta).count();
                    std::copy(dd, dd + nd, in.begin() + 1);
                    src = nd > 0 ? 2 : 0;
                }
                defer_tap = (dft != nullptr);
                m.forward_n(in.data(), 1 + nd);
                m.argmax_rows(1 + nd, ids.data());
                const int a = greedy_accepted(ids.data(), in.data(), nd, is_end);   // drafts 0 .. a - 1 verified
                m.commit(1 + a);
                defer_tap = false;
                if (dft) dft->ingest(dctx, m.tap_buffer(), 1 + a, m.tap_pos0());
                ++cycles; drafted += nd; accepted += a;
                if (src == 1) { ++c_lk; a_lk += a; } else if (src == 2) { ++c_dfl; a_dfl += a; }
                bool eog = false;
                for (int j = 0; j < a; ++j) {
                    if (is_end(in[1 + j])) { eog = true; break; }
                    printf("%s", tx.piece(in[1 + j]).c_str()); fflush(stdout); ++n;
                    hist.push_back(in[1 + j]);
                }
                if (eog) break;
                pend = ids[a];
            }
        } else {
            int32_t t = first_tok;
            for (; n < n_gen; ++n) {
                smp.accept(t);
                if (is_end(t)) break;
                printf("%s", tx.piece(t).c_str());
                fflush(stdout);
                if (n + 1 >= n_gen) { ++n; break; }
                m.decode(t);
                if (tkK == 1) m.argmax_rows(1, &t);
                else if (tkK > 1) { m.topk_rows(m.logits_n(0), 1, tkK, ki.data(), kv.data()); t = smp.sample_topk(ki.data(), kv.data(), tkK); }
                else { m.logits_to_host(lg.data()); t = smp.sample(lg.data()); }
            }
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        if (lookup || dft) fprintf(stderr, "spec: %ld passes, %ld drafts, %ld accepted (%.2f tokens a pass); lookup %ld passes %ld kept, "
                                   "DFlash-2 %ld passes %ld kept (%.2f ms a draft)\n", cycles, drafted, accepted, cycles ? (double) n / cycles : 0.0,
                                   c_lk, a_lk, c_dfl, a_dfl, c_dfl ? dfl_ms / c_dfl : 0.0);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    return 0;
}

static int run(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] [--lora PATH[:SCALE]] [--lora-scaled PATH SCALE] ...\n"); return 1; }
    std::string prompt = "The capital of France is";
    bool chat = false, think = true, show = false;
    int n_gen = 128, n_ctx = 4096, mtp_d = -1;   // -1: not given (the head file's depth, else off); -2: --mtp auto
    bool check_n = false, check_pf_ = false;
    float mtp_gap = -1;
    int draft_vocab = -1;
    std::string mtp_file, image, mmproj, dflash;
    std::vector<AdapterSpec> adapter_specs;
    int depth = 0, pp = 0, batch = 0;
    bool pipe = false;
    int kv_type = 0;
    bool kv_host = false, pfile = false, lookup = false;
    int dfl_n_max = 15;
    SamplerParams sp;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-p") prompt = next();
        else if (a == "-f") {   // the prompt from a file (long contexts: argv caps an argument at 128 KB)
            std::ifstream fp(next(), std::ios::binary);
            if (!fp) { fprintf(stderr, "g9-gen: cannot read the prompt file\n"); return 1; }
            std::stringstream ss; ss << fp.rdbuf(); prompt = ss.str(); pfile = true;
        }
        else if (a == "--kv-host") kv_host = true;   // qwen4exp: K / V in host RAM, a VRAM cache of the selected blocks
        else if (a == "--chat") chat = true;
        else if (a == "--no-think") think = false;
        else if (a == "--show-prompt") show = true;
        else if (a == "-n") n_gen = std::stoi(next());
        else if (a == "--mtp") { const std::string v = next(); mtp_d = v == "auto" ? -2 : std::stoi(v); }   // MTP draft depth 1..4 (greedy)
        else if (a == "--mtp-gap") mtp_gap = std::stof(next());       // adaptive depth (as G9_MTP_GAP)
        else if (a == "--draft-vocab") draft_vocab = std::stoi(next());   // the draft lm_head scores ids 0 .. N - 1 (as G9_MTP_VOCAB)
        else if (a == "--check-n") check_n = true;
        else if (a == "--kv-sum") g_kv_sum = true;   // Glimmer: read the prompt (chunks, the last token alone), hash K / V and the logits
        else if (a == "--kv-split") { g_kv_split = std::stoi(next()); g_kv_sum = true; }
        else if (a == "--check-multi") g_check_multi = std::stoi(next());   // Glimmer: forward_multi over N sequences vs decode()
        else if (a == "--check-copy") g_check_copy = true;   // Glimmer: a prefix copied from another sequence vs that sequence
        else if (a == "--check-pf") check_pf_ = true;   // decode vs batched prefill logits (KLD), every prompt position
        else if (a == "--depth") depth = std::stoi(next());
        else if (a == "--pp") pp = std::stoi(next());   // bench: prefill of pp random tokens (warm-up + 2 timed runs), then exit
        else if (a == "--kv") {
            const std::string v = next();
            if (v == "f16") kv_type = 0;
            else if (v == "q8_0") kv_type = 1;
            else if (v == "tq4") kv_type = 2;
            else if (v == "f16-q8_0") kv_type = 3;   // Muse Glimmer: only V in q8_0
            else { fprintf(stderr, "g9-gen: unknown --kv %s (expected f16, q8_0, tq4, or f16-q8_0 for Muse Glimmer)\n", v.c_str()); return 1; }
        }            // KV cache type: f16 (default), q8_0, or tq4
        else if (a == "--mtp-file") mtp_file = next();       // MTP head from another GGUF; "none": no auto-pickup (mtp_head.h)            // forward_n / commit vs decode(), logits bit for bit
        else if (a == "--dflash") dflash = next();   // Qwen4, greedy: drafts from a DFlash2 GGUF (Muse Glimmer: as --dflash-file)
        else if (a == "--dflash-file") dflash = next();   // Muse Glimmer, greedy: DFlash-2 drafts (dflash-Muse-Glimmer-1.5-*.gguf)
        else if (a == "--dflash-n-max") dfl_n_max = std::stoi(next());   // Muse Glimmer: DFlash-2 drafts a pass at most (1 .. 15)
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--image") image = next();     // with --mmproj: the prompt is a user turn with this image before it
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--pipe") pipe = true;   // with --batch: the batched run as two groups in flight (decode_batch_begin / _end; G9_PIPE_MTP=1 and --mtp D: with drafts)   // test: B prompts in B slots, decode_batch vs each alone (greedy)
        else if (a == "--temp") sp.temp = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--min-p") sp.min_p = std::stof(next());
        else if (a == "--seed") sp.seed = (uint32_t) std::stoul(next());
        else if (a == "--lora" || a == "--lora-scaled") {
            try {
                const std::string path = next();
                if (a == "--lora") adapter_specs.push_back(adapter_stack_spec(path));
                else adapter_specs.push_back({path, adapter_stack_scale(next())});
            } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
        }
        else if (a == "--lookup") lookup = true;   // Glimmer, greedy: prompt-lookup drafts verified by forward_n (up to 24 columns)
        else if (a == "--chat-template-file") {
            const std::string p = next();
            setenv("G9_CHAT_TEMPLATE_FILE", p.c_str(), 1);
            unsetenv("G9_CHAT_TEMPLATE");
        }
        else if (a == "--chat-template") {
            const std::string v = next();
            setenv("G9_CHAT_TEMPLATE", v.c_str(), 1);
            unsetenv("G9_CHAT_TEMPLATE_FILE");
        }
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    try {
        if (adapter_specs.empty()) adapter_specs = adapter_stack_from_env();
        check_adapter_stack_mode(adapter_specs, !dflash.empty());
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    Text tx(argv[1]);
    std::vector<int32_t> toks;
    std::string rendered;
    if (chat) toks = tx.chat_tokens({{"user", prompt}}, true, think, &rendered);
    else { toks = tx.tokenize(prompt, true, true); rendered = prompt; }
    if (getenv("G9_PROMPT_MAX")) {   // bench: the first N prompt tokens (long-context runs from a text file)
        const size_t mx = (size_t) std::max(1, atoi(getenv("G9_PROMPT_MAX")));
        if (toks.size() > mx) toks.resize(mx);
    }
    if (show) fprintf(stderr, "--- prompt (%zu tokens) ---\n%s\n---\n", toks.size(), rendered.c_str());
    if (getenv("G9_DUMP_IDS")) {   // the prompt token ids, comma separated (feeds other engines the same prompt)
        for (size_t i = 0; i < toks.size(); ++i) fprintf(stderr, "%s%d", i ? "," : "ids: ", (int) toks[i]);
        fprintf(stderr, "\n");
    }

    GGUFFile f;
    f.open(argv[1]);
    try {
        if (adapter_specs.empty()) adapter_from_env(f);
        else apply_adapter_stack(f, adapter_specs);
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    ModelConfig mc = load_config_or_exit(f, "g9-gen");
    if (mc.arch != Arch::QWEN35 && mc.arch != Arch::INKLING && mc.arch != Arch::FLINT && mc.arch != Arch::GLIMMER &&
        mc.arch != Arch::NEMOCHONK && mc.arch != Arch::GEMMA4 && !Cascade::matches(mc)) {
        fprintf(stderr, "g9-gen: %s cannot be run by this tool (architecture not supported)\n", f.arch().c_str());
        return 1;
    }
    if ((mc.arch == Arch::NEMOCHONK || Cascade::matches(mc)) && !adapter_specs.empty()) { fprintf(stderr, "g9-gen: --lora: Qwen models only\n"); return 1; }
    if (Cascade::matches(mc)) {
        try {
            if (mtp_d > 0 || check_n || check_pf_ || batch || depth || pp || !image.empty() || kv_type || kv_host ||
                n_gen < 1 || n_ctx <= 0 || toks.size() + n_gen > size_t(n_ctx))
                throw std::runtime_error("Cascade needs one text sequence within context, F16 KV, no speculation");
            Cascade m(f, n_ctx);
            print_vram_use("g9-gen");
            Sampler smp(sp, m.n_vocab());
            std::vector<float> lg(m.n_vocab());
            auto start = clk::now();
            m.prefill(toks);
            for (auto id : toks) smp.accept(id);
            smp.begin_reply();
            m.logits_to_host(lg.data());
            auto first = clk::now();
            int n = 0;
            if (!chat && !pfile) printf("%s", prompt.c_str());
            for (; n < n_gen; ++n) {
                auto id = smp.sample(lg.data());
                if (!n) first = clk::now();
                smp.accept(id);
                if (tx.is_eog(id)) break;
                printf("%s", tx.piece(id).c_str());
                fflush(stdout);
                m.decode(id);
                m.logits_to_host(lg.data());
            }
            double seconds = std::chrono::duration<double>(clk::now() - first).count();
            fprintf(stderr, "\nCascade prompt %zu TTFT %.3f ms decode %d %.3f tok/s\n", toks.size(),
                    std::chrono::duration<double, std::milli>(first - start).count(), n, n / seconds);
            return 0;
        } catch (const std::exception &e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    }
    try { vram_limit_from_env(); }   // here, so that every family below sees the smaller card
    catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    if (mc.arch == Arch::GEMMA4) {
        try {
            if (!adapter_specs.empty() || check_n || check_pf_ || batch || depth || pp || !image.empty() || kv_type || kv_host || !dflash.empty())
                throw std::runtime_error("Gemma 4: one text sequence, f16 KV, optional --mtp-file PATH and --mtp N");
            if (n_gen < 1 || n_ctx < 1 || toks.empty() || toks.size() + n_gen + Gemma4::few > size_t(n_ctx))
                throw std::runtime_error("Gemma 4: the prompt and the reply do not fit the context");
            const std::string head = mtp_d == 0 ? "" : Gemma4::find_draft(argv[1], mc.gemma, mtp_file);
            GGUFFile df;
            if (!head.empty()) df.open(head);
            Gemma4 m(f, mc.gemma, n_ctx, head.empty() ? nullptr : &df);
            print_vram_use("g9-gen");
            const int most = head.empty() ? 0 : std::min(mtp_d > 0 ? mtp_d : Gemma4::draft_depth, Gemma4::few - 1);
            const float gap = mtp_gap >= 0 ? mtp_gap : Gemma4::draft_gap;
            Sampler smp(sp, m.n_vocab());
            const int K = smp.topk_needed();
            std::vector<float> lg(K ? 0 : m.n_vocab()), tv(size_t(Gemma4::few) * std::max(K, 1));
            std::vector<int32_t> ti(tv.size());
            auto rows = [&](int n) { if (K) m.topk(n, K, ti.data(), tv.data()); };
            auto pick = [&](int row) {
                if (K) return smp.sample_topk(&ti[size_t(row) * K], &tv[size_t(row) * K], K);
                m.logits_to_host(lg.data(), row);
                return smp.sample(lg.data());
            };
            const auto t0 = clk::now();
            m.prefill(toks);
            for (auto id : toks) smp.accept(id);
            smp.begin_reply();
            rows(1);
            int32_t y = pick(0);
            const auto t1 = clk::now();
            int n = 0, cycles = 0, drafted = 0, kept = 0, copied = 0;
            Gemma4Drafts drafts;
            std::vector<int32_t> seen(toks.begin(), toks.end());
            double t_draft = 0;
            if (!chat && !pfile) printf("%s", prompt.c_str());
            auto emit = [&](int32_t id) {   // false: the reply ends here
                smp.accept(id);
                if (tx.is_eog(id)) return false;
                printf("%s", tx.piece(id).c_str());
                return ++n < n_gen;
            };
            for (bool more = emit(y); more;) {
                int32_t col[Gemma4::few] = {y};
                const auto a = clk::now();
                const int k = drafts.propose(m, seen, y, n_gen - n, most, gap, col + 1);
                t_draft += std::chrono::duration<double>(clk::now() - a).count();
                m.check(col, k + 1);
                rows(k + 1);
                int i = 0;
                for (;; ++i) {   // row i is what follows col[i]
                    y = pick(i);
                    more = emit(y);
                    if (!more || i == k || y != col[i + 1]) break;
                }
                m.keep(i + 1);
                seen.insert(seen.end(), col, col + i + 1);
                drafts.result(k, i);
                ++cycles; drafted += k; kept += i; copied += drafts.from_text ? i : 0;
            }
            const double s = std::chrono::duration<double>(clk::now() - t1).count();
            fprintf(stderr, "\nGemma 4 prompt %zu: %.3f s, %.1f tok/s; reply %d: %.2f tok/s; %d cycles, drafts %d, kept %d (%.0f %%), %d of them copied from the text, %.2f ms drafting a cycle\n", toks.size(),
                    std::chrono::duration<double>(t1 - t0).count(), toks.size() / std::chrono::duration<double>(t1 - t0).count(), n, n / s, cycles, drafted, kept,
                    drafted ? 100.0 * kept / drafted : 0.0, copied, cycles ? 1e3 * t_draft / cycles : 0.0);
            return 0;
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    }
    if (mc.arch == Arch::NEMOCHONK) {
        if ((mtp_d != -1 && mtp_d != int(!mtp_file.empty())) || mtp_gap != -1 || draft_vocab != -1 || !dflash.empty() ||
            check_n || check_pf_ || batch || pipe || depth || pp || kv_type || kv_host || !image.empty() || !mmproj.empty()) {
            fprintf(stderr, "g9-gen: NemoChonk supports one text sequence with f16 KV and optional --mtp-file PATH (depth 1)\n");
            return 1;
        }
        if (n_ctx < 1 || n_gen < 0 || toks.empty() || toks.size() + size_t(n_gen) > size_t(n_ctx)) {
            fprintf(stderr, "g9-gen: NemoChonk needs a nonempty prompt and prompt + generation within context\n");
            return 1;
        }
        NemoChonk model(f, n_ctx, mtp_file);
        Sampler sampler(sp, tx.n_vocab());
        for (int32_t t : toks) sampler.accept(t);
        sampler.begin_reply();
        const auto start = clk::now();
        const std::vector<float> * logits = &model.prefill(toks);
        const auto prefilled = clk::now();
        std::string completion;
        const bool paired = model.has_draft() && sp.temp <= 0 && sampler.topk_needed() == 1 && n_gen > 2;
        NemoGreedy greedy;
        int generated = 0;
        for (; generated < n_gen; ++generated) {
            if (greedy.next < 0 && std::any_of(logits->begin(), logits->end(), [](float x) { return !std::isfinite(x); }))
                throw std::runtime_error("NemoChonk produced non-finite logits");
            const int32_t t = greedy.next >= 0 ? greedy.next : sampler.sample(logits->data());
            if (getenv("G9_NEMO_TRACE")) fprintf(stderr, "token=%d\n", t);
            if (tx.is_eog(t)) break;
            sampler.accept(t);
            completion += tx.piece(t);
            if (generated + 1 < n_gen) {
                if (paired) greedy.advance(model, t);
                else logits = &model.decode(t);
            }
        }
        const auto finished = clk::now();
        greedy.stats.report();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        const std::string text = utf8_replaced(completion);
        fwrite(text.data(), 1, text.size(), stdout);
        fputc('\n', stdout);
        fprintf(stderr, "NemoChonk prefill %zu tokens in %.3f s, generated %d tokens in %.3f s\n", toks.size(),
                std::chrono::duration<double>(prefilled - start).count(), generated,
                std::chrono::duration<double>(finished - prefilled).count());
        return 0;
    }

    if (mc.arch == Arch::FLINT) {   // Flint: plain decode, the prompt in chunks of G9_FLINT_UB tokens
        if (mtp_d < 0) mtp_d = 0;
        if (mtp_d || check_n || batch || !image.empty()) { fprintf(stderr, "g9-gen: Flint runs plain decode, --pp, --depth and --check-pf only\n"); return 1; }
        // In --pp mode the file contains multiple distinct prompt windows.
        const int64_t needed = pp > 0 && !check_pf_ ? (int64_t) pp : (int64_t) toks.size() + n_gen;
        if (depth < 0 || (int64_t) depth + needed > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
        FlintOptions fo; fo.n_ctx = n_ctx;
        if (getenv("G9_FLINT_UB")) fo.n_ubatch = atoi(getenv("G9_FLINT_UB"));
        FlintSpec fs; fs.init(0);   // G9_FLINT_SPEC=k: drafts copied from the context, k a cycle at most (flint_spec.h)
        fs.dmax = std::max(0, std::min(fs.dmax, fo.n_ubatch - 1));
        if (fs.dmax > 0) fo.spec_rows = fs.dmax + 1;
        if (check_pf_) fo.all_logits = true;
        try {
        Flint m(f, mc.flint, fo);
        if (check_pf_) {
            const int V = m.n_vocab();
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all((size_t) toks.size() * V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
                const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
                m.forward(toks.data() + j0, n, true);
                for (int t = 0; t < n; ++t) m.logits_to_host(all.data() + (j0 + t) * V, t);
            }
            return check_pf(la, all, V);
        }
        print_vram_use("g9-gen");
        auto fill = [&](int n, uint32_t r) {   // n random tokens through forward in n_ubatch chunks
            std::vector<int32_t> rt(n);
            for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
            for (int j0 = 0; j0 < n; j0 += m.n_ubatch()) m.forward(rt.data() + j0, std::min(m.n_ubatch(), n - j0), false);
        };
        if (pp > 0) {   // warm-up + 2 timed runs, after depth tokens (untimed)
            const bool text = getenv("G9_PP_TEXT") && atoi(getenv("G9_PP_TEXT"));
            const bool server = getenv("G9_PP_SERVER") && atoi(getenv("G9_PP_SERVER"));
            const int off = text && getenv("G9_PP_OFF") ? atoi(getenv("G9_PP_OFF")) : 0;
            if (off < 0 || (text && (int64_t) depth + pp + 2LL * off > (int64_t) toks.size())) {
                fprintf(stderr, "Flint: invalid prefill offset or insufficient prompt text\n");
                return 1;
            }
            auto read_text = [&](size_t start, int count) {
                for (int i = 0; i < count; i += m.n_ubatch())
                    m.forward(toks.data() + start + i, std::min(m.n_ubatch(), count - i), false);
            };
            for (int run = 0; run < 3; ++run) {
                m.reset();
                if (depth > 0) {
                    if (text) read_text(0, depth); else fill(depth, 777u);
                    G9_CK(hipStreamSynchronize(m.stream()));
                }
                auto a = clk::now();
                if (text) {
                    const size_t pos = depth + (size_t)(2 - run) * off;
                    read_text(pos, pp - int(server));
                    if (server) m.decode(toks[pos + pp - 1]);
                } else fill(pp, 12345u);
                G9_CK(hipStreamSynchronize(m.stream()));
                const double s = std::chrono::duration<double>(clk::now() - a).count();
                fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
            }
            return 0;
        }
        if (depth > 0) { fill(depth, 777u); G9_CK(hipStreamSynchronize(m.stream())); }
        Sampler smp(sp, m.n_vocab());
        std::vector<float> lg(m.n_vocab());
        auto t0 = clk::now();
        for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
            const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
            m.forward(toks.data() + j0, n, false);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        m.logits_to_host(lg.data());
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        if (fs.dmax > 0) {   // speculative: the pending token and the drafts copied from the context in one forward
            std::vector<int32_t> hist(toks.begin(), toks.end());
            fs.begin();
            int32_t t = smp.sample(lg.data());
            for (bool done = false; !done;) {
                smp.accept(t);
                fs.tok(t);
                if (tx.is_eog(t)) break;
                printf("%s", tx.piece(t).c_str());
                fflush(stdout);
                if (++n >= n_gen) break;
                hist.push_back(t);
                int32_t dr[8], rows[8];
                const int nd = fs.choose(dr, std::min({fs.find(hist.data(), (int) hist.size(), dr), n_gen - n, m.verify_rows(fs.dmax + 1) - 1}));
                ++fs.steps;
                const auto ta = clk::now();
                if (nd == 0) {
                    m.decode(t); m.logits_to_host(lg.data()); t = smp.sample(lg.data());
                    fs.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                    continue;
                }
                rows[0] = t;
                std::copy(dr, dr + nd, rows + 1);
                const int p0 = m.n_past();
                m.forward(rows, nd + 1, true);
                int j = 0;
                for (;;) {
                    m.logits_to_host(lg.data(), j);
                    const int32_t u = smp.sample(lg.data());
                    if (j < nd && u == dr[j]) {   // the draft is the sampler's own pick: kept
                        smp.accept(u);
                        fs.tok(u);
                        ++j;
                        if (tx.is_eog(u)) { done = true; break; }
                        printf("%s", tx.piece(u).c_str());
                        hist.push_back(u);
                        if (++n >= n_gen) { done = true; break; }
                        continue;
                    }
                    t = u;
                    break;
                }
                fflush(stdout);
                fs.seen(nd, j);
                m.set_n_past(p0 + j + 1);
                if (!done) fs.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
        } else
        for (; n < n_gen; ++n) {
            const int32_t t = smp.sample(lg.data());
            smp.accept(t);
            if (tx.is_eog(t)) break;
            printf("%s", tx.piece(t).c_str());
            fflush(stdout);
            m.decode(t);
            m.logits_to_host(lg.data());
        }
        auto t2 = clk::now();
        if (fs.dmax > 0)
            fprintf(stderr, "\n\nspec: %ld steps, %ld verifies, %ld drafts, %ld kept (%.0f %%), %.2f tokens a step, copy rate %.2f, ms %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n",
                    fs.steps, fs.cyc, fs.drafted, fs.kept, fs.drafted ? 100.0 * fs.kept / fs.drafted : 0.0, fs.steps ? (double) n / fs.steps : 0.0, fs.rate(),
                    fs.ms[0], fs.ms[1], fs.ms[2], fs.ms[3], fs.ms[4], fs.ms[5], fs.ms[6], fs.ms[7]);
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch == Arch::INKLING) {   // Inkling 2 Mini: plain decode only (prompt token by token)
        if (mtp_d < 0) mtp_d = 0;
        if (mtp_d || check_n || batch || depth || pp || !image.empty()) {
            fprintf(stderr, "g9-gen: Inkling runs plain decode and --check-pf only (no --mtp, --check-n, --batch, --depth, --pp, --image)\n");
            return 1;
        }
        if ((int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "prompt + n exceeds ctx %d\n", n_ctx); return 1; }
        if (kv_type == 2) { fprintf(stderr, "g9-gen: Inkling supports f16 or q8_0 KV only (--kv tq4 -> q8_0)\n"); }
        InkOptions io; io.n_ctx = n_ctx; io.kv_q8 = kv_type != 0;   // the prompt in chunks of G9_INK_UB (1024) tokens; 1: token by token
        if (getenv("G9_INK_UB")) io.n_ubatch = atoi(getenv("G9_INK_UB"));
        if (check_pf_) io.all_logits = true;
        try {
        Inkling m(f, mc.ink, io);
        if (check_pf_) {
            const int V = m.n_vocab();
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all((size_t) toks.size() * V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
                const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
                m.forward(toks.data() + j0, n, true);
                for (int t = 0; t < n; ++t) m.logits_to_host(all.data() + (j0 + t) * V, t);
            }
            return check_pf(la, all, V);
        }
        print_vram_use("g9-gen");
        Sampler smp(sp, m.n_vocab());
        std::vector<float> lg(m.n_vocab());
        auto t0 = clk::now();
        for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
            const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
            m.forward(toks.data() + j0, n, false);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        m.logits_to_host(lg.data());
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        if (m.chain_ok() && smp.topk_needed() == 1) {
            // greedy chain: the token is the device argmax; decode n + 2 is queued before the host reads token n, so the
            // printing and the graph launch overlap the GPU (the same decodes as below: n_gen of them, the last unused)
            int launched = 0;
            m.argmax_async(0);
            if (launched < n_gen) { m.decode_next(); m.argmax_async(1); ++launched; }
            for (; n < n_gen; ++n) {
                const int32_t t = m.argmax_wait(n & 1);
                if (launched < n_gen) { m.decode_next(); m.argmax_async(n & 1); ++launched; }
                smp.accept(t);
                if (tx.is_eog(t)) break;
                printf("%s", tx.piece(t).c_str());
                if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");
                fflush(stdout);
            }
            G9_CK(hipStreamSynchronize(m.stream()));
            n_gen = 0;   // the loop below is skipped
        }
        for (; n < n_gen; ++n) {
            const int32_t t = smp.sample(lg.data());
            smp.accept(t);
            if (tx.is_eog(t)) break;
            printf("%s", tx.piece(t).c_str());
            if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");   // between the thinking and the answer
            fflush(stdout);
            m.decode(t);
            m.logits_to_host(lg.data());
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch == Arch::GLIMMER) {
        if (dflash.empty() && !mtp_file.empty() && mtp_file != "none") {   // --mtp-file of architecture dflash: the drafter
            GGUFFile df;
            df.open(mtp_file);
            if (df.arch() == "dflash") dflash = mtp_file;
            else { fprintf(stderr, "g9-gen: Muse Glimmer has no MTP head: --mtp-file %s is %s, not dflash\n", mtp_file.c_str(), df.arch().c_str()); return 1; }
        }
        if (mtp_d == 0) dflash.clear();   // --mtp 0: no drafter (A/B)
        else if (mtp_d > 0) dfl_n_max = std::min(dfl_n_max, mtp_d);
        return run_glimmer(f, mc.glim, tx, toks, prompt, argv[1], chat, pfile, n_gen, n_ctx, sp, check_n, check_pf_, pp, lookup, dflash,
                           dfl_n_max, glimmer_kv_of(kv_type), batch || depth || !image.empty());
    }
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-gen: unsupported architecture\n"); return 1; }
    if (kv_host) setenv("G9_KV_HOST", "1", 1);   // fit_qwen and the constructor read it
    MtpSettings ms{};
    try {   // the MTP head (built-in, --mtp-file, or a matching mtp-*.gguf next to the model) and its draft settings
        const MtpHead hd = resolve_mtp_head(argv[1], f, mc.qwen, mtp_file);
        const bool batchy = check_n || batch || depth || pp || !image.empty();   // runs that take --mtp literally
        fprintf(stderr, "g9-gen: %s\n", mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), batchy && mtp_d < 0 ? 0 : mtp_d,
                                                      mtp_gap, draft_vocab, true, sp.temp <= 0, ms).c_str());
        mtp_d = ms.depth; mtp_file = mtp_d > 0 ? hd.path : "";
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    try {
        const char * sl = getenv("G9_LAYERS");
        if (sl && *sl) {   // the slice is checked here too, so a bad combination exits cleanly before any GPU work
            if (mc.qwen.qwen4) throw std::runtime_error("G9_LAYERS: Qwen3.8 only (Qwen4 loads whole)");
            for (const char * v : {"G9_SPLIT", "G9_TSPLIT"})
                if (const char * x = getenv(v); x && *x) throw std::runtime_error(std::string("G9_LAYERS and ") + v + " exclude each other");
        }
        if (pp > 0) n_ctx = std::max(n_ctx, depth + pp + 64);   // the timed prompt needs its room, before the fit check
        if (!sl || !*sl)   // a slice is smaller than the whole model fit_qwen sizes
            fit_qwen_ctx(f, mc.qwen, mtp_d > 0, kv_type, 0, mtp_file, n_ctx, true, batch > 0 ? batch : 1, argv[1]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_type == 1; o.kv_type = kv_type;
    o.fit_draft_vocab = ms.vocab;
    if (batch > 0) o.n_slots = batch;
    o.dflash_path = dflash;
    Qwen35 m(f, mc.qwen, o);
    print_vram_use("g9-gen");
    if (!image.empty()) {   // image + text prompt: vision encoder (mtmd, CPU), our prefill_embd, plain decode
        if (mmproj.empty()) { fprintf(stderr, "g9-gen: --image needs --mmproj\n"); return 1; }
        Vision vis(mmproj, tx);
        std::ifstream fi(image, std::ios::binary);
        if (!fi) { fprintf(stderr, "g9-gen: cannot read %s\n", image.c_str()); return 1; }
        std::stringstream ss; ss << fi.rdbuf();
        const auto p = tx.chat_params({{"user", std::string(vis.marker()) + prompt}}, true, think);
        const auto t0 = clk::now();
        const auto segs = vis.segments(p, {ss.str()}, mc.qwen.n_embd);
        const auto t1 = clk::now();
        const float * lg = nullptr;
        int ntok = 0, nimg = 0;
        size_t rows = 0;
        for (auto & s : segs) rows += s.image ? (size_t) s.nx * s.ny : s.toks.size();
        if (rows + (size_t) n_gen > (size_t) n_ctx) { fprintf(stderr, "g9-gen: the image and the prompt take %zu rows; with -n %d that exceeds ctx %d\n", rows, n_gen, n_ctx); return 1; }
        for (auto & s : segs) {
            if (s.image) { lg = m.prefill_embd(s.embd.data(), s.nx, s.ny, mtp_d > 0); ntok += s.nx * s.ny; ++nimg;
                           fprintf(stderr, "image: %d x %d = %d rows, position advances %d\n", s.nx, s.ny, s.nx * s.ny, std::max(s.nx, s.ny)); }
            else if (!s.toks.empty()) { lg = m.prefill(s.toks.data(), (int) s.toks.size(), mtp_d > 0); ntok += (int) s.toks.size(); }
        }
        G9_CK(hipStreamSynchronize(m.stream()));
        const auto t2 = clk::now();
        Sampler smp(sp, m.n_vocab());
        std::vector<float> row(m.n_vocab());
        std::string out;
        int n = 0;
        const auto t3 = clk::now();
        for (; n < n_gen; ++n) {
            int32_t t;
            if (sp.temp <= 0) { float v; m.topk_rows(lg, 0, 1, 1, &t, &v); }
            else { m.row_to_host(lg, row.data()); t = smp.sample(row.data()); smp.accept(t); }
            if (tx.is_eog(t)) break;
            const std::string pc = tx.piece(t);
            out += pc; fputs(pc.c_str(), stdout); fflush(stdout);
            lg = m.decode(t);
        }
        const auto t4 = clk::now();
        auto sec = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        fprintf(stderr, "\n\nimage encode %.2f s (%d image%s, CPU)   prefill %d rows %.2f s   decode %d tokens %.2f s (%.1f tok/s)\n",
                vis.encode_ms / 1e3, nimg, nimg == 1 ? "" : "s", ntok, sec(t1, t2), n, sec(t3, t4), n / sec(t3, t4));
        (void) t0;
        return 0;
    }
    if (batch > 0) {   // B prompts (the prompt + " (variant b)"): each decoded alone in slot 0, then all B together
        if (batch > Qwen35::BMAX) { fprintf(stderr, "g9-gen: --batch 1..%d\n", Qwen35::BMAX); return 1; }
        const int B = batch, V = m.n_vocab();
        std::vector<std::vector<int32_t>> P(B), ref(B), got(B);
        std::vector<std::vector<float>> refv(B), gotv(B);   // the top-1 logit of every step: bit for bit
        for (int b = 0; b < B; ++b) P[b] = tx.tokenize(b ? prompt + " (variant " + std::to_string(b) + ")" : prompt, true, true);
        std::vector<int32_t> ids(B); std::vector<float> vals(B);
        auto argmax = [&](const float * lg, int rows) { m.topk_rows(lg, V, rows, 1, ids.data(), vals.data()); };
        double t_alone = 0;
        for (int b = 0; b < B; ++b) {
            m.use_slot(0); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), false), 1);
            int32_t y = ids[0];
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < n_gen; ++i) { ref[b].push_back(y); argmax(m.decode(y), 1); y = ids[0]; refv[b].push_back(vals[0]); }
            t_alone += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        }
        std::vector<int> sl(B); std::vector<int32_t> y(B);
        const bool pipe_mtp = pipe && B >= 2 && mtp_d > 0 && getenv("G9_PIPE_MTP") && atoi(getenv("G9_PIPE_MTP")) == 1;
        if (pipe_mtp && !m.enable_pipe_verify()) { fprintf(stderr, "g9-gen: G9_PIPE_MTP=1 needs Qwen4 on a layer split (G9_SPLIT) and device KV\n"); return 1; }
        if (pipe_mtp) for (auto & p : P) if ((int) p.size() + n_gen + PIPE_DRAFTS + 2 > n_ctx) { fprintf(stderr, "g9-gen: --ctx is too small for the prompt and -n\n"); return 1; }
        std::vector<const float *> ph(B);   // drafts: the slot's h rows and their tokens the MTP head has not read
        for (int b = 0; b < B; ++b) {
            sl[b] = b; m.use_slot(b); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), pipe_mtp), 1);
            y[b] = ids[0];
            ph[b] = m.hpend();
        }
        double t_full = 0; size_t n_full = 0;   // until the first slot has its n_gen tokens: every slot writing
        long checks = 0, drafted = 0, held = 0;
        auto a = std::chrono::steady_clock::now();
        if (pipe_mtp) {   // the server's pipe_mtp, greedy: a slot leaves its group at n_gen tokens
            const int HW = m.h_width();
            std::vector<DevBuf> hb(B);
            for (auto & h : hb) h.alloc((size_t) (PIPE_DRAFTS + 1) * HW * 4);
            std::vector<std::vector<int32_t>> pt(B), d(B);
            std::vector<SpecCtl> ctl(B);
            for (int b = 0; b < B; ++b) { pt[b] = {y[b]}; ctl[b].init(mtp_d, ms.spec, ms.vocab); ctl[b].toks(P[b].begin(), P[b].end()); ctl[b].tok(y[b]); }
            std::vector<int> grp[2];
            pipe_split(sl, grp);
            PipeRows rows[2];
            auto draft = [&](int g) {
                std::vector<int> & G = grp[g];
                G.erase(std::remove_if(G.begin(), G.end(), [&](int b) { return (int) got[b].size() >= n_gen; }), G.end());
                if (G.empty()) return false;
                const int cap = std::min(mtp_d, pipe_drafts((int) G.size()));
                m.mtp_vocab = 1;
                for (int b : G) { d[b].clear(); const int v = ctl[b].draft_vocab(); m.mtp_vocab = !v || !m.mtp_vocab ? 0 : std::max(m.mtp_vocab, v); }
                std::vector<std::pair<int, int>> on;   // the slots that draft on, and the hcat row of their last h
                for (int b : G) on.push_back({b, 0});
                for (int k = 0; k < cap && !on.empty(); ++k) {
                    for (int j = 0; j < (int) on.size(); ++j) {
                        const auto [b, r] = on[j];
                        m.use_slot(b);
                        if (k == 0) m.mtp(ph[b], pt[b].data(), (int) pt[b].size(), m.n_past() - (int) pt[b].size() + 1, false);
                        else m.mtp(m.hcat() + (size_t) r * HW, &d[b][k - 1], 1, m.n_past() + k, false);
                        G9_CK(hipMemcpyAsync(m.hcat() + (size_t) j * HW, m.mtp_h(), (size_t) HW * 4, hipMemcpyDeviceToDevice, m.stream()));   // j <= r: read already
                    }
                    int32_t t[PIPE_LANES]; float v[PIPE_LANES];
                    const float * lg = m.project_drafts(m.hcat(), (int) on.size());
                    m.topk_rows(lg, m.mtp_nlog(), (int) on.size(), 1, t, v, m.mtp_nlog());
                    std::vector<std::pair<int, int>> next;
                    for (int j = 0; j < (int) on.size(); ++j) {
                        const int b = on[j].first;
                        d[b].push_back(t[j]);
                        if (ctl[b].mtp_depth() > k + 1) next.push_back({b, j});
                    }
                    on = next;
                }
                rows[g].lay((int) G.size(), [&](int i) { return (int) d[G[i]].size(); }, [&](int i, int k) { return d[G[i]][k]; }, [&](int i) { return y[G[i]]; });
                return true;
            };
            auto settle = [&](int g) {
                const PipeRows & R = rows[g];
                int32_t ys[PIPE_ROWS]; float vs[PIPE_ROWS];
                m.topk_rows(m.logits_n(0), V, R.lanes * R.width, 1, ys, vs);
                ++checks;
                for (int i = 0; i < R.lanes; ++i) {
                    const int b = grp[g][i], c = R.first(i), D = (int) d[b].size();
                    int k = 0;
                    while (k < D && d[b][k] == ys[c + k]) ++k;
                    for (int j = 0; j <= k && (int) got[b].size() < n_gen; ++j) { got[b].push_back(j ? d[b][j - 1] : y[b]); gotv[b].push_back(vs[c + j]); }
                    m.commit_col(b, c, k + 1);
                    G9_CK(hipMemcpyAsync(hb[b].p, m.h_n(c), (size_t) (k + 1) * HW * 4, hipMemcpyDeviceToDevice, m.stream()));
                    ph[b] = hb[b].as<float>();
                    y[b] = ys[c + k];
                    pt[b].assign(d[b].begin(), d[b].begin() + k); pt[b].push_back(y[b]);
                    ctl[b].seen(d[b][0], k > 0, 0, k);
                    for (int32_t t : pt[b]) ctl[b].tok(t);
                    drafted += D; held += k;
                    if (n_full == 0 && (int) got[b].size() >= n_gen) {
                        for (auto & x : got) n_full += x.size();
                        t_full = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
                    }
                }
            };
            pipe_groups(draft, [&](int g) { m.pipe_far(g, grp[g].data(), rows[g].lanes, rows[g].toks.data(), rows[g].width); },
                        [&](int g) { m.pipe_home(g); }, settle);
        } else if (pipe && B >= 2) {   // group 0: the first (B + 1) / 2 slots, group 1 the rest; each group's next step queued at once
            // (a layer split over three or four cards: as many groups as cards, as g9-server's pipe_step)
            const int NG = std::max(2, std::min({m.split_cards(), B, (int) Qwen35::GMAX}));
            int gb[Qwen35::GMAX], gn[Qwen35::GMAX];
            for (int g = 0, at = 0; g < NG; ++g) { gb[g] = at; gn[g] = (B - at + NG - g - 1) / (NG - g); at += gn[g]; }
            std::vector<int32_t> gi(B); std::vector<float> gv(B);
            for (int g = 0; g < NG; ++g) {
                for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
            }
            for (int i = 0; i < n_gen; ++i)
                for (int g = 0; g < NG; ++g) {
                    m.decode_batch_end(g, &gi[gb[g]], &gv[gb[g]]);
                    for (int b = gb[g]; b < gb[g] + gn[g]; ++b) { y[b] = gi[b]; gotv[b].push_back(gv[b]); }
                    if (i + 1 < n_gen) {
                        for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                        m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
                    }
                }
        } else
        for (int i = 0; i < n_gen; ++i) {
            for (int b = 0; b < B; ++b) got[b].push_back(y[b]);
            argmax(m.decode_batch(sl.data(), y.data(), B), B);
            for (int b = 0; b < B; ++b) { y[b] = ids[b]; gotv[b].push_back(vals[b]); }
        }
        const double t_b = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        int same = 0;
        for (int b = 0; b < B; ++b) {
            int k = 0;
            while (k < n_gen && ref[b][k] == got[b][k]) ++k;
            int kv = 0;
            while (kv < k && !memcmp(&refv[b][kv], &gotv[b][kv], 4)) ++kv;
            same += k == n_gen && kv == n_gen;
            if (k < n_gen) fprintf(stderr, "slot %d: first difference at token %d\n", b, k);
            else if (kv < n_gen) fprintf(stderr, "slot %d: tokens identical, first top-1 logit difference at step %d (%.9g vs %.9g)\n", b, kv, refv[b][kv], gotv[b][kv]);
        }
        char gs[40] = "";
        if (pipe) snprintf(gs, sizeof gs, " (%d groups in flight)", std::max(2, std::min({m.split_cards(), B, (int) Qwen35::GMAX})));
        fprintf(stderr, "batch %d%s: %d tokens a slot; alone %.1f tok/s, batched %.1f tok/s total (%.1f a slot, %.2fx); %d of %d slots token- and logit-identical\n",
                B, gs, n_gen, B * n_gen / t_alone, B * n_gen / t_b, n_gen / t_b, t_alone / t_b, same, B);
        if (pipe_mtp) fprintf(stderr, "with drafts: %ld checks, %.2f drafts and %.2f kept a check; %.1f tok/s while all %d slots were writing\n",
                              checks, (double) drafted / std::max(1L, checks), (double) held / std::max(1L, checks), n_full / std::max(1e-9, t_full), B);
        // kmap reads the last decode line: here a batched step is one "token" (B tokens, one a slot)
        fprintf(stderr, "decode %d tokens %.2f s (%.2f tok/s) (batched steps of %d slots)\n", n_gen, t_b, n_gen / t_b, B);
        return same == B ? 0 : 2;
    }
    if (pp > 0) {
        std::vector<int32_t> rt(pp);
        uint32_t r = 12345;
        for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
        for (int run = 0; run < 3; ++run) {
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            auto a = std::chrono::steady_clock::now();
            m.prefill(rt.data(), pp, o.load_mtp);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
        }
        return 0;
    }
    if (depth + (int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
    if (depth > 0) m.bench_depth(depth);

    const int V = m.n_vocab(), E = mc.qwen.n_embd, NM = Qwen35::NMAX, NL = getenv("G9_LOOKUP_MAX") ? std::min(NM - 1, atoi(getenv("G9_LOOKUP_MAX"))) : 4;
    if (check_pf_) {
        std::vector<std::vector<float>> la;
        std::vector<float> row(V), all((size_t) toks.size() * V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        m.reset();
        if (depth > 0) m.bench_depth(depth);
        m.prefill(toks.data(), (int) toks.size(), false, all.data());
        return check_pf(la, all, V);
    }
    if (check_n) {   // decode() logits of every prompt position vs forward_n chunks of every width 2 .. NMAX with alternating partial commits
        std::vector<std::vector<float>> la;
        std::vector<float> row(V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        const char * logit_hash = getenv("G9_LOGIT_HASH");
        if (logit_hash && !strcmp(logit_hash, "1")) {   // the same prompt with other flags or another build must print the same number
            uint64_t h = 1469598103934665603ull;
            for (auto & r : la) for (float f : r) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
            printf("decode logits: %zu rows, hash %016llx\n", la.size(), (unsigned long long) h);
        }
        m.reset();
        if (depth > 0) m.bench_depth(depth);
        size_t s = 0; int it = 0, bad = 0, cols = 0; double md = 0;
        while (s < toks.size()) {
            const int n = (int) std::min<size_t>(NM - it % (NM - 1), toks.size() - s);   // 8, 7, .. 2, 8, ..
            m.forward_n(&toks[s], n);
            G9_CK(hipStreamSynchronize(m.stream()));
            for (int i = 0; i < n; ++i) {
                m.row_to_host(m.logits_n(i), row.data());
                int nb = 0;
                for (int v = 0; v < V; ++v) if (row[v] != la[s + i][v]) { ++nb; md = std::max(md, (double) std::fabs(row[v] - la[s + i][v])); }
                bad += nb != 0; ++cols;
            }
            const int a = (it++ & 1) ? std::max(1, n / 2) : n;
            m.commit(a);
            s += a;
        }
        printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (!dflash.empty()) {   // greedy: a DFlash2 block of drafts a cycle, verified in one forward_n
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --dflash decodes greedy (temp ignored)\n");
        auto ms_of = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const int P = (int) toks.size(), DP = DflCtl::P;
        const int dv = draft_vocab >= 0 ? draft_vocab : 98304;
        auto t0 = clk::now();
        m.prefill(toks.data(), P, false);
        int32_t y; float yv;
        m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        int n_out = 0; bool done = false;
        auto emit = [&](int32_t t) {
            if (done) return;
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        DflCtl ctl;
        int32_t d[8], in[8], ys[8]; float conf[8], vs[8];
        const int s0 = 0;
        double msd = 0, msv = 0;
        while (!done && m.n_past() + NM < n_ctx) {
            const auto a0 = clk::now();
            m.dfl_draft(&s0, &y, 1, d, conf, dv);
            const auto a1 = clk::now();
            const int w = ctl.pick(conf);
            in[0] = y; std::copy(d, d + w, in + 1);
            m.forward_n(in, w + 1);
            m.topk_rows(m.logits_n(0), V, w + 1, 1, ys, vs);
            int a = 0;
            while (a < w && d[a] == ys[a]) ++a;
            m.commit(a + 1);
            const auto a2 = clk::now();
            msd += ms_of(a0, a1); msv += ms_of(a1, a2);
            ctl.time(w + 1, (float) ms_of(a0, a1), (float) ms_of(a1, a2));
            ctl.seen(conf, w, a);
            for (int k = 0; k < a; ++k) emit(d[k]);
            y = ys[a]; emit(y);
        }
        // the last positions of the context, where a cycle of drafts has no room: one token at a time
        while (!done && m.n_past() < n_ctx) {
            float v;
            m.topk_rows(m.decode(y), 0, 1, 1, &y, &v);
            emit(y);
        }
        auto t2 = clk::now();
        const double tp = ms_of(t0, t1) / 1e3, tg = ms_of(t1, t2) / 1e3;
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        const double cy = std::max(1L, ctl.n_cyc);
        fprintf(stderr, "dflash: %ld cycles, %.2f drafts and %.2f accepted a cycle; draft %.2f ms, verify %.2f ms a cycle; confidence scale %.2f\naccepted:", ctl.n_cyc,
                ctl.n_dr / cy, ctl.n_acc / cy, msd / cy, msv / cy, ctl.cal);
        for (int k = 0; k <= DP; ++k) fprintf(stderr, " %ld", ctl.hist[k]);
        fprintf(stderr, "\nby place (tried, held, mean confidence):");
        for (int k = 0; k < DP; ++k) fprintf(stderr, " %ld %.2f %.2f |", ctl.tried[k], ctl.ok[k] / std::max(1.0, (double) ctl.tried[k]), ctl.cs[k] / std::max(1.0, (double) ctl.tried[k]));
        fprintf(stderr, "\nverify ms by columns:");
        for (int k = 1; k <= DP + 1; ++k) fprintf(stderr, " %.1f", ctl.tv[k]);
        fprintf(stderr, "\n");
        return 0;
    }
    Sampler smp(sp, m.n_vocab());
    std::vector<float> lg(m.n_vocab());
    if (mtp_d > 0) {   // greedy MTP: draft mtp_d tokens with the nextn head, verify them in one forward_n
        if (!m.has_mtp()) { fprintf(stderr, "g9-gen: this file has no MTP head\n"); return 1; }
        if (mtp_d > NM - 1) { fprintf(stderr, "g9-gen: --mtp 1..%d\n", NM - 1); return 1; }
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --mtp decodes greedy (temp ignored)\n");
        const hipStream_t st = m.stream();
        auto t0 = clk::now();
        const int P = (int) toks.size();
        int nl = 0;
        const float * lg0 = nullptr;
        if (m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) lg0 = m.prefill(toks.data(), P, true);   // GEMM prefill (+ MTP pairs)
        for (int s = lg0 ? P : 0; s < P;) {   // prefill: forward_n chunks; MTP pairs (h_{j-1}, x_j) at MTP position j
            const int n = std::min(NM, P - s);
            m.forward_n(&toks[s], n);
            m.commit(n);
            const int HW = m.h_width();   // qwen4exp: the hc-wide residual
            G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
            if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
            G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
            m.mtp_fill(m.hcat(), &toks[s], n, s);
            nl = n; s += n;
        }
        int32_t y; float yv;
        m.topk_rows(lg0 ? lg0 : m.logits_n(nl - 1), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        // pending MTP pairs: h rows (device, contiguous) and their tokens; the last pair's logits give draft 0
        const float * ph = m.hpend();
        std::vector<int32_t> pt{y};
        int n_out = 0, cycles = 0, acc_tot = 0;
        std::vector<int> hist(NM, 0);   // accepted drafts a cycle (lookup cycles: up to NM - 1)
        bool done = false;
        auto emit = [&](int32_t t) {
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM); std::vector<float> vs(NM);
        // spec_ctl.h: the depth (1 .. --mtp) from the acceptance so far, and lookup drafts (Qwen4 default; G9_SPEC_ADAPT)
        SpecCtl ctl;
        ctl.init(mtp_d, mc.qwen.qwen4 && ms.spec, ms.vocab);
        ctl.toks(toks.begin(), toks.end()); ctl.tok(y);
        std::vector<int32_t> hs;   // prompt + output, the pending token last (the lookup's history)
        const bool sfx_on = (getenv("G9_SUFFIX") && !strcmp(getenv("G9_SUFFIX"), "1")) && ctl.ngk == 0 && mc.qwen.qwen4;
        const int sfx_min = getenv("G9_SUFFIX_MIN") ? std::max(3, atoi(getenv("G9_SUFFIX_MIN"))) : 4;
        SuffixIndex sfx;
        LookupCtl lkc;
        long n_sfx = 0, n_sfx_dr = 0, n_sfx_acc = 0;
        if (ctl.ngk > 0 || sfx_on) { hs.assign(toks.begin(), toks.end()); hs.push_back(y); }
        // G9_MTP_PROF=1: GPU time a cycle by phase (events; every phase ends in its top-k's stream sync):
        // draft body, draft lm_head, draft top-k, verify body, verify lm_head, verify top-k, commit + host
        const bool prof = getenv("G9_MTP_PROF") != nullptr;
        // Correctness only: fingerprint real MTP verification rows. Mode 2
        // also verifies a different proposal and discards it before retrying.
        const char * verify_check = getenv("G9_MTP_VERIFY_CHECK");
        const bool cancel_verify = verify_check && !strcmp(verify_check, "2");
        const bool hash_verify = cancel_verify || (verify_check && !strcmp(verify_check, "1"));
        std::vector<float> verify_row(hash_verify ? V : 0);
        std::vector<int32_t> trial(cancel_verify ? NM : 0);
        uint64_t verify_hash = 1469598103934665603ull;
        int verified_rows = 0, max_width = 0, cancelled = 0, partial = 0, full = 0;
        m.mtp_vocab = ms.vocab;   // reduced draft vocab (first N ids); --draft-vocab, G9_MTP_VOCAB or the head file
        // gap g (--mtp-gap, G9_MTP_GAP or the head file): adaptive depth - draft k + 1 only while draft k's top-1 logit leads its top-2 by >= g
        const float gap = ms.gap;
        int32_t tk2[2]; float tv2[2]; long dsum = 0;
        auto draft = [&](const float * lg, int k) {   // top-1 into d[k]; true when deeper drafting is warranted
            if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return true; }
            m.topk_rows(lg, 0, 1, 2, tk2, tv2, m.mtp_nlog()); d[k] = tk2[0];
            return tv2[0] - tv2[1] >= gap;
        };
        hipEvent_t pe[4] = {}; double pms[7] = {}; bool p3 = false;
        if (prof) { for (auto & e : pe) G9_CK(hipEventCreate(&e)); G9_CK(hipEventCreate(&m.prof_lm)); }
        auto el = [](hipEvent_t a, hipEvent_t b) { float ms; G9_CK(hipEventElapsedTime(&ms, a, b)); return (double) ms; };
        auto pbeg = [&]() { if (prof) { G9_CK(hipEventRecord(pe[0], st)); if (p3) { G9_CK(hipEventSynchronize(pe[0])); pms[6] += el(pe[3], pe[0]); p3 = false; } } };
        auto pmid = [&]() { if (prof) G9_CK(hipEventRecord(pe[1], st)); };
        auto pend = [&](int s) {
            if (!prof) return;
            G9_CK(hipEventRecord(pe[2], st)); G9_CK(hipEventSynchronize(pe[2]));
            pms[s] += el(pe[0], m.prof_lm); pms[s + 1] += el(m.prof_lm, pe[1]); pms[s + 2] += el(pe[1], pe[2]);
            if (s == 3) { G9_CK(hipEventRecord(pe[3], st)); p3 = true; }
        };
        while (!done) {
            if (m.n_past() + mtp_d + 1 > n_ctx) break;
            const int np = (int) pt.size();
            int ng = ctl.lookup([&](int i) { return hs[i]; }, (int) hs.size(), nd.data(), NL);
            int sfx_lb = -1, sfx_c = 0;
            const auto st0 = clk::now();
            if (sfx_on && ng == 0 && hs.size() > 3) {
                const size_t cur_n = hs.size() - 1;
                sfx.sync(hs.data(), cur_n);
                auto hfn = [&](int i) { return hs[i]; };
                SuffixIndex::Match sm = sfx.find(hs.data(), cur_n, hfn, (int) hs.size(), nd.data(), NM - 1, sfx_min, lookup_img_stop(), true);
                if (sm.len > 0 && sm.len < LookupCtl::MIN) {
                    if (sm.hits < 2 || sm.top_votes * 4 < sm.hits * 3) sm = {};
                    else sm.c = std::min(sm.c, sm.len);
                }
                if (sm.len > 0 && sm.c > 0 && m.n_past() + sm.c + 1 <= n_ctx) {
                    sfx_lb = LookupCtl::bucket(sm.len);
                    sfx_c = sm.c;
                }
            }
            if (ng > 0 && m.n_past() + ng + 1 > n_ctx) ng = 0;
            const bool d0 = ng == 0 || ctl.mtp_first();   // the MTP head drafts token 0 (else it only takes the pairs)
            m.mtp_vocab = ctl.draft_vocab();
            m.ple_prefetch_tok(y);
            pbeg();
            const float * lgd = nullptr;
            if (d0) lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, true);
            else m.mtp_fill(ph, pt.data(), np, m.n_past() - np + 1);
            pmid();
            bool more = d0 ? draft(lgd, 0) : false;
            pend(0);
            const int32_t md0 = d0 ? d[0] : -1;
            ng = ctl.take(ng, nd.data(), md0);
            bool took_sfx = false;
            if (ng == 0 && sfx_lb >= 0 && nd[0] == md0 && lkc.pick(sfx_lb)) { ng = sfx_c; took_sfx = true; }
            else if (sfx_lb >= 0 && nd[0] != md0) sfx_lb = -1;
            if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
            int dd = ng > 0 ? ng : 1;   // drafts this cycle
            for (int k = 1; ng == 0 && k < ctl.mtp_depth() && more; ++k) {
                pbeg();
                lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                pmid();
                more = draft(lgd, k); ++dd;
                pend(0);
            }
            dsum += dd;
            in[0] = y;
            for (int k = 0; k < dd; ++k) in[k + 1] = d[k];
            if (cancel_verify && cancelled < 4) {
                const int before = m.n_past();
                std::copy_n(in.begin(), dd + 1, trial.begin());
                trial[0] = (trial[0] + 1) % V;
                m.forward_n(trial.data(), dd + 1);
                int32_t ignored_id; float ignored_value;
                m.topk_rows(m.logits_n(dd), V, 1, 1, &ignored_id, &ignored_value);
                m.drop_n();
                if (m.n_past() != before) throw std::runtime_error("MTP cancellation moved the committed cursor");
                bool rejected = false;
                try { m.commit(1); }
                catch (const std::runtime_error & ex) {
                    if (strcmp(ex.what(), "qwen35: commit count")) throw;
                    rejected = true;
                }
                if (!rejected) throw std::runtime_error("MTP cancellation left a committable proposal");
                ++cancelled;
            }
            pbeg();
            m.forward_n(in.data(), dd + 1);
            pmid();
            m.topk_rows(m.logits_n(0), V, dd + 1, 1, ys.data(), vs.data());
            pend(3);
            int a = 0;
            while (a < dd && d[a] == ys[a]) ++a;
            if (hash_verify) {
                max_width = std::max(max_width, dd + 1);
                for (int col = 0; col <= dd; ++col) {
                    m.row_to_host(m.logits_n(col), verify_row.data());
                    for (float f : verify_row) {
                        if (!std::isfinite(f)) throw std::runtime_error("nonfinite MTP verification logit");
                        uint32_t bits;
                        memcpy(&bits, &f, sizeof bits);
                        verify_hash = (verify_hash ^ bits) * 1099511628211ull;
                    }
                    ++verified_rows;
                }
                if (a < dd) ++partial; else ++full;
            }
            m.commit(a + 1);
            ctl.seen(md0, md0 >= 0 && md0 == ys[0], took_sfx ? 0 : ng, a);
            if (sfx_lb >= 0) {
                lkc.seen(sfx_lb, took_sfx, a + 1, std::chrono::duration<double, std::milli>(clk::now() - st0).count());
                if (took_sfx) { ++n_sfx; n_sfx_dr += ng; n_sfx_acc += a; }
            }
            ++cycles; acc_tot += a; ++hist[std::min(a, NM - 1)];
            for (int k = 0; k < a && !done; ++k) emit(d[k]);
            y = ys[a];
            if (!done) emit(y);
            if (ctl.ngk > 0 || sfx_on) { for (int k = 0; k < a; ++k) hs.push_back(d[k]); hs.push_back(y); }
            for (int k = 0; k < a; ++k) ctl.tok(d[k]);
            ctl.tok(y);
            ph = m.h_n(0);
            pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
        }
        // the last positions of the context, where a cycle of drafts has no room: one token at a time
        while (!done && m.n_past() < n_ctx) {
            float v;
            m.topk_rows(m.decode(y), 0, 1, 1, &y, &v);
            emit(y);
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        fprintf(stderr, "mtp depth %d: %d cycles, %.2f drafts accepted a cycle (%.1f %%), %.2f tokens a cycle; accepted-count histogram:",
                mtp_d, cycles, (double) acc_tot / std::max(1, cycles), 100.0 * acc_tot / std::max(1, cycles * mtp_d),
                (double) (acc_tot + cycles) / std::max(1, cycles));
        for (int k = 0; k < NM; ++k) fprintf(stderr, " %d", hist[k]);
        fprintf(stderr, "\n");
        if (ctl.adapt || ctl.ngk > 0)
            fprintf(stderr, "spec: depth 2 in %ld of %ld cycles (adapt %d), draft vocab %d in %ld; lookup (k >= %d) %ld cycles, %ld drafts, %ld accepted (%.1f %%)\n",
                    ctl.n_d2, ctl.n_cyc, (int) ctl.adapt, ctl.vfix > 0 ? ctl.vfix : ctl.vcut, ctl.n_vcut, ctl.ngk, ctl.n_ng, ctl.n_ng_dr, ctl.n_ng_acc, 100.0 * ctl.n_ng_acc / std::max(1L, ctl.n_ng_dr));
        if (n_sfx > 0)
            fprintf(stderr, "suffix (min %d): %ld cycles, %ld drafts, %ld accepted (%.1f %%)\n",
                    sfx_min, n_sfx, n_sfx_dr, n_sfx_acc, 100.0 * n_sfx_acc / std::max(1L, n_sfx_dr));
        if (gap > 0) fprintf(stderr, "adaptive depth (gap %.2f): %.2f drafts a cycle\n", gap, (double) dsum / std::max(1, cycles));
        if (hash_verify)
            fprintf(stderr, "mtp verification: cycles=%d rows=%d width=%d cancelled=%d partial=%d full=%d hash=%016llx\n",
                    cycles, verified_rows, max_width, cancelled, partial, full, (unsigned long long) verify_hash);
        if (prof) {
            const char * nm[7] = {"draft body", "draft lm_head", "draft top-k", "verify body", "verify lm_head", "verify top-k", "commit + host"};
            double tot = 0;
            for (double v : pms) tot += v;
            fprintf(stderr, "mtp prof, ms a cycle:");
            for (int i = 0; i < 7; ++i) fprintf(stderr, " %s %.2f |", nm[i], pms[i] / std::max(1, cycles));
            fprintf(stderr, " total %.2f (wall %.2f)\n", tot / std::max(1, cycles), tg * 1e3 / std::max(1, cycles));
        }
        return 0;
    }
    auto t0 = clk::now();
    {   // prefill: forward_n chunks (bit-identical to decode(), several columns a matvec), the last token by decode()
        static const bool one = getenv("G9_PREFILL_1") != nullptr;
        const int P = (int) toks.size();
        int s = 0;
        try {
            if (!one && m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) { m.prefill(toks.data(), P, false); s = P; }   // GEMM prefill
            while (!one && s + 1 < P) { const int n = std::min(NM, P - 1 - s); m.forward_n(&toks[s], n); m.commit(n); s += n; }
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: chunked prefill off (%s)\n", e.what()); m.reset(); s = 0; }
        for (; s < P; ++s) m.decode(toks[s]);
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
    }
    const int K = smp.topk_needed();
    std::vector<int32_t> tki(64); std::vector<float> tkv(64);
    auto next = [&]() { if (K) m.topk_to_host(K, tki.data(), tkv.data()); else m.logits_to_host(lg.data()); };
    next();
    auto t1 = clk::now();
    if (!chat && !pfile) printf("%s", prompt.c_str());
    fflush(stdout);
    int n = 0;
    for (; n < n_gen; ++n) {
        const int32_t t = K ? smp.sample_topk(tki.data(), tkv.data(), K) : smp.sample(lg.data());
        smp.accept(t);
        if (tx.is_eog(t)) break;
        printf("%s", tx.piece(t).c_str());
        fflush(stdout);
        m.decode(t);
        next();
    }
    auto t2 = clk::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
            toks.size() / tp, n, tg, n / tg);
    return 0;
}


// Nothing in this tool may end the process with an uncaught exception: a file it cannot run is a clean exit 1.
int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-gen: %s\n", e.what());
        return 1;
    }
}
