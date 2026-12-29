// g9-kld MODEL.gguf BASE.kldbase [--chunks N] [--ctx N]: the quality gate against llama.cpp.
// BASE comes from llama-perplexity --kl-divergence-base (holds the tokens and 16-bit log-probs per scored position),
// or from the tail tool (magic "_logtail": the same plus an int32 first scored position; only the last positions of a
// long chunk are scored, so a 128K check fits in RAM and on disk).
// We run the same chunks (state reset per chunk, BOS rule as perplexity) one token at a time and report llama.cpp's
// statistics: mean KLD (+- err), median/p99/max, same-top-p, PPL of both, RMS of delta p.
// --save OUT: also write our own log-probs as a base file of the same format (same tokens, chunks run, scored
// positions), so a non-exact switch can be measured against the exact path: save with it off, run with it on.
#include "gguf_file.h"
#include "adapter.h"
#include "config.h"
#include "qwen35.h"
#include "fit.h"
#include "inkling.h"
#include "flint.h"
#include "glimmer.h"
#include "cascade.h"
#include "nemochonk.h"
#include <memory>
#include "device.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace g9;

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: g9-kld MODEL.gguf BASE.kldbase [--chunks N] [--prefill] [--kv f16|q8_0|tq4] [--save OUT.kldbase]\n"); return 1; }
    int max_chunks = 1 << 30, kv_type = 0;
    bool lead = false;   // --prefill on Cascade-3 / NemoChonk: the tokens before the first scored one in batches, as a server reads a prompt
    bool pf = false;   // --prefill: every chunk through Qwen35::prefill (GEMM), all logits from it
    const char * save = nullptr;   // --save OUT: our log-probs as a base file
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--chunks")) max_chunks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill")) pf = true;
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save = argv[++i];
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) {
            const char * v = argv[++i];
            if (!strcmp(v, "q8_0")) kv_type = 1;
            else if (!strcmp(v, "f16-q8_0")) kv_type = 3;   // Muse Glimmer
            else if (!strcmp(v, "tq4")) kv_type = 2;
            else if (!strcmp(v, "f16")) kv_type = 0;
            else { fprintf(stderr, "g9-kld: unknown --kv %s\n", v); return 1; }
        }
    }
    std::ifstream in(argv[2], std::ios::binary);
    char magic[9] = {0};
    in.read(magic, 8);
    const bool tail = in && !strcmp(magic, "_logtail");
    if (!in || (strcmp(magic, "_logits_") && !tail)) { fprintf(stderr, "not a kldbase file\n"); return 1; }
    uint32_t n_ctx; int n_vocab, n_chunk;
    in.read((char *) &n_ctx, 4); in.read((char *) &n_vocab, 4); in.read((char *) &n_chunk, 4);
    std::vector<int32_t> tokens((size_t) n_ctx * n_chunk);
    in.read((char *) tokens.data(), tokens.size() * 4);
    int32_t first = (int32_t) n_ctx / 2;
    if (tail) in.read((char *) &first, 4);
    if (!in || first < 1 || first >= (int) n_ctx - 1) { fprintf(stderr, "bad kldbase header\n"); return 1; }
    const int nscore = n_ctx - 1 - first, nv = 2 * ((n_vocab + 1) / 2) + 4;
    const int off = tail ? first : 0;   // --prefill host logits start at this position

    GGUFFile f;
    f.open(argv[1]);
    try {
        const auto specs = adapter_stack_from_env();
        check_adapter_stack_mode(specs);
        if (specs.empty()) adapter_from_env(f);
        else apply_adapter_stack(f, specs);
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    ModelConfig mc = load_config(f);
    const bool add_bos = f.get_int("tokenizer.ggml.add_bos_token", 0) != 0;
    const int bos = (int) f.get_int("tokenizer.ggml.bos_token_id", -1);
    std::unique_ptr<Qwen35> qm;
    std::unique_ptr<Inkling> im;
    std::unique_ptr<Flint> fm;
    std::unique_ptr<Glimmer> gm;
    std::unique_ptr<Cascade> cm;
    std::unique_ptr<NemoChonk> nm;
    if (mc.arch == Arch::FLINT) {
        FlintOptions o; o.n_ctx = (int) n_ctx; o.all_logits = true;   // --prefill: chunks of G9_FLINT_UB (1024) tokens through Flint::forward
        if (getenv("G9_FLINT_UB")) o.n_ubatch = atoi(getenv("G9_FLINT_UB"));
        fm.reset(new Flint(f, mc.flint, o));
    } else if (mc.arch == Arch::GLIMMER) {
        GlimmerOptions o; o.n_ctx = (int) n_ctx; o.prefill_chunk = std::min((int) n_ctx, 1024); o.kv = glimmer_kv_of(kv_type);
        gm.reset(new Glimmer(f, mc.glim, o));
    } else if (mc.arch == Arch::QWEN35) {
        vram_limit_from_env();   // G9_VRAM_LIMIT_GB, as g9-gen / g9-server
        // MoE: fit picks the expert tier / cache when the model does not fit the card (g9-gen does the same)
        if (mc.qwen.moe) fit_qwen_ctx(f, mc.qwen, false, kv_type, 0, "", (int) n_ctx, true, 1, argv[1]);
        QwenOptions o; o.n_ctx = (int) n_ctx; o.load_mtp = false; o.prefill_chunk = pf ? 512 : 0; o.kv_q8 = kv_type == 1; o.kv_type = kv_type;
        qm.reset(new Qwen35(f, mc.qwen, o));
    } else if (Cascade::matches(mc)) {
        if (pf) { lead = true; pf = false; }
        cm = std::make_unique<Cascade>(f, (int) n_ctx);
    } else if (mc.arch == Arch::NEMOCHONK) {
        if (pf) { lead = true; pf = false; }
        try { nm = std::make_unique<NemoChonk>(f, n_ctx); }
        catch (const std::exception & e) { fprintf(stderr, "g9-kld: %s\n", e.what()); return 1; }
    } else {
        InkOptions o; o.n_ctx = (int) n_ctx; o.all_logits = true;   // --prefill: chunks of G9_INK_UB (1024) tokens through Inkling::forward
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        im.reset(new Inkling(f, mc.ink, o));
    }
    const int m_vocab = fm ? fm->n_vocab() : gm ? gm->n_vocab() : qm ? qm->n_vocab() : cm ? cm->n_vocab() : nm ? mc.nemo.vocab : im->n_vocab();
    if (m_vocab != n_vocab) { fprintf(stderr, "vocab %d vs base %d\n", m_vocab, n_vocab); return 1; }
    printf("kld: %s vs %s\n  n_ctx %u, %d chunks (running %d), vocab %d, add_bos %d, scored %d per chunk (from position %d)\n", argv[1], argv[2],
           n_ctx, n_chunk, std::min(n_chunk, max_chunks), n_vocab, add_bos, nscore, first);

    std::vector<uint16_t> base((size_t) nscore * nv);
    std::ofstream sv;
    std::vector<uint16_t> mine(save ? (size_t) nv : 0);
    if (save) {   // the header as the input's, with the chunks this run scores
        const int nc = std::min(n_chunk, max_chunks);
        sv.open(save, std::ios::binary);
        sv.write(magic, 8); sv.write((const char *) &n_ctx, 4); sv.write((const char *) &n_vocab, 4); sv.write((const char *) &nc, 4);
        sv.write((const char *) tokens.data(), (size_t) n_ctx * nc * 4);
        if (tail) sv.write((const char *) &first, 4);
        if (!sv) { fprintf(stderr, "cannot write %s\n", save); return 1; }
    }
    std::vector<float> lg(n_vocab), all(pf ? (size_t) (n_ctx - 1 - off) * n_vocab : 0);
    std::vector<double> klds;
    double s_nll = 0, s_nll_base = 0, s_pd2 = 0;
    long same = 0, cnt = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < std::min(n_chunk, max_chunks); ++ch) {
        in.read((char *) base.data(), base.size() * 2);
        if (!in) { fprintf(stderr, "short read at chunk %d\n", ch); return 1; }
        if (fm) fm->reset(); else if (gm) gm->reset(); else if (qm) qm->reset(); else if (cm) cm->reset(); else if (nm) nm->reset(); else im->reset();
        const int32_t * tk = tokens.data() + (size_t) ch * n_ctx;
        double c_kld = 0; long c_same = 0;
        if (pf) {
            std::vector<int32_t> in(n_ctx - 1);
            for (int j = 0; j < (int) n_ctx - 1; ++j) in[j] = (j == 0 && add_bos) ? bos : tk[j];
            if (qm) {
                if (off) { qm->prefill(in.data(), off, false); qm->prefill(in.data() + off, (int) n_ctx - 1 - off, false, all.data()); }
                else qm->prefill(in.data(), (int) n_ctx - 1, false, all.data());
            } else if (gm) {
                if (off) { gm->prefill(in.data(), off); gm->prefill(in.data() + off, (int) n_ctx - 1 - off, all.data()); }
                else gm->prefill(in.data(), (int) n_ctx - 1, all.data());
            } else if (fm)
                for (int j0 = 0; j0 < (int) n_ctx - 1; j0 += fm->n_ubatch()) {
                    const int n = std::min(fm->n_ubatch(), (int) n_ctx - 1 - j0);
                    fm->forward(in.data() + j0, n, true);
                    for (int t = 0; t < n; ++t)
                        if (j0 + t >= off) fm->logits_to_host(all.data() + (size_t) (j0 + t - off) * n_vocab, t);
                }
            else
                for (int j0 = 0; j0 < (int) n_ctx - 1; j0 += im->n_ubatch()) {
                    const int n = std::min(im->n_ubatch(), (int) n_ctx - 1 - j0);
                    im->forward(in.data() + j0, n, true);
                    for (int t = 0; t < n; ++t)
                        if (j0 + t >= off) im->logits_to_host(all.data() + (size_t) (j0 + t - off) * n_vocab, t);
                }
        }
        int j0 = 0;
        if (lead) {
            std::vector<int32_t> in(tk, tk + first);
            if (add_bos) in[0] = bos;
            const int step = nm ? NemoChonk::chunk : Cascade::chunk;
            for (; j0 < first; j0 += std::min(step, first - j0)) {
                if (nm) nm->read(&in[j0], std::min(step, first - j0), false);
                else cm->read(&in[j0], std::min(step, first - j0), false);
            }
        }
        for (int j = j0; j < (int) n_ctx - 1; ++j) {
            const int tok = (j == 0 && add_bos) ? bos : tk[j];
            if (!pf) { if (nm) lg = nm->decode(tok); else if (fm) fm->decode(tok); else if (gm) gm->decode(tok); else if (qm) qm->decode(tok); else if (cm) cm->decode(tok); else im->decode(tok); }
            if (j < first) continue;
            if (pf) memcpy(lg.data(), all.data() + (size_t) (j - off) * n_vocab, (size_t) n_vocab * 4);
            else if (fm) fm->logits_to_host(lg.data()); else if (gm) gm->logits_to_host(lg.data()); else if (qm) qm->logits_to_host(lg.data()); else if (cm) cm->logits_to_host(lg.data()); else if (im) im->logits_to_host(lg.data());
            if (nm && std::any_of(lg.begin(), lg.end(), [](float x) { return !std::isfinite(x); })) {
                fprintf(stderr, "g9-kld: NemoChonk chunk %d position %d: non-finite logits\n", ch, j);
                return 1;
            }
            const uint16_t * bp = base.data() + (size_t) (j - first) * nv;
            float scale, minlp;
            memcpy(&scale, bp, 4); memcpy(&minlp, bp + 2, 4);
            bp += 4;
            // ours: log softmax
            float mx = lg[0]; int imax = 0;
            for (int i = 1; i < n_vocab; ++i) if (lg[i] > mx) { mx = lg[i]; imax = i; }
            double se = 0; for (int i = 0; i < n_vocab; ++i) se += expf(lg[i] - mx);
            const float lse = (float) log(se);
            if (save) {   // log-probs in 16 bits over [max(min, -16), max]: scale, min, then one value a token
                float lo = 0, hi = -1e30f;
                for (int i = 0; i < n_vocab; ++i) { const float lp = lg[i] - mx - lse; hi = std::max(hi, lp); lo = std::min(lo, lp); }
                lo = std::max(lo, -16.f);
                const float sc = std::max(hi - lo, 1e-6f) / 65535.f;
                memcpy(mine.data(), &sc, 4); memcpy(mine.data() + 2, &lo, 4);
                for (int i = 0; i < nv - 4; ++i) {
                    const float lp = i < n_vocab ? lg[i] - mx - lse : lo;
                    mine[4 + i] = (uint16_t) std::min(65535.f, std::max(0.f, nearbyintf((lp - lo) / sc)));
                }
                sv.write((const char *) mine.data(), (size_t) nv * 2);
            }
            const int nt = tk[j + 1];
            const float nll = mx + lse - lg[nt];
            const float nll_base = -(scale * bp[nt] + minlp);
            double kld = 0; int imax_b = -1; float pmax = 0;
            for (int i = 0; i < n_vocab; ++i) {
                const float lpb = scale * bp[i] + minlp;
                if (i == 0 || lpb > pmax) { pmax = lpb; imax_b = i; }
                if (lpb > -16.f) kld += expf(lpb) * (lpb - lg[i] + mx + lse);
            }
            if (getenv("G9_KLD_SHOW") && kld > atof(getenv("G9_KLD_SHOW"))) printf("  pos %d kld %.4f top ours %d (%.3f) base %d (%.3f)\n", j, kld, imax, expf(lg[imax] - mx - lse), imax_b, expf(pmax));
            klds.push_back(kld);
            c_kld += kld; c_same += imax == imax_b;
            s_nll += nll; s_nll_base += nll_base;
            const double pd = exp(-nll) - exp(-nll_base);
            s_pd2 += pd * pd;
            same += imax == imax_b; ++cnt;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  chunk %d: mean KLD %.6f, same top %.2f%%  (%.1f tok/s so far)\n", ch, c_kld / nscore, 100.0 * c_same / nscore,
               (ch + 1) * (n_ctx - 1) / s);
        fflush(stdout);
    }
    std::vector<double> sk = klds;
    std::sort(sk.begin(), sk.end());
    double mean = 0, m2 = 0;
    for (double k : klds) { mean += k; m2 += k * k; }
    mean /= cnt; m2 /= cnt;
    const double err = sqrt(std::max(0.0, m2 - mean * mean) / (cnt - 1));
    printf("RESULT positions %ld\n", cnt);
    printf("  Mean KLD: %.6f +- %.6f\n  Median KLD: %.6f\n  99.0%% KLD: %.6f\n  Maximum KLD: %.6f\n", mean, err, sk[cnt / 2],
           sk[(size_t) (0.99 * (cnt - 1))], sk.back());
    printf("  Same top p: %.3f %%\n  PPL(ours) %.4f  PPL(base) %.4f  RMS dp %.4f %%\n", 100.0 * same / cnt, exp(s_nll / cnt),
           exp(s_nll_base / cnt), 100.0 * sqrt(s_pd2 / cnt));
    if (save) { sv.close(); printf("saved our log-probs as a base: %s\n", save); }
    const bool pass = mean <= 0.01 && (double) same / cnt >= 0.95;
    printf("KLD GATE %s (mean <= 0.01, same top >= 95%%)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 2;
}
