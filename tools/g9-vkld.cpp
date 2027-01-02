// g9-vkld MODEL.gguf MMPROJ.gguf CASES.txt REF.vref [--ref] [-n N] [--ctx N] [--threads N] [--ubatch N]
// Qwen (qwen35), Gemma 4 and Inkling 2 Mini files. G9_VKLD_ZERO=1: the control, every picture row set to zero.
// The image-input quality gate against llama.cpp. CASES.txt: one case a line, "IMG[,IMG...]<TAB>PROMPT" (the images
// go before the prompt in one user turn; thinking off).
// --ref: llama.cpp (vendored, CPU) runs every case with its own mtmd evaluation (encoder, positions, chunking),
//        greedy-generates N tokens and writes their logits to REF.vref.
// else:  Ruby (our prefill_embd / decode, the same CPU encoder) runs every case, teacher-forced on the reference's
//        tokens (a .mp4 / .webm / .mkv / .avi / .mov file is read as a video), and reports KLD(llama.cpp || Ruby) and same-top over those positions, per case and overall.
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "gemma4.h"
#include "inkling.h"
#include "text.h"
#include "vision.h"
#include "chat.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace g9;
using clk = std::chrono::steady_clock;

struct Case { std::vector<std::string> images, files; std::string prompt; };

static std::string slurp(const std::string & f) {
    std::ifstream in(f, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + f);
    std::stringstream ss; ss << in.rdbuf(); return ss.str();
}

static std::vector<Case> load_cases(const std::string & path) {
    std::vector<Case> cs;
    std::ifstream in(path);
    std::string line;
    const std::string dir = path.find('/') == std::string::npos ? "" : path.substr(0, path.rfind('/') + 1);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) throw std::runtime_error("case line without a tab: " + line);
        Case c;
        std::stringstream ss(line.substr(0, tab));
        std::string f;
        while (std::getline(ss, f, ',')) { c.files.push_back(f); c.images.push_back(slurp(f[0] == '/' ? f : dir + f)); }
        c.prompt = line.substr(tab + 1);
        cs.push_back(c);
    }
    return cs;
}

// a video file (by its name) is laid out by Ruby's video path at mtmd's own sampling, 2 fps and up to 768 frames
static std::vector<VisionMedia> case_media(const Case & c) {
    std::vector<VisionMedia> media;
    for (size_t k = 0; k < c.images.size(); ++k) {
        const std::string & fn = c.files[k];
        const size_t dot = fn.rfind('.');
        const std::string ext = dot == std::string::npos ? "" : fn.substr(dot + 1);
        VisionMedia vm;
        vm.bytes = c.images[k];
        vm.video = ext == "mp4" || ext == "webm" || ext == "mkv" || ext == "avi" || ext == "mov";
        vm.vo.fps = 2.0f; vm.vo.max_frames = 768;
        media.push_back(std::move(vm));
    }
    return media;
}

static common_chat_params case_params(const Text & tx, const Vision & vis, const Case & c) {
    std::string content;
    for (size_t i = 0; i < c.images.size(); ++i) content += vis.marker();
    content += c.prompt;
    return tx.chat_params({{"user", content}}, true, false);
}

static int run(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: g9-vkld MODEL.gguf MMPROJ.gguf CASES.txt REF.vref [--ref] [-n N] [--ctx N] [--threads N] [--ubatch N]\n"); return 1; }
    bool ref = false;
    int n_gen = 64, n_ctx = 8192, n_ub = 2048, nth = (int) std::thread::hardware_concurrency();
    for (int i = 5; i < argc; ++i) {
        if (!strcmp(argv[i], "--ref")) ref = true;
        else if (!strcmp(argv[i], "-n")) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx")) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ubatch")) n_ub = atoi(argv[++i]);   // the reference's batch: another one gives the noise floor
        else if (!strcmp(argv[i], "--threads")) nth = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config_or_exit(f, "g9-vkld");
    if (mc.arch != Arch::QWEN35 && mc.arch != Arch::GEMMA4 && mc.arch != Arch::INKLING) {
        fprintf(stderr, "g9-vkld: Qwen, Gemma 4 and Inkling models only (this file is %s)\n", f.arch().c_str());
        return 1;
    }
    const std::vector<Case> cases = load_cases(argv[3]);
    Text tx(argv[1]);
    const int V = tx.n_vocab();

    if (ref) {   // ---- llama.cpp reference (CPU)
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) { fprintf(stderr, "g9-vkld: llama.cpp could not load %s\n", argv[1]); return 1; }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx; cp.n_batch = 2048; cp.n_ubatch = n_ub; cp.n_threads = nth; cp.n_threads_batch = nth;
        Vision vis(argv[2], model, nth);
        std::ofstream out(argv[4], std::ios::binary);
        out.write("g9vref01", 8);
        const int32_t nc = (int32_t) cases.size();
        out.write((const char *) &nc, 4); out.write((const char *) &V, 4);
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            llama_context * lctx = llama_init_from_model(model, cp);
            if (!lctx) { fprintf(stderr, "g9-vkld: no llama context\n"); return 1; }
            const auto p = case_params(tx, vis, cases[ci]);
            mtmd_input_chunks * ch = vis.chunks(p, case_media(cases[ci]));
            const size_t n_prompt = mtmd_helper_get_n_tokens(ch);
            const auto t0 = clk::now();
            llama_pos np = 0;
            if (mtmd_helper_eval_chunks(vis.ctx(), lctx, ch, 0, 0, cp.n_batch, true, &np) != 0) { fprintf(stderr, "g9-vkld: eval failed\n"); return 1; }
            mtmd_input_chunks_free(ch);
            const double tp = std::chrono::duration<double>(clk::now() - t0).count();
            std::vector<int32_t> toks;
            std::vector<float> rows;
            for (int i = 0; i < n_gen; ++i) {
                const float * lg = llama_get_logits_ith(lctx, -1);
                rows.insert(rows.end(), lg, lg + V);
                int32_t t = (int32_t) (std::max_element(lg, lg + V) - lg);
                toks.push_back(t);
                if (tx.is_eog(t)) break;
                llama_batch b = llama_batch_get_one(&toks.back(), 1);
                if (llama_decode(lctx, b) != 0) { fprintf(stderr, "g9-vkld: decode failed\n"); return 1; }
            }
            const int32_t n = (int32_t) toks.size(), npr = (int32_t) n_prompt;
            out.write((const char *) &npr, 4); out.write((const char *) &n, 4);
            out.write((const char *) toks.data(), (size_t) n * 4);
            out.write((const char *) rows.data(), rows.size() * 4);
            std::string txt;
            for (int32_t t : toks) txt += tx.piece(t);
            fprintf(stderr, "ref case %zu: %zu prompt tokens (positions %d), prefill %.1f s, %d tokens: %.80s\n", ci, n_prompt, (int) np, tp, n,
                    txt.c_str());
            llama_free(lctx);
        }
        llama_model_free(model);
        return 0;
    }

    // ---- Ruby vs the reference
    std::ifstream in(argv[4], std::ios::binary);
    char magic[9] = {0};
    in.read(magic, 8);
    int32_t nc = 0, rv = 0;
    in.read((char *) &nc, 4); in.read((char *) &rv, 4);
    if (!in || strcmp(magic, "g9vref01") || nc != (int32_t) cases.size() || rv != V) { fprintf(stderr, "g9-vkld: %s does not match the cases / vocab\n", argv[4]); return 1; }
    // one engine a family: text tokens, a picture's rows, the logits of the last position, one more token
    std::unique_ptr<Qwen35> q;
    std::unique_ptr<Gemma4> g;
    std::unique_ptr<Inkling> k;
    int n_embd = 0;
    if (mc.arch == Arch::QWEN35) { QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = false; q = std::make_unique<Qwen35>(f, mc.qwen, o); n_embd = mc.qwen.n_embd; }
    else if (mc.arch == Arch::GEMMA4) { g = std::make_unique<Gemma4>(f, mc.gemma, n_ctx); n_embd = mc.gemma.n_embd; }
    else { InkOptions o; o.n_ctx = n_ctx; k = std::make_unique<Inkling>(f, mc.ink, o); n_embd = mc.ink.n_embd; }
    const int nv = q ? V : g ? g->n_vocab() : k->n_vocab();
    if (nv > V) { fprintf(stderr, "g9-vkld: the engine has %d logits, the reference %d\n", nv, V); return 1; }
    const bool zero = getenv("G9_VKLD_ZERO") && atoi(getenv("G9_VKLD_ZERO"));   // the control: every picture row set to zero, the gate must fail
    Vision vis(argv[2], tx, nth);
    fprintf(stderr, "g9-vkld: picture encoder on the %s\n", vis.encoder_backend());
    std::vector<float> row(V);
    const float * lg = nullptr;
    auto read_row = [&] {
        std::fill(row.begin(), row.end(), -1e30f);   // logits the engine does not return (padding)
        if (q) {
            G9_CK(hipStreamSynchronize(q->stream()));   // the engine's stream is non-blocking: wait before reading
            G9_CK(hipMemcpy(row.data(), lg, (size_t) V * 4, hipMemcpyDeviceToHost));
        } else if (g) g->logits_to_host(row.data());
        else k->logits_to_host(row.data());
    };
    double sk = 0, sk2 = 0; long nk = 0, same = 0;
    std::vector<double> all;
    for (int ci = 0; ci < nc; ++ci) {
        int32_t npr = 0, n = 0;
        in.read((char *) &npr, 4); in.read((char *) &n, 4);
        std::vector<int32_t> toks(n);
        std::vector<float> rows((size_t) n * V);
        in.read((char *) toks.data(), (size_t) n * 4);
        in.read((char *) rows.data(), rows.size() * 4);
        if (q) q->reset(); else if (g) g->reset(); else k->reset();
        const auto p = case_params(tx, vis, cases[ci]);
        const std::vector<VisionMedia> media = case_media(cases[ci]);
        auto segs = vis.segments(p, media, n_embd);
        if (zero) for (auto & sg : segs) if (sg.image) std::fill(sg.embd.begin(), sg.embd.end(), 0.0f);
        int ntok = 0;
        for (auto & s : segs) {
            const int ns = s.image ? s.nx * s.ny : (int) s.toks.size();
            if (!ns) continue;
            if (q) lg = s.image ? q->prefill_embd(s.embd.data(), s.nx, s.ny, false) : q->prefill(s.toks.data(), ns, false);
            else if (g) {
                if (s.image) {   // a picture is read in one pass
                    if (!s.seq || ns > Gemma4::chunk) { fprintf(stderr, "g9-vkld: case %d: a picture of %d rows\n", ci, ns); return 1; }
                    g->read_rows(s.embd.data(), ns, true);
                } else for (int a = 0; a < ns; a += Gemma4::chunk) g->read(s.toks.data() + a, std::min((int) Gemma4::chunk, ns - a), true);
            } else {
                const int U = k->n_ubatch();
                std::vector<int> zero(U, 0);
                std::vector<const float *> rp(U);
                for (int a = 0; a < ns; a += U) {
                    const int m = std::min(U, ns - a);
                    if (s.image) {
                        for (int t = 0; t < m; ++t) rp[t] = s.embd.data() + (size_t) (a + t) * n_embd;
                        k->forward_rows(zero.data(), rp.data(), m);
                    } else k->forward(s.toks.data() + a, m, false);
                }
            }
            ntok += ns;
        }
        if (ntok != npr) { fprintf(stderr, "g9-vkld: case %d: %d prompt tokens, the reference had %d\n", ci, ntok, npr); return 1; }
        double ck = 0; int cs = 0;
        for (int i = 0; i < n; ++i) {
            read_row();
            const float * r = rows.data() + (size_t) i * V;
            const float mr = *std::max_element(r, r + V), mo = *std::max_element(row.begin(), row.end());
            double zr = 0, zo = 0;
            for (int k = 0; k < V; ++k) { zr += std::exp((double) r[k] - mr); zo += std::exp((double) row[k] - mo); }
            const double lzr = std::log(zr), lzo = std::log(zo);
            double kl = 0;
            for (int k = 0; k < V; ++k) {
                const double lp = r[k] - mr - lzr, lq = row[k] - mo - lzo;
                kl += std::exp(lp) * (lp - lq);
            }
            kl = std::max(0.0, kl);
            const int tr = (int) (std::max_element(r, r + V) - r), to = (int) (std::max_element(row.begin(), row.end()) - row.begin());
            ck += kl; cs += tr == to;
            sk += kl; sk2 += kl * kl; ++nk; same += tr == to; all.push_back(kl);
            if (i + 1 < n) {
                if (q) lg = q->decode(toks[i]);
                else if (g) g->decode(toks[i]);
                else k->decode(toks[i]);
            }
        }
        std::string fl;
        for (auto & x : cases[ci].files) fl += (fl.empty() ? "" : ",") + x;
        printf("case %d (%s): %d prompt tokens, %d positions, mean KLD %.6f, same top %.1f %%\n", ci, fl.c_str(), npr, n, ck / std::max(1, n),
               100.0 * cs / std::max(1, n));
    }
    std::sort(all.begin(), all.end());
    const double mean = sk / std::max(1L, nk), sd = nk > 1 ? std::sqrt(std::max(0.0, sk2 / nk - mean * mean) / (nk - 1)) : 0;
    const double st = 100.0 * same / std::max(1L, nk);
    printf("Mean KLD: %.6f +- %.6f   median %.6f   p99 %.6f   max %.6f   Same top p: %.3f %% (%ld positions)   IMAGE KLD GATE %s (mean <= 0.01, same top >= 95%%)\n",
           mean, sd, all.empty() ? 0 : all[all.size() / 2], all.empty() ? 0 : all[std::min(all.size() - 1, all.size() * 99 / 100)],
           all.empty() ? 0 : all.back(), st, nk, mean <= 0.01 && st >= 95.0 ? "PASS" : "FAIL");
    return 0;
}


// Nothing in this tool may end the process with an uncaught exception: a file it cannot run is a clean exit 1.
int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-vkld: %s\n", e.what());
        return 1;
    }
}
