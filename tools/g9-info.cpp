// g9-info MODEL.gguf [--keys] [--tensors] [--layouts] [--fit [GB]]: config from metadata, type histogram, kernel coverage.
// --fit [GB]: the VRAM fit check's figures on the CPU (weights, buffers, KV a token, MTP head as the engine would load it)
//   and the most context that fits in GB free, as g9-server with one slot (default 16 GiB less 0.2 GB, as ruby pull: an
//   estimate of a 16 GB card's free memory).
// --layouts: one tab-separated line per matrix the engine uploads, with the layout it picks (input for kernel tuning):
//   M name type_id type K N n_mat used visits role layout ktype glu
// type_id / type: the GGUF type; K: row length; N: rows a matrix; n_mat: matrices (experts) in the tensor;
// used: matrices a decoded token multiplies (n_expert_used for an expert stack, else 1); visits: times a decoded token
// runs the block (Inkling's loop core: loop_count); role: trunk | head | mtp (nextn blocks: loaded with MTP only);
// layout: row | r4 (ROW + R4 repack) | v4 | raw (raw rows, not a matvec: the fused GDN alpha / beta) | none;
// ktype: the kernel's type id (R4: ruby pseudo types); glu: 1 on ffn_gate / ffn_up when single-token decode runs
// the pair as one fused gate + up + SWIGLU kernel (mv_q8_glu), else 0. G9_LAYOUT / G9_R4 / G9_NO_FUSE apply as in
// the engine; a tune table (G9_TUNE) is not loaded, so tuned kernel choices are not shown. One card, no split.
// No GPU needed.
// --fit-sim CARDS [--ram GIB] [--pin GIB] [--slots N] [--ctx N] [--mtp FILE] [--kv q8_0]: fit_qwen_ctx's own decision (expert
//   tier, expert cache, hybrid, layer split K, context) for a machine that is not here, on the CPU: CARDS the cards' sizes in
//   GiB ("16", "16,16": two cards are a layer split, G9_SPLIT=0,1), --ram the RAM (GiB, default 32; 4 of it for the OS), --pin
//   the GPU-mapped cap (GiB, the kernel's ttm pages_limit: default half the RAM). A card starts with its size less 0.2 GB
//   free. Then the expert cache each card would get (an estimate). One machine a run: G9_EXP_HOST / G9_SPLIT are set here.
#include "gguf_file.h"
#include "config.h"
#include "../src/models/nemotron-cascade3/cascade.h"
#include "planner.h"
#include "repack.h"
#include "model.h"
#include "mv.h"
#include "qwen35.h"
#include "inkling.h"
#include "glimmer.h"
#include "nemochonk.h"
#include "fit.h"
#include "mtp_head.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <stdexcept>

using namespace g9;

static int block_of(const std::string & n) {   // blk.<i>. -> i, else -1
    if (n.rfind("blk.", 0) != 0) return -1;
    return atoi(n.c_str() + 4);
}

// is_mat of the engine that runs mc (Weights::load)
static bool engine_mat(const ModelConfig & mc, const TensorInfo & t) {
    if (mc.arch == Arch::QWEN35) return qwen35_is_mat(t, mc.qwen.qwen4);
    if (mc.arch == Arch::GLIMMER) return glimmer_is_mat(t);
    if (mc.arch == Arch::INKLING) return inkling_is_mat(t);
    return false;
}

static void layouts(const GGUFFile & f, const ModelConfig & mc) {
    const bool qwen = mc.arch == Arch::QWEN35 || mc.arch == Arch::GLIMMER;   // Glimmer: dense, one visit a block
    std::map<int, int> visits;   // block -> evaluations a token
    if (!qwen) for (int b : mc.ink.eval_block()) visits[b]++;
    const bool tied = f.find("output.weight") == nullptr;
    const int used = qwen ? (mc.qwen.moe ? mc.qwen.n_expert_used : 1) : mc.ink.n_expert_used;
    printf("# arch %s tied %d n_expert_used %d\n", mc.arch == Arch::GLIMMER ? "muse-glimmer" : qwen ? (mc.qwen.qwen4 ? "qwen4" : "qwen35") : "inkling",
           tied ? 1 : 0, used);
    std::map<std::string, V4Layout> L;
    std::vector<const TensorInfo *> mats;
    for (auto & t : f.tensors()) {
        if (!engine_mat(mc, t)) continue;
        if (t.name == "token_embd.weight" && (!qwen || !tied)) continue;   // looked up on the host, not a matvec
        if (t.name == "per_layer_token_embd.weight") continue;            // Qwen4 n-gram table: host mmap, not a matvec
        mats.push_back(&t);
        try { L[t.name] = weight_layout(t); } catch (std::exception &) {}
    }
    for (const TensorInfo * tp : mats) {
        const TensorInfo & t = *tp;
        const int b = block_of(t.name);
        const char * role = b < 0 ? "head" : mc.arch == Arch::QWEN35 && b >= mc.qwen.n_layer ? "mtp" : "trunk";
        const int64_t n_mat = t.ne[2] * t.ne[3];
        const int vis = b < 0 || qwen ? 1 : visits.count(b) ? visits[b] : 0;
        const char * lay = "none";
        int kt = (int) t.type, glu = 0;
        auto it = L.find(t.name);
        if (it != L.end()) {
            const V4Layout & l = it->second;
            lay = !l.row ? "v4" : l.r4 ? "r4" : row_possible(l.type, t.ne[0], n_mat) ? "row" : "raw";
            kt = row_kernel_type(l);
            if (qwen && b >= 0) {
                const bool up = t.name.find("ffn_up.weight") != std::string::npos, gate = t.name.find("ffn_gate.weight") != std::string::npos;
                if (up || gate) {
                    const std::string pre = t.name.substr(0, t.name.rfind(up ? "ffn_up" : "ffn_gate"));
                    auto u = L.find(pre + "ffn_up.weight"), g = L.find(pre + "ffn_gate.weight");
                    if (u != L.end() && g != L.end()) glu = mv_q8_glu_ok(DevMat{u->second, nullptr}, DevMat{g->second, nullptr}) ? 1 : 0;
                }
            }
        }
        printf("M\t%s\t%d\t%s\t%lld\t%lld\t%lld\t%d\t%d\t%s\t%s\t%d\t%d\n", t.name.c_str(), (int) t.type, type_name(t.type),
               (long long) t.ne[0], (long long) t.ne[1], (long long) n_mat, n_mat > 1 ? used : 1, vis, role, lay, kt, glu);
    }
}

// the fit check's figures without a card (fit.cpp): f16 and q8_0 KV, MTP as the engine would pick it
static void fit_report(const char * path, const GGUFFile & f, const QwenConfig & c, double gb_free) {
    const MtpHead hd = resolve_mtp_head(path, f, c, "");
    const bool mtp = c.has_mtp || !hd.path.empty();
    const size_t fr = (size_t) (gb_free * 1e9);
    printf("  fit (estimate: the engine's own formula, g9-server with one slot, %.2f GB free): MTP head %s\n", gb_free,
           !hd.path.empty() ? hd.path.c_str() : c.has_mtp ? "built-in" : "none");
    for (int q8 = 0; q8 < 2; ++q8)
        for (int m = mtp ? 1 : 0; m >= 0; --m) {
            FitPlan p = fit_qwen_est(f, c, m != 0, q8 != 0, 4, m ? hd.path : std::string(), 0, c.n_layer, true);   // g9-server, one slot: 4 checkpoints
            p.free = fr;
            printf("    %s KV, MTP %s: weights %.2f GB + buffers %.2f GB + KV %.1f KiB a token: most that fits --ctx %d\n",
                   q8 ? "q8_0" : "f16 ", m ? "on " : "off", p.weights / 1e9, (p.fixed + p.per_slot) / 1e9, (p.per_token + p.per_token_all) / 1024.0,
                   p.max_ctx(1));
        }
}

// Glimmer: one card, then each rank of the tensor split (G9_TSPLIT=a,b), f16 KV, the default prefill chunk, no taps and 5
// (DFlash2's target_layers)
// one line in fit_report's form: a model with one f16 sequence (Cascade-3, NemoChonk)
static void fit_line(FitPlan p, const char * mtp, int trained, double gb_free) {
    p.free = size_t(gb_free * 1e9);
    printf("    f16  KV, MTP %s: weights %.2f GB + buffers %.2f GB + KV %.1f KiB a token: most that fits --ctx %d\n", mtp, p.weights / 1e9,
           (p.fixed + p.per_slot) / 1e9, p.per_token / 1024.0, std::min(p.max_ctx(1), trained));
}
static void fit_report_glimmer(const GGUFFile & f, const GlimmerConfig & c, double gb_free) {
    const size_t fr = (size_t) (gb_free * 1e9);
    const int chunk = GlimmerOptions().prefill_chunk;
    printf("  fit (estimate: the engine's own formula, one sequence, %.2f GB free a card, prefill chunk %d):\n", gb_free, chunk);
    for (int taps : {0, 5})
        for (int rank = -1; rank < 2; ++rank) {
            FitPlan p = fit_glimmer_est(f, c, chunk, taps, rank);
            p.free = fr;
            printf("    %-22s %d taps: weights %.2f GB + buffers %.2f GB + KV %.1f KiB a token: most that fits --ctx %d\n",
                   rank < 0 ? "one card," : rank == 0 ? "G9_TSPLIT rank 0 (head)," : "G9_TSPLIT rank 1,", taps, p.weights / 1e9,
                   (p.fixed + p.per_slot) / 1e9, (p.per_token + p.per_token_all) / 1024.0, std::min(p.max_ctx(1), c.n_ctx_train));
        }
}

// one card's expert cache as ExpertOffload::xc_init would size it (estimate): what the fit left free at the load, the
// engine's margins (SPARE + MISC are not allocated) back, less xc_init's reserve as g9-server sets it (1024 + 512 MB +
// the VRAM checkpoints, G9_EXP_RESERVE_AUTO); C experts in each host layer
static void sim_cache(const GGUFFile & f, const QwenConfig & c, const FitPlan & p, int ctx, int slots, int lo, int hi, int card) {
    size_t per = 0, host = 0;
    int nl = 0;
    for (auto & t : f.tensors()) {
        if (t.name.rfind("blk.", 0) != 0 || !exp_host(t.name)) continue;
        const int il = atoi(t.name.c_str() + 4);
        if (il < lo || il >= hi) continue;
        try { per += weight_layout(t).mat_bytes; host += t.nbytes; } catch (std::exception &) {}
        nl += t.name.find("ffn_down_exps") != std::string::npos;
    }
    if (!nl) { printf("  card %d: every routed expert of its layers in VRAM\n", card); return; }
    const char * ce = getenv("G9_EXP_CACHE");
    const bool cache = ce && atoi(ce);
    const int n_recr = c.n_layer - c.n_attn_layers();
    const double st = (double) c.gdn_state_bytes() + (double) std::max(0, n_recr) * c.conv_dim() * (c.ssm_conv - 1) * 4;
    const double res = (1024.0 + 512.0) * 1048576.0 + (double) slots * std::max(1, 4 / slots) * st, left = (double) p.free - (double) p.need(ctx, slots) + (512.0 + 384.0) * 1048576.0;
    const double budget = std::max(0.0, left - res);
    const int C = cache && budget > per ? (int) std::min<double>((budget - per) / per, c.n_expert) : 0;
    printf("  card %d: %d layers' routed experts in pinned host RAM (%.1f GB); %s\n", card, nl, host / 1e9,
           cache ? "" : "no expert cache (whole layers read over PCIe)");
    if (cache)
        printf("  card %d: expert cache (estimate): %d of %d experts a host layer in VRAM (%.1f GB; %.1f GB free after the load less the %.1f GB reserve)\n",
               card, C, c.n_expert, C * (double) per / 1e9, budget / 1e9, res / 1e9);
}

static int fit_sim(const char * path, int argc, char ** argv) {
    std::vector<double> cards;
    double ram = 32, pin = -1;
    int slots = 1, ctx = 262144;
    bool ctx_given = false, kv_q8 = false;
    std::string mtp;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
        if (a == "--fit-sim") { for (const char * q = next(); *q;) { char * e; cards.push_back(strtod(q, &e)); q = *e == ',' ? e + 1 : e; if (e == q && *q) break; } }
        else if (a == "--ram") ram = atof(next());
        else if (a == "--pin") pin = atof(next());
        else if (a == "--slots") slots = std::max(1, atoi(next()));
        else if (a == "--ctx") { ctx = atoi(next()); ctx_given = true; }
        else if (a == "--mtp") mtp = next();
        else if (a == "--kv") kv_q8 = std::string(next()) == "q8_0";
    }
    if (cards.empty() || cards.size() > 2) throw std::runtime_error("--fit-sim wants one or two card sizes in GiB (16 or 16,16)");
    if (pin < 0) pin = ram / 2;
    FitSim sim;
    for (double g : cards) { sim.total.push_back((size_t) (g * 1073741824.0)); sim.free.push_back((size_t) (g * 1073741824.0 - 0.2e9)); }
    sim.ram_gib = ram; sim.pin_gib = pin;
    fit_sim_set(&sim);
    if (cards.size() == 2) setenv("G9_SPLIT", "0,1", 1);
    GGUFFile f;
    f.open(path);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::QWEN35) throw std::runtime_error("--fit-sim: Qwen models only");
    const QwenConfig & c = mc.qwen;
    const bool m = !mtp.empty() && mtp != "0";
    const int ck = std::max(1, 4 / slots);   // g9-server: VRAM checkpoints a slot
    printf("fit-sim: %s\n  cards", path);
    for (double g : cards) printf(" %g GiB", g);
    printf(" (%s), RAM %g GiB, GPU-mapped cap %g GiB, %d slot%s, KV %s, MTP %s, ctx %s\n", cards.size() == 2 ? "layer split" : "one card", ram, pin,
           slots, slots > 1 ? "s" : "", kv_q8 ? "q8_0" : "f16", m ? mtp.c_str() : "off", ctx_given ? std::to_string(ctx).c_str() : "default");
    fflush(stdout);
    int got = 0;
    try { got = fit_qwen_ctx(f, c, m, kv_q8, ck, m ? mtp : std::string(), ctx, ctx_given, slots, path); }
    catch (std::exception & e) { fflush(stderr); printf("  verdict: DOES NOT FIT\n  error: %s\n", e.what()); return 2; }
    fflush(stderr);
    const char * eh = getenv("G9_EXP_HOST");
    printf("  verdict: FITS, ctx %d%s; G9_SPLIT=%s G9_EXP_HOST=%s G9_EXP_CACHE=%s\n", got, slots > 1 ? " a slot" : "",
           getenv("G9_SPLIT") ? getenv("G9_SPLIT") : "-", eh && *eh ? eh : "-", getenv("G9_EXP_CACHE") ? getenv("G9_EXP_CACHE") : "-");
    if (cards.size() == 1) {
        const FitPlan p = fit_qwen(f, c, m, kv_q8, ck, m ? mtp : std::string());
        printf("  pinned host RAM: %.1f GB of experts; RAM in use about %.1f GB (with 3 GiB for the process and 4 GiB for the OS)\n", p.host / 1e9,
               (p.host + (7.0 * 1073741824.0)) / 1e9);
        sim_cache(f, c, p, got, slots, 0, c.n_layer, 0);
    } else {
        int a = 0, b = 1, k = 0;
        sscanf(getenv("G9_SPLIT"), "%d,%d:%d", &a, &b, &k);
        const FitPlan pf = fit_qwen_part(f, c, m, kv_q8, ck, m ? mtp : std::string(), 0, k, false, 0);
        const FitPlan ph = fit_qwen_part(f, c, m, kv_q8, ck, m ? mtp : std::string(), k, c.n_layer, true, 1);
        printf("  pinned host RAM: %.1f GB of experts; RAM in use about %.1f GB (with 3 GiB for the process and 4 GiB for the OS)\n", (pf.host + ph.host) / 1e9,
               (pf.host + ph.host + 7.0 * 1073741824.0) / 1e9);
        sim_cache(f, c, pf, got, slots, 0, k, 0);
        sim_cache(f, c, ph, got, slots, k, c.n_layer, 1);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-info MODEL.gguf [--keys] [--tensors] [--layouts] [--fit [GB]] [--fit-sim CARDS ...]\n"); return 1; }
    for (int i = 2; i < argc; ++i)
        if (!strcmp(argv[i], "--fit-sim")) {
            try { return fit_sim(argv[1], argc, argv); }
            catch (std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
        }
    bool keys = false, tens = false, lays = false, fit = false;
    double fit_gb = 16.0 * 1.073741824 - 0.2;   // as ruby pull: the card less 0.2 GB
    for (int i = 2; i < argc; ++i) {
        keys |= !strcmp(argv[i], "--keys"); tens |= !strcmp(argv[i], "--tensors"); lays |= !strcmp(argv[i], "--layouts");
        if (!strcmp(argv[i], "--fit")) { fit = true; if (i + 1 < argc && atof(argv[i + 1]) > 0) fit_gb = atof(argv[++i]); }
    }
    try {
        GGUFFile f;
        f.open(argv[1]);
        if (lays) {
            ModelConfig lm = load_config(f);
            if (lm.arch == Arch::NEMOTRON) {
                printf("%s: tensor layouts are not classified (%s)\n", f.arch().c_str(),
                       Cascade::matches(lm) ? "Cascade-3 uses packed projections and native embedding rows" : "unknown Nemotron geometry");
                return 0;
            }
            if (lm.arch == Arch::NEMOCHONK) {
                printf("# arch nemochonk tied 0 n_expert_used %d\n", lm.nemo.active_experts);
                for (const auto & w : plan_nemochonk_weights(f, lm.nemo)) {
                    const auto & t = *w.tensor;
                    const auto & mat = w.layout;
                    if (!mat.blck) continue;
                    const int b = block_of(t.name);
                    const char * role = b < 0 ? "head" : b >= lm.nemo.layers ? "mtp" : "trunk";
                    printf("M\t%s\t%d\t%s\t%lld\t%lld\t%lld\t%d\t1\t%s\tv4\t%d\t0\n",
                           t.name.c_str(), int(t.type), type_name(t.type), (long long) mat.K, (long long) mat.N,
                           (long long) mat.n_mat, mat.n_mat > 1 ? lm.nemo.active_experts : 1, role, int(mat.type));
                }
                return 0;
            }
            layouts(f, lm); return 0;
        }
        printf("%s\n  arch %s, %zu tensors, %.2f GB\n", f.path().c_str(), f.arch().c_str(), f.tensors().size(), f.file_size() / 1e9);
        for (auto & m : f.missing_files()) printf("  not found: %s (the Qwen4 n-gram table is looked for at load: G9_PLE)\n", m.c_str());
        if (keys) for (auto & k : f.keys()) if (k.rfind("tokenizer.", 0) != 0) printf("  %s = %s\n", k.c_str(), f.describe(k).c_str());
        ModelConfig mc = load_config(f);
        printf("%s\n", mc.summary().c_str());
        std::map<std::string, std::pair<size_t, int>> hist;
        size_t total = 0, unsup = 0, gap = 0;
        const bool qwen = mc.arch == Arch::QWEN35;
        for (auto & t : f.tensors()) {
            auto & h = hist[type_name(t.type)];
            h.first += t.nbytes; h.second++; total += t.nbytes;
            const bool mat = t.n_dims >= 2;
            std::string note;
            if (mat) {
                try { v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]); }
                catch (std::exception & e) { note = e.what(); unsup += t.nbytes; }
            }
            // a matrix the engine uploads (not the host-side embeddings): decode and prefill kernels (model.h)
            if (note.empty() && engine_mat(mc, t) && t.name != "per_layer_token_embd.weight" &&
                t.name != "token_embd.weight") {
                note = matrix_kernel_gap(t, qwen ? qwen35_prefill_route : nullptr);   // what this engine would actually refuse
                if (!note.empty()) gap += t.nbytes;
            }
            if (tens || !note.empty())
                printf("  %-40s %-8s [%lld, %lld, %lld] %zu %s\n", t.name.c_str(), type_name(t.type), (long long) t.ne[0], (long long) t.ne[1],
                       (long long) t.ne[2], t.nbytes, note.c_str());
        }
        printf("  types:");
        for (auto & [k, v] : hist) printf(" %s %.1f%% (%d)", k.c_str(), 100.0 * v.first / total, v.second);
        printf("\n  matrices without a v4 layout: %.3f GB\n", unsup / 1e9);
        printf("  matrices without a decode or prefill kernel: %.3f GB%s\n", gap / 1e9, gap ? " (Qwen: the load stops, G9_LOAD_CHECK; else the first prompt fails)" : "");
        if (fit) {
            if (Cascade::matches(mc)) {
                fit_line(Cascade::fit(f, mc, false), "off", mc.qwen.n_ctx_train, fit_gb);
            } else if (qwen || mc.arch == Arch::NEMOTRON) fit_report(argv[1], f, mc.qwen, fit_gb);
            else if (mc.arch == Arch::GLIMMER) fit_report_glimmer(f, mc.glim, fit_gb);
        }
        if (fit && mc.arch == Arch::NEMOCHONK) {
            const std::string head = NemoChonk::find_draft(argv[1], mc.nemo, "");
            fit_line(NemoChonk::fit(f, mc.nemo, "", false), "off", mc.nemo.max_ctx, fit_gb);
            if (!head.empty()) fit_line(NemoChonk::fit(f, mc.nemo, head, false), "on ", mc.nemo.max_ctx, fit_gb);
        }
    } catch (std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
