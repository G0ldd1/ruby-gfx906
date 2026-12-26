#include "fit.h"
#include "flint.h"
#include "glimmer.h"
#include "glimmer_ts.h"
#include "device.h"
#include "mv.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

static constexpr size_t MB = 1u << 20;
static constexpr int CHUNK = 1024;               // QwenOptions::prefill_chunk default
static constexpr size_t SPARE = 512 * MB;        // safety margin (measured peak: weights + KV + ~2.1 GB at chunk 1024)
static constexpr size_t MISC = 384 * MB;         // logits, split-K partials, top-k, rocBLAS workspace

static double gb(size_t b) { return b / 1e9; }

// audit 2 (split) switches: 0 gives 2.1.2's behaviour
static bool fit_sw(const char * name, bool def) { const char * e = getenv(name); return e && *e ? atoi(e) != 0 : def; }

// the same device eligibility the weight loader enforces: a plan is only for a card this build can run on
static void fit_device_eligible(int dev) {
    std::string why;
    if (!kernels_match_device(dev, why)) throw std::runtime_error("fit: " + why);
}

size_t FitPlan::need(int n_ctx, int n_slots) const {
    return weights + fixed + (size_t) n_ctx * per_token_all + (size_t) n_slots * (per_slot + (size_t) n_ctx * per_token);
}

int FitPlan::max_ctx(int n_slots) const {
    const size_t base = weights + fixed + (size_t) n_slots * per_slot;
    if (base >= free) return 0;
    const size_t per = per_token_all + (size_t) n_slots * per_token;
    return (int) std::min<size_t>(((free - base) / per) / 1024 * 1024, 1 << 22);
}

static size_t mat_bytes(const TensorInfo & t) {
    size_t b;
    const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);   // as Weights::load
    if (raw != GGML_TYPE_COUNT && t.n_dims >= 2) b = row_layout(raw, t.ne[0], t.ne[1], 1).bytes;
    else if (t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos) b = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]).bytes;
    else b = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
    return ((b + 255) & ~(size_t) 255) + 256;
}

FitPlan fit_qwen(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path) {
    return fit_qwen_part(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, 0, c.n_layer, true, -1);
}

FitPlan fit_qwen_part(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                      int lo, int hi, bool head, int dev) {
    FitPlan p = fit_qwen_est(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path, lo, hi, head);
    fit_device_eligible(dev);
    int prev = -1;
    if (dev >= 0) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(dev)); }
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    if (dev >= 0) G9_CK(hipSetDevice(prev));
    return p;
}

CacheCharge cache_charge(int n_blocks, int kv_elements_per_block, int indexer_elements_per_block, int bytes_per_element) {
    CacheCharge cc;
    if (n_blocks <= 0 || bytes_per_element <= 0) return cc;
    cc.kv = (size_t) n_blocks * (size_t) (kv_elements_per_block > 0 ? kv_elements_per_block : 0) * (size_t) bytes_per_element;
    cc.indexer = (size_t) n_blocks * (size_t) (indexer_elements_per_block > 0 ? indexer_elements_per_block : 0) * (size_t) bytes_per_element;
    return cc;
}

FitPlan fit_qwen_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                     int lo, int hi, bool head, const GGUFFile * opened_head) {
    FitPlan p;
    // weights: the same tensors and layouts as Weights::load in the Qwen35 constructor (layer split: blk.<lo..hi-1> here,
    // everything else, the MTP block included, with the head)
    const bool tied = f.find("output.weight") == nullptr;
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight" && !tied) continue;
        if (t.name == "per_layer_token_embd.weight") continue;   // host mmap
        const int il = t.name.rfind("blk.", 0) == 0 ? std::stoi(t.name.substr(4)) : -1;
        if ((!load_mtp || !mtp_path.empty()) && il >= c.n_layer) continue;   // --mtp-file replaces a built-in head
        if (il >= 0 && il < c.n_layer ? (il < lo || il >= hi) : !head) continue;
        p.weights += mat_bytes(t);
    }
    // KV: the attention layers of the trunk here, plus the MTP block when loaded (from this file or --mtp-file)
    int n_attn = 0, n_recr = 0, n_ffn = 0;
    for (int il = lo; il < hi; ++il) (c.is_attn(il) ? n_attn : c.is_recr(il) ? n_recr : n_ffn) += 1;
    if (load_mtp && head && mtp_path.empty()) for (int il = c.n_layer; il < c.n_layer_all; ++il) n_attn += c.is_attn(il);
    if (load_mtp && head && !mtp_path.empty()) {
        GGUFFile local;
        if (!opened_head) local.open(mtp_path);
        const GGUFFile & m = opened_head ? *opened_head : local;
        const std::string pre = "blk." + std::to_string(c.n_layer) + ".";
        for (auto & t : m.tensors()) if (t.name.rfind(pre, 0) == 0) p.weights += mat_bytes(t);
        n_attn += 1;
    }
    const size_t rb = kv_q8 ? 16 + c.head_dim : 2 * c.head_dim;
    const int kvh_trunk = c.kv_heads_total(lo, hi);   // only Attention blocks owe KV; an FFN-only block owes none
    int kvh = kvh_trunk;
    if (load_mtp && head && mtp_path.empty())
        for (int il = c.n_layer; il < c.n_layer_all; ++il) if (c.is_attn(il)) kvh += c.n_head_kv_at(il);   // the built-in head's own block
    if (load_mtp && head && !mtp_path.empty()) {   // the attached head must match the layer it follows, not the widest layer
        GGUFFile h;
        h.open(mtp_path);
        int la = -1;
        for (int il = lo; il < hi; ++il) if (c.is_attn(il)) la = il;
        const int want_kv = la >= 0 ? c.n_head_kv_at(la) : c.n_head_kv;
        const int hk = (int) h.get_int(".attention.head_count_kv", want_kv);
        const int hd = (int) h.get_int(".attention.key_length", c.head_dim);
        if (hk != want_kv || hd != c.head_dim)
            throw std::runtime_error("fit: --mtp-file has " + std::to_string(hk) + " kv heads x " + std::to_string(hd) +
                                     " per head, but the trunk layer it attaches to has " + std::to_string(want_kv) +
                                     " x " + std::to_string(c.head_dim));
        kvh += hk;
    }
    p.per_token = (size_t) kvh * 2 * rb;
    p.per_token_all = (size_t) c.n_head * 4;
    size_t host_slot = 0;
    if (c.qwen4 && c.idx_pool > 0) {   // QSA (qwen4_qsa.inc): pooled indexer keys, scores; raw keys (n_ctx rows, host KV: a ring)
        if (!c.kv_heads_uniform(lo, hi))
            throw std::runtime_error("fit: QSA pools one index per attention layer; the slice mixes kv head counts, which this path cannot charge");
        const char * kh = getenv("G9_KV_HOST");
        const bool host = kh && atoi(kh) != 0;
        const size_t DI = c.idx_dim, P = c.idx_pool, H = 2048;
        const size_t QG = getenv("G9_QSA_QG") ? std::max(5, atoi(getenv("G9_QSA_QG"))) : 64;
        const size_t S = getenv("G9_KV_SLOTS") ? std::max(4096, atoi(getenv("G9_KV_SLOTS"))) : 8192;
        p.per_token += (size_t) n_attn * DI * 2 / P + QG * 4 / P +
                       (host ? 8 / P : cache_charge(n_attn, 0, (int) DI, 2).indexer);   // the same charge the DSA case checks
        p.fixed += std::max((size_t) 65 * QG * c.n_head * (c.head_dim + 2) * 4, (size_t) (kv_q8 || host ? 0 : 512) * c.n_head * 2310 * 4);   // attention partials / the prompt kernels (qwen4_qsread.inc)
        if (host) {
            p.per_token -= (size_t) kvh_trunk * 2 * rb;   // K / V rows in host RAM: the same sum the charge used
            host_slot = (size_t) kvh_trunk * (2 * H + P * S) * rb + (size_t) n_attn * 2 * H * DI * 2;   // ring + cache, raw-key ring (a slot)
        }
    }
    const size_t state = (size_t) n_recr * (c.recr_state_one() + 2 * c.conv_state_one());  // the conv window is kept twice (ping-pong)
    p.per_slot = state * (1 + std::max(0, ckpt_per_slot)) + host_slot;
    // prefill chunk buffers, as sized in the Qwen35 constructor
    const size_t E = c.n_embd, F = c.n_ff, hd = c.head_dim;
    const size_t row = 4 * (6 * E + c.conv_dim() + 2 * c.ssm_inner + 5 * c.n_head * hd + 2 * c.n_head_kv * hd + 3 * F +
                            2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state) + 2 * q8_bytes(std::max<int64_t>(F, 2 * E)) + 2 * (F + 2 * F) +
                       (size_t) c.n_expert_used * c.moe_row_bytes() + c.moe_token_bytes();   // MoE: K expert rows a token
    // the fp16 weight slots of the widest GEMM (dense: gate + up; MoE: the attention / GDN input projections), and the
    // MoE rows' padding (up to 7 an expert)
    const size_t FW = c.moe ? std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * c.n_head * hd}) : F;
    // G9_FIT_QSA (default 1): keep the QSA buffers counted above; 0: overwritten as in 2.1.2 (they were never counted)
    static const bool qsa = !getenv("G9_FIT_QSA") || atoi(getenv("G9_FIT_QSA")) != 0;
    if (!qsa) p.fixed = 0;
    p.fixed += (size_t) CHUNK * row + 2 * (2 * FW * E * 2) + (size_t) 7 * c.n_expert * c.moe_row_bytes() + 512 * MB + SPARE + MISC;
    return p;
}

size_t fit_extra = 0;
int fit_qwen_ctx(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                 int n_ctx, bool ctx_given, int n_slots, const std::string & model_path) {
    const char * sp = getenv("G9_SPLIT");
    const char * ts = getenv("G9_TSPLIT");
    if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) {
        if ((sp && *sp) || (ts && *ts)) throw std::runtime_error("G9_RSPLIT excludes G9_SPLIT and G9_TSPLIT");
        int a = -1, b = -1, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(rs, "%d,%d", &a, &b) != 2 || a == b || a < 0 || b < 0 || a >= nd || b >= nd)
            throw std::runtime_error("G9_RSPLIT requires two distinct visible cards");

        // Both ranks hold every slot. Use the loader's head counts for KV, GDN and scratch.
        // The QSA indexer keys and scores depend on idx_dim/pool, not the KV head count.
        auto p = fit_qwen_est(f, rs_config(c), load_mtp, kv_q8, ckpt_per_slot, mtp_path, 0, c.n_layer, true);
        p.weights += fit_extra;
        // Retain conservative whole weights except for known cuts. Never deduct an unloaded head.
        for (const auto & t : f.tensors()) {
            const int il = t.name.rfind("blk.", 0) == 0 ? std::stoi(t.name.substr(4)) : -1;
            if (il >= c.n_layer && (!load_mtp || !mtp_path.empty())) continue;
            if (t.name == "output.weight" || (!c.moe && il >= 0 && t.n_dims == 2 && t.name.find(".ffn_") != std::string::npos) ||
                (il >= 0 && il < c.n_layer && t.name.find("_exps.weight") != std::string::npos))
                p.weights -= mat_bytes(t) / 2;
        }
        int prev = -1;
        G9_CK(hipGetDevice(&prev));
        try {
            for (int dev : {a, b}) {
                G9_CK(hipSetDevice(dev));
                const size_t avail = device_free_bytes(), total = device_total_bytes();
                fprintf(stderr, "fit: row split card %d: need %zu bytes at ctx %d, %zu free of %zu\n",
                        dev, p.need(n_ctx, n_slots), n_ctx, avail, total);
                if (dev == a || avail < p.free) { p.free = avail; p.total = total; }
            }
        } catch (...) {
            G9_CK(hipSetDevice(prev));
            throw;
        }
        G9_CK(hipSetDevice(prev));
        return fit_ctx(p, n_ctx, ctx_given, n_slots, model_path);
    }
    if (!sp || !*sp || (ts && *ts)) {
        auto p = fit_qwen(f, c, load_mtp, kv_q8, ckpt_per_slot, mtp_path);
        p.weights += fit_extra;
        return fit_ctx(p, n_ctx, ctx_given, n_slots, model_path);
    }
    // layer split: layers [0, K) on card far, the rest and the head on card home. Checkpoints are kept in host RAM
    // (a VRAM copy would cross cards), so none in VRAM. No K: the K that fits the most context (ties: the most even weights).
    int a = -1, b = -1, k = 0, nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    const int n = sscanf(sp, "%d,%d:%d", &a, &b, &k);
    if (n < 2 || a == b || a < 0 || b < 0 || a >= nd || b >= nd)
        throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": want far,home or far,home:K with two of the " + std::to_string(nd) + " visible cards");
    // G9_SPLIT_DFLASH_CHECK (audit2-split finding 3, default 1): the DFlash2 drafter is refused on a layer split; say so
    // here, before both cards load the model (2.1.2: the constructor refused it after the load)
    if (fit_extra > 0 && fit_sw("G9_SPLIT_DFLASH_CHECK", true))
        throw std::runtime_error("--dflash (the DFlash2 drafter) runs on one card or with the row split G9_RSPLIT, not with the layer split G9_SPLIT");
    const int k_lo = std::max(1, c.qwen4 ? c.ple_layer + 1 : 1), k_hi = c.n_layer - 1;
    auto plans = [&](int kk) {
        return std::make_pair(fit_qwen_part(f, c, load_mtp, kv_q8, 0, mtp_path, 0, kk, false, a),
                              fit_qwen_part(f, c, load_mtp, kv_q8, 0, mtp_path, kk, c.n_layer, true, b));
    };
    if (n < 3) {
        int best = -1, best_ctx = -1;
        double best_diff = 0;
        for (int kk = k_lo; kk <= k_hi; ++kk) {
            const auto pp = plans(kk);
            const int mx = std::min(pp.first.max_ctx(n_slots), pp.second.max_ctx(n_slots));
            const double diff = std::abs((double) pp.first.weights - (double) pp.second.weights);
            if (mx > best_ctx || (mx == best_ctx && diff < best_diff)) { best = kk; best_ctx = mx; best_diff = diff; }
        }
        k = best;
        char v[64];
        snprintf(v, sizeof v, "%d,%d:%d", a, b, k);
        setenv("G9_SPLIT", v, 1);   // the Qwen35 constructor reads it
        fprintf(stderr, "fit: layer split: K = %d chosen (G9_SPLIT=%s)\n", k, v);
    } else if (k < k_lo || k > k_hi) {
        throw std::runtime_error("G9_SPLIT=" + std::string(sp) + ": K must be " + std::to_string(k_lo) + " .. " + std::to_string(k_hi));
    }
    const auto pp = plans(k);
    const int mx = std::min(pp.first.max_ctx(n_slots), pp.second.max_ctx(n_slots));
    auto line = [&](const FitPlan & p, int d, const char * what, int ctx) {
        fprintf(stderr, "fit: card %d (%s): weights %.1f GB + buffers %.1f GB + KV %.0f KiB a token x %d tokens: %.1f of %.1f GB free\n", d, what,
                gb(p.weights), gb(p.fixed + (size_t) n_slots * p.per_slot), (p.per_token + p.per_token_all) / 1024.0, ctx, gb(p.need(ctx, n_slots)), gb(p.free));
    };
    if (mx <= 0) {
        line(pp.first, a, "far", 0); line(pp.second, b, "home", 0);
        throw std::runtime_error(model_path + " does not fit on the two cards, not even with a tiny context: a smaller quant is needed.");
    }
    // G9_SPLIT_MIN_CTX (audit2-split finding 1, default 1): one card's floor; 2.1.2 started a split with 1024 tokens
    if (mx < 4096 && fit_sw("G9_SPLIT_MIN_CTX", true)) {
        line(pp.first, a, "far", mx); line(pp.second, b, "home", mx);
        throw std::runtime_error(model_path + " does not fit on the two cards with a usable context: the most that fits is --ctx " +
                                 std::to_string(mx) + (n_slots > 1 ? " per slot" : "") + ", under the 4096 a chat needs.\n"
                                 "  Try a smaller quant, --kv q8_0 (half the KV cache), fewer --slots, --mtp 0, or close other programs using the GPUs.");
    }
    const int ctx = std::min(n_ctx, mx);
    if (n_ctx > mx && ctx_given) {
        line(pp.first, a, "far", mx); line(pp.second, b, "home", mx);
        throw std::runtime_error("--ctx " + std::to_string(n_ctx) + " does not fit on the two cards; the most that fits is --ctx " + std::to_string(mx) +
                                 (n_slots > 1 ? " per slot" : "") + ".\n  --kv q8_0 halves the KV cache, and fewer --slots need less.");
    }
    line(pp.first, a, "far", ctx); line(pp.second, b, "home", ctx);
    fprintf(stderr, "fit: layer split: most that fits --ctx %d%s\n", mx, n_slots > 1 ? " per slot" : "");
    if (n_ctx > mx) fprintf(stderr, "fit: --ctx %d does not fit on the two cards; using --ctx %d (the most that fits)\n", n_ctx, mx);
    return ctx;
}

FitPlan fit_flint(const GGUFFile & f, const FlintConfig & c, int n_ubatch, int ckpt, int swa_keep) {
    setenv("G9_LAYOUT", "v4", 0);   // before the first pick_layout (it reads G9_LAYOUT once)
    FitPlan p;
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") continue;   // embedded on the host
        if (flint_is_mat(t)) { p.weights += mat_bytes(t); continue; }
        const size_t n = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        p.weights += ((n * 4 + 255) & ~(size_t) 255) + 256;
        if (t.name.find("ffn_gate_inp") != std::string::npos) p.weights += ((n * 2 + 255) & ~(size_t) 255) + 256;   // the BF16 decode router
    }
    // full-attention layers keep n_ctx rows, the sliding-window ones a ring of n_swa + n_ubatch rows (f16 K and V)
    const int T = std::max(1, n_ubatch), HK = c.n_head_kv, D = c.head_dim, E = c.n_embd, H = c.n_head;
    const int nf = c.n_full(), ns = c.n_layer - nf;
    const size_t row = (size_t) 2 * HK * D * 2;
    p.per_token = (size_t) nf * row;
    const size_t ring = (size_t) ns * (c.n_swa + T + std::max(0, swa_keep)) * row;
    p.per_slot = ring + (size_t) std::max(0, ckpt) * ring;
    // chunk buffers as the constructor sizes them (the largest), then the engine spare
    const size_t F = c.expert_ff, KU = c.n_expert_used, rows = (size_t) T * KU + 7 * c.n_expert, FF = std::max(c.n_ff, c.shexp_ff);
    p.fixed = (size_t) c.n_vocab * 4 + rows * (2 * F + E) * 4 * 2 + (size_t) T * H * D * 4 * 3 + (size_t) T * E * 4 * 12 +
              (size_t) T * FF * 4 * 3 + SPARE + MISC;
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    p.ink = true;   // the Inkling hints: no MTP, no q8_0 KV, one sequence
    return p;
}

FitPlan fit_ink(const GGUFFile & f, const InklingConfig & c, int n_ubatch, int ckpt, bool kv_q8) {
    FitPlan p;
    // weights as Inkling's constructor loads them: the dense attention / expert matrices and output repacked, the
    // rest fp32 arrays, the embedding on the host
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight") {   // on the device too for the greedy chain (q8_0; G9_INK_CHAIN=0: host only)
            const char * ch = getenv("G9_INK_CHAIN");
            if (t.type == GGML_TYPE_Q8_0 && (!ch || atoi(ch) != 0)) p.weights += ggml_row_size(t.type, t.ne[0]) * t.ne[1];
            continue;
        }
        const std::string & n = t.name;
        bool mat = n == "output.weight" || n.find("_exps.weight") != std::string::npos;
        for (const char * s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight"})
            mat = mat || n.find(s) != std::string::npos;
        if (mat) p.weights += mat_bytes(t);
        else p.weights += (((size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4 + 255) & ~(size_t) 255) + 256;
    }
    // the visits (blocks before the loop once, the loop loop_count times, the rest once): full ones keep n_ctx rows,
    // SWA ones a ring of n_swa + n_ubatch rows
    const int T = std::max(1, n_ubatch), HK = c.n_head_kv[0], D = c.head_dim, E = c.n_embd;
    int n_full = 0, n_swa = 0;
    for (int b = 0; b < c.n_block; ++b) {
        const int k = (b >= c.loop_start && b < c.loop_end) ? c.loop_count : 1;
        (c.is_swa[b] ? n_swa : n_full) += k;
    }
    const char * ke = getenv("G9_INK_KV");
    kv_q8 = kv_q8 || (ke && !strcmp(ke, "q8_0"));   // as Inkling's constructor (ink_kv_q8_env)
    const size_t row = kv_q8 ? (size_t) 2 * HK * (D + D / 32 * 2) : (size_t) 2 * HK * D * 2;   // K and V: f16, or q8_0 (int8 + f16 scale a 32)
    p.per_token = (size_t) n_full * row;
    const size_t ring = (size_t) n_swa * (c.n_swa + T) * row, conv = (size_t) (n_full + n_swa) * 3 * (2 * HK * D + 2 * E) * 4;
    p.per_slot = ring + conv + (size_t) std::max(0, ckpt) * (ring + conv);
    // chunk buffers, as sized in the constructor (the largest ones; the rest is in MISC)
    const size_t F = c.expert_ff, KU = c.n_expert_used, rows = (size_t) T * KU + 7 * c.n_expert;
    const size_t mx = std::max({(size_t) c.n_head[0] * D, (size_t) 2 * E, 2 * F});
    p.fixed = (size_t) c.n_vocab * 4 + (size_t) (2 * c.n_eval + 8) * T * E * 4 + rows * (2 * F + E) * 4 +
              (size_t) 8 * T * mx * 4 + (size_t) 11 * T * E * 4 + (size_t) T * std::max(c.rel_extent, c.n_swa) * c.n_head[0] * 4 + SPARE + MISC;
    fit_device_eligible(-1);
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    p.ink = true;
    return p;
}

FitPlan fit_glimmer_est(const GGUFFile & f, const GlimmerConfig & c0, int chunk, int n_taps, int rank, int kv_mode) {
    GlimmerKvMode kvm = kv_mode == 2 ? GlimmerKvMode::Q8_0 : kv_mode == 1 ? GlimmerKvMode::F16_Q8 : GlimmerKvMode::F16;
    if (kvm == GlimmerKvMode::F16) {
        if (const char * e = getenv("G9_KV"); e && *e) kvm = parse_glimmer_kv(e);
    }
    const GlimmerConfig c = rank >= 0 ? glimmer_ts_config(c0) : c0;
    const bool tied = f.find("output.weight") == nullptr;
    FitPlan p;
    p.ink = true;
    size_t lm = 0, big = 0;
    for (const auto & t0 : f.tensors()) {
        if (glimmer_skip(t0, rank, tied)) continue;
        TensorInfo t = t0;
        if (rank >= 0) {
            const TensorSlice s = glimmer_ts_slice(c0, t0);
            if (s.dim >= 0) t.ne[s.dim] /= 2;
        }
        const size_t b = mat_bytes(t);
        p.weights += b;
        if (t.name == "output.weight" || t.name == "token_embd.weight") lm = b;
    }
    const size_t E = c.n_embd, F = c.n_ff, HQ = (size_t) c.n_head * c.head_dim, HK = (size_t) c.n_head_kv * c.head_dim;
    big = std::max({2 * F * E, (2 * HQ + 2 * HK) * E, F * E});
    (void) lm;
    const size_t T = (size_t) std::max(chunk, 24), NMAX = 24;
    const size_t k_rb = kvm == GlimmerKvMode::Q8_0 ? (size_t) c.n_head_kv * 136 : HK * 2;
    const size_t v_rb = kvm != GlimmerKvMode::F16  ? (size_t) c.n_head_kv * 136 : HK * 2;
    const size_t row = k_rb + v_rb;   // K + V of a position (f16, f16-q8_0, or q8_0)
    p.per_token = (size_t) c.n_global() * row;
    // SWA layers: a window of n_swa - 1 rows plus a pass (chunk) and the shift scratch (glimmer.hip swa_slide)
    p.per_slot = (size_t) c.n_swa_layers() * (c.n_swa + T) * row + (size_t) c.n_swa * std::max(k_rb, v_rb);
    // pass buffers (T rows): residual x2, xn, t, q8, q / gate / ao, k / v, ffn gate / up; logits (NMAX rows, rank 0); taps;
    // attention partials; the prefill attention budget (G9_GL_ATTN_MB, 256); the GEMM's two weight slots (int8 + scales)
    const size_t q8 = (size_t) (std::max(E, F) / 32) * 36;
    p.fixed = T * (4 * E * 4 + q8 + 3 * HQ * 4 + 2 * HK * 4 + 2 * F * 4) + (rank == 1 ? 0 : NMAX * (size_t) c.n_vocab * 4) +
              T * (size_t) n_taps * E * 4 + (size_t) 1024 * 16 * 130 * 4 + ((size_t) 256 << 20) + 2 * (big * 3 / 2) + SPARE + MISC;
    if (rank != 1) p.weights += fit_extra;   // beside it on the home card: g9-server's DFlash2 drafter (weights, ring, scratch)
    return p;
}

int fit_glimmer_ctx(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_ctx, bool ctx_given, const std::string & model_path, int kv_mode) {
    const char * tse = getenv("G9_TSPLIT");
    if (!(tse && *tse)) {
        FitPlan p = fit_glimmer_est(f, c, chunk, n_taps, -1, kv_mode);
        p.free = device_free_bytes();
        p.total = device_total_bytes();
        return fit_ctx(p, std::min(n_ctx, c.n_ctx_train), ctx_given, 1, model_path);
    }
    int a = -1, b = -1;
    if (sscanf(tse, "%d,%d", &a, &b) != 2) throw std::runtime_error("G9_TSPLIT=a,b");
    FitPlan pr[2];
    int prev = 0;
    G9_CK(hipGetDevice(&prev));
    for (int r = 0; r < 2; ++r) {
        pr[r] = fit_glimmer_est(f, c, chunk, n_taps, r, kv_mode);
        G9_CK(hipSetDevice(r ? b : a));
        pr[r].free = device_free_bytes();
        pr[r].total = device_total_bytes();
    }
    G9_CK(hipSetDevice(prev));
    if (a == b) {   // both halves on one card (testing): one plan of the two
        FitPlan s = pr[0];
        s.weights += pr[1].weights; s.fixed += pr[1].fixed; s.per_slot += pr[1].per_slot; s.per_token += pr[1].per_token;
        return fit_ctx(s, std::min(n_ctx, c.n_ctx_train), ctx_given, 1, model_path);
    }
    const int r = pr[0].max_ctx(1) <= pr[1].max_ctx(1) ? 0 : 1;
    fprintf(stderr, "fit: tensor split: card %d most that fits --ctx %d, card %d --ctx %d\n", a, pr[0].max_ctx(1), b, pr[1].max_ctx(1));
    return fit_ctx(pr[r], std::min(n_ctx, c.n_ctx_train), ctx_given, 1, model_path);
}

int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path) {
    const int mx = p.max_ctx(n_slots);
    const std::string name = model_path.substr(model_path.find_last_of('/') + 1);
    if (mx < 4096) {
        char b[1024];
        snprintf(b, sizeof b,
                 "%s does not fit on this card: it needs %.1f GB with a minimal context (weights %.1f GB) and %.1f GB is free (of %.1f GB).\n%s",
                 name.c_str(), gb(p.need(4096, n_slots)), gb(p.weights), gb(p.free), gb(p.total),
                 p.ink ? "  Try a smaller quant (an IQ3_S file of Inkling 2 Mini needs about 13 GB), or close other programs using the GPU."
                       : "  Try a smaller quant (on a 16 GB card: an IQ3_XXS or IQ2_S file of Qwen3.8-27B), --mtp 0 to leave the\n"
                         "  MTP head off, or close other programs using the GPU.");
        throw std::runtime_error(b);
    }
    auto summary = [&](int ctx) {
        fprintf(stderr, "fit: weights %.1f GB + buffers %.1f GB + KV %.0f KiB a token x %d tokens%s: %.1f of %.1f GB free (most that fits: --ctx %d)\n",
                gb(p.weights), gb(p.fixed + (size_t) n_slots * p.per_slot), (p.per_token + p.per_token_all) / 1024.0, ctx,
                n_slots > 1 ? " x slots" : "", gb(p.need(ctx, n_slots)), gb(p.free), mx);
    };
    if (p.need(n_ctx, n_slots) <= p.free) { summary(n_ctx); return n_ctx; }
    if (!ctx_given) {
        summary(mx);
        fprintf(stderr, "fit: --ctx %d does not fit in %.1f GB free; using --ctx %d (the most that fits%s)\n", n_ctx, gb(p.free), mx,
                n_slots > 1 ? ", per slot" : "");
        return mx;
    }
    char b[1024];
    snprintf(b, sizeof b,
             "--ctx %d does not fit: it needs %.1f GB and %.1f GB is free (of %.1f GB). The most that fits is --ctx %d%s.%s",
             n_ctx, gb(p.need(n_ctx, n_slots)), gb(p.free), gb(p.total), mx, n_slots > 1 ? " per slot" : "",
             p.ink ? "" : "\n  --kv q8_0 halves the KV cache, and fewer --slots need less.");
    throw std::runtime_error(b);
}

void vram_limit_from_env() {   // every visible card (a layer split uses two)
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    if (!e || !*e) return;
    int nd = 0, prev = 0;
    G9_CK(hipGetDeviceCount(&nd));
    G9_CK(hipGetDevice(&prev));
    for (int d = 0; d < nd; ++d) {
        G9_CK(hipSetDevice(d));
        const size_t lim = (size_t) (atof(e) * 1073741824.0), tot = device_total_bytes(), fr = device_free_bytes();   // a "16 GB" card is 16 GiB
        if (lim >= tot) continue;
        const size_t ballast = std::min(tot - lim, fr);
        void * p = nullptr;
        G9_CK(hipMalloc(&p, ballast));   // held for the life of the process
        fprintf(stderr, "G9_VRAM_LIMIT_GB=%s: card %d: %.1f GB set aside, %.1f GB left free\n", e, d, gb(ballast), gb(device_free_bytes()));
    }
    G9_CK(hipSetDevice(prev));
}

void print_vram_use(const char * tool) {
    const size_t fr = device_free_bytes(), tot = device_total_bytes();
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    const size_t lim = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), tot) : tot;
    fprintf(stderr, "%s: VRAM %.1f of %.1f GB in use\n", tool, gb(lim > fr ? lim - fr : 0), gb(lim));
    // layer split: the line above is the home card (current); the far card on its own line (audit2-split finding 4)
    const char * sp = getenv("G9_SPLIT");
    int a = -1, b = -1, cur = -1, nd = 0;
    if (!sp || !*sp || sscanf(sp, "%d,%d", &a, &b) != 2 || hipGetDevice(&cur) != hipSuccess || hipGetDeviceCount(&nd) != hipSuccess ||
        a < 0 || a >= nd || a == cur)
        return;
    if (hipSetDevice(a) != hipSuccess) return;
    const size_t fr2 = device_free_bytes(), tot2 = device_total_bytes();
    const size_t lim2 = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), tot2) : tot2;
    fprintf(stderr, "%s: VRAM on card %d (layer split, far): %.1f of %.1f GB in use\n", tool, a, gb(lim2 > fr2 ? lim2 - fr2 : 0), gb(lim2));
    G9_CK(hipSetDevice(cur));
}

} // namespace g9
