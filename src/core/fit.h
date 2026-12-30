// VRAM fit check, run before a model is loaded: the exact repacked weight size, the per-token KV cache, per-slot
// state and the prefill buffers, against the free memory on the card. Picks a context that fits (or says why not)
// instead of failing half-way through loading.
#pragma once
#include <string>
#include "config.h"
#include "gguf_file.h"

namespace g9 {

struct FitPlan {
    size_t weights = 0;        // repacked weights (and the MTP head when loaded)
    size_t per_token = 0;      // KV cache bytes per context token, one slot
    size_t per_token_all = 0;  // per context token, independent of slots (attention scores)
    size_t per_slot = 0;       // recurrent state per slot (+ VRAM checkpoints in the server)
    size_t fixed = 0;          // prefill and decode buffers at the full prefill chunk, plus the engine spare
    size_t free = 0, total = 0;
    bool ink = false;          // Inkling: no MTP head, no q8_0 KV, one sequence (the hints change)
    size_t need(int n_ctx, int n_slots) const;
    int max_ctx(int n_slots) const;   // largest context (a multiple of 1024) that fits; 0: not even the weights fit
};
// One context position across a set of blocks: the K/V rows each block caches, plus the indexer key each block keeps.
struct CacheCharge {
    size_t kv = 0, indexer = 0;
    size_t total() const { return kv + indexer; }
};
CacheCharge cache_charge(int n_blocks, int kv_elements_per_block, int indexer_elements_per_block, int bytes_per_element);

// Resolve the Qwen KV format before choosing an engine, estimating memory or loading weights.
// As in the native loader, a nonzero format takes precedence over G9_KV.
int qwen_kv_type(int kv_type);

// Optional MonoidFoldCache (Fold-KV v3.1) decode attention kernel flag (off by default).
// Enabled by kv_type == 4 (--kv fold), G9_KV=fold, or G9_FOLD_KV=1.
bool fold_kv_enabled(int kv_type = 0);

// ckpt_per_slot: recurrent-state checkpoints a slot keeps in VRAM (g9-server); mtp_path: a separate MTP GGUF (--mtp-file)
// kv_type: 0 = f16, 1 = q8_0, 2 = tq4 (bool kv_q8 converts implicitly to 0/1)
FitPlan fit_qwen(const GGUFFile & f, const QwenConfig & c, bool load_mtp, int kv_type, int ckpt_per_slot, const std::string & mtp_path = "",
                 int n_ctx = 0);

// fit_qwen_part's figures without the card (free / total 0): no GPU needed (g9-info --fit)
FitPlan fit_qwen_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, int kv_type, int ckpt_per_slot, const std::string & mtp_path,
                     int lo, int hi, bool head, const GGUFFile * opened_head = nullptr, int n_ctx = 0, int ts_rank = -1);
// n_ctx: the context asked for, when the user gave one (a short one keeps the KV of G9_KV_HOST on the card); ts_rank 0 / 1: that
// card of the tensor split G9_TSPLIT=a,b (half of each tensor ts_slice cuts, rank 1 without the lm head)

// one card of a layer split: trunk layers [lo, hi), head: the embeddings, output and MTP block; dev: the card (-1: current)
FitPlan fit_qwen_part(const GGUFFile & f, const QwenConfig & c, bool load_mtp, int kv_type, int ckpt_per_slot, const std::string & mtp_path,
                      int lo, int hi, bool head, int dev, int n_ctx = 0);

// fit_ctx(fit_qwen(...)), or with G9_SPLIT=far,home[:K] both cards of the layer split (no K: picks the K that fits the
// most context and writes it back into G9_SPLIT for the model constructor), or with G9_TSPLIT=a,b both cards of the tensor split
// (G9_FIT_TSPLIT=0: the whole model on one card, the bound up to 2.2.3)
extern size_t fit_left;    // VRAM the last fit found free beyond what the model will need at its context (SIZE_MAX: no fit was made); embed.hip grows into it
extern size_t fit_extra;   // VRAM fit_qwen_ctx keeps free on one card for what is loaded beside the model (the DFlash2 drafter)
int fit_qwen_ctx(const GGUFFile & f, const QwenConfig & c, bool load_mtp, int kv_type, int ckpt_per_slot, const std::string & mtp_path,
                 int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);

// Inkling: n_ubatch the prefill chunk (InkOptions), ckpt the checkpoints kept in VRAM (g9-server), kv_q8 the q8_0 KV
// cache (G9_INK_KV=q8_0 counts too)
FitPlan fit_ink(const GGUFFile & f, const InklingConfig & c, int n_ubatch, int ckpt, bool kv_q8 = false, bool kv_fold = false, int n_ctx = 0);

// Flint: n_ubatch the prefill chunk, swa_keep the extra ring rows (FlintOptions), ckpt the checkpoints kept in VRAM (g9-server). Sets G9_LAYOUT=v4
// (unless set) as Flint's constructor does, so the sizes are the ones it loads.
FitPlan fit_flint(const GGUFFile & f, const FlintConfig & c, int n_ubatch, int ckpt, int swa_keep, bool kv_fold = false, int n_ctx = 0);

// Muse Glimmer (glimmer.hip). chunk: the prefill chunk (GlimmerOptions::prefill_chunk), n_taps: DFlash2 feature taps (0: none).
// rank -1: one card; 0 / 1: that rank of the tensor split G9_TSPLIT=a,b (half of each tensor glimmer_ts_slice cuts, rank 1
// without the lm head). No card needed (free / total 0).
FitPlan fit_glimmer_est(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int rank, int kv_mode = 0, int n_ctx = 0);   // kv_mode: GlimmerKvMode
// fit_ctx over one card, or with G9_TSPLIT=a,b over both ranks (the card with the least room decides). n_slots (g9-server
// --slots): sequences, each its own KV cache (FitPlan::per_token a context token of the global layers, per_slot the
// sliding-window rings); the caller counts the drafter's context of each in fit_extra
int fit_glimmer_ctx(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_ctx, bool ctx_given, const std::string & model_path,
                    int n_slots = 1, int kv_mode = 0);

// The context to run with. ctx_given: the user passed --ctx (then too big is an error; the default is lowered to
// what fits, with a note). Throws std::runtime_error with a readable message when nothing fits.
int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);

// G9_VRAM_LIMIT_GB=16: allocate the rest of the card first, so a bigger card behaves like a 16 GB one (testing).
void vram_limit_from_env();

// "VRAM: 14.1 of 16.0 GB in use" after loading
void print_vram_use(const char * tool);

} // namespace g9
