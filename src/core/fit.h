// VRAM fit check, run before a model is loaded: the exact repacked weight size, the per-token KV cache, per-slot
// state and the prefill buffers, against the free memory on the card. Picks a context that fits (or says why not)
// instead of failing half-way through loading.
#pragma once
#include <string>
#include <vector>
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
    size_t host = 0;           // routed experts in host RAM (exp_host)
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
// With G9_RSPLIT (and G9_RS_FIT, default 1) one card of the row split: the tensors it cuts at half size, KV / attention /
// GDN state with a rank's heads, no expert cache or host tier (the row split keeps every expert in VRAM)
extern size_t fit_left;    // VRAM the last fit found free beyond what the model will need at its context (SIZE_MAX: no fit was made); embed.hip grows into it
extern size_t fit_extra;   // VRAM fit_qwen_ctx keeps free on one card for what is loaded beside the model (the DFlash2 drafter)
int fit_qwen_ctx(const GGUFFile & f, const QwenConfig & c, bool load_mtp, int kv_type, int ckpt_per_slot, const std::string & mtp_path,
                 int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);
extern size_t fit_vision;  // VRAM kept free for the GPU vision encoder on the card holding the output head (vision_gpu_reserve)

// Inkling: n_ubatch the prefill chunk (InkOptions), ckpt the checkpoints kept in VRAM (g9-server), kv_q8 the q8_0 KV
// cache (G9_INK_KV=q8_0 counts too)
FitPlan fit_ink(const GGUFFile & f, const InklingConfig & c, int n_ubatch, int ckpt, bool kv_q8 = false);

// Flint: n_ubatch the prefill chunk, swa_keep the extra ring rows (FlintOptions), ckpt the checkpoints kept in VRAM (g9-server). Sets G9_LAYOUT=v4
// (unless set) as Flint's constructor does, so the sizes are the ones it loads.
FitPlan fit_flint(const GGUFFile & f, const FlintConfig & c, int n_ubatch, int ckpt, int swa_keep);

// Muse Glimmer (glimmer.hip). chunk: the prefill chunk (GlimmerOptions::prefill_chunk), n_taps: DFlash2 feature taps (0: none).
// rank -1: one card; 0 / 1: that rank of the tensor split G9_TSPLIT=a,b (half of each tensor glimmer_ts_slice cuts, rank 1
// without the lm head). No card needed (free / total 0).
FitPlan fit_glimmer_est(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int rank, int kv_mode = 0);   // kv_mode: GlimmerKvMode
// fit_ctx over one card, or with G9_TSPLIT=a,b over both ranks (the card with the least room decides). n_slots (g9-server
// --slots): sequences, each its own KV cache (FitPlan::per_token a context token of the global layers, per_slot the
// sliding-window rings); the caller counts the drafter's context of each in fit_extra
int fit_glimmer_ctx(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_ctx, bool ctx_given, const std::string & model_path,
                    int n_slots = 1, int kv_mode = 0);

// The context to run with. ctx_given: the user passed --ctx (then too big is an error; the default is lowered to
// what fits, with a note). Throws std::runtime_error with a readable message when nothing fits.
int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);

// The expert tier: trunk layers whose routed experts (ffn_{gate,up,down}_exps) live in pinned host RAM, read over
// PCIe. G9_EXP_HOST="a-b,c,..." names them; with none named, fit_qwen_ctx picks the fewest that let the model fit
// (each card's last layers first) and writes them back into G9_EXP_HOST for the model constructor.
bool exp_host(const std::string & tensor_name);

// the row split (G9_RSPLIT; tsplit.inc): the dim rs_slice cuts tensor t along (-1: mirrored; c the whole model's config)
// and a rank's config (half the attention / GDN heads)
int rs_cut_dim(const QwenConfig & c, const TensorInfo & t);
QwenConfig rs_rank_config(const QwenConfig & c);
bool exp_host_layer(int il);

// A machine for fit_qwen_ctx to decide on without a GPU (g9-info --fit-sim): each card's free and total VRAM, the RAM
// (GiB, as G9_HOST_RAM_GB: 4 GiB of it for the OS) and the GPU-mapped cap (GiB, the kernel's ttm pages_limit: half the RAM
// unless raised). Null (the default): the real cards and host.
struct FitSim {
    std::vector<size_t> free, total;
    double ram_gib = 0, pin_gib = 0;
};
void fit_sim_set(const FitSim * s);

// G9_VRAM_LIMIT_GB=16: allocate the rest of the card first, so a bigger card behaves like a 16 GB one (testing).
void vram_limit_from_env();

// "VRAM: 14.1 of 16.0 GB in use" after loading
void print_vram_use(const char * tool);

} // namespace g9
