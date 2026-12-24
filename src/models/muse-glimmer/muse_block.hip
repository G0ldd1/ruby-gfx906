// One Muse Glimmer transformer block on Ruby's own g9core/HIP path. See muse_block.h for why the
// block is split into a head and a tail, and for the rule that an unsupported operation throws a
// named gap instead of computing something else.
//
// Build: g9core, with -ffp-contract=off for this file (CMakeLists.txt). That flag is not cosmetic
// here. The reference builds each norm as rms_norm and then a separate multiply, and rotates a pair
// as two products and a sum; with contraction on, HIP is free to fold those into fma and the fused
// form is a DIFFERENT function at the last bit. muse_qknorm.hip carries the same flag for the same
// reason, and review 49 requires the arithmetic order to be stated rather than discovered in the
// ISA. The accepted rungs in muse_diag.hip keep their current flags so their already-compared bytes
// do not move: this file reproduces them, it does not replace them.
#include "muse_block.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// This file writes the f16 KV cache attention reads, so it names the half type and its conversion
// directly rather than relying on a translation unit that happens to have pulled them in already.
#include <hip/hip_fp16.h>

// muse_qknorm.hip defines this launcher at global scope and no header declares it. Named here so the
// block calls the reviewed 128-wide weighted Q/K norm instead of a second implementation of it.
int muse_qk_norm_launch(const float * x, const float * w, float * y, int rows, float eps, hipStream_t st);

namespace g9 {

// Identical in shape and in fold order to m_block_sum in muse_diag.hip: a 64-lane butterfly across
// the wavefront, then the wave partials folded through shared memory in index order. It is repeated
// rather than shared because that one is file-static, and a block whose norm reduction differed from
// the accepted rung's reduction would make a ladder mismatch impossible to interpret. Hoisting the
// two into one header is a follow-up, not part of this increment.
template <int BS>
static __device__ __forceinline__ float b_block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// y = f32(f32(x * rsqrtf(mean(x^2) + eps)) * w), one row per block, 256 threads striding the row.
//
// This is every weighted norm in the block, and there are four of them, differing only in the weight
// and the epsilon: attn_norm and ffn_norm at the metadata epsilon (muse-glimmer.cpp:86 and :141,
// build_norm(..., weight, NULL, LLM_NORM_RMS, il)) and attn_post_norm and ffn_post_norm at the
// reference's post_norm_eps = 1e-8f (:64, applied at :128-129 and :153-154, which are written as
// ggml_rms_norm(cur, post_norm_eps) followed by ggml_mul(cur, weight) - unweighted, then multiplied).
// The two steps below are named because that is two nodes in the reference, and folding them into one
// expression is the arithmetic of a different graph.
//
// The weights are used exactly as the file stores them: the converter already applied the +1 shift
// (muse-glimmer.cpp:32-33), so incrementing them here would shift twice.
//
// x and y must not alias, and __restrict__ says so to the compiler: each thread reads xr[i] in the second
// loop after other threads have already written yr[i] in theirs, so an in-place call is a data race whose
// result depends on lane scheduling, not a harmless in-place norm. Both post-sublayer norms therefore get
// their own output buffer. The reduction itself reads only x, so a distinct y costs one extra row of
// traffic and no arithmetic difference.
__global__ void __launch_bounds__(256) k_b_rmsnorm_w(const float * __restrict__ x, const float * __restrict__ wt,
                                                     float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = b_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float scaled = scale * xr[i];      // the rms_norm node
        yr[i] = scaled * wt[i];                  // the mul node
    }
}

// cur = a + b: the two residual adds (muse-glimmer.cpp:137 ffn_inp = cur + inpSA, :157 l_out = cur +
// ffn_inp). Elementwise on the same [T][n_embd] layout, so no index work is hidden in here.
__global__ void k_b_add(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// K and V from the projections' f32 [T][n_head_kv * head_dim] into the f16 cache attention reads
// (gemm.h, Gemm::attn: key row stride n_head_kv * hd halves, row index = absolute position). The
// linear layout of a cache row and of a projection row are the same sequence, so this is a
// straight-width convert and head g's slice starts at g * hd in both.
//
// Rounding: __float2half_rn is round-to-nearest-even, which is what ggml's f32->f16 cast does. A V
// cache of a different width would be a different model, so this file only ever writes f16 here and
// says so in the attention row.
__global__ void k_b_kv_pack(const float * __restrict__ k, const float * __restrict__ v,
                            __half * __restrict__ kc, __half * __restrict__ vc, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        kc[i] = __float2half_rn(k[i]);
        vc[i] = __float2half_rn(v[i]);
    }
}

// Rotary, one thread per rotated pair, writing a copy rather than rotating in place so a block can be
// replayed from its recorded projections and produce the same bytes.
//
// Pairing and angle are the pinned reference's, not a choice:
//   - mode GGML_ROPE_TYPE_NORMAL calls rotate_pairs(n_dims, 1, cache, src + n_offs, dst + n_offs, 1)
//     (ops.cpp:6717-6719), i.e. it rotates ADJACENT elements (2k, 2k+1). The NEOX form at :6720-6724
//     is the same rotation with step n_dims/2, i.e. halves. This model takes the NORMAL branch, so
//     "consecutive-pairs" is the default and "halves" is present only so the first logit comparison
//     can measure the other convention out rather than argue about it.
//   - the angle of pair k is pos * theta_k with theta_k = 1 / base^(2k / n_rot): ggml builds
//     theta_scale = powf(freq_base, -2.0f / n_dims) and gives both elements of a pair the same
//     cos/sin (ggml_rope_cache_init, used at ops.cpp:6698). n_dims there is the rotated width, which
//     for this model equals head_dim (rope_dims defaults to it), so no pass-through tail exists and
//     b_validate refuses any other shape instead of dropping the tail.
//   - pos is the token's ABSOLUTE position, read from DEVICE memory: the caller's host vector is uploaded
//     by muse_block_tail on the same stream before either rotation launches. This is the BL-34
//     row-identity claim, not a local row index.
//
// out[2k]   = cos*v0 - sin*v1
// out[2k+1] = cos*v1 + sin*v0
// as two products and one sum each, which is what the contraction-off build guarantees.
__global__ void k_b_rope(const float * __restrict__ src, float * __restrict__ dst,
                         const int64_t * __restrict__ pos_dev, int n_head, int hd, int n_rot,
                         float theta_base, int halves, int64_t npairs) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= npairs) return;
    const int nk = n_rot / 2;
    const int64_t row = i / nk;
    const int pair = (int) (i % nk);
    const int t = (int) (row / n_head);

    const int i0 = halves ? pair : 2 * pair;
    const int i1 = halves ? pair + nk : 2 * pair + 1;

    const float * xr = src + row * hd;
    float * dr = dst + row * hd;

    const float theta = 1.0f / powf(theta_base, (float) (2 * pair) / (float) n_rot);
    const float ang = (float) pos_dev[t] * theta;  // ggml widens the position to float the same way
    float s, c;
    sincosf(ang, &s, &c);

    const float v0 = xr[i0], v1 = xr[i1];
    dr[i0] = c * v0 - s * v1;
    dr[i1] = c * v1 + s * v0;
}

// out = f32(silu(gate_out) * up_out), the dense SwiGLU of the reference: build_ffn is called with
// LLM_FFN_SILU and LLM_FFN_PAR (muse-glimmer.cpp:145-151), which for that pair resolves to
// ggml_swiglu_split(cur, tmp) where cur is the GATE projection's output and tmp the UP projection's
// (llama-graph.cpp:2636-2640, :2676-2677). So the activation lands on the gate operand, and swapping
// the two operands is a silently different network.
//
// silu is x / (1 + expf(-x)) - the pinned library's own scalar definition, ggml_silu_f32 at
// ggml/src/ggml-cpu/vec.h:1090-1092, and the same expression the vector paths compute.
//
// The operand that carries the activation is the GATE projection's output: build_ffn resolves to
// ggml_swiglu_split(cur, tmp) at llama-graph.cpp:2676 with cur = gate and tmp = up, and that op's scalar
// loop is y[i] = ggml_silu_f32(x[i]) * g[i] with x = src0 = cur (vec.cpp:538). Swapping the operands is
// a silently different network, so this kernel takes gate first.
//
// No clamp applies to this model, and that is a checked fact rather than an assumption: the clamp branch
// at llama-graph.cpp:2655-2673 is taken only when hparams.swiglu_clamp_shexp[il] exceeds 1e-6, the Muse
// graph loader never reads any swiglu_clamp key (no such read exists in src/models/muse-glimmer.cpp),
// llama-model.cpp:1780-1782 zero-fills all three clamp arrays for every layer, and the selected file
// carries no clamp key at all. A nonzero clamp would need a loader that reads it; if such a file is ever
// selected, the key is simply ignored by the metadata loader and the FFN below is the unclamped function -
// so the row states what it computed, and the file identity is what bounds that claim.
__global__ void k_b_silu_mul(const float * __restrict__ g, const float * __restrict__ u,
                             float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    y[i] = (x / (1.0f + expf(-x))) * u[i];
}

static void b_ck(hipError_t e, const char * what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("muse-block: ") + what + ": " + hipGetErrorString(e));
}

// The retained KV, in exactly the layout Gemm::attn already reads: row = absolute position, row stride =
// n_head_kv * head_dim, which is what k_b_kv_pack has always written. Nothing about the attention path has to change
// to consume it, which is the reason a cached step is a small patch rather than a new kernel.
//
// Every row is zeroed when its layer is allocated, on purpose: a row that was never written must read as zeros rather
// than as whatever the previous tenant of that address held. A zero KV row gives an attention output a reader can
// question; stale bytes give a plausible number and no symptom at all.
void MuseKvCache::init(int n_layers, int cap_rows, int kvd) {
    release();
    if (n_layers <= 0 || cap_rows <= 0 || kvd <= 0)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": layers " + std::to_string(n_layers) +
                                 ", rows " + std::to_string(cap_rows) + ", kv width " + std::to_string(kvd));
    const size_t bytes = (size_t) cap_rows * (size_t) kvd * sizeof(__half);
    for (int l = 0; l < n_layers; ++l) {
        __half * kp = nullptr, * vp = nullptr;
        hipError_t e = hipMalloc(&kp, bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(bytes);
        b_ck(e, "KV cache K allocation");
        e = hipMalloc(&vp, bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(bytes);
        b_ck(e, "KV cache V allocation");
        b_ck(hipMemset(kp, 0, bytes), "zero KV cache K");
        b_ck(hipMemset(vp, 0, bytes), "zero KV cache V");
        k.push_back(kp);
        v.push_back(vp);
        filled.push_back(0);
    }
    layers = n_layers;
    capacity = cap_rows;
    kv_dim = kvd;
}

void MuseKvCache::release() {
    for (__half * p : k) if (p) (void) hipFree(p);
    for (__half * p : v) if (p) (void) hipFree(p);
    k.clear();
    v.clear();
    filled.clear();
    layers = 0;
    capacity = 0;
    kv_dim = 0;
}

// The refusal here is the check that a cached step reads what it thinks it reads: the rows a layer HOLDS must be the
// prefix the batch CLAIMS. A cache that was never written, written twice, or filled in a different layer order fails
// on the first block that disagrees, naming the layer and both counts, instead of attending over zeros or over the
// wrong tokens and producing a logit vector that looks exactly like an ordinary one.
void MuseKvCache::slot(int layer, int pbase, int rows, MuseKvSlot * out) {
    if (layers <= 0 || layer < 0 || layer >= layers || filled.size() != (size_t) layers)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": block " + std::to_string(layer) +
                                 " of " + std::to_string(layers) + " layers");
    if (filled[(size_t) layer] != pbase)
        throw std::runtime_error(std::string(muse_blk_gap_cache_rows) + ": block " + std::to_string(layer) +
                                 " holds " + std::to_string(filled[(size_t) layer]) +
                                 " rows and this batch reads " + std::to_string(pbase) + " of them as its prefix");
    if (pbase < 0 || rows <= 0 || (int64_t) pbase + (int64_t) rows > (int64_t) capacity)
        throw std::runtime_error(std::string(muse_blk_gap_cache_cap) + ": block " + std::to_string(layer) +
                                 " would write rows " + std::to_string(pbase) + ".." +
                                 std::to_string((int64_t) pbase + rows - 1) + " of capacity " +
                                 std::to_string(capacity));
    // Two addresses, deliberately both returned: the kernel that reads keys starts at key 0 and reads `pbase + rows` of
    // them, and the kernel that writes this batch's rows starts at row `pbase`. See MuseKvSlot.
    out->k_read = k[(size_t) layer];
    out->v_read = v[(size_t) layer];
    out->k_pack = k[(size_t) layer] + (int64_t) pbase * kv_dim;
    out->v_pack = v[(size_t) layer] + (int64_t) pbase * kv_dim;
}

void MuseKvCache::advance(int layer, int rows) {
    if (layers <= 0 || layer < 0 || layer >= layers)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": block " + std::to_string(layer) +
                                 " of " + std::to_string(layers) + " layers");
    filled[(size_t) layer] += rows;
}

long long MuseKvCache::bytes() const {
    return (long long) layers * 2LL * (long long) capacity * (long long) kv_dim * (long long) sizeof(__half);
}

static std::string bn(int layer, const char * tail) { return "blk." + std::to_string(layer) + "." + tail; }

// Stage names carry the layer only on the route that needs it - see MuseBlockCtx::suffix_stages. A one-block
// run gets exactly the names the accepted bring-up wrote, because those rows and files are already evidence;
// a chain gets l_out-0 ... l_out-3 so fifteen stages per block stay attributable and match the reference
// capture's own suffix. The route integer in muse_diag.hip is the only thing that decides it, so a run cannot
// silently pick the other naming. The stage FILE name inherits the row name, so the fact is stated once.
std::string muse_blk_stage_name(const MuseBlockCtx & bc, const char * name) {
    std::string s = bc.suffix_stages ? std::string(name) + "-" + std::to_string(bc.layer) : std::string(name);
    // The route that records a second pass over the same blocks in the same table needs its names separable, and the
    // ONLY place that suffix is appended is here, so a row's own name and every other row's reference to it are
    // produced by one line of code. Both accepted routes leave the field empty and get exactly the names they had.
    s += bc.stage_suffix;
    return s;
}

// An input that IS one of this block's own stage rows is named through the same call that named the row. The chain
// writes l_out-1 and Qcur_normed-2; an inputs column that said l_out or Qcur_normed pointed at a row the table does
// not contain, so a reader could not follow the graph. Deriving the reference from b_stage makes the two impossible
// to disagree. With suffix_stages off this returns exactly the strings the accepted one-block table already has.
static std::string b_in(const MuseBlockCtx & bc, const char * name) { return muse_blk_stage_name(bc, name); }

// The block's input row by its real name: embd_norm for block 0, l_out-<layer-1> for a later block, both from
// MuseBlockCtx::in_name. Unset keeps the accepted one-block text, where the block input was not produced by this
// code and had no row to point at.
static std::string b_block_in(const MuseBlockCtx & bc) { return bc.in_name.empty() ? std::string("block_in") : bc.in_name; }

// The matrices this block multiplies, in the order the block reads them. muse_diag.hip walks the same
// list to report each one's ggml type, uploaded layout and kernel gap, so a run states which matrix
// it could not execute before it executes any of them.
//
// Every name here is the name the file actually carries, taken from the tensor listing of the bring-up
// quant (logs/t19_Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf.info, the blk.0 block) and cross-checked against
// the metadata loader that requires them (src/core/config.cpp:671-678). The output projection is
// attn_output.weight, not any shorter form: no file in the tree carries blk.N.attn_o.weight, so a lookup
// under that name would fail on the first run. The reference graph builds the same tensor from
// LLM_TENSOR_ATTN_OUTPUT (refrepos/.../src/models/muse-glimmer.cpp) and its capture manifest records
// blk.0.attn_output.weight ne=[4096,6656,1], which is the [q_dim, n_embd] shape this call multiplies.
std::vector<std::string> muse_block_matrices(int layer) {
    return { bn(layer, "attn_q.weight"),       bn(layer, "attn_k.weight"),      bn(layer, "attn_v.weight"),
             bn(layer, "attn_gate.weight"),     bn(layer, "attn_output.weight"), bn(layer, "ffn_up.weight"),
             bn(layer, "ffn_gate.weight"),      bn(layer, "ffn_down.weight") };
}

static const DevMat & need_mat(Weights & w, int layer, const char * tail) {
    const std::string n = bn(layer, tail);
    const DevMat * m = w.find_mat(n);
    if (!m) throw std::runtime_error(std::string(muse_blk_gap_matrix) + ": " + n);
    return *m;
}

static const float * need_vec(Weights & w, int layer, const char * tail) {
    const std::string n = bn(layer, tail);
    const float * p = w.find_vec(n);
    if (!p) throw std::runtime_error(std::string(muse_blk_gap_tensor) + ": " + n);
    return p;
}

// Everything that would make this block compute a different function than the reference's is refused
// here, once, before a single launch. Each refusal names the value it found.
static void b_validate(const MuseBlockCtx & bc) {
    if (!bc.c || !bc.w || !bc.gemm || !bc.st) throw std::runtime_error("muse-block: incomplete context (config, weights, gemm and stream are all required)");
    if (bc.layer < 0) throw std::runtime_error("muse-block: no layer selected");
    if (bc.T <= 0) throw std::runtime_error("muse-block: no tokens in this batch");
    if (!bc.pos_host) throw std::runtime_error("muse-block: no absolute position vector; rotary cannot run without it (BL-34)");
    if (bc.rope_mode != "consecutive-pairs" && bc.rope_mode != "halves")
        throw std::runtime_error(std::string(muse_blk_gap_rope_mode) + ": got " + bc.rope_mode);
    const MuseConfig & c = *bc.c;
    if (c.head_dim != 128)
        throw std::runtime_error(std::string(muse_blk_gap_head_dim) + ": head_dim " + std::to_string(c.head_dim));
    if (c.n_head <= 0 || c.n_head_kv <= 0 || c.n_head % c.n_head_kv != 0)
        throw std::runtime_error(std::string(muse_blk_gap_kv_heads) + ": n_head " + std::to_string(c.n_head) +
                                 ", n_head_kv " + std::to_string(c.n_head_kv));
    // A prefix is only meaningful if there is somewhere to read it from. With no cache the keys in front of the batch
    // do not exist, so the combination is refused rather than run against whatever the attention buffer happened to
    // hold: Gemm::attn would happily read `pbase + nt` rows from a buffer allocated for `nt`.
    if (bc.pbase < 0) throw std::runtime_error("muse-block: negative prefix length " + std::to_string(bc.pbase));
    if (bc.pbase != 0 && !bc.kv)
        throw std::runtime_error(std::string(muse_blk_gap_position) + ": pbase " + std::to_string(bc.pbase));
    if ((size_t) bc.layer >= c.is_swa.size())
        throw std::runtime_error("muse-block: layer " + std::to_string(bc.layer) + " has no sliding-window pattern entry");
    // What has to be bounded is the KEYS the block reads, not the tokens in this batch: a windowed block whose batch
    // is one token and whose prefix is 4000 long still reads past a 2048 window. Within one window the causal and
    // causal-windowed masks select the same set of keys, so every route accepted before the window clamp existed ran
    // the mask-free case exactly. Past one window the clamp is what makes the read meaningful, and it reaches only
    // as far as the run declared through seq_cap - the bound its retained KV was sized for; with seq_cap 0 this is
    // exactly the batch-length test the accepted routes ran.
    if (c.is_swa[bc.layer] && c.n_swa > 0) {
        const int64_t allowed = bc.seq_cap > 0 ? (int64_t) bc.seq_cap : (int64_t) c.n_swa;
        if ((int64_t) bc.pbase + bc.T > allowed)
            throw std::runtime_error(std::string(muse_blk_gap_window) + ": keys " +
                                     std::to_string((int64_t) bc.pbase + bc.T) + " (prefix " + std::to_string(bc.pbase) +
                                     " + batch " + std::to_string(bc.T) + ") > bound " + std::to_string(allowed) +
                                     " (window " + std::to_string(c.n_swa) + ") at block " + std::to_string(bc.layer));
    }
    if (c.is_rope(bc.layer)) {
        const int nrot = c.rope_dims > 0 ? c.rope_dims : c.head_dim;
        if (nrot != c.head_dim)
            throw std::runtime_error("muse-block: rope needs the rotated width to equal the head width; components past the rotated width would have to be copied through, and this kernel does not do that yet (rotated " +
                                     std::to_string(nrot) + ", head " + std::to_string(c.head_dim) + ")");
        if (nrot % 2 != 0) throw std::runtime_error("muse-block: rotated width must be even");
    }
}

// The rotary base for one block, in one place, because two callers need the identical value: the ROPE
// row's text and the kernel's arithmetic. A row that named one base while the kernel used another would
// be an unfalsifiable record.
static float b_rope_base(const MuseConfig & c, int layer) {
    const bool swa = (size_t) layer < c.is_swa.size() && c.is_swa[layer];
    return (swa && c.rope_base_swa > 0.0f) ? c.rope_base_swa : c.rope_base;
}

// What the pattern says about this block, recorded in the rows so a reader sees the decision the block
// took rather than inferring it from a layer number, and so nothing claims machinery this increment
// does not build.
//
// The cache line states the TRUTH about the route that ran. Scratch route: attention runs against scratch allocated
// and freed inside this call, so no history is retained between calls - naming a ring or a growing cache would have
// made the row read like a supported policy. Cached route: attention runs against this layer's own retained rows, and
// the row states how many were already in front of the batch and how many were read, because those two numbers ARE
// the cached step's claim; a reader can check them against the batch size and against the run's own sequence length.
//
// The window text follows the same rule: what must fit inside one window is the keys that were read, so the cached
// route states the total rather than the batch length. Both are enforced by b_validate, not asserted here.
static std::string b_mask_fact(const MuseConfig & c, int layer, int T, int pbase, bool cached, int seq_cap) {
    const bool swa = (size_t) layer < c.is_swa.size() && c.is_swa[layer];
    std::string s = "mask=causal";
    if (cached) {
        s += ",cache=per-layer-retained-f16,cache_rows_in_front=" + std::to_string(pbase) +
             ",cache_rows_read=" + std::to_string((int64_t) pbase + T);
    } else {
        s += ",cache=per-call-scratch-no-retained-kv";
    }
    if (!swa) return s + ",window_configured=0,reason=full-attention-block";
    s += ",window_configured=" + std::to_string(c.n_swa);
    const int64_t keys = (int64_t) pbase + T;
    if (seq_cap > 0 && keys > (int64_t) c.n_swa) {
        // Past one window the clamp is real, and the row states it at the LAST query of this batch: that query is at
        // position keys-1 and sees exactly window keys, from key keys-window on. This is the published rule BL-30
        // pinned (the call containing position 2,048 gives sliding layers indices 1..2048 and full layers 0..2048),
        // and it is what makes the edge and the first excluded key machine-readable from ruby_stages.tsv.
        s += ",window_applied=left-clamp-per-query,total_keys=" + std::to_string(keys) +
             ",visible_keys_at_last_query=" + std::to_string(c.n_swa) +
             ",first_visible_key_at_last_query=" + std::to_string(keys - c.n_swa);
    } else if (cached) {
        s += ",window_applied=none-all-read-keys-inside-one-window,total_keys=" + std::to_string(keys);
    } else {
        s += ",window_applied=none-batch-fits-inside-one-window";
    }
    s += ",batch_tokens=" + std::to_string(T);
    return s;
}

// Numbers in a row must be the numbers, not a rounded rendering of them. std::to_string on a float gives
// six decimals, which renders the reference's post-sublayer epsilon 1e-8 as the string 0.000000: a row
// that reads as an exact zero is worse than no row, because a reader cannot tell a rounding artefact from
// a real zero. %g prints the shortest exact-decimal form, so 1e-08 and 1e-05 read as themselves and
// 500000 does not sprout six pointless decimals.
static std::string b_num(float v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.9g", (double) v);
    return buf;
}

static std::string b_rope_fact(const MuseConfig & c, int layer, const std::string & mode) {
    if (!c.is_rope(layer)) return "rope_applied=no,n_rot=0,reason=pattern-nope-for-this-block";
    const int nrot = c.rope_dims > 0 ? c.rope_dims : c.head_dim;
    const float base = b_rope_base(c, layer);
    // The base is chosen the way the reference chooses it: the trained SWA base for a block that has a
    // sliding window, the runtime base otherwise (llama-model.cpp:3342 reads
    // hparams.is_swa(il) ? rope_freq_base_train_swa : cparams.rope_freq_base). For this model the file
    // carries no separate SWA key, so both metadata values are 500000 and the distinction is invisible in
    // the comparison - which is exactly why it is written the reference's way rather than collapsed.
    return "rope_applied=yes,n_rot=" + std::to_string(nrot) + ",rope_pairing=" + mode +
           ",rope_theta_base=" + b_num(base) + ",position=absolute";
}

// PERF-5 candidate B. b_wait is the conditional half of b_launch_sync: it does exactly what the call it replaces did,
// or nothing, and it adds no error check of its own. That matters more than it looks: hipGetLastError() clears the
// error state, so an extra check in a helper would consume a failure that a later site is today the one to report,
// and would move where an error surfaces. b_launch_sync keeps its own check in the same order as today - refused
// launch first, then the wait - so with wait=true the two helpers run the same calls, in the same order, as the code
// they replace. With wait=false the only difference is the absent hipStreamSynchronize.
static void b_wait(hipStream_t st, const char * what, bool wait) {
    if (wait)
        b_ck(hipStreamSynchronize(st), what);
}

static void b_launch_sync(hipStream_t st, const char * what, bool wait = true) {
    b_ck(hipGetLastError(), what);
    b_wait(st, what, wait);
}

void muse_block_head(const MuseBlockCtx & bc, const DevBuf & block_in, DevBuf & normed, DevBuf & q, DevBuf & k,
                     DevBuf & v, DevBuf & gate, MuseStageReporter * rep) {
    b_validate(bc);
    if (!rep) throw std::runtime_error("muse-block: no stage reporter");
    const bool w = bc.stage_waits;   // false only on a generation route whose reporter reads nothing back
    const MuseConfig & c = *bc.c;
    const int T = bc.T, E = c.n_embd;
    const int QD = c.q_dim(), KVD = c.kv_dim();
    hipStream_t st = bc.st;

    // attn_norm: weighted, metadata epsilon (muse-glimmer.cpp:86)
    const float * an = need_vec(*bc.w, bc.layer, "attn_norm.weight");
    normed.alloc((size_t) T * E * 4);
    k_b_rmsnorm_w<<<T, 256, 0, st>>>(block_in.as<float>(), an, normed.as<float>(), E, c.eps);
    b_launch_sync(st, "attn_norm launch", w);
    rep->stage(muse_blk_stage_name(bc, "attn_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
               b_block_in(bc) + "," + bn(bc.layer, "attn_norm.weight") + ",eps=" + b_num(c.eps) + ",weighted=once",
               normed.as<float>(), (long long) T * E);

    // q, k, v and the gate from that same normed input (muse-glimmer.cpp:93 build_qkv and :97
    // build_lora_mm(wqkv_gate, attn_inp), where attn_inp is the norm saved before build_qkv).
    struct { const char * stage, * tail; DevBuf * dst; int n; } proj[] = {
        { "Qcur", "attn_q.weight", &q, QD },
        { "Kcur", "attn_k.weight", &k, KVD },
        { "Vcur", "attn_v.weight", &v, KVD },
        { "gate", "attn_gate.weight", &gate, QD },
    };
    for (auto & p : proj) {
        p.dst->alloc((size_t) T * p.n * 4);
        bc.gemm->run(need_mat(*bc.w, bc.layer, p.tail), normed.as<float>(), E, p.dst->as<float>(), p.n, T);
        b_wait(st, "projection", w);
        rep->stage(muse_blk_stage_name(bc, p.stage), "MULMAT", bc.layer, { p.n, T, 1, 1 },
                   b_in(bc, "attn_norm") + "," + bn(bc.layer, p.tail), p.dst->as<float>(), (long long) T * p.n);
    }
}

void muse_block_tail(const MuseBlockCtx & bc, const DevBuf & q, const DevBuf & k, const DevBuf & v,
                     const DevBuf & gate, const DevBuf & residual_in, DevBuf & l_out, MuseStageReporter * rep) {
    b_validate(bc);
    if (!rep) throw std::runtime_error("muse-block: no stage reporter");
    const bool w = bc.stage_waits;   // false only on a generation route whose reporter reads nothing back
    const MuseConfig & c = *bc.c;
    const int T = bc.T, E = c.n_embd;
    const int QD = c.q_dim(), KVD = c.kv_dim();
    const int NH = c.n_head, NKV = c.n_head_kv, HD = c.head_dim, FF = c.n_ff;
    const bool rope_on = c.is_rope(bc.layer);
    const int nrot = rope_on ? (c.rope_dims > 0 ? c.rope_dims : c.head_dim) : 0;
    const std::string rope_fact = b_rope_fact(c, bc.layer, bc.rope_mode),
                    mask_fact = b_mask_fact(c, bc.layer, T, bc.pbase, bc.kv != nullptr, bc.seq_cap);
    hipStream_t st = bc.st;
    // One block per 256 elements OF THE ARRAY BEING WALKED: an element-count-derived grid, never a
    // borrowed one, because the attention tail moves between QD-wide, E-wide and FF-wide arrays and a
    // grid sized for one of them silently under-writes another.
    auto b_grid = [](int64_t n) -> unsigned { return (unsigned) ((n + 255) / 256); };

    // --- QK-norm: weighted RMS at row length head_dim (muse-glimmer.cpp:102-103), the reviewed
    // 128-wide kernel so the rounding is the one already derived for BL-60 rather than a new one.
    // The eps is the layer epsilon, not the post-sublayer one: this is build_norm(..., il).
    const float * qnw = need_vec(*bc.w, bc.layer, "attn_q_norm.weight");
    const float * knw = need_vec(*bc.w, bc.layer, "attn_k_norm.weight");
    DevBuf qn, kn;
    qn.alloc((size_t) T * QD * 4);
    kn.alloc((size_t) T * KVD * 4);
    if (muse_qk_norm_launch(q.as<float>(), qnw, qn.as<float>(), T * NH, c.eps, st) != 0)
        throw std::runtime_error("muse-block: the QK-norm kernel refused to launch for Q");
    b_wait(st, "Qcur_normed", w);
    rep->stage(muse_blk_stage_name(bc, "Qcur_normed"), "RMS_NORM", bc.layer, { HD, (int64_t) T * NH, 1, 1 },
               b_in(bc, "Qcur") + "," + bn(bc.layer, "attn_q_norm.weight") + ",eps=" + b_num(c.eps) +
                   ",row=head_dim=128,weighted=once",
               qn.as<float>(), (long long) T * QD);
    if (muse_qk_norm_launch(k.as<float>(), knw, kn.as<float>(), T * NKV, c.eps, st) != 0)
        throw std::runtime_error("muse-block: the QK-norm kernel refused to launch for K");
    b_wait(st, "Kcur_normed", w);
    rep->stage(muse_blk_stage_name(bc, "Kcur_normed"), "RMS_NORM", bc.layer, { HD, (int64_t) T * NKV, 1, 1 },
               b_in(bc, "Kcur") + "," + bn(bc.layer, "attn_k_norm.weight") + ",eps=" + b_num(c.eps) +
                   ",row=head_dim=128,weighted=once,k-weight-is-ones-at-conversion=yes",
               kn.as<float>(), (long long) T * KVD);

    // --- Rotary on Q and K only (never V), and only where the pattern says so. A NoPE block launches
    // nothing here and emits no ROPE row at all, which is what BL-53 requires so a missing flag can
    // never be read as a pass.
    DevBuf qr, kr;
    const float * q_rope = qn.as<float>();
    const float * k_rope = kn.as<float>();
    if (rope_on) {
        // The positions the kernel reads live in DEVICE memory. bc.pos_host is host storage by contract, so
        // it is uploaded here, on this same stream, and posd outlives both rotations below: a kernel that
        // dereferenced a host pointer would fault or read garbage, and on an APU with unified addressing it
        // can even appear to work, which is the worst possible failure for a numerical comparison.
        // Uploading here rather than accepting a device pointer also means a caller cannot hand in a buffer
        // that is on another stream or already freed.
        //
        // The values are the ABSOLUTE position of each token, taken from the caller's vector rather than
        // derived from the row index: the ladder's batches are contiguous from zero today, and BL-34
        // requires the row identity to come from the submitted position even when that is the case.
        DevBuf posd;
        posd.alloc((size_t) T * sizeof(int64_t));
        b_ck(hipMemcpyAsync(posd.p, bc.pos_host, (size_t) T * sizeof(int64_t), hipMemcpyHostToDevice, st),
             "upload absolute positions");
        b_ck(hipStreamSynchronize(st), "upload absolute positions");

        const float base = b_rope_base(c, bc.layer);
        const int halves = bc.rope_mode == "halves" ? 1 : 0;
        const int64_t * pos_dev = posd.as<const int64_t>();
        qr.alloc((size_t) T * QD * 4);
        kr.alloc((size_t) T * KVD * 4);
        const int64_t qp = (int64_t) T * NH * (nrot / 2);
        k_b_rope<<<(unsigned) ((qp + 255) / 256), 256, 0, st>>>(qn.as<float>(), qr.as<float>(), pos_dev, NH, HD,
                                                               nrot, base, halves, qp);
        b_launch_sync(st, "Qcur_rope launch", w);
        rep->stage(muse_blk_stage_name(bc, "Qcur_rope"), "ROPE", bc.layer, { HD, (int64_t) T * NH, 1, 1 },
                   b_in(bc, "Qcur_normed") + "," + rope_fact, qr.as<float>(), (long long) T * QD);
        const int64_t kp = (int64_t) T * NKV * (nrot / 2);
        k_b_rope<<<(unsigned) ((kp + 255) / 256), 256, 0, st>>>(kn.as<float>(), kr.as<float>(), pos_dev, NKV, HD,
                                                               nrot, base, halves, kp);
        b_launch_sync(st, "Kcur_rope launch", w);
        rep->stage(muse_blk_stage_name(bc, "Kcur_rope"), "ROPE", bc.layer, { HD, (int64_t) T * NKV, 1, 1 },
                   b_in(bc, "Kcur_normed") + "," + rope_fact, kr.as<float>(), (long long) T * KVD);
        q_rope = qr.as<float>();
        k_rope = kr.as<float>();
    }

    // --- K,V into the f16 cache layout attention reads. Reported inside the attention row rather
    // than as its own stage: it is a width change, not a graph node, and the reference has no node
    // to join it to.
    //
    // Two destinations, one kernel and one layout. Scratch (every accepted route): rows allocated for this call and
    // freed when the block returns, and read back from the same address. A layer's retained cache (a cached step): the
    // same rows written at row `pbase`, and attention handed row 0 of the same buffer so it reads the prefix and this
    // batch's rows in one pass. The pack offset and the read address are the only difference between the two routes,
    // and both come from one `slot` call, so a route cannot read the rows after its prefix in place of the prefix.
    __half * kc_p = nullptr, * vc_p = nullptr, * kc_r = nullptr, * vc_r = nullptr;
    DevBuf kc_scratch, vc_scratch;
    if (bc.kv) {
        MuseKvSlot sl;
        bc.kv->slot(bc.layer, bc.pbase, T, &sl);
        kc_p = sl.k_pack;
        vc_p = sl.v_pack;
        kc_r = sl.k_read;
        vc_r = sl.v_read;
    } else {
        kc_scratch.alloc((size_t) T * KVD * 2);
        vc_scratch.alloc((size_t) T * KVD * 2);
        kc_p = kc_scratch.as<__half>();
        vc_p = vc_scratch.as<__half>();
        // With no cache there is no prefix, so the batch's rows start at key 0 and the read address and the pack
        // address are the same buffer - which is exactly what it means for `pbase` to be 0 here.
        kc_r = kc_p;
        vc_r = vc_p;
    }
    {
        const int64_t n = (int64_t) T * KVD;
        k_b_kv_pack<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(k_rope, v.as<float>(), kc_p, vc_p, n);
        b_launch_sync(st, "kv pack launch");
    }

    // --- Attention with the gate. Gemm::attn (gemm.hip:1493-1523) is two rocblas GEMMs over an f16
    // cache, k_attn_softmax (:1461) and k_attn_gate (:1484), which multiplies the attention output by
    // 1/(1+expf(-gate)) - so the reference's attn_gate_sig and attn_gated nodes (:119-121) happen
    // inside this call, before the output projection at :124, in the order the reference sets.
    // Consequence, stated rather than hidden: this run produces NO separate attn_gate_sig row and NO
    // pre-gate attn_out row, so those two BL-53 capture rows stay unproduced here.
    // scale is the reference's kq_scale = 1/sqrtf(head_dim) (muse-glimmer.cpp:77, passed at :116);
    // the qk_scale_factor this model folds into attn_q_norm at conversion rides on the norm weight
    // (:100-101), so applying any other scale here would be a second, invented factor.
    DevBuf ao;
    ao.alloc((size_t) T * QD * 4);
    // The window argument carries CTX-1's clamp: windowed blocks hand the kernel the file's window, so a query at
    // position q reads keys max(0, q - window + 1) .. q; full-attention blocks hand 0 and read the whole prefix, as
    // they always have. Every query inside its first window computes boundary 0 and takes exactly the loops the
    // accepted runs took, so those bytes do not move - see k_attn_softmax (gemm.hip) for the same statement.
    const bool swa_layer = (size_t) bc.layer < c.is_swa.size() && c.is_swa[bc.layer];
    bc.gemm->attn(q_rope, kc_r, vc_r, gate.as<float>(), ao.as<float>(), T, bc.pbase, NH, NKV,
                  HD, 1.0f / sqrtf((float) HD), (swa_layer && c.n_swa > 0) ? c.n_swa : 0);
    b_wait(st, "attention", w);
    // The op token ATTENTION is a LOCAL diagnostic label, not a member of the accepted operation
    // vocabulary: this engine runs no flash-attention kernel, so claiming FLASH_ATTN_EXT would describe a
    // kernel that does not exist here. One row covers the reference's attn_out, attn_gate_sig and
    // attn_gated nodes because the gate is fused inside Gemm::attn; the row says so, and the comparison
    // joins on operation and inputs rather than on a name either side invented.
    rep->stage(muse_blk_stage_name(bc, "attn_gated"), "ATTENTION", bc.layer, { HD, (int64_t) T * NH, 1, 1 },
               (rope_on ? b_in(bc, "Qcur_rope") + "," + b_in(bc, "Kcur_rope") + ",Vcur" : b_in(bc, "Qcur_normed") + "," + b_in(bc, "Kcur_normed") + ",Vcur") +
                   ",gate,op-label-is-local-diagnostic=yes,realised=two-rocblas-gemms+k_attn_softmax+k_attn_gate"
                   "(gemm.hip:1493-1523),kv_dtype=f16,scale=1/sqrt(head_dim),"
                   "gate=sigmoid-fused-before-output-projection,covers-reference-nodes=attn_out+attn_gate_sig+"
                   "attn_gated," +
                   mask_fact + ",rope_applied=" + (rope_on ? "yes" : "no"),
               ao.as<float>(), (long long) T * QD);

    // --- output projection, then the post-attention norm at post_eps and its weight, then residual.
    DevBuf cur, pan, ffn_inp;
    cur.alloc((size_t) T * E * 4);
    bc.gemm->run(need_mat(*bc.w, bc.layer, "attn_output.weight"), ao.as<float>(), QD, cur.as<float>(), E, T);
    b_wait(st, "attn_output", w);
    rep->stage(muse_blk_stage_name(bc, "attn_o_proj"), "MULMAT", bc.layer, { E, T, 1, 1 },
               b_in(bc, "attn_gated") + "," + bn(bc.layer, "attn_output.weight"), cur.as<float>(), (long long) T * E);

    // The norm writes its own buffer, not the projection's: see the no-alias contract on k_b_rmsnorm_w.
    // eps here is the reference's post_norm_eps, not a metadata value (muse-glimmer.cpp:63-64, applied at
    // :128-129), which the row states because the file carries no key for it.
    const float * apn = need_vec(*bc.w, bc.layer, "post_attention_norm.weight");
    pan.alloc((size_t) T * E * 4);
    k_b_rmsnorm_w<<<T, 256, 0, st>>>(cur.as<float>(), apn, pan.as<float>(), E, c.post_eps);
    b_launch_sync(st, "post_attention_norm launch", w);
    rep->stage(muse_blk_stage_name(bc, "attn_post_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
               b_in(bc, "attn_o_proj") + "," + bn(bc.layer, "post_attention_norm.weight") + ",eps=" + b_num(c.post_eps) +
                   ",eps-is-reference-constant-not-metadata=yes,weighted=once",
               pan.as<float>(), (long long) T * E);

    ffn_inp.alloc((size_t) T * E * 4);
    k_b_add<<<b_grid((int64_t) T * E), 256, 0, st>>>(pan.as<float>(), residual_in.as<float>(), ffn_inp.as<float>(),
                                                     (int64_t) T * E);
    b_launch_sync(st, "ffn_inp launch", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_inp"), "ADD", bc.layer, { E, T, 1, 1 }, b_in(bc, "attn_post_norm") + "," + b_block_in(bc), ffn_inp.as<float>(),
               (long long) T * E);

    // --- FFN: norm, up and gate from the same normed input, silu(gate)*up, down.
    DevBuf fn, fu, fg, fsw, pfn;
    fn.alloc((size_t) T * E * 4);
    k_b_rmsnorm_w<<<T, 256, 0, st>>>(ffn_inp.as<float>(), need_vec(*bc.w, bc.layer, "ffn_norm.weight"),
                                     fn.as<float>(), E, c.eps);
    b_launch_sync(st, "ffn_norm launch", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
               b_in(bc, "ffn_inp") + "," + bn(bc.layer, "ffn_norm.weight") + ",eps=" + b_num(c.eps) + ",weighted=once",
               fn.as<float>(), (long long) T * E);

    fu.alloc((size_t) T * FF * 4);
    bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_up.weight"), fn.as<float>(), E, fu.as<float>(), FF, T);
    b_wait(st, "ffn_up", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_up"), "MULMAT", bc.layer, { FF, T, 1, 1 }, b_in(bc, "ffn_norm") + "," + bn(bc.layer, "ffn_up.weight"),
               fu.as<float>(), (long long) T * FF);

    fg.alloc((size_t) T * FF * 4);
    bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_gate.weight"), fn.as<float>(), E, fg.as<float>(), FF, T);
    b_wait(st, "ffn_gate", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_gate"), "MULMAT", bc.layer, { FF, T, 1, 1 }, b_in(bc, "ffn_norm") + "," + bn(bc.layer, "ffn_gate.weight"),
               fg.as<float>(), (long long) T * FF);

    fsw.alloc((size_t) T * FF * 4);
    k_b_silu_mul<<<b_grid((int64_t) T * FF), 256, 0, st>>>(fg.as<float>(), fu.as<float>(), fsw.as<float>(),
                                                           (int64_t) T * FF);
    b_launch_sync(st, "ffn_swiglu launch", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_swiglu"), "SWIGLU", bc.layer, { FF, T, 1, 1 },
               b_in(bc, "ffn_gate") + "," + b_in(bc, "ffn_up") +
                   ",form=silu(gate)*up,silu=x/(1+exp(-x))(vec.h:1090),operand=gate-activated"
                   "(vec.cpp:538),clamp=none-not-configured-for-this-model,llama-graph.cpp:2676=yes",
               fsw.as<float>(), (long long) T * FF);

    cur.alloc((size_t) T * E * 4);
    bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_down.weight"), fsw.as<float>(), FF, cur.as<float>(), E, T);
    b_wait(st, "ffn_down", w);
    // The reference names this tensor ffn_out at the cb() site (muse-glimmer.cpp:151) because build_ffn
    // returns the down-projection result; the row keeps the weight-derived name this ladder uses for
    // MULMAT rows and states the reference's name in the free-text column so the join needs no guessing.
    rep->stage(muse_blk_stage_name(bc, "ffn_down"), "MULMAT", bc.layer, { E, T, 1, 1 },
               b_in(bc, "ffn_swiglu") + "," + bn(bc.layer, "ffn_down.weight") + ",reference-cb-name=ffn_out", cur.as<float>(),
               (long long) T * E);

    const float * fpn = need_vec(*bc.w, bc.layer, "post_ffw_norm.weight");
    pfn.alloc((size_t) T * E * 4);
    k_b_rmsnorm_w<<<T, 256, 0, st>>>(cur.as<float>(), fpn, pfn.as<float>(), E, c.post_eps);
    b_launch_sync(st, "post_ffw_norm launch", w);
    rep->stage(muse_blk_stage_name(bc, "ffn_post_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
               b_in(bc, "ffn_down") + "," + bn(bc.layer, "post_ffw_norm.weight") + ",eps=" + b_num(c.post_eps) +
                   ",eps-is-reference-constant-not-metadata=yes,weighted=once",
               pfn.as<float>(), (long long) T * E);

    l_out.alloc((size_t) T * E * 4);
    k_b_add<<<b_grid((int64_t) T * E), 256, 0, st>>>(pfn.as<float>(), ffn_inp.as<float>(), l_out.as<float>(),
                                                     (int64_t) T * E);
    b_launch_sync(st, "l_out launch", w);
    rep->stage(muse_blk_stage_name(bc, "l_out"), "ADD", bc.layer, { E, T, 1, 1 }, b_in(bc, "ffn_post_norm") + "," + b_in(bc, "ffn_inp"), l_out.as<float>(),
               (long long) T * E);

    // Last statement in the block, after the final residual is computed AND reported, because `filled` is what the
    // next batch is told this layer holds: a count that stands for block completion has to be moved by a completed
    // block. The K and V rows were written earlier and cannot be unwritten, but a block that throws in the output
    // projection, the FFN or this residual did not produce the hidden state those rows belong with, so its rows stay
    // out of the count and the next `slot` call refuses on the mismatch rather than reading them as a prefix.
    if (bc.kv) bc.kv->advance(bc.layer, T);
}

} // namespace g9
