#include "muse_graph.h"
#include "muse_attn_fused.h"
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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// This file writes the f16 KV cache attention reads, so it names the half type and its conversion
// directly rather than relying on a translation unit that happens to have pulled them in already.
#include <hip/hip_fp16.h>

// The accepted BL-116 q8_0 codec, vendored byte-for-byte (SHA-256 in the BL-116 evidence note: muse_kv_q8_hip.h
// 29b38538e405e1da..., muse_kv_q8.h b4a40c19e306951b...). It is NOT edited here and NOT called to do the runtime's
// packing - its per-row launches are the right shape for a fixture and the wrong shape for a 52-layer block chain.
// What this file takes from it is the codec's own bit casts, which the quantized kernels below call, and which
// g9-kvq8test uses as the oracle these kernels' bytes are compared against.
#include "kvq8/muse_kv_q8_hip.h"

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

// ---- BL-116: the quantized (`q8_0`) plane kernels ---------------------------------------------------------------
// These exist because `Gemm::attn` is two rocBLAS GEMMs over f16 rows and this increment does not touch it, so a
// quantized retained plane has to be (a) written by kernels that produce EXACTLY the accepted BL-116 codec's bytes and
// (b) decoded back to f16 for the rows a block reads. Both are here, and neither is a fresh definition of the codec:
// every operation below is the accepted `kvq8/muse_kv_q8_hip.h` kernel's own operation sequence, with `row` replaced
// by `first_row + blockIdx.x` so a whole batch is packed in one launch instead of one launch per row. The bit casts
// are that header's `dev_f32_to_half_bits` / `dev_half_bits_to_f32`, called rather than re-typed, and g9-kvq8test
// compares these kernels' bytes against the accepted per-row kernels over the codec's own case classes rather than
// leaving the match as a claim in a comment.
//
// Layout, per plane, exactly as the accepted layout defines it: all codes (one i8 per value, row stride `kv_dim`),
// then that plane's whole scale region (one f16 per 32-value block, row stride `kv_dim / 32`, little-endian). Hence
// every scale address below is made from `plane_rows`, the number of rows the PLANE holds.
//
// One block per batch row (validate and pack) or per row-and-block (decode), 256 threads. The block-parallel form is
// the accepted per-row kernel's thread structure unchanged: within a 32-value block, thread 0 writes the scale pair
// and the lanes stride the 32 codes, with the same `__syncthreads()` between blocks that the accepted kernel has.
//
// Rounding and clamping are the accepted ones, stated here because a reader must be able to check them:
//   amax = max over the block of fabsf(x)              (a comparison chain, so a NaN never becomes the max)
//   d    = amax / 127.0f ; scale = f16_bits(d)          (round-to-nearest-even, the vendored converter)
//   id   = d ? 1.0f / d : 0.0f                          (a zero-scale block codes to zeros, as the accepted one does)
//   code = clamp((int)roundf(x * id), -127, +127) stored as one two's-complement byte
// and the read decodes `(float)(int8_t)code * f32_from_f16_bits(scale)`, rounded to f16 ONCE because that is what
// the GEMM operand type is: the stored value is the decoded product, not a second quantization of it.
__global__ void k_b_kv_val_q8(const float * __restrict__ src, int kv_dim, int * __restrict__ flag, int64_t n_rows) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const float * x = src + r * (int64_t) kv_dim;
    __shared__ int bad[1];
    if (threadIdx.x == 0) bad[0] = 0;
    __syncthreads();
    const int blocks = kv_dim / 32;
    for (int b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(x[b * 32 + i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t sc = musekvhip::dev_f32_to_half_bits(d);
        const bool fin = ((sc >> 10) & 0x1fu) != 31u;
        const bool zero = (sc & 0x7fffu) == 0u;
        int local = 0;
        if (amax != 0.0f && !fin) local = 1;      // a block whose scale would be inf or nan is not representable
        if (amax != 0.0f && zero) local = 1;      // ...nor one whose non-zero amax rounds to a zero scale
        const float id = d ? 1.0f / d : 0.0f;
        for (int i = (int) threadIdx.x; i < 32; i += (int) blockDim.x)
            if (!isfinite(x[b * 32 + i] * id)) local = 1;
        if (local) atomicMax(bad, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0 && bad[0]) atomicMax(flag, 1);
}

__global__ void k_b_kv_val_f16(const float * __restrict__ src, int kv_dim, int * __restrict__ flag, int64_t n_rows) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const float * x = src + r * (int64_t) kv_dim;
    __shared__ int bad[1];
    if (threadIdx.x == 0) bad[0] = 0;
    __syncthreads();
    int local = 0;
    for (int d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        const float v = x[d];
        if (!isfinite(v)) local = 1;
        const uint16_t h = musekvhip::dev_f32_to_half_bits(v);
        if (v != 0.0f && ((h >> 10) & 0x1fu) == 31u) local = 1;   // a finite f32 whose f16 image is inf/nan
    }
    if (local) atomicMax(bad, 1);
    __syncthreads();
    if (threadIdx.x == 0 && bad[0]) atomicMax(flag, 1);
}

__global__ void k_b_kv_pack_q8(const float * __restrict__ src, uint8_t * __restrict__ codes,
                               uint8_t * __restrict__ scales, int kv_dim, int blocks, int64_t n_rows) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) return;
    const float * x = src + r * (int64_t) kv_dim;
    const int64_t code_off = r * kv_dim;          // `codes`/`scales` already point at THIS batch's first row
    const int64_t scale_off = r * blocks * 2;
    for (int b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(x[b * 32 + i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t sc = musekvhip::dev_f32_to_half_bits(d);
        if (threadIdx.x == 0) {
            scales[scale_off + b * 2] = (uint8_t) (sc & 0xffu);
            scales[scale_off + b * 2 + 1] = (uint8_t) ((sc >> 8) & 0xffu);
        }
        const float id = d ? 1.0f / d : 0.0f;
        for (int i = (int) threadIdx.x; i < 32; i += (int) blockDim.x) {
            int code = (int) roundf(x[b * 32 + i] * id);
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            codes[code_off + b * 32 + i] = (uint8_t) code;
        }
        __syncthreads();
    }
}

// The f16 plane's pack, element-for-element the accepted `k_b_kv_pack` conversion (`__float2half_rn`), with the
// accepted launch shape (one element per thread, 256-thread blocks over the batch's value count).
__global__ void k_b_kv_pack_f16(const float * __restrict__ src, __half * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_b_kv_decode_q8(const uint8_t * __restrict__ codes, const uint8_t * __restrict__ scales,
                                 __half * __restrict__ dst, int kv_dim, int blocks) {
    const int64_t r = blockIdx.y;
    const int b = (int) blockIdx.x;
    const uint16_t sc = (uint16_t) (scales[r * blocks * 2 + b * 2] |
                                    ((uint16_t) scales[r * blocks * 2 + b * 2 + 1] << 8));
    const float d = musekvhip::dev_half_bits_to_f32(sc);
    for (int i = threadIdx.x; i < 32; i += blockDim.x)
        dst[r * (int64_t) kv_dim + b * 32 + i] = __float2half_rn((float) (int8_t) codes[r * kv_dim + b * 32 + i] * d);
}

// One f16 status word per pack, device-resident and reused: the cache owns it (`pack_flag`), so two caches - a test's
// and a run's, or two tests' - cannot read each other's verdict. The accepted protocol reads the flag back BEFORE any
// write and the runtime does the same.
static void b_ck(hipError_t e, const char * what);   // defined with the cache helpers below

// Copy `rows` rows of ONE plane between two buffers that may be held at different depths. An f16 plane is one
// contiguous run per row range. A `q8_0` plane is TWO: its codes region and its scale region, each with its own row
// stride, and the scale region of each side begins after THAT side's whole codes region - which is why the two
// `plane_rows` arguments are separate and why no single "row bytes" multiply can serve a wrapped staging copy.
// The caller still splits the range into wrap runs; nothing about the ring's row arithmetic changed here.
static void b_plane_copy(uint8_t * dst, long long dst_plane_rows, const uint8_t * src, long long src_plane_rows,
                         MuseKvKind kind, int kv_dim, long long dst_row0, long long src_row0, long long rows,
                         hipStream_t st, const char * what) {
    if (rows <= 0) return;
    if (kind == MuseKvKind::q8_0) {
        const long long nb = (long long) kv_dim / 32LL * 2LL;
        b_ck(hipMemcpyAsync(dst + dst_row0 * kv_dim, src + src_row0 * kv_dim, (size_t) rows * kv_dim,
                            hipMemcpyDeviceToDevice, st), what);
        b_ck(hipMemcpyAsync(dst + dst_plane_rows * kv_dim + dst_row0 * nb,
                            src + src_plane_rows * kv_dim + src_row0 * nb, (size_t) rows * nb,
                            hipMemcpyDeviceToDevice, st), what);
    } else {
        const long long rb = (long long) kv_dim * 2LL;
        b_ck(hipMemcpyAsync(dst + dst_row0 * rb, src + src_row0 * rb, (size_t) rows * rb,
                            hipMemcpyDeviceToDevice, st), what);
    }
}

// A plane's own byte extent for `rows` rows. `row_bytes` is the cache's realized per-row cost for that plane.
static size_t b_plane_bytes(long long rows, long long row_bytes) { return (size_t) (rows * row_bytes); }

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
    // r3 reviewer point (4): vector bookkeeping must not be able to throw after an allocation exists.
    // resize/assign throw BEFORE any hipMalloc runs, so the loop below only writes into storage that is
    // already owned: each hipMalloc's output pointer goes directly into its vector slot, and the only code
    // between "allocation succeeded" and "pointer owned" is the hardware itself. A failed hipMalloc leaves a
    // nullptr the release() path already tolerates. This also makes a repeated init safe: release() above
    // returns every vector to empty, so resize here cannot leave stale rows.
    k.assign((size_t) n_layers, nullptr);
    v.assign((size_t) n_layers, nullptr);
    filled.assign((size_t) n_layers, 0);
    in_flight.assign((size_t) n_layers, 0);
    in_flight_rows.assign((size_t) n_layers, -1);
    const size_t bytes = (size_t) cap_rows * (size_t) kvd * sizeof(__half);
    for (int l = 0; l < n_layers; ++l) {
        hipError_t e = hipMalloc(&k[(size_t) l], bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(bytes);
        b_ck(e, "KV cache K allocation");
        e = hipMalloc(&v[(size_t) l], bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(bytes);
        b_ck(e, "KV cache V allocation");
        b_ck(hipMemset(k[(size_t) l], 0, bytes), "zero KV cache K");
        b_ck(hipMemset(v[(size_t) l], 0, bytes), "zero KV cache V");
    }
    layers = n_layers;
    capacity = cap_rows;
    kv_dim = kvd;
    // BL-116: the control route's planes are f16 and only f16 - `init` has no kind argument to give them - but its
    // realized row cost is still recorded, because reset() and the notes read those fields rather than re-deriving a
    // second f16 formula that could disagree with the one the allocation above used.
    kinds = MuseKvPlanes{};
    k_row_bytes = v_row_bytes = (long long) kvd * 2LL;
}

// BL-115 (r3). RETAINED storage and STAGING storage, sized and accounted separately.
//
// Retained: a windowed layer holds `min(window, cap_rows)` rows, so its retained cost is the file's own and
// never a function of the prompt - which is the whole point of bounding it - and never more than control
// either: r2 sized the ring at the window even when the run's bound was SMALLER, which cost rows no sequence
// could reach (r2 verdict, point 3). When the bound reaches the window, exactly `window` is enough, and the
// argument is one line: after a commit that ends at absolute position e the oldest resident row is e - window,
// and the earliest key any later query can still read is (e + 1) - window, so the row a commit reuses is
// always one the published rule has already dropped. When the ring sits at `cap` instead, the bound check
// makes every batch end at or before cap, so no wrap is reachable and the linear ring IS the whole sequence.
// A full-attention (NoPE) layer keeps all `cap_rows` rows - the rule never drops its history.
//
// Staging: one shared buffer is where attention reads after the first wrap; its depth can never exceed
// what a staged batch could actually occupy - min(window - 1, cap - 1) prefix rows plus the EFFECTIVE
// admission min(admit, ring). Batches bigger than that are refused rather than split: safe splitting is not
// implemented, and guessing at one is how a window loses a row without saying so. The effective admission is
// derived once from the actual bounds (r4 point 1), which is what keeps every commit destination within two
// runs of the ring's wrap.
//
// Checked preallocation arithmetic: the geometry is costed against the device's free bytes BEFORE the first
// hipMalloc, every product and sum overflow-checked, and the run is refused naming required-vs-free - or
// naming a card that will not answer the question at all, because an unmeasured ask is not an admitted ask.
// Bookkeeping then mirrors init(): vectors sized before any allocation, pointers allocated directly into
// owned storage, so no window exists in which a live allocation is unowned (r2 verdict, point 4).
void MuseKvCache::init_bounded(int n_layers, int cap_rows, int kvd, const std::vector<bool> & is_swa,
                               int window, int admit, const MuseKvPlanes & kv, bool direct) {
    release();
    if (n_layers <= 0 || cap_rows <= 0 || kvd <= 0 || window <= 0 || admit <= 0 ||
        (size_t) n_layers != is_swa.size())
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": bounded init wants layers, rows, kv width,"
                                 " a positive window and admit and one pattern entry per layer; got layers " +
                                 std::to_string(n_layers) + ", rows " + std::to_string(cap_rows) + ", kv width " +
                                 std::to_string(kvd) + ", window " + std::to_string(window) + ", admit " +
                                 std::to_string(admit) + ", pattern " + std::to_string(is_swa.size()));
    ring_rows = window < cap_rows ? window : cap_rows;   // retained: the window, or the bound when that is smaller
    // ONE effective admission derived from the actual bounds (r4 verdict point 1): r3 REFUSED admit > ring,
    // which - with the generation route passing its fixed 512 - rejected valid short runs (T=5, 24 steps:
    // ring = min(window, 29) = 29 < 512). A requested admit larger than the ring never named a capability the
    // cache lacked: no batch can exceed the bound the ring already covers, so the request clamps instead of
    // quarrelling. The route's estimator computes min(admit, ring) by the same formula from the same inputs.
    admit_rows = admit < ring_rows ? admit : ring_rows;
    const long long cap_prefix_max = (long long)cap_rows - 1 < (long long)window - 1
                                         ? (long long)cap_rows - 1 : (long long)window - 1;
    // ws_rows in long long, guarded BEFORE the room question (r4: check overflow before the int addition):
    // with the admission clamped to the ring, ws <= 2*ring - 1, so the ring-arithmetic guard pre-empts at
    // kvd >= 2 - but kvd 1 leaves room for the SUM to leave int while every product check passes, and an
    // overflowed int here would silently shrink staging under a later copy. Deterministic named refusal.
    const long long ws_ll = cap_prefix_max + (long long)admit_rows;
    if (ws_ll > (long long)2147483647)
        throw std::runtime_error(std::string(muse_blk_gap_cache_room) + ": this bounded geometry asks a staging "
                                 "depth of " + std::to_string(ws_ll) + " rows, which does not fit the row "
                                 "counts the buffer arithmetic uses; refused before any room question is asked");
    ws_rows = (int)ws_ll;   // staging: never deeper than one stageable batch could occupy
    k.assign((size_t) n_layers, nullptr);
    v.assign((size_t) n_layers, nullptr);
    filled.assign((size_t) n_layers, 0);
    in_flight.assign((size_t) n_layers, 0);
    in_flight_rows.assign((size_t) n_layers, -1);
    swa.assign((size_t) n_layers, 0);
    long long nswa = 0, nfull = 0;
    for (size_t l = 0; l < is_swa.size(); ++l) { if (is_swa[l]) ++nswa; else ++nfull; }
    for (int l = 0; l < n_layers; ++l) swa[(size_t) l] = is_swa[(size_t) l] ? 1 : 0;
    // Checked arithmetic: a geometry that overflows int64 or exceeds free memory is a named refusal, never
    // a silently sized cache. __builtin_*_overflow is the compiler's own overflow test, constant-folded here.
    //
    // BL-116: PER PLANE, because a quantized K plane and an f16 V plane cost different amounts and both numbers are
    // realized properties of the run. For f16/f16 `k_row_bytes + v_row_bytes` multiplies out to exactly the
    // `2 * kv_dim * sizeof(half)` row the accepted route charged, so every accepted bounded literal still holds.
    // The eager quantized route adds its own read-decode scratch to the ask - `decode_rows` rows of f16 per quantized
    // plane, where decode_rows is the deepest read any layer of this geometry can be asked for, ring or staging -
    // so a card that cannot hold the read path is refused here, not at the first block.
    std::string kind_why;
    if (!muse_kv_planes_supported(kv, kvd, &kind_why))
        throw std::runtime_error(std::string(muse_blk_gap_cache_kind) + ": " + kind_why);
    k_row_bytes = muse_kv_plane_row_bytes(kv.k, kvd, &kind_why);
    v_row_bytes = muse_kv_plane_row_bytes(kv.v, kvd, &kind_why);
    if (k_row_bytes <= 0 || v_row_bytes <= 0)
        throw std::runtime_error(std::string(muse_blk_gap_cache_kind) + ": " + kind_why);
    kinds = kv;
    q8_blocks = kinds.quantized() ? kvd / 32 : 0;
    decode_rows = !direct && kinds.quantized() ? ((long long) cap_rows > (long long) ws_rows ? (long long) cap_rows
                                                                                  : (long long) ws_rows)
                                    : 0LL;
    const long long row_bytes = k_row_bytes + v_row_bytes;   // one row of both planes, whatever their types
    long long rb_swa = 0, rb_full = 0, t1 = 0, t2 = 0, need = 0, dq1 = 0, dq_b = 0;
    const long long dq_plane = (long long) kvd * 2LL;        // one decoded f16 row
    if (__builtin_mul_overflow((long long) ring_rows, k_row_bytes, &rb_swa) ||
        __builtin_mul_overflow(nswa, rb_swa, &t1) ||
        __builtin_mul_overflow((long long) cap_rows, k_row_bytes, &rb_full) ||
        __builtin_mul_overflow(nfull, rb_full, &dq1) ||
        __builtin_add_overflow(t1, dq1, &t1) ||
        __builtin_mul_overflow((long long) ring_rows, v_row_bytes, &rb_swa) ||
        __builtin_mul_overflow(nswa, rb_swa, &dq1) ||
        __builtin_add_overflow(t1, dq1, &t1) ||
        __builtin_mul_overflow((long long) cap_rows, v_row_bytes, &rb_full) ||
        __builtin_mul_overflow(nfull, rb_full, &dq1) ||
        __builtin_add_overflow(t1, dq1, &t1) ||
        __builtin_mul_overflow((long long) ws_rows, k_row_bytes, &rb_swa) ||
        __builtin_mul_overflow((long long) ws_rows, v_row_bytes, &rb_full) ||
        __builtin_add_overflow(rb_swa, rb_full, &t2) ||
        (kinds.k == MuseKvKind::q8_0 && (__builtin_mul_overflow(decode_rows, dq_plane, &dq1) ||
                                         __builtin_add_overflow(dq_b, dq1, &dq_b))) ||
        (kinds.v == MuseKvKind::q8_0 && (__builtin_mul_overflow(decode_rows, dq_plane, &dq1) ||
                                         __builtin_add_overflow(dq_b, dq1, &dq_b))) ||
        __builtin_add_overflow(t1, t2, &need) || __builtin_add_overflow(need, dq_b, &need))
        throw std::runtime_error(std::string(muse_blk_gap_cache_room) + ": this bounded geometry (" +
                                 std::to_string(nswa) + " windowed x " + std::to_string(ring_rows) + " + " +
                                 std::to_string(nfull) + " full x " + std::to_string(cap_rows) + " + staging 2 x " +
                                 std::to_string(ws_rows) + " rows" +
                                 (dq_b > 0 ? " + q8 read-decode scratch " + std::to_string((kinds.k == MuseKvKind::q8_0 ? 1 : 0) + (kinds.v == MuseKvKind::q8_0 ? 1 : 0)) + " x " + std::to_string(decode_rows) +
                                             " rows of f16" : "") +
                                 ") does not fit addressable arithmetic; refused");
    size_t free_b = 0, total_b = 0;
    const hipError_t room_e = hipMemGetInfo(&free_b, &total_b);
    if (room_e != hipSuccess)
        throw std::runtime_error(std::string(muse_blk_gap_cache_room) + ": the card would not answer the"
                                 " free-memory question, and a bounded run whose sizing came from arithmetic"
                                 " that could not be checked is refused before allocating");
    if ((long long) free_b < need)
        throw std::runtime_error(std::string(muse_blk_gap_cache_room) + ": retained " +
                                 std::to_string(nswa) + " windowed layers x " + std::to_string(ring_rows) +
                                 " rows + " + std::to_string(nfull) + " full-attention layers x " +
                                 std::to_string(cap_rows) + " rows + staging 2 x " + std::to_string(ws_rows) +
                                 " rows, planes K=" + std::string(muse_kv_kind_name(kv.k)) + " (" +
                                 std::to_string(k_row_bytes) + " B/row) V=" +
                                 std::string(muse_kv_kind_name(kv.v)) + " (" + std::to_string(v_row_bytes) +
                                 " B/row)" +
                                 (dq_b > 0 ? " + q8 read-decode scratch " + std::to_string(dq_b) + " bytes" : "") +
                                 " = " + std::to_string(need) + " bytes, device reports " +
                                 std::to_string((long long) free_b) + " free of " + std::to_string((long long) total_b));
    // Per-plane allocation, each plane sized by its OWN row cost, and zeroed: an f16 plane of zeros reads as zero
    // keys, and a q8_0 plane of zeros reads as zero codes against a zero scale, which the accepted decode turns into
    // exactly 0.0f. Either way a row that was never written gives a reader a zero to question rather than another
    // tensor's bytes to believe - the same reason the f16 route has always zeroed its rings.
    for (int l = 0; l < n_layers; ++l) {
        const int rows = is_swa[(size_t) l] ? ring_rows : cap_rows;
        const size_t kb = b_plane_bytes(rows, k_row_bytes), vb = b_plane_bytes(rows, v_row_bytes);
        hipError_t e = hipMalloc(&k[(size_t) l], kb);
        if (e == hipErrorOutOfMemory) out_of_vram(kb);
        b_ck(e, "bounded KV cache K allocation");
        e = hipMalloc(&v[(size_t) l], vb);
        if (e == hipErrorOutOfMemory) out_of_vram(vb);
        b_ck(e, "bounded KV cache V allocation");
        b_ck(hipMemset(k[(size_t) l], 0, kb), "zero bounded KV cache K");
        b_ck(hipMemset(v[(size_t) l], 0, vb), "zero bounded KV cache V");
    }
    const size_t ws_kb = b_plane_bytes(ws_rows, k_row_bytes), ws_vb = b_plane_bytes(ws_rows, v_row_bytes);
    ws_k = nullptr;
    hipError_t e = hipMalloc(&ws_k, ws_kb);
    if (e == hipErrorOutOfMemory) out_of_vram(ws_kb);
    b_ck(e, "bounded KV staging K allocation");
    ws_v = nullptr;
    e = hipMalloc(&ws_v, ws_vb);
    if (e == hipErrorOutOfMemory) out_of_vram(ws_vb);
    b_ck(e, "bounded KV staging V allocation");
    b_ck(hipMemset(ws_k, 0, ws_kb), "zero bounded KV staging K");
    b_ck(hipMemset(ws_v, 0, ws_vb), "zero bounded KV staging V");
    // The quantized read path's scratch, and only for the planes that need it: a plane that stays f16 is read in
    // place and gets no scratch, so an f16-K / q8-V run pays for one plane's decode buffer, not two. Sized once at
    // the deepest read this geometry can ask for and reused by every layer, so nothing here grows with the number of
    // layers and nothing survives the block that used it.
    const size_t dq_bytes = (size_t) (decode_rows * (long long) kvd * 2LL);
    if (dq_bytes && kv.k == MuseKvKind::q8_0) {
        dq_k = nullptr;
        e = hipMalloc(&dq_k, dq_bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(dq_bytes);
        b_ck(e, "bounded KV q8 read-decode scratch K allocation");
        b_ck(hipMemset(dq_k, 0, dq_bytes), "zero bounded KV q8 read-decode scratch K");
    }
    if (dq_bytes && kv.v == MuseKvKind::q8_0) {
        dq_v = nullptr;
        e = hipMalloc(&dq_v, dq_bytes);
        if (e == hipErrorOutOfMemory) out_of_vram(dq_bytes);
        b_ck(e, "bounded KV q8 read-decode scratch V allocation");
        b_ck(hipMemset(dq_v, 0, dq_bytes), "zero bounded KV q8 read-decode scratch V");
    }
    if (kinds.quantized()) {
        pack_flag = nullptr;
        e = hipMalloc(&pack_flag, sizeof(int));
        if (e == hipErrorOutOfMemory) out_of_vram(sizeof(int));
        b_ck(e, "bounded KV pack flag allocation");
        b_ck(hipMemset(pack_flag, 0, sizeof(int)), "zero bounded KV pack flag");
    }
    bounded = true;
    window_rows = window;   // admit_rows already holds the effective min(admit, ring_rows)
    seq_bound = cap_rows;   // the bound every layer still refuses to write past, windowed or not
    layers = n_layers;
    capacity = cap_rows;
    kv_dim = kvd;
}

void MuseKvCache::poison(const std::string & why) {
    if (!poisoned) poison_reason = why;   // the first fault is the cause; later ones are its consequence
    poisoned = true;
}

void MuseKvCache::release() {
    for (__half * p : k) if (p) (void) hipFree(p);
    for (__half * p : v) if (p) (void) hipFree(p);
    if (ws_k) (void) hipFree(ws_k);
    if (ws_v) (void) hipFree(ws_v);
    ws_k = ws_v = nullptr;
    if (dq_k) (void) hipFree(dq_k);
    if (dq_v) (void) hipFree(dq_v);
    dq_k = dq_v = nullptr;
    if (pack_flag) (void) hipFree(pack_flag);
    pack_flag = nullptr;
    kinds = MuseKvPlanes{};   // an un-built cache has no quantized plane to report
    k_row_bytes = v_row_bytes = 0;
    q8_blocks = 0;
    decode_rows = 0;
    decode_peak_rows = 0;
    test_fault_pack = 0;
    k.clear();
    v.clear();
    filled.clear();
    swa.clear();
    in_flight.clear();
    in_flight_rows.clear();
    layers = 0;
    capacity = 0;
    kv_dim = 0;
    bounded = false;
    poisoned = false;
    poison_reason.clear();
    test_fault_commit = 0;
    stage_rows_peak = stage_batch_peak = 0;
    decode_peak_rows = 0;
    ws_owner = -1;
    ws_staged_rows = 0;
    phys_hw = 0;   // the media is gone, so the floor it carried is gone with it
    window_rows = admit_rows = ring_rows = ws_rows = seq_bound = 0;
}

// One plane's read and pack addresses, decided in one place so the four slot() routes below cannot each invent their
// own arithmetic. An f16 plane's two addresses are exactly the two MuseKvSlot has always handed out. A `q8_0` plane
// has no f16 rows to point at (its f16 fields are left null, so a caller that used them would fault rather than read
// codes as halves), and its scale addresses are made from `plane_rows` - the depth of the buffer this plane lives in,
// ring, full-history or staging - because the scale region begins after that buffer's whole codes region. A staged
// row therefore cannot borrow the ring's scale offset, which is the one quantized mistake this could make silently.
static void b_slot_plane(__half ** read16, __half ** pack16, MuseKvSlot::Q8Plane * q8, void * base, MuseKvKind kind,
                         long long plane_rows, int kv_dim, int blocks, long long pack_row) {
    if (kind == MuseKvKind::q8_0) {
        uint8_t * const b = (uint8_t *) base;
        const long long scale_stride = (long long) blocks * 2LL;
        *read16 = nullptr;
        *pack16 = nullptr;
        q8->read_codes = b;
        q8->read_scales = b + plane_rows * (long long) kv_dim;
        q8->pack_codes = b + pack_row * (long long) kv_dim;
        q8->pack_scales = b + plane_rows * (long long) kv_dim + pack_row * scale_stride;
        q8->plane_rows = plane_rows;
    } else {
        *read16 = (__half *) base;
        *pack16 = (__half *) base + pack_row * (long long) kv_dim;
    }
}

// The refusal here is the check that a cached step reads what it thinks it reads: the rows a layer HOLDS must be the
// prefix the batch CLAIMS. A cache that was never written, written twice, or filled in a different layer order fails
// on the first block that disagrees, naming the layer and both counts, instead of attending over zeros or over the
// wrong tokens and producing a logit vector that looks exactly like an ordinary one.
void MuseKvCache::slot(int layer, int pbase, int rows, hipStream_t st, MuseKvSlot * out) {
    if (layers <= 0 || layer < 0 || layer >= layers || filled.size() != (size_t) layers)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": block " + std::to_string(layer) +
                                 " of " + std::to_string(layers) + " layers");
    // A poisoned bounded cache reads and writes nothing more, whatever else its state happens to look like:
    // the refusal that names the cause is the honest one, so it comes before every other bounded check.
    if (bounded && poisoned)
        throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (reason: " + poison_reason + ")");
    // Pairing (r3 verdict, point 2): one batch per layer at a time. A second slot for a layer whose previous
    // batch has not advanced is refused before any state is consulted beyond the poison check - an unsettled
    // batch means rows may be mid-write, and a second claim on the same layer would make two writers of one
    // region indistinguishable from ordinary traffic.
    if (bounded && in_flight[(size_t) layer])
        throw std::runtime_error(std::string(muse_blk_gap_cache_pair) + ": block " + std::to_string(layer) +
                                 " already has a batch in flight for " + std::to_string(in_flight_rows[(size_t) layer]) +
                                 " rows; advance() or reset() must settle it first");
    if (filled[(size_t) layer] != pbase)
        throw std::runtime_error(std::string(muse_blk_gap_cache_rows) + ": block " + std::to_string(layer) +
                                 " holds " + std::to_string(filled[(size_t) layer]) +
                                 " rows and this batch reads " + std::to_string(pbase) + " of them as its prefix");
    if (pbase < 0 || rows <= 0)
        throw std::runtime_error(std::string(muse_blk_gap_cache_cap) + ": block " + std::to_string(layer) +
                                 " asked for pbase " + std::to_string(pbase) + " and " + std::to_string(rows) + " rows");
    if (!bounded) {
        // The control route, byte for byte what it always was: one linear buffer, attention from row 0,
        // pack at row pbase. `st` is ignored because nothing is queued - every refusal above still happens first.
        if ((int64_t) pbase + (int64_t) rows > (int64_t) capacity)
            throw std::runtime_error(std::string(muse_blk_gap_cache_cap) + ": block " + std::to_string(layer) +
                                     " would write rows " + std::to_string(pbase) + ".." +
                                     std::to_string((int64_t) pbase + rows - 1) + " of capacity " +
                                     std::to_string(capacity));
        b_slot_plane(&out->k_read, &out->k_pack, &out->k8, k[(size_t) layer], kinds.k, capacity, kv_dim, q8_blocks,
                     pbase);
        b_slot_plane(&out->v_read, &out->v_pack, &out->v8, v[(size_t) layer], kinds.v, capacity, kv_dim, q8_blocks,
                     pbase);
        out->pbase_attn = pbase;
        out->read_rows = pbase + rows;   // what Gemm::attn is about to read: key 0 through key pbase + rows - 1
        return;
    }
    // Bounded route. Admission first, before anything is staged or written: a batch larger than this cache's
    // staging was sized for cannot be served without splitting, and splitting is not implemented, so it is
    // refused - the refusal names the number the caller's planner must respect.
    if (swa[(size_t) layer] && rows > admit_rows)
        throw std::runtime_error(std::string(muse_blk_gap_cache_cap) + ": block " + std::to_string(layer) +
                                 " (bounded windowed) would write " + std::to_string(rows) +
                                 " rows but this cache admits at most " + std::to_string(admit_rows) +
                                 "; oversized batches are refused, not split - safe chunking is not implemented" +
                                 " (ring depth: " + std::to_string(ring_rows) + " rows)");
    if ((int64_t) pbase + (int64_t) rows > (int64_t) seq_bound)
        throw std::runtime_error(std::string(muse_blk_gap_cache_cap) + ": block " + std::to_string(layer) +
                                 " would write rows " + std::to_string(pbase) + ".." +
                                 std::to_string((int64_t) pbase + rows - 1) + " past the declared bound " +
                                 std::to_string(seq_bound) + (swa[(size_t) layer] ? " (bounded windowed layer)" :
                                                                                       " (full-history layer)"));
    if (!swa[(size_t) layer]) {
        // Full-attention (NoPE) layer: full history, exactly the control route's geometry at the run's bound. A
        // quantized plane of this class is the case the read-decode scratch is sized for: every retained row is
        // readable, so its decode depth is the run's own bound, not the window.
        b_slot_plane(&out->k_read, &out->k_pack, &out->k8, k[(size_t) layer], kinds.k, capacity, kv_dim, q8_blocks,
                     pbase);
        b_slot_plane(&out->v_read, &out->v_pack, &out->v8, v[(size_t) layer], kinds.v, capacity, kv_dim, q8_blocks,
                     pbase);
        out->pbase_attn = pbase;
        out->read_rows = pbase + rows;
        in_flight[(size_t) layer] = 1;
        in_flight_rows[(size_t) layer] = rows;
        return;
    }
    // Windowed layer. While nothing has wrapped (pbase + rows <= window) the ring IS a linear cache: attention
    // reads it in place at the same addresses the control would, zero copies, and the batch's own rows are
    // physically fresh rows no query has ever seen - nothing stale is reachable. Past that point everything
    // this batch can read lives in STAGING: the up-to-window-1 visible prefix rows, copied from the ring in
    // the one or two runs its wrap leaves them in, with this batch's rows packed right behind them and
    // pbase_attn shifted to the staging prefix. A chunk that straddles the wrap therefore crosses the boundary
    // row entirely inside staging - the ring learns about those rows only at advance(), after the block
    // succeeded, so there is no intermediate commit at the wrap point. The published sliding rule evaluated
    // from the shifted base selects, per query, exactly the keys - set, order and count - the full-history
    // route would show; the softmax reduction's bounds differ, which is why the claim stops at identities.
    const int prefix_vis = pbase < window_rows - 1 ? pbase : window_rows - 1;
    if ((int64_t) pbase + (int64_t) rows <= (int64_t) ring_rows) {
        b_slot_plane(&out->k_read, &out->k_pack, &out->k8, k[(size_t) layer], kinds.k, ring_rows, kv_dim, q8_blocks,
                     pbase);
        b_slot_plane(&out->v_read, &out->v_pack, &out->v8, v[(size_t) layer], kinds.v, ring_rows, kv_dim, q8_blocks,
                     pbase);
        out->pbase_attn = pbase;
        out->read_rows = pbase + rows;
        in_flight[(size_t) layer] = 1;
        in_flight_rows[(size_t) layer] = rows;
        return;
    }
    // Staged batches share ONE buffer, so the reservation is the second half of the pairing rule: while a
    // staged batch is unsettled, staging belongs to that batch - no other layer's staged slot runs over it,
    // whatever else the cache looks like. (The same layer is already refused by the per-layer pairing check.)
    if (ws_owner >= 0 && ws_owner != layer)
        throw std::runtime_error(std::string(muse_blk_gap_cache_pair) + ": shared staging is reserved by block " +
                                 std::to_string(ws_owner) + " for its unsettled " + std::to_string(ws_staged_rows) +
                                 "-row batch; block " + std::to_string(layer) + " cannot stage over a live batch - "
                                 "advance() or reset() must settle it first");
    try {
        const int64_t first = (int64_t) pbase - prefix_vis;   // absolute position of staging's first old row
        for (int which = 0; which < 2; ++which) {
            const bool is_v = which != 0;
            uint8_t * const ring = (uint8_t *) (is_v ? v[(size_t) layer] : k[(size_t) layer]);
            uint8_t * const ws = (uint8_t *) (is_v ? ws_v : ws_k);
            const MuseKvKind kind = is_v ? kinds.v : kinds.k;
            int64_t done = 0;   // staging rows filled so far; the ring source wraps, the staging destination does not
            while (done < prefix_vis) {
                const int64_t src = (first + done) % ring_rows;   // the absolute positions are contiguous...
                const int64_t run = std::min<int64_t>(prefix_vis - done, ring_rows - src);   // ...the rows may not be
                // One call, either plane: an f16 row range is one copy exactly as it always was, and a `q8_0` range
                // is its codes run plus its scales run, each at its own row stride and its own scale-region base.
                b_plane_copy(ws, ws_rows, ring, ring_rows, kind, kv_dim, done, src, run, st,
                             "bounded KV window staging copy");
                done += run;
            }
        }
        if (prefix_vis + rows > stage_rows_peak) stage_rows_peak = prefix_vis + rows;
        if (rows > stage_batch_peak) stage_batch_peak = rows;
        b_slot_plane(&out->k_read, &out->k_pack, &out->k8, ws_k, kinds.k, ws_rows, kv_dim, q8_blocks, prefix_vis);
        b_slot_plane(&out->v_read, &out->v_pack, &out->v8, ws_v, kinds.v, ws_rows, kv_dim, q8_blocks, prefix_vis);
        out->pbase_attn = prefix_vis;
        out->read_rows = prefix_vis + rows;
        in_flight[(size_t) layer] = 1;
        in_flight_rows[(size_t) layer] = rows;
        ws_owner = layer;             // staging belongs to this batch until advance() or reset() settles it
        ws_staged_rows = rows;
    } catch (const std::exception & e) {
        poison(std::string("slot(layer ") + std::to_string(layer) + ", pbase " + std::to_string(pbase) +
               ", rows " + std::to_string(rows) + "): " + e.what());
        throw;
    }
}

// BL-116: write one batch's K and V rows into planes of the two selected types, then serve the f16 rows the block's
// attention call reads. The f16/f16 route never reaches either function - the block keeps its own accepted
// `k_b_kv_pack` launch and reads the rings in place - so the accepted route's launches are untouched.
//
// The protocol is the accepted codec's, and its ORDER is the requirement: BOTH planes' every source row is validated
// BEFORE either plane is written, and the verdict is read back from the device before a write is launched. One
// rejected row means neither plane is written, the cache is poisoned, `filled` has not moved, and only reset() makes
// the cache askable again. A row is rejected when
//   - an f16 plane would have to hold a non-finite value, or a finite f32 whose f16 image is inf/nan, or
//   - a q8_0 plane would have to hold a 32-value block whose non-zero amax produces an inf/nan scale or rounds to a
//     zero scale, or whose scaled values are not finite (which is what a non-finite input looks like after scaling).
void MuseKvCache::pack_planes(const MuseKvSlot & sl, const float * k_src, const float * v_src, int rows,
                              hipStream_t st) {
    if (!bounded || rows <= 0)
        throw std::runtime_error(std::string(muse_blk_gap_kv_pack) +
                                 ": a quantized pack needs the bounded cache and at least one row");
    // Finding 1 (r1 verdict): the per-batch reject status word `pack_flag` exists only on a cache with a quantized
    // plane, because the accepted f16 route has never had one - production converts an f16 batch with `k_b_kv_pack`
    // in the block itself, and that path is untouched by this increment. Zeroing a flag this cache never allocated
    // would fail on a null destination, and skipping the validation to avoid that would be the silent skip this
    // ticket forbids, so an f16/f16 cache is refused here by name instead.
    if (!quantized())
        throw std::runtime_error(std::string(muse_blk_gap_kv_route) + " (this cache's planes are K=" +
                                 muse_kv_kind_name(kinds.k) + " V=" + muse_kv_kind_name(kinds.v) + ")");
    // A poisoned cache writes nothing more (the same rule `slot` and `advance` enforce): rows it can no longer vouch
    // for must not gain a new batch, whose bytes could then not be told apart from the half-batch that poisoned it.
    if (poisoned)
        throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (a pack asked it to write " +
                                 std::to_string(rows) + " more rows; reason: " + poison_reason + ")");
    bool is_full_history = false;
    for (int l = 0; l < layers; ++l) {
        if (!swa[(size_t) l] &&
            ((sl.k_read && sl.k_read == k[(size_t) l]) ||
             (sl.k8.read_codes && sl.k8.read_codes == (const uint8_t *) k[(size_t) l]))) {
            is_full_history = true;
            break;
        }
    }
    if (!is_full_history && rows > admit_rows)
        throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": a batch of " + std::to_string(rows) +
                                 " rows exceeds this cache's admission of " + std::to_string(admit_rows) +
                                 ", so its staging tail cannot hold it; nothing was written");
    try {
        int flag = 0;
        b_ck(hipMemsetAsync(pack_flag, 0, sizeof(int), st), "zero KV pack flag");
        for (int which = 0; which < 2; ++which) {
            const bool is_v = which != 0;
            const float * src = is_v ? v_src : k_src;
            const MuseKvKind kind = is_v ? kinds.v : kinds.k;
            if (kind == MuseKvKind::q8_0)
                k_b_kv_val_q8<<<(unsigned) rows, 256, 0, st>>>(src, kv_dim, pack_flag, (int64_t) rows);
            else
                k_b_kv_val_f16<<<(unsigned) rows, 256, 0, st>>>(src, kv_dim, pack_flag, (int64_t) rows);
            b_ck(hipGetLastError(), (std::string("validate KV ") + (is_v ? "V" : "K") + " rows").c_str());
        }
        b_ck(hipStreamSynchronize(st), "read KV pack validation result");
        b_ck(hipMemcpy(&flag, pack_flag, sizeof(int), hipMemcpyDeviceToHost), "read KV pack validation result");
        if (flag || test_fault_pack == 1) {
            poison("a row of this batch is not representable in the selected KV plane types"
                   " (rejected by the pre-write validation of both planes)" +
                   std::string(test_fault_pack == 1 ? " [injected]" : ""));
            throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + " (reason: " + poison_reason + ")");
        }
        // Nothing was rejected: write both planes. An f16 plane gets exactly the conversion the accepted pack kernel
        // performed; a q8_0 plane gets codes then scales at the addresses the slot decided for it.
        for (int which = 0; which < 2; ++which) {
            const bool is_v = which != 0;
            const float * src = is_v ? v_src : k_src;
            const MuseKvKind kind = is_v ? kinds.v : kinds.k;
            if (kind == MuseKvKind::q8_0) {
                const MuseKvSlot::Q8Plane & q8 = is_v ? sl.v8 : sl.k8;
                if (!q8.pack_codes || !q8.pack_scales)
                    throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": the slot handed no q8_0 pack"
                                             " address for its " + (is_v ? "V" : "K") + " plane; nothing was written");
                k_b_kv_pack_q8<<<(unsigned) rows, 256, 0, st>>>(src, q8.pack_codes, q8.pack_scales, kv_dim, q8_blocks,
                                                                (int64_t) rows);
            } else {
                __half * dst = is_v ? sl.v_pack : sl.k_pack;
                if (!dst)
                    throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": the slot handed no f16 pack"
                                             " address for its " + (is_v ? "V" : "K") + " plane; nothing was written");
                const int64_t n = (int64_t) rows * (int64_t) kv_dim;
                k_b_kv_pack_f16<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(src, dst, n);
            }
            b_ck(hipGetLastError(), (std::string("write KV ") + (is_v ? "V" : "K") + " plane").c_str());
            if (test_fault_pack == 2 && !is_v) {   // the K plane landed; pretend the V write never completed
                poison("injected pack fault after the K plane wrote and before the V plane completed");
                throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + " (reason: " + poison_reason + ")");
            }
        }
        b_ck(hipStreamSynchronize(st), "complete KV plane writes");
    } catch (...) {
        if (!poisoned) poison("a KV plane write failed while committing this batch");
        throw;
    }
}

// Serve the f16 rows attention reads. A plane that is already f16 is returned in place - no copy, no scratch - and a
// `q8_0` plane is decoded into this cache's bounded scratch, for exactly the `read_rows` rows the slot said the
// attention call will index. `read_rows` is at most `decode_rows` by construction (`decode_rows` is the deeper of the
// geometry's two read depths, the run bound and the staging depth); the check below is what turns that from a claim
// into a refusal, so the scratch can never be read past.
void MuseKvCache::decode_planes(const MuseKvSlot & sl, hipStream_t st, __half ** k_out, __half ** v_out) {
    // The read side of the same rule: a poisoned cache hands out no rows, because a row it cannot vouch for is worse
    // than a refusal - attention would score against it as if it were retained history.
    if (poisoned)
        throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (a read asked it for " +
                                 std::to_string(sl.read_rows) + " rows; reason: " + poison_reason + ")");
    *k_out = sl.k_read;
    *v_out = sl.v_read;
    // An f16 plane is served from where it lies, and that is all this call does for a cache with no quantized plane.
    // Unlike pack_planes this needs no per-batch status word - it queues no write and mutates nothing - so keeping it
    // working for the f16 route costs nothing and lets one read-side rule cover both plane types.
    if (!quantized()) return;
    if (sl.read_rows <= 0)
        throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": a quantized read asked for " +
                                 std::to_string(sl.read_rows) + " rows");
    if ((long long) sl.read_rows > decode_rows)
        throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": a quantized read asked for " +
                                 std::to_string(sl.read_rows) + " rows, past this cache's decode scratch depth of " +
                                 std::to_string(decode_rows) + "; the run is refused rather than read past a buffer");
    for (int which = 0; which < 2; ++which) {
        const bool is_v = which != 0;
        const MuseKvKind kind = is_v ? kinds.v : kinds.k;
        if (kind != MuseKvKind::q8_0) continue;
        const MuseKvSlot::Q8Plane & q8 = is_v ? sl.v8 : sl.k8;
        __half * dst = is_v ? dq_v : dq_k;
        if (!q8.read_codes || !q8.read_scales || !dst)
            throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": a quantized read has no plane or no"
                                     " scratch for its " + (is_v ? "V" : "K") + " plane");
        if (sl.read_rows > decode_peak_rows) decode_peak_rows = sl.read_rows;
        dim3 grid((unsigned) q8_blocks, (unsigned) sl.read_rows);
        k_b_kv_decode_q8<<<grid, 256, 0, st>>>(q8.read_codes, q8.read_scales, dst, kv_dim, q8_blocks);
        b_ck(hipGetLastError(), (std::string("decode KV ") + (is_v ? "V" : "K") + " plane").c_str());
        if (is_v) *v_out = dst; else *k_out = dst;
    }
    b_ck(hipStreamSynchronize(st), "complete KV read decode");
}

void MuseKvCache::advance(int layer, int rows, hipStream_t st) {
    if (layers <= 0 || layer < 0 || layer >= layers)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": block " + std::to_string(layer) +
                                 " of " + std::to_string(layers) + " layers");
    if (bounded && poisoned)
        throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (reason: " + poison_reason + ")");
    // Pairing, the advance half (r3 verdict, point 2): this call must be the settle of a batch slot()
    // actually handed out, with exactly the rows slot() handed out. Either mismatch poisons - an unpaired
    // advance is a second writer nobody accounted for, and a row-count mismatch means the caller's picture
    // of the rows and the cache's already disagree, so "publish" would be a lie either way.
    if (bounded && (!in_flight[(size_t) layer] || in_flight_rows[(size_t) layer] != rows)) {
        poison("advance(layer " + std::to_string(layer) + ", rows " + std::to_string(rows) +
               ") does not pair: in flight is " +
               std::string(in_flight[(size_t) layer] ? std::to_string(in_flight_rows[(size_t) layer]) : "none"));
        throw std::runtime_error(std::string(muse_blk_gap_cache_pair) + " (reason: " + poison_reason + ")");
    }
    // Injection seam, used only by g9-kvtest, placed AFTER the pairing checks so it tests exactly what its
    // name says. 1 = as if the commit copies failed at the device before enqueueing anything; 2 = as if the
    // K rows committed and the V copies failed - the real partial commit, where the fixture can read a ring
    // whose K half moved and whose V half did not. Production leaves 0.
    if (bounded && test_fault_commit == 1) {
        poison("injected mid-commit fault (before enqueue) at advance(layer " + std::to_string(layer) +
               ", rows " + std::to_string(rows) + ")");
        throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (reason: " + poison_reason + ")");
    }
    const bool staged_commit = bounded && swa[(size_t) layer] &&
                               (int64_t) filled[(size_t) layer] + (int64_t) rows > (int64_t) ring_rows;
    if (staged_commit) {
        // The block succeeded, so this batch's rows are at the staging tail. Same-stream ordering puts these
        // copies after the pack that wrote them; the fast-path test is slot()'s own expression - one rule,
        // two sites, nothing to disagree about. A fault poisons rather than half-publishes, and the count is
        // deliberately NOT moved - the cache is unusable for anything but reset().
        const int pbase = filled[(size_t) layer];
        try {
            const int prefix_vis = pbase < window_rows - 1 ? pbase : window_rows - 1;
            for (int which = 0; which < 2; ++which) {
                if (bounded && test_fault_commit == 2 && which == 1) {
                    poison("injected commit fault after the K rows committed, before V, at advance(layer " +
                           std::to_string(layer) + ", rows " + std::to_string(rows) + ")");
                    throw std::runtime_error(std::string(muse_blk_gap_cache_poison) + " (reason: " + poison_reason + ")");
                }
                const bool is_v = which != 0;
                uint8_t * const ring = (uint8_t *) (is_v ? v[(size_t) layer] : k[(size_t) layer]);
                uint8_t * const src = (uint8_t *) (is_v ? ws_v : ws_k);
                const MuseKvKind kind = is_v ? kinds.v : kinds.k;
                int64_t done = 0;   // the destination wraps; the source (staging tail) is contiguous
                while (done < rows) {
                    const int64_t dst = ((int64_t) pbase + done) % ring_rows;
                    const int64_t run = std::min<int64_t>(rows - done, ring_rows - dst);
                    // The same plane-copy rule as the staging copy on the way in: this is where a quantized batch's
                    // codes AND its scales move from staging's tail into the ring, at the RING's scale base rather
                    // than staging's. A row that moved one region without the other would be a fresh code against a
                    // stale scale - the two regions of a plane move together or the commit does not happen, and any
                    // fault below poisons before `filled` moves, so no reader can see the half.
                    b_plane_copy(ring, ring_rows, src, ws_rows, kind, kv_dim, dst, prefix_vis + done, run, st,
                                 "bounded KV ring completion copy");
                    done += run;
                }
            }
            // Publication follows COMPLETION, not queueing (r3 verdict, point 2): once `filled` moves, hosts
            // downstream will size the next batch's staging copies and rewind's floor from it, so the commit
            // it describes must be on the media, not merely in a queue. A fast-path batch enqueues nothing
            // here and syncs nothing: its rows were written by the pack kernel on `st` and every later user
            // is queued after that kernel on `st`, exactly as the control route has always ordered them.
            b_ck(hipStreamSynchronize(st), "bounded KV ring completion sync");
        } catch (const std::exception & e) {
            poison(std::string("advance(layer ") + std::to_string(layer) + ", rows " +
                   std::to_string(rows) + "): " + e.what());
            throw;
        }
    }
    filled[(size_t) layer] += rows;
    if (bounded) {
        // The physical high-water is what the retained floor is derived from; it only ever moves forward with
        // real commits, and reset/release are the only things that clear it. A rewind moves the LOGICAL
        // counter and must never pull this back - the overwritten row stays overwritten.
        if (filled[(size_t) layer] > phys_hw) phys_hw = filled[(size_t) layer];
        in_flight[(size_t) layer] = 0;
        in_flight_rows[(size_t) layer] = -1;
        if (ws_owner == layer) { ws_owner = -1; ws_staged_rows = 0; }
    }
}

void MuseKvCache::reset(hipStream_t st) {
    if (layers <= 0 || filled.size() != (size_t) layers)
        throw std::runtime_error(std::string(muse_blk_gap_cache_init) + ": reset on a cache with " +
                                 std::to_string(layers) + " layers");
    try {
        for (int l = 0; l < layers; ++l) {
            const int rows = bounded && swa[(size_t) l] ? ring_rows : capacity;
            b_ck(hipMemsetAsync(k[(size_t) l], 0, b_plane_bytes(rows, k_row_bytes), st), "reset KV cache K");
            b_ck(hipMemsetAsync(v[(size_t) l], 0, b_plane_bytes(rows, v_row_bytes), st), "reset KV cache V");
        }
        if (bounded && ws_k) {
            b_ck(hipMemsetAsync(ws_k, 0, b_plane_bytes(ws_rows, k_row_bytes), st), "reset KV staging K");
            b_ck(hipMemsetAsync(ws_v, 0, b_plane_bytes(ws_rows, v_row_bytes), st), "reset KV staging V");
        }
        // The quantized route's read scratch is zeroed with the rest of it: what a fresh sequence reads out of a row
        // it has not written yet must be zero there too, exactly as in the rings, and reset() is the only exit that
        // makes a cache askable again.
        if (dq_k) b_ck(hipMemsetAsync(dq_k, 0, b_plane_bytes(decode_rows, (long long) kv_dim * 2LL), st),
                       "reset KV q8 read scratch K");
        if (dq_v) b_ck(hipMemsetAsync(dq_v, 0, b_plane_bytes(decode_rows, (long long) kv_dim * 2LL), st),
                       "reset KV q8 read scratch V");
        if (pack_flag) b_ck(hipMemsetAsync(pack_flag, 0, sizeof(int), st), "reset KV pack flag");
        // r3 verdict, point 2: a clear that was only QUEUED has not cleared anything. The zeroing COMPLETES
        // before any host state is relaxed; if the sync fails, the catch keeps the cache poisoned and the
        // throw stands, so a reset nobody could prove never silently admits a fresh sequence.
        b_ck(hipStreamSynchronize(st), "reset KV completion sync");
    } catch (const std::exception & e) {
        poison(std::string("reset: ") + e.what());
        throw;
    }
    std::fill(filled.begin(), filled.end(), 0);
    poisoned = false;   // reset is the only way out: rows, counts, poison, reservations and the floor - together
    poison_reason.clear();
    stage_rows_peak = stage_batch_peak = 0;
    decode_peak_rows = 0;
    std::fill(in_flight.begin(), in_flight.end(), 0);
    std::fill(in_flight_rows.begin(), in_flight_rows.end(), -1);
    ws_owner = -1;
    ws_staged_rows = 0;
    phys_hw = 0;   // the media really is zeroed now, so the floor it carried is gone with it
}

bool MuseKvCache::rewind(int p0, std::string * why_not) {
    auto no = [&why_not](const std::string & m) { if (why_not) *why_not = m; return false; };
    // No count moves on any refusal path below, so a refused rewind leaves the cache exactly askable again.
    if (layers <= 0 || filled.size() != (size_t) layers)
        return no("the cache is not initialised, so there is no sequence to rewind");
    if (!bounded)
        return no("this is the full-history control cache: every position it wrote is still held, and rewind "
                  "is not part of the route that uses it");
    if (poisoned)
        return no("the cache is poisoned after a failed device operation; only reset() may follow - rewinding "
                  "would read rows whose committed state is unknown");
    for (int l = 0; l < layers; ++l)
        if (in_flight[(size_t) l])
            return no("a batch is in flight for block " + std::to_string(l) +
                      ": advance() or reset() must settle it before a rewind between passes");
    int H = filled[0];
    for (int l = 1; l < layers; ++l)
        if (filled[(size_t) l] != H)
            return no("the layers end at different positions (block 0 at " + std::to_string(H) + ", block " +
                      std::to_string(l) + " at " + std::to_string(filled[(size_t) l]) +
                      "): this is an interrupted pass, and without rollback proof the cache serves only reset()");
    if (p0 < 0 || p0 > H)
        return no("target " + std::to_string(p0) + " is outside the retained sequence [0, " + std::to_string(H) + "]");
    // The retained floor belongs to the MEDIA, not the logical counter (r3 verdict, point 1): phys_hw is the
    // highest position ever committed to the rings, and a rewind moves only the counts - the row that commit
    // overwrote stays overwritten. Deriving the floor from H instead (r2) let rewind(2061) lower it and then
    // wrongly admit rewind(2060), whose window starts at a position 2061 had already replaced.
    const long long need_start = (long long) p0 - (window_rows - 1) > 0 ? (long long) p0 - (window_rows - 1) : 0;
    const long long floor = phys_hw > (long long) ring_rows ? phys_hw - (long long) ring_rows : 0;
    if (need_start < floor)
        return no("the history a query at " + std::to_string(p0) + " needs starts at " + std::to_string(need_start) +
                  ", but the retained floor is " + std::to_string(floor) + " (physical high-water " +
                  std::to_string(phys_hw) + " - ring " + std::to_string(ring_rows) + "): that row was overwritten, "
                  "and the floor is fixed by the physical high-water and the ring capacity - a rewind moves the "
                  "logical counter, never the floor, and the floor survives every rewind");
    for (int l = 0; l < layers; ++l) filled[(size_t) l] = p0;   // phys_hw deliberately untouched: rows keep living
    return true;
}

long long MuseKvCache::bytes() const {
    // BL-116: `k_row_bytes + v_row_bytes` is the realized cost of one row of BOTH planes, so for the f16 route this
    // multiplies out to exactly the `2 * kv_dim * sizeof(half)` unit it always used - the same number, from the same
    // fields the allocation used, rather than a second formula that could disagree with it. A quantized plane's unit
    // is its codes plus its scales, and the read-decode scratch this cache holds is counted here too, because it IS
    // device memory this cache holds; the run's note states it separately so a reader can see what is retained and
    // what is read scratch.
    const long long unit = k_row_bytes + v_row_bytes;
    if (!bounded)
        return (long long) layers * (long long) capacity * unit;
    long long nfull = 0, nswa = 0;
    for (char s : swa) { if (s) ++nswa; else ++nfull; }
    const long long dq = quantized() ? decode_rows * (long long) kv_dim * 2LL *
                                           ((kinds.k == MuseKvKind::q8_0 ? 1LL : 0LL) +
                                            (kinds.v == MuseKvKind::q8_0 ? 1LL : 0LL))
                                      : 0LL;
    return nfull * (long long) capacity * unit + nswa * (long long) ring_rows * unit +
           (ws_k ? (long long) ws_rows * unit : 0LL) + dq;
}

std::string MuseKvCache::bytes_note() const {
    if (!bounded) return std::string();
    long long nfull = 0, nswa = 0;
    for (char s : swa) { if (s) ++nswa; else ++nfull; }
    const long long unit = k_row_bytes + v_row_bytes;
    // For f16/f16 these are the exact numbers - and the exact text - the accepted bounded route reported. A quantized
    // plane's per-class figure is its own realized cost (codes plus scales), and the two extra fields below name the
    // types and the read scratch so no reader has to infer that a smaller number means a different layout.
    std::string extra;
    if (quantized()) {
        const long long dq = decode_rows * (long long) kv_dim * 2LL *
                             ((kinds.k == MuseKvKind::q8_0 ? 1LL : 0LL) + (kinds.v == MuseKvKind::q8_0 ? 1LL : 0LL));
        // PER PLANE and per class, so "K is q8_0" is a byte figure a reader can check against
        // `rows * (kv_dim + (kv_dim / 32) * 2)` rather than a claim beside a combined total.
        const long long rk = nswa * ring_rows * k_row_bytes + nfull * (long long) capacity * k_row_bytes;
        const long long rv = nswa * ring_rows * v_row_bytes + nfull * (long long) capacity * v_row_bytes;
        extra = ",kv-plane-types=K-" + std::string(muse_kv_kind_name(kinds.k)) +
                "-V-" + std::string(muse_kv_kind_name(kinds.v)) +
                ",kv-row-bytes=K-" + std::to_string(k_row_bytes) + "+V-" + std::to_string(v_row_bytes) +
                (k_row_bytes != (long long) kv_dim * 2LL
                     ? "(q8_0 codes-" + std::to_string(kv_dim) + "+scales-" +
                       std::to_string((long long) kv_dim / 32LL * 2LL) + " per row)"
                     : "") +
                (v_row_bytes != (long long) kv_dim * 2LL
                     ? "(q8_0 codes-" + std::to_string(kv_dim) + "+scales-" +
                       std::to_string((long long) kv_dim / 32LL * 2LL) + " per row)"
                     : "") +
                ",kv-retained-bytes=K-" + std::to_string(rk) + "+V-" + std::to_string(rv) +
                ",kv-staging-bytes=K-" + std::to_string(ws_rows * k_row_bytes) +
                "+V-" + std::to_string(ws_rows * v_row_bytes) +
                ",q8-read-decode-scratch=" + std::to_string(dq) + "B(" + std::to_string(decode_rows) +
                "-rows-f16-per-quantized-plane,reused-by-every-layer)" +
                // Finding 2 (r1 verdict): this cache also owns the pack validation word, and the figure above is the
                // retained + staging + scratch plan. Stating the word separately is the honest option: it is a
                // per-cache device allocation, not a per-row cost, and folding 4 bytes into `bytes()` would make the
                // accepted f16 byte figures and this one differ in kind rather than in size.
                ",q8-pack-validation-word=" + std::to_string(pack_flag ? sizeof(int) : 0) +
                "B(per-cache-device-allocation,not-in-the-figures-above,within-the-admission-headroom)";
    }
    return ",bounded-kv=windowed-layers-" + std::to_string(nswa) + "-retained-" + std::to_string(ring_rows) +
           "-rows(" + std::string(ring_rows < window_rows ? "bound-capped-" : "=file-window-") +
           std::to_string(window_rows) + ";fixed-" +
           std::to_string(nswa * ring_rows * unit) + "B)" +
           ",full-layers-" + std::to_string(nfull) + "-" + std::to_string(capacity) +
           "-rows;full-" + std::to_string(nfull * capacity * unit) + "B-growing)" +
           ",transient-staging-2x" + std::to_string(ws_rows) + "-rows(window-" + std::to_string(window_rows) +
           "-1+admit-" + std::to_string(admit_rows) + ";staging-" +
           std::to_string((long long) ws_rows * unit) + "B)" + extra;
}

std::string MuseKvCache::usage_note(int rows_used) const {
    if (!bounded) return std::string();
    long long nfull = 0, nswa = 0;
    for (char s : swa) { if (s) ++nswa; else ++nfull; }
    // Allocated vs used per class, and staging allocated vs the worst batch slot() actually staged - the
    // numbers a sizing review needs, reported rather than derived from the formula a second time.
    // BL-116: the realized plane types and the decode scratch's depth are stated here too, from the fields the cache
    // was built with. A row that says `K-q8_0` is a row whose KV bytes are codes plus scales; nothing in this note is
    // a request that was made, only what the run actually has.
    return ",bounded-usage: retained-rows-allocated windowed-" + std::to_string(nswa * ring_rows) +
           "(used-" + std::to_string(rows_used < ring_rows ? rows_used : ring_rows) + " per windowed layer" +
           (rows_used > ring_rows ? ", older evicted" : "") + ") full-" + std::to_string(nfull * capacity) +
           "(used-" + std::to_string(rows_used) + " per full layer), staging-rows-" + std::to_string(ws_rows) +
           "(peak-batch-" + std::to_string(stage_batch_peak) + ", peak-span-" + std::to_string(stage_rows_peak) + ")" +
           (quantized() ? std::string(",kv-planes K-") + muse_kv_kind_name(kinds.k) + " V-" +
                              muse_kv_kind_name(kinds.v) + ",q8-read-rows-peak-" +
                              std::to_string(decode_peak_rows) + "-of-" + std::to_string(decode_rows)
                        : std::string());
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
    if (!bc.pos_host) throw std::runtime_error("muse-block: no absolute position vector; rotary cannot run without it");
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
static std::string b_mask_fact(const MuseConfig & c, int layer, int T, int pbase, bool cached, int seq_cap,
                               bool bounded_kv = false, int ring_rows = 0, int admit_rows = 0) {
    const bool swa = (size_t) layer < c.is_swa.size() && c.is_swa[layer];
    std::string s = "mask=causal";
    if (cached) {
        // BL-115: a bounded windowed layer states what it REALLY read - the assembled window's numbers, the
        // ring's depth, and the absolute first/last visible key - so a row from a bounded run cannot be
        // mistaken for a row from the full-history control it is numerically equal to. Every other route's
        // text is untouched (bounded_kv false keeps the accepted wording byte for byte).
        if (bounded_kv && swa && c.n_swa > 0) {
            const int64_t prefix_vis = pbase < c.n_swa - 1 ? pbase : c.n_swa - 1;
            s += ",cache=per-layer-bounded-f16-ring,ring_rows=" + std::to_string(ring_rows) +
                 ",admit_rows=" + std::to_string(admit_rows) +
                 ",cache_rows_in_front_read=" + std::to_string(prefix_vis) +
                 ",cache_rows_read=" + std::to_string(prefix_vis + T) +
                 ",first_absolute_key_read=" + std::to_string((int64_t) pbase - prefix_vis) +
                 ",last_absolute_key_read=" + std::to_string((int64_t) pbase + T - 1);
        } else if (bounded_kv) {
            s += ",cache=per-layer-retained-f16(bounded-route-full-history-layer),cache_rows_in_front=" +
                 std::to_string(pbase) + ",cache_rows_read=" + std::to_string((int64_t) pbase + T);
        } else {
            s += ",cache=per-layer-retained-f16,cache_rows_in_front=" + std::to_string(pbase) +
                 ",cache_rows_read=" + std::to_string((int64_t) pbase + T);
        }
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

    auto alloc_buf = [&](DevBuf & b, size_t bytes) {
        if (bc.graph) { if (!b.p) b.alloc(bytes); }
        else if (bc.scratch) { if (b.n < bytes) b.alloc(bytes); }
        else b.alloc(bytes);
    };
    auto project = [&]() {
        // attn_norm: weighted, metadata epsilon (muse-glimmer.cpp:86)
        const float * an = need_vec(*bc.w, bc.layer, "attn_norm.weight");
        alloc_buf(normed, (size_t) T * E * 4);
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
        const bool packed_group = !w && bc.gemm->packed_generation();
        bool packed = false;
        if (packed_group) {
            const DevMat * matrices[4];
            float * outputs[4];
            for (int j = 0; j < 4; ++j) {
                auto & p = proj[j];
                alloc_buf(*p.dst, (size_t) T * p.n * 4);
                matrices[j] = &need_mat(*bc.w, bc.layer, p.tail);
                if (matrices[j]->L.K != E || matrices[j]->L.N != p.n)
                    throw std::runtime_error(std::string("muse-block: unexpected packed projection shape for ") + p.tail);
                outputs[j] = p.dst->as<float>();
            }
            packed = bc.gemm->try_packed(matrices, 4, normed.as<float>(), E, outputs, T);
        }
        for (auto & p : proj) {
            if (!packed) {
                if (!packed_group) alloc_buf(*p.dst, (size_t) T * p.n * 4);
                bc.gemm->run(need_mat(*bc.w, bc.layer, p.tail), normed.as<float>(), E, p.dst->as<float>(), p.n, T);
            }
            b_wait(st, "projection", w);
            rep->stage(muse_blk_stage_name(bc, p.stage), "MULMAT", bc.layer, { p.n, T, 1, 1 },
                       b_in(bc, "attn_norm") + "," + bn(bc.layer, p.tail), p.dst->as<float>(), (long long) T * p.n);
        }
    };
    if (bc.graph) bc.graph->submit(2 * bc.layer, st, project);
    else project();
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
                    mask_fact = b_mask_fact(c, bc.layer, T, bc.pbase, bc.kv != nullptr, bc.seq_cap,
                                            bc.kv ? bc.kv->bounded : false, bc.kv ? bc.kv->ring_rows : 0,
                                            bc.kv ? bc.kv->admit_rows : 0);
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
    auto alloc_buf = [&](DevBuf & b, size_t bytes) {
        if (bc.graph) { if (!b.p) b.alloc(bytes); }
        else if (bc.scratch) { if (b.n < bytes) b.alloc(bytes); }
        else b.alloc(bytes);
    };
    MuseGraph local;
    auto & buf = bc.graph ? *bc.graph : (bc.scratch ? *bc.scratch : local);
    auto & qn = buf.qn;
    auto & kn = buf.kn;
    alloc_buf(qn, (size_t) T * QD * 4);
    alloc_buf(kn, (size_t) T * KVD * 4);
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
    auto & qr = buf.qr;
    auto & kr = buf.kr;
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
        auto & posd = buf.pos;
        if (!bc.graph && !bc.scratch) {
            posd.alloc((size_t) T * sizeof(int64_t));
            b_ck(hipMemcpyAsync(posd.p, bc.pos_host, (size_t) T * sizeof(int64_t), hipMemcpyHostToDevice, st),
                 "upload absolute positions");
            b_ck(hipStreamSynchronize(st), "upload absolute positions");
        }

        const float base = b_rope_base(c, bc.layer);
        const int halves = bc.rope_mode == "halves" ? 1 : 0;
        const int64_t * pos_dev = posd.as<const int64_t>();
        alloc_buf(qr, (size_t) T * QD * 4);
        alloc_buf(kr, (size_t) T * KVD * 4);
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
    int attn_pbase = bc.pbase;   // what Gemm::attn is handed as its prefix length; the slot may shift it (BL-115)
    DevBuf kc_scratch, vc_scratch;
    // BL-116: on a quantized cache this batch's rows go through the typed pack (both planes validated before either
    // is written) and the attention read is served from the per-block f16 decode of the stored codes. `kv_packed` is
    // what keeps the accepted f16 launch below from also writing this batch - one batch, one writer.
    bool kv_packed = false;
    MuseKvSlot sl{};
    if (bc.kv) {
        bc.kv->slot(bc.layer, bc.pbase, T, st, &sl);
        kc_p = sl.k_pack;
        vc_p = sl.v_pack;
        kc_r = sl.k_read;
        vc_r = sl.v_read;
        attn_pbase = sl.pbase_attn;
        if (bc.kv->quantized()) {
            bc.kv->pack_planes(sl, k_rope, v.as<float>(), T, st);
            if (!bc.fused_workspace) bc.kv->decode_planes(sl, st, &kc_r, &vc_r);
            else if (bc.kv->poisoned || sl.read_rows != attn_pbase + T)
                throw std::runtime_error("muse: invalid direct KV read");
            kc_p = vc_p = nullptr;   // no f16 pack destination exists on this route; see the guard below
            kv_packed = true;
        }
    } else {
        alloc_buf(kc_scratch, (size_t) T * KVD * 2);
        alloc_buf(vc_scratch, (size_t) T * KVD * 2);
        kc_p = kc_scratch.as<__half>();
        vc_p = vc_scratch.as<__half>();
        // With no cache there is no prefix, so the batch's rows start at key 0 and the read address and the pack
        // address are the same buffer - which is exactly what it means for `pbase` to be 0 here.
        kc_r = kc_p;
        vc_r = vc_p;
    }
    if (!kv_packed) {
        if (!kc_p || !vc_p)
            throw std::runtime_error(std::string(muse_blk_gap_kv_pack) + ": the cache handed no f16 pack address for"
                                     " a route that is not quantized");
        const int64_t n = (int64_t) T * KVD;
        k_b_kv_pack<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(k_rope, v.as<float>(), kc_p, vc_p, n);
        // A speculative linear-cache pass publishes decisions only after
        // its stream barrier. Attention reads these bytes on this stream.
        b_launch_sync(st, "kv pack launch", !bc.deferred_linear_pack || w || !bc.kv || bc.kv->bounded);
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
    auto & ao = buf.ao;
    alloc_buf(ao, (size_t) T * QD * 4);
    // The window argument carries CTX-1's clamp: windowed blocks hand the kernel the file's window, so a query at
    // position q reads keys max(0, q - window + 1) .. q; full-attention blocks hand 0 and read the whole prefix, as
    // they always have. Every query inside its first window computes boundary 0 and takes exactly the loops the
    // accepted runs took, so those bytes do not move - see k_attn_softmax (gemm.hip) for the same statement.
    const bool swa_layer = (size_t) bc.layer < c.is_swa.size() && c.is_swa[bc.layer];
    const int win = swa_layer && c.n_swa > 0 ? c.n_swa : 0;
    if (bc.fused_workspace) {
        if (NH != 32 || NKV != 2 || HD != 128)
            throw std::runtime_error("muse: unsupported fused attention dimensions");
        auto plane = [](const __half * f, const MuseKvSlot::Q8Plane & p) -> MusePlane {
            if (f) return {f, nullptr};
            if (!p.read_codes || !p.read_scales) throw std::runtime_error("muse: missing q8 plane");
            return {p.read_codes, p.read_scales};
        };
        muse_attn_fused(st, q_rope, plane(kc_r,sl.k8), plane(vc_r,sl.v8), gate.as<float>(),
                        ao.as<float>(), T, attn_pbase, win, bc.fused_workspace);
    } else {
        bc.gemm->attn(q_rope, kc_r, vc_r, gate.as<float>(), ao.as<float>(), T, attn_pbase, NH, NKV,
                       HD, 1.0f / sqrtf((float) HD), win);
    }
    b_wait(st, "attention", w);
    // Both routes fuse the sigmoid gate into the attention output.
    rep->stage(muse_blk_stage_name(bc, "attn_gated"), "ATTENTION", bc.layer, { HD, (int64_t) T * NH, 1, 1 },
               (rope_on ? b_in(bc, "Qcur_rope") + "," + b_in(bc, "Kcur_rope") + ",Vcur" : b_in(bc, "Qcur_normed") + "," + b_in(bc, "Kcur_normed") + ",Vcur") +
                   (bc.fused_workspace ? ",gate,op-label-is-local-diagnostic=yes,realised=fused-online-gqa,kv_dtype=" :
                    ",gate,op-label-is-local-diagnostic=yes,realised=two-rocblas-gemms+k_attn_softmax+k_attn_gate"
                    "(gemm.hip:1493-1523),kv_dtype=") +
                   // BL-116: the RETAINED types, from the cache that was built, not from what was asked. Both planes
                   // f16 - every route before BL-116 - still writes exactly `kv_dtype=f16`, so those rows do not move.
                   (bc.kv ? bc.kv->plane_note() : std::string("f16")) +
                   ",scale=1/sqrt(head_dim),"
                   "gate=sigmoid-fused-before-output-projection,covers-reference-nodes=attn_out+attn_gate_sig+"
                   "attn_gated," +
                   mask_fact + ",rope_applied=" + (rope_on ? "yes" : "no"),
               ao.as<float>(), (long long) T * QD);

    // --- output projection, then the post-attention norm at post_eps and its weight, then residual.
    auto finish = [&]() {
        auto & cur = buf.cur;
        auto & pan = buf.pan;
        auto & ffn_inp = buf.ffn_inp;
        alloc_buf(cur, (size_t) T * E * 4);
        bc.gemm->run(need_mat(*bc.w, bc.layer, "attn_output.weight"), ao.as<float>(), QD, cur.as<float>(), E, T);
        b_wait(st, "attn_output", w);
        rep->stage(muse_blk_stage_name(bc, "attn_o_proj"), "MULMAT", bc.layer, { E, T, 1, 1 },
                   b_in(bc, "attn_gated") + "," + bn(bc.layer, "attn_output.weight"), cur.as<float>(), (long long) T * E);

        // The norm writes its own buffer, not the projection's: see the no-alias contract on k_b_rmsnorm_w.
        // eps here is the reference's post_norm_eps, not a metadata value (muse-glimmer.cpp:63-64, applied at
        // :128-129), which the row states because the file carries no key for it.
        const float * apn = need_vec(*bc.w, bc.layer, "post_attention_norm.weight");
        alloc_buf(pan, (size_t) T * E * 4);
        k_b_rmsnorm_w<<<T, 256, 0, st>>>(cur.as<float>(), apn, pan.as<float>(), E, c.post_eps);
        b_launch_sync(st, "post_attention_norm launch", w);
        rep->stage(muse_blk_stage_name(bc, "attn_post_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
                   b_in(bc, "attn_o_proj") + "," + bn(bc.layer, "post_attention_norm.weight") + ",eps=" + b_num(c.post_eps) +
                       ",eps-is-reference-constant-not-metadata=yes,weighted=once",
                   pan.as<float>(), (long long) T * E);

        alloc_buf(ffn_inp, (size_t) T * E * 4);
        k_b_add<<<b_grid((int64_t) T * E), 256, 0, st>>>(pan.as<float>(), residual_in.as<float>(), ffn_inp.as<float>(),
                                                         (int64_t) T * E);
        b_launch_sync(st, "ffn_inp launch", w);
        rep->stage(muse_blk_stage_name(bc, "ffn_inp"), "ADD", bc.layer, { E, T, 1, 1 }, b_in(bc, "attn_post_norm") + "," + b_block_in(bc), ffn_inp.as<float>(),
                   (long long) T * E);

        // --- FFN: norm, up and gate from the same normed input, silu(gate)*up, down.
        auto & fn = buf.fn;
        auto & fu = buf.fu;
        auto & fg = buf.fg;
        auto & fsw = buf.fsw;
        auto & pfn = buf.pfn;
        alloc_buf(fn, (size_t) T * E * 4);
        k_b_rmsnorm_w<<<T, 256, 0, st>>>(ffn_inp.as<float>(), need_vec(*bc.w, bc.layer, "ffn_norm.weight"),
                                         fn.as<float>(), E, c.eps);
        b_launch_sync(st, "ffn_norm launch", w);
        rep->stage(muse_blk_stage_name(bc, "ffn_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
                   b_in(bc, "ffn_inp") + "," + bn(bc.layer, "ffn_norm.weight") + ",eps=" + b_num(c.eps) + ",weighted=once",
                   fn.as<float>(), (long long) T * E);

        const bool packed_ffn = !w && bc.gemm->packed_generation();
        bool fused = false;
        const DevMat * packed_weights[2] = {};
        if (packed_ffn) {
            packed_weights[0] = &need_mat(*bc.w, bc.layer, "ffn_up.weight");
            packed_weights[1] = &need_mat(*bc.w, bc.layer, "ffn_gate.weight");
            for (const auto * mat : packed_weights) {
                if (mat->L.K != E || mat->L.N != FF)
                    throw std::runtime_error("muse-block: unexpected packed FFN projection shape");
            }
            alloc_buf(fsw, (size_t) T * FF * 4);
            if (T == 1) {
                fused = bc.gemm->try_packed_glu(*packed_weights[0], *packed_weights[1],
                                               fn.as<float>(), fsw.as<float>());
            }
        }
        if (!fused) {
            alloc_buf(fu, (size_t) T * FF * 4);
            bool packed = false;
            if (packed_ffn) {
                alloc_buf(fg, (size_t) T * FF * 4);
                float * outputs[] = {fu.as<float>(), fg.as<float>()};
                packed = bc.gemm->try_packed(packed_weights, 2, fn.as<float>(), E, outputs, T);
            }
            if (!packed) bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_up.weight"), fn.as<float>(), E, fu.as<float>(), FF, T);
            b_wait(st, "ffn_up", w);
            rep->stage(muse_blk_stage_name(bc, "ffn_up"), "MULMAT", bc.layer, { FF, T, 1, 1 },
                       b_in(bc, "ffn_norm") + "," + bn(bc.layer, "ffn_up.weight"), fu.as<float>(), (long long) T * FF);

            if (!packed_ffn) alloc_buf(fg, (size_t) T * FF * 4);
            if (!packed) bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_gate.weight"), fn.as<float>(), E, fg.as<float>(), FF, T);
            b_wait(st, "ffn_gate", w);
            rep->stage(muse_blk_stage_name(bc, "ffn_gate"), "MULMAT", bc.layer, { FF, T, 1, 1 },
                       b_in(bc, "ffn_norm") + "," + bn(bc.layer, "ffn_gate.weight"), fg.as<float>(), (long long) T * FF);

            if (!packed_ffn) alloc_buf(fsw, (size_t) T * FF * 4);
            k_b_silu_mul<<<b_grid((int64_t) T * FF), 256, 0, st>>>(fg.as<float>(), fu.as<float>(), fsw.as<float>(),
                                                                   (int64_t) T * FF);
            b_launch_sync(st, "ffn_swiglu launch", w);
        }
        rep->stage(muse_blk_stage_name(bc, "ffn_swiglu"), "SWIGLU", bc.layer, { FF, T, 1, 1 },
                   b_in(bc, "ffn_gate") + "," + b_in(bc, "ffn_up") +
                       ",form=silu(gate)*up,silu=x/(1+exp(-x))(vec.h:1090),operand=gate-activated"
                       "(vec.cpp:538),clamp=none-not-configured-for-this-model,llama-graph.cpp:2676=yes",
                   fsw.as<float>(), (long long) T * FF);

        alloc_buf(cur, (size_t) T * E * 4);
        bc.gemm->run(need_mat(*bc.w, bc.layer, "ffn_down.weight"), fsw.as<float>(), FF, cur.as<float>(), E, T);
        b_wait(st, "ffn_down", w);
        // The reference names this tensor ffn_out at the cb() site (muse-glimmer.cpp:151) because build_ffn
        // returns the down-projection result; the row keeps the weight-derived name this ladder uses for
        // MULMAT rows and states the reference's name in the free-text column so the join needs no guessing.
        rep->stage(muse_blk_stage_name(bc, "ffn_down"), "MULMAT", bc.layer, { E, T, 1, 1 },
                   b_in(bc, "ffn_swiglu") + "," + bn(bc.layer, "ffn_down.weight") + ",reference-cb-name=ffn_out", cur.as<float>(),
                   (long long) T * E);

        const float * fpn = need_vec(*bc.w, bc.layer, "post_ffw_norm.weight");
        alloc_buf(pfn, (size_t) T * E * 4);
        k_b_rmsnorm_w<<<T, 256, 0, st>>>(cur.as<float>(), fpn, pfn.as<float>(), E, c.post_eps);
        b_launch_sync(st, "post_ffw_norm launch", w);
        rep->stage(muse_blk_stage_name(bc, "ffn_post_norm"), "RMS_NORM", bc.layer, { E, T, 1, 1 },
                   b_in(bc, "ffn_down") + "," + bn(bc.layer, "post_ffw_norm.weight") + ",eps=" + b_num(c.post_eps) +
                       ",eps-is-reference-constant-not-metadata=yes,weighted=once",
                   pfn.as<float>(), (long long) T * E);

        alloc_buf(l_out, (size_t) T * E * 4);
        k_b_add<<<b_grid((int64_t) T * E), 256, 0, st>>>(pfn.as<float>(), ffn_inp.as<float>(), l_out.as<float>(),
                                                         (int64_t) T * E);
        b_launch_sync(st, "l_out launch", w);
        rep->stage(muse_blk_stage_name(bc, "l_out"), "ADD", bc.layer, { E, T, 1, 1 }, b_in(bc, "ffn_post_norm") + "," + b_in(bc, "ffn_inp"), l_out.as<float>(),
                   (long long) T * E);
    };
    if (bc.graph) bc.graph->submit(2 * bc.layer + 1, st, finish);
    else finish();

    // Last statement in the block, after the final residual is computed AND reported, because `filled` is what the
    // next batch is told this layer holds: a count that stands for block completion has to be moved by a completed
    // block. The K and V rows were written earlier and cannot be unwritten, but a block that throws in the output
    // projection, the FFN or this residual did not produce the hidden state those rows belong with, so its rows stay
    // out of the count and the next `slot` call refuses on the mismatch rather than reading them as a prefix.
    if (bc.kv) bc.kv->advance(bc.layer, T, st);
}

} // namespace g9
