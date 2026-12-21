#include "muse_diag.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "config.h"
#include "device.h"
#include "gemm.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

// This is the reduction Ruby itself uses on this card: float partials combined in a 64-lane wave butterfly and then
// across warps, with rsqrtf for the reciprocal square root. It is NOT the same arithmetic as the pinned CPU reference,
// which accumulates the F32 products in ggml_float (double), forms the mean in double, and uses 1.0f/sqrtf
// (llama.cpp v1.2.0 ggml/src/ggml-cpu/ops.cpp:4288-4296). The two differences - accumulation precision and the
// reciprocal - are separated and measured by the norm oracle, not assumed away here.
template <int BS>
static __device__ __forceinline__ float m_block_sum(float v, float * sh) {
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

// y = x * rsqrt(mean(x^2) + eps), no weight: the unweighted embedding norm the pinned reference applies before block 0
// (llama.cpp v1.2.0 src/models/muse-glimmer.cpp:70, build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)).
// The Muse GGUF stores no embedding-norm weight, so applying one here would be an invented transform.
__global__ void __launch_bounds__(256) k_m_rmsnorm_u(const float * __restrict__ x, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = m_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = scale * xr[i];
}

// y = x * rsqrt(mean(x^2) + eps) * w: the norms whose weights the file stores. Muse's are stored already +1-shifted by
// the converter, so the weight is used as it stands and never incremented here.
__global__ void __launch_bounds__(256) k_m_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                                                   float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = m_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = scale * xr[i] * w[i];
}

static void ck(hipError_t e, const char * what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("muse-diag: ") + what + ": " + hipGetErrorString(e));
}

static unsigned long long fnv64(const void * p, size_t n) {
    unsigned long long h = 1469598103934665603ull;      // FNV-1a 64, the same binding the reference capture uses
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static void write_stage(const std::string & path, const float * host, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("muse-diag: cannot open " + path + " for writing");
    const size_t w = fwrite(host, sizeof(float), n, f);
    const int f1 = fflush(f), f2 = fclose(f);
    if (w != n || f1 != 0 || f2 != 0)
        throw std::runtime_error("muse-diag: stage write incomplete for " + path + ": " + std::to_string(w) +
                                 " of " + std::to_string(n) + " rows of floats (flush " + std::to_string(f1) +
                                 ", close " + std::to_string(f2) + ")");
}

DiagReport muse_diagnostic(const std::string & model_path, const std::vector<int32_t> & tokens,
                           const std::string & out_dir) {
    DiagReport R;
    if (tokens.empty()) throw std::runtime_error("muse-diag: no tokens to run");

    GGUFFile f;
    f.open(model_path);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::MUSE)
        throw std::runtime_error("muse-diag: " + f.arch() + " is not muse-glimmer; this diagnostic has no other arch");
    const MuseConfig & c = mc.muse;
    const int T = (int) tokens.size(), E = c.n_embd;
    const int64_t QD = c.q_dim(), KVD = c.kv_dim();
    for (int32_t t : tokens)
        if (t < 0 || t >= c.n_vocab)
            throw std::runtime_error("muse-diag: token id " + std::to_string(t) + " is outside the vocabulary " +
                                     std::to_string(c.n_vocab));

    DeviceCaps caps = device_caps();
    if (!caps.found()) throw std::runtime_error("muse-diag: no device record: " + caps.error);
    R.device_index = caps.index;
    R.device_name = caps.name;
    R.device_bdf = caps.bdf;
    R.device_arch = caps.arch;
    R.device_target = caps.target;
    R.matrix_units = caps.matrix;
    R.tokens = T;

    hipStream_t st = nullptr;
    ck(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream create");
    // the stream must outlive the Gemm and every buffer that feeds it, including on the throw path: a guard declared
    // here is destroyed last, and Gemm's own destructor runs while the stream is still alive
    struct StreamGuard {
        hipStream_t s;
        ~StreamGuard() { if (s) (void) hipStreamDestroy(s); }
    } stream_guard{st};

    // Block 0 only, for now: the point of this increment is the embedding path and the first projections, and loading
    // all 52 blocks would put ~12 GB on the card to measure two rungs.
    auto in_blk0 = [](const std::string & n) { return n.rfind("blk.0.", 0) == 0; };
    auto is_norm = [](const std::string & n) { return n.find("norm") != std::string::npos; };
    const TensorInfo & emb = f.at("token_embd.weight");
    Weights w;
    w.load(f,
           [&](const TensorInfo & t) { return in_blk0(t.name) && t.n_dims >= 2 && !is_norm(t.name); },
           [&](const TensorInfo & t) { return t.name == "token_embd.weight" || t.name == "output.weight" || !in_blk0(t.name); },
           false);

    for (const char * n : { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight" }) {
        const TensorInfo & t = f.at(n);
        DiagMatrix dm;
        dm.name = n;
        dm.type = ggml_type_name(t.type);
        dm.layout = "v4 matrix";
        dm.kernel_gap = matrix_kernel_gap(t);
        dm.int8_path = Gemm::int8_path(w.mat(n));
        R.matrices.push_back(dm);
    }

    // the buffer names carry what they hold, so a stage cannot silently read the wrong one: `x` is the raw embedding
    // rows and `embd_norm` is the unweighted norm output, which is also block 0's residual input
    DevBuf x, embd_norm, q, k, v, g;
    x.alloc((size_t) T * E * 4);
    embd_norm.alloc((size_t) T * E * 4);
    q.alloc((size_t) T * QD * 4);
    k.alloc((size_t) T * KVD * 4);
    v.alloc((size_t) T * KVD * 4);
    g.alloc((size_t) T * QD * 4);

    std::vector<float> host((size_t) T * E);
    for (int i = 0; i < T; ++i) embed_row(f, emb, tokens[i], host.data() + (size_t) i * E);
    ck(hipMemcpyAsync(x.p, host.data(), (size_t) T * E * 4, hipMemcpyHostToDevice, st), "upload embedding rows");

    StageRow row;
    row.seq_id = 0;
    row.pos_first = 0;
    row.pos_last = T - 1;
    row.dtype = "f32";

    {
        StageRow s = row;
        s.name = "embd";
        s.op = "GET_ROWS";
        s.ne = { E, T, 1, 1 };
        s.inputs = "token_embd.weight(" + std::string(ggml_type_name(emb.type)) + "),inp_tokens";
        s.bytes = (long long) host.size() * 4;
        s.fnv64 = fnv64(host.data(), host.size() * sizeof(float));
        s.file = out_dir + "/01_embd.f32.bin";
        write_stage(s.file, host.data(), host.size());
        R.stages.push_back(s);
    }

    k_m_rmsnorm_u<<<T, 256, 0, st>>>(x.as<float>(), embd_norm.as<float>(), E, c.eps);
    ck(hipGetLastError(), "unweighted embedding norm launch");
    ck(hipStreamSynchronize(st), "unweighted embedding norm");
    {
        StageRow s = row;
        s.name = "embd_norm";
        s.op = "RMS_NORM";
        s.ne = { E, T, 1, 1 };
        s.inputs = "embd,eps=" + std::to_string(c.eps) + ",unweighted";
        s.bytes = (long long) T * E * 4;
        ck(hipMemcpyAsync(host.data(), embd_norm.p, (size_t) T * E * 4, hipMemcpyDeviceToHost, st), "read embd_norm");
        ck(hipStreamSynchronize(st), "read embd_norm");
        s.fnv64 = fnv64(host.data(), (size_t) T * E * sizeof(float));
        s.file = out_dir + "/02_embd_norm.f32.bin";
        write_stage(s.file, host.data(), (size_t) T * E);
        R.stages.push_back(s);
    }

    const float * an = w.vec("blk.0.attn_norm.weight");
    if (!an) throw std::runtime_error("muse-diag: blk.0.attn_norm.weight was not uploaded as an fp32 array");
    // block 0's input is the embedding-norm output, and that same tensor is also the block's residual input (the
    // reference sets inpL to the normed embedding at muse-glimmer.cpp:69-70, then inpSA = inpL per block). Reading the
    // raw `x` here would compute a different function than the declared inputs claim.
    DevBuf normed;
    normed.alloc((size_t) T * E * 4);
    k_m_rmsnorm<<<T, 256, 0, st>>>(embd_norm.as<float>(), an, normed.as<float>(), E, c.eps);
    ck(hipGetLastError(), "block 0 attn_norm launch");
    ck(hipStreamSynchronize(st), "block 0 attn_norm");
    {
        StageRow s = row;
        s.name = "attn_norm";
        s.op = "RMS_NORM";
        s.layer = 0;
        s.ne = { E, T, 1, 1 };
        s.inputs = "embd_norm,blk.0.attn_norm.weight,eps=" + std::to_string(c.eps);
        s.bytes = (long long) T * E * 4;
        ck(hipMemcpyAsync(host.data(), normed.p, (size_t) T * E * 4, hipMemcpyDeviceToHost, st), "read attn_norm");
        ck(hipStreamSynchronize(st), "read attn_norm");
        s.fnv64 = fnv64(host.data(), (size_t) T * E * sizeof(float));
        s.file = out_dir + "/03_attn_norm.f32.bin";
        write_stage(s.file, host.data(), (size_t) T * E);
        R.stages.push_back(s);
    }

    Gemm gemm(st);
    gemm.begin();
    struct { const char * stage, * weight; DevBuf * dst; int64_t n; } proj[] = {
        { "Qcur", "blk.0.attn_q.weight",   &q, QD },
        { "Kcur", "blk.0.attn_k.weight",   &k, KVD },
        { "Vcur", "blk.0.attn_v.weight",   &v, KVD },
        { "gate", "blk.0.attn_gate.weight", &g, QD },
    };
    std::vector<float> out(host.size());
    for (auto & p : proj) {
        gemm.run(w.mat(p.weight), normed.as<float>(), E, p.dst->as<float>(), p.n, T);
        ck(hipStreamSynchronize(st), "projection");
        StageRow s = row;
        s.name = p.stage;
        s.op = "MULMAT";
        s.layer = 0;
        s.ne = { p.n, T, 1, 1 };
        s.inputs = std::string("attn_norm,") + p.weight;
        s.bytes = (long long) T * p.n * 4;
        ck(hipMemcpyAsync(out.data(), p.dst->p, (size_t) T * p.n * 4, hipMemcpyDeviceToHost, st), "read projection");
        ck(hipStreamSynchronize(st), "read projection");
        s.fnv64 = fnv64(out.data(), (size_t) T * p.n * sizeof(float));
        s.file = out_dir + "/" + std::string(R.stages.size() < 9 ? "0" : "") + std::to_string(R.stages.size() + 1) +
                 "_" + p.stage + ".f32.bin";
        write_stage(s.file, out.data(), (size_t) T * p.n);
        R.stages.push_back(s);
    }

    ck(hipStreamSynchronize(st), "projections complete");
    return R;
}

} // namespace g9
