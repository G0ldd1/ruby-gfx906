// Runtime LoRA adapter loader and GPU scratch (PEFT .safetensors + adapter_config.json, and GGUF LoRA).
// Supports Tier 1 (full-attention q/k/v/o) and Tier 2 (GDN qkv/z/a/b/out, dense FFN, MoE shared expert, lm_head)
// across Qwen4-35B-A3B (qwen4exp) and Qwen3.8-27B (qwen35 / qwen35moe), including multi-LoRA rank concatenation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "config.h"
#include "device.h"
#include "gguf_file.h"
#include "mv.h"

namespace g9 {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

// Parse "PATH" or "PATH:SCALE" (only splits on ':' when suffix is a finite float and raw path does not exist).
LoraSpec parse_lora_spec(const std::string & arg);
// Parse comma-separated list of LoraSpecs from an environment variable (e.g. G9_LORA).
std::vector<LoraSpec> parse_lora_env(const char * env);
// Rough VRAM estimate (bytes) before loading, for context auto-fit (fit_extra).
size_t lora_estimate_vram(const std::vector<LoraSpec> & specs);

// One target weight matrix's stacked LoRA delta:
//   y[t][n] += sum_r B_t_f16[r][n] * (scale_r[r] * sum_k A_f16[r][k] * x[t][k])
// A is [R][K] row-major fp16 (each rank row normalized to [-1, 1]).
// Bt is [R][N] row-major fp16 (transposed B, each rank row normalized to [-1, 1]).
// scale_r[r]     = a_norm[r] * b_norm[r] * adapter_scale (FP32, used by decode nt <= 8).
// rel_scale_r[r] = scale_r[r] / host_b_scale in [-1, 1] (FP32, used by prefill nt > 8).
struct LoraMat {
    int K = 0, N = 0, R = 0;
    const uint16_t * A = nullptr;
    const uint16_t * Bt = nullptr;
    const float * scale_r = nullptr;
    const float * rel_scale_r = nullptr;
    float host_b_scale = 0.0f;
    int dev = -1;
};

// Read-only GPU LoRA weights shared safely between a Qwen35 decoder and its OVERLAP reader.
class LoraSet {
public:
    void load(const std::vector<LoraSpec> & specs, const GGUFFile & f, const QwenConfig & c,
              int split = 0, int far_dev = -1);

    // Direct upload of a single FP32 (A [R][K], B [N][R]) LoRA pair (used by unit tests).
    void load_test_mat(const std::string & name, int K, int N, int R,
                       const float * A_host, const float * B_host, float scale);

    const LoraMat * find(const std::string & gguf_name) const {
        auto it = mats_.find(gguf_name);
        return it == mats_.end() ? nullptr : &it->second;
    }
    const DevMat * find_merged(const std::string & gguf_name) const {
        auto it = merged_.find(gguf_name);
        return it == merged_.end() ? nullptr : &it->second;
    }

    bool empty() const { return mats_.empty() && merged_.empty(); }
    bool has_shexp(int il) const { return il >= 0 && il < (int) shexp_mask_.size() && shexp_mask_[il] != 0; }
    bool has_gdn_ab(int il) const { return il >= 0 && il < (int) gdn_ab_mask_.size() && gdn_ab_mask_[il] != 0; }
    int max_R() const { return max_r_; }
    int max_K() const { return max_k_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int n_adapters() const { return n_adapters_; }
    int n_targets() const { return (int) mats_.size() + (int) merged_.size(); }
    int n_skipped() const { return n_skipped_; }

private:
    std::vector<DevBuf> arenas_;
    std::unordered_map<std::string, LoraMat> mats_;
    std::unordered_map<std::string, DevMat> merged_;   // F32 ROW merged ssm_alpha / ssm_beta
    std::vector<uint8_t> shexp_mask_;
    std::vector<uint8_t> gdn_ab_mask_;
    int max_r_ = 0, max_k_ = 0;
    size_t vram_bytes_ = 0;
    int n_adapters_ = 0, n_skipped_ = 0;
};

// Per-instance (per-stream) scratch buffers + lazy rocBLAS handle for prefill LoRA.
class LoraScratch {
public:
    LoraScratch() = default;
    ~LoraScratch();
    LoraScratch(const LoraScratch &) = delete;
    LoraScratch & operator=(const LoraScratch &) = delete;

    // Pre-allocate decode scratch (required before HIP Graph capture for nt <= 8).
    void prealloc(int max_r, int max_nt_dec = 8);

    // y[t][0..n_eff) += scale * B @ (A @ x[t]), where x has stride ldx and y has stride ldy.
    // nt <= 8: custom bit-exact HIP kernels (HIP-Graph-safe).
    // nt > 8:  chunked FP16 rocBLAS GEMM with FP32 accumulation (in-place beta = 1.0).
    void apply(const LoraMat & m, const float * x, int64_t ldx, float * y, int64_t ldy,
               int nt, hipStream_t st, int n_limit = 0);

private:
    DevBuf h_;     // FP32 intermediate [max(nt_dec, CHUNK) * max_R]
    DevBuf xh_;    // FP16 input chunk [CHUNK * K] (prefill only)
    DevBuf hf_;    // FP16 scaled intermediate [CHUNK * R] (prefill only)
    void * blas_ = nullptr;
    hipStream_t blas_st_ = nullptr;
};

} // namespace g9
