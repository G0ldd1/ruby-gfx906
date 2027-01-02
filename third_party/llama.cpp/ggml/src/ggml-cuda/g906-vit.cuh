#pragma once

#include "common.cuh"

// Kernels of the image encoder for gfx906. Each returns false when the operation is not its own (the caller goes on).

// G9_VISION_ATTN=0: off. Flash attention, fp16 K and V, no mask, heads of 64 or 72
bool ggml_cuda_g906_vit_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// G9_VISION_MM=0: off, 2: bf16 weights too. Matrix products, fp16 weights x fp32 activations
bool ggml_cuda_g906_vit_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// G9_VISION_NORM=0: off. RMS norm of rows of 64 or 72, times a vector when mul is given
bool ggml_cuda_g906_vit_rms_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * mul, ggml_tensor * dst);

// whether it would take this norm (the caller then does not fuse it with the rope behind it)
bool ggml_cuda_g906_vit_rms_norm_takes(const ggml_tensor * norm, const ggml_tensor * mul);

// How often they were launched, 0: attention, 1: products, 2: norms. Tests read it ("g9_vit_launches" of the backend's registry). The
// replay of a recorded graph launches nothing here.
int64_t ggml_cuda_g906_vit_launches(int kind);
