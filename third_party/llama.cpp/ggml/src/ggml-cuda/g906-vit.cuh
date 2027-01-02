#pragma once

#include "common.cuh"

// Kernels of the image encoder for gfx906. Each returns false when the operation is not its own (the caller goes on).

// G9_VISION_ATTN=0: off. Flash attention, fp16 K and V, no mask, heads of 64 or 72
bool ggml_cuda_g906_vit_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// G9_VISION_MM=0: off, 2: bf16 weights too. Matrix products, fp16 weights x fp32 activations
bool ggml_cuda_g906_vit_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// How often they were launched, 0: attention, 1: products. Tests read it ("g9_vit_launches" of the backend's registry). The
// replay of a recorded graph launches nothing here.
int64_t ggml_cuda_g906_vit_launches(int kind);
