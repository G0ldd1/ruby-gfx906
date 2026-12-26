#pragma once
// BL-116 isolated HIP codec prototype v5 for Strata. Source only: no build,
// no execution, no shared edits. Layout is the reviewed rev7 split-plane
// layout (256 codes + 16 scale bytes per q8 plane row at 256 dims). Eager
// mode only.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace g9 {
namespace musekvhip {

struct PlaneStrides {
    int64_t rows = 0;
    int64_t kv_dim = 0;
    int64_t f16_row_bytes = 0;
    int64_t q8_row_bytes = 0;
    int64_t scale_region_offset = 0;
    int64_t plane_bytes = 0;
};

inline PlaneStrides expected_strides(int64_t rows, int64_t kv_dim) {
    PlaneStrides s;
    s.rows = rows;
    s.kv_dim = kv_dim;
    s.f16_row_bytes = kv_dim * 2;
    s.q8_row_bytes = kv_dim + (kv_dim / 32) * 2;
    s.scale_region_offset = rows * kv_dim;
    s.plane_bytes = rows * s.q8_row_bytes;
    return s;
}

__device__ __forceinline__ float dev_bits_f32(uint32_t x) {
    return *reinterpret_cast<float*>(&x);
}

__device__ __forceinline__ uint32_t dev_f32_bits(float f) {
    return *reinterpret_cast<uint32_t*>(&f);
}

// Vendored ggml_compute_fp32_to_fp16 (third_party/llama.cpp/ggml-impl.h:426),
// proven round-to-nearest-even, verbatim body with bit helpers inlined.
__device__ __forceinline__ uint16_t dev_f32_to_half_bits(float f) {
    const float scale_to_inf = dev_bits_f32(UINT32_C(0x77800000));
    const float scale_to_zero = dev_bits_f32(UINT32_C(0x08800000));
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;

    const uint32_t w = dev_f32_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) {
        bias = UINT32_C(0x71000000);
    }

    base = dev_bits_f32((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t bits = dev_f32_bits(base);
    const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}

__device__ __forceinline__ float dev_half_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) { f <<= 1; e -= 1; }
            f &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (frac << 13);
    }
    return dev_bits_f32(bits);
}

// Status flag semantics: 0 means accept / publish is allowed, nonzero means
// the row was rejected. A write-phase HIP error also means no publication.
struct DevPackStatus {
    int reject = 0;
};

inline bool args_ok(int mode, const float * k_src, const float * v_src,
                    const uint8_t * k_base, const uint8_t * v_base,
                    const int * status, int64_t rows, int64_t row, int64_t kv_dim) {
    if (mode < 0 || mode > 2) return false;
    if (!k_src || !v_src || !k_base || !v_base || !status) return false;
    if (rows <= 0 || row < 0 || row >= rows) return false;
    if (kv_dim <= 0 || (kv_dim % 32) != 0) return false;
    if (rows > (int64_t)INT32_MAX / kv_dim) return false;
    if (row > (int64_t)INT32_MAX / kv_dim) return false;
    return true;
}

__global__ void k_validate_f16_row(const float * __restrict__ src, int64_t kv_dim,
                                   int * __restrict__ flag) {
    __shared__ int bad[1];
    if (threadIdx.x == 0) bad[0] = 0;
    __syncthreads();
    int local = 0;
    for (int64_t d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        const float v = src[d];
        if (!isfinite(v)) local = 1;
        const uint16_t h = dev_f32_to_half_bits(v);
        if (v != 0.0f && ((h >> 10) & 0x1fu) == 31u) local = 1;
    }
    if (local) atomicMax(bad, 1);
    __syncthreads();
    if (threadIdx.x == 0 && bad[0]) atomicMax(flag, 1);
}

__global__ void k_validate_q8_row(const float * __restrict__ src, int64_t kv_dim,
                                  int * __restrict__ flag) {
    __shared__ int bad[1];
    if (threadIdx.x == 0) bad[0] = 0;
    __syncthreads();
    const int64_t blocks = kv_dim / 32;
    for (int64_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(src[b * 32 + i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t sc = dev_f32_to_half_bits(d);
        const bool fin = ((sc >> 10) & 0x1fu) != 31u;
        const bool zero = (sc & 0x7fffu) == 0u;
        int local = 0;
        if (amax != 0.0f && !fin) local = 1;
        if (amax != 0.0f && zero) local = 1;
        const float id = d ? 1.0f / d : 0.0f;
        for (int i = (int)threadIdx.x; i < 32; i += (int)blockDim.x) {
            const float xq = src[b * 32 + i] * id;
            if (!isfinite(xq)) local = 1;
        }
        if (local) atomicMax(bad, 1);
        __syncthreads();
    }
    if (threadIdx.x == 0 && bad[0]) atomicMax(flag, 1);
}

__global__ void k_write_f16_row(const float * __restrict__ src, uint8_t * __restrict__ base,
                                int64_t row, int64_t kv_dim) {
    const int64_t off = row * (kv_dim * 2);
    for (int64_t d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        const uint16_t h = dev_f32_to_half_bits(src[d]);
        base[off + d * 2] = (uint8_t)(h & 0xffu);
        base[off + d * 2 + 1] = (uint8_t)((h >> 8) & 0xffu);
    }
    __syncthreads();
}

__global__ void k_write_q8_row(const float * __restrict__ src, uint8_t * __restrict__ base,
                               int64_t rows, int64_t row, int64_t kv_dim) {
    const int64_t blocks = kv_dim / 32;
    const int64_t data_off = row * kv_dim;
    const int64_t scale_off = rows * kv_dim + row * (kv_dim / 32) * 2;
    for (int64_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(src[b * 32 + i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t sc = dev_f32_to_half_bits(d);
        if (threadIdx.x == 0) {
            base[scale_off + b * 2] = (uint8_t)(sc & 0xffu);
            base[scale_off + b * 2 + 1] = (uint8_t)((sc >> 8) & 0xffu);
        }
        const float id = d ? 1.0f / d : 0.0f;
        for (int i = (int)threadIdx.x; i < 32; i += (int)blockDim.x) {
            int code = (int)roundf(src[b * 32 + i] * id);
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            base[data_off + b * 32 + i] = (uint8_t)code;
        }
        __syncthreads();
    }
}

// Validate-then-write two-plane pack, eager only. Host argument validation
// runs before memset. Every launch is checked immediately with
// hipGetLastError; a launch failure drains the stream, marks the plane
// unusable by the caller, and returns the error without publishing. A
// sync failure after any write launch also quarantines the affected plane:
// the row may have been partially executed and must be treated as
// unusable by the caller. The caller publishes the row count only when
// this returns hipSuccess and the device flag is still 0.
inline hipError_t muse_kv_hip_pack_both(int mode, const float * k_src, const float * v_src,
                                        uint8_t * k_base, uint8_t * v_base,
                                        int64_t rows, int64_t row, int64_t kv_dim,
                                        int * status, hipStream_t stream, bool * quarantine) {
    if (quarantine) *quarantine = false;
    if (!args_ok(mode, k_src, v_src, k_base, v_base, status, rows, row, kv_dim)) return hipErrorInvalidValue;
    if (!stream) return hipErrorInvalidValue;
    hipError_t e = hipMemsetAsync(status, 0, sizeof(int), stream);
    if (e != hipSuccess) return e;
    const bool k_f16 = (mode == 0 || mode == 2);
    const bool v_f16 = (mode == 0);
    if (k_f16) k_validate_f16_row<<<1, 256, 0, stream>>>(k_src, kv_dim, status);
    else k_validate_q8_row<<<1, 256, 0, stream>>>(k_src, kv_dim, status);
    e = hipGetLastError();
    if (e != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        if (quarantine) *quarantine = true;
        return e;
    }
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) return e;
    if (v_f16) k_validate_f16_row<<<1, 256, 0, stream>>>(v_src, kv_dim, status);
    else k_validate_q8_row<<<1, 256, 0, stream>>>(v_src, kv_dim, status);
    e = hipGetLastError();
    if (e != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        if (quarantine) *quarantine = true;
        return e;
    }
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) return e;
    int flag = 0;
    e = hipMemcpy(&flag, status, sizeof(int), hipMemcpyDeviceToHost);
    if (e != hipSuccess) return e;
    if (flag != 0) return hipSuccess; // rejected; neither plane written
    if (k_f16) k_write_f16_row<<<1, 256, 0, stream>>>(k_src, k_base, row, kv_dim);
    else k_write_q8_row<<<1, 256, 0, stream>>>(k_src, k_base, rows, row, kv_dim);
    e = hipGetLastError();
    if (e != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        if (quarantine) *quarantine = true;
        return e;
    }
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) {
        if (quarantine) *quarantine = true;
        return e;
    }
    if (v_f16) k_write_f16_row<<<1, 256, 0, stream>>>(v_src, v_base, row, kv_dim);
    else k_write_q8_row<<<1, 256, 0, stream>>>(v_src, v_base, rows, row, kv_dim);
    e = hipGetLastError();
    if (e != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        if (quarantine) *quarantine = true;
        return e;
    }
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) {
        if (quarantine) *quarantine = true;
        return e;
    }
    // No redundant writeback of the zero flag: status is already zero.
    return hipSuccess;
}

__global__ void k_unpack_f16_row(const uint8_t * __restrict__ base, float * __restrict__ dst,
                                 int64_t row, int64_t kv_dim) {
    if (blockIdx.x != 0) return;
    const int64_t off = row * (kv_dim * 2);
    for (int64_t d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        const uint16_t h = (uint16_t)(base[off + d * 2] | ((uint16_t)base[off + d * 2 + 1] << 8));
        dst[d] = dev_half_bits_to_f32(h);
    }
}

__global__ void k_unpack_q8_row(const uint8_t * __restrict__ base, float * __restrict__ dst,
                                int64_t rows, int64_t row, int64_t kv_dim) {
    if (blockIdx.x != 0) return;
    const int64_t blocks = kv_dim / 32;
    const int64_t data_off = row * kv_dim;
    const int64_t scale_off = rows * kv_dim + row * (kv_dim / 32) * 2;
    for (int64_t b = 0; b < blocks; ++b) {
        const uint16_t sc = (uint16_t)(base[scale_off + b * 2] | ((uint16_t)base[scale_off + b * 2 + 1] << 8));
        const float d = dev_half_bits_to_f32(sc);
        for (int i = (int)threadIdx.x; i < 32; i += (int)blockDim.x) {
            dst[b * 32 + i] = (float)(int8_t)base[data_off + b * 32 + i] * d;
        }
        __syncthreads();
    }
}

} // namespace musekvhip
} // namespace g9
