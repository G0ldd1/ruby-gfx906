#pragma once
#include "device.h"

namespace g9 {

// Keep pageable transfers below ROCclr's 64 KiB automatic host registration threshold
// on gfx906. Finish before the caller reuses the source (including on the OOM path).
inline void upload_pageable(void * dst, const void * src, size_t bytes, hipStream_t stream) {
    constexpr size_t chunk = 32 * 1024;
    for (size_t i = 0; i < bytes; i += chunk)
        G9_CK(hipMemcpyAsync((char *) dst + i, (const char *) src + i,
                             std::min(chunk, bytes - i), hipMemcpyHostToDevice, stream));
    G9_CK(hipStreamSynchronize(stream));
}

// Publish the pair together. In particular, the first allocation alone must never
// make the event ring look initialized after a failure on the second allocation.
inline bool pin_upload_pair(float * (&out)[2], size_t bytes) {
    void * p[2] = {};
    for (int i = 0; i < 2; ++i) {
        hipError_t rc = hipHostMalloc(&p[i], bytes, hipHostMallocDefault);
        if (rc == hipErrorOutOfMemory) {
            (void) hipGetLastError();
            if (i) G9_CK(hipHostFree(p[0]));
            return false;
        }
        G9_CK(rc);
    }
    out[0] = (float *) p[0];
    out[1] = (float *) p[1];
    return true;
}

} // namespace g9
