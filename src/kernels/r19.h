#pragma once
#include "device.h"
#include "mv.h"
#include <cstring>

namespace g9 {
// Never apply to a grid polling another block, including R5, R6 and R17.
inline bool r19_cap() {
    static const char * const v = getenv("G9_R19_CAP");
    static const bool on = v && !strcmp(v, "1");
    return on;
}

inline size_t r19_lds(int waves, int threads, size_t fixed, size_t dynamic = 0) {
    if (!waves || !r19_cap()) return dynamic;
    // Match ldscap.cpp: whole workgroups, 64 KiB/CU, 512-byte granules.
    const int groups = std::max(1, waves / ((threads + 63) / 64));
    const size_t want = (65536u / groups) & ~size_t(511);
    return fixed + dynamic < want ? want - fixed : dynamic;
}

// Keep the head ISA in its own translation unit. Eligibility still follows
// mv.hip's live tuning table and generic override, including on the draft path.
bool r19_draft_allowed(const V4Layout & L);
bool r19_draft(const DevMat & W, const void * y, float * out, DevBuf & cache, const uint8_t * & source, hipStream_t s);
bool r19_head(const DevMat & W, const void * y, float * out, int64_t os, int nt, size_t sm, hipStream_t s);
// G9_R22_SEG=1: the Q8_0 projections production runs with S = 8 waves a row group (mv_r22.hip, same sums)
bool r22_proj(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s);
} // namespace g9
