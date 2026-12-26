#pragma once
#include "r19.h"

namespace g9 {
// Called directly by qgrid_bench. The model owns the G9_R23_QGRID flag.
// x and its Q8_1 image y have nt contiguous 2048-element columns.
// Output pitches are 8192, 512, 512 and 128 floats. False means no launch.
bool r23_qgrid(const DevMat & q, const DevMat & k, const DevMat & v, const DevMat & idx,
               const float * x, const void * y, float * qo, float * ko, float * vo, float * io,
               int nt, hipStream_t s);
} // namespace g9
