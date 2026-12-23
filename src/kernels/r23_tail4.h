#pragma once
#include "mv.h"

namespace g9 {

// Resolve all three device-grouped readers before emitting any compact items.
// They take contiguous q8_1 inputs and float outputs, with the layer's fixed K and N.
using R23Tail4Reader = void (*)(const uint8_t *, const int *, int, const void *, float *, hipStream_t);
bool r23_tail4_plan(const DevMat * const weights[3], const int nc[3], int E, int F, int ne, R23Tail4Reader readers[3]);

} // namespace g9
