// LoRA adapters (GGUF, general.type "adapter"), added to the model's matrices while they are loaded: W + scale * B * A.
// Nothing runs beside the matvecs, so the speed is the model's own, on every layout and split.
#pragma once
#include <string>
#include "gguf_file.h"

namespace g9 {

struct AdapterInfo {
    std::string path, name;
    int matrices = 0, rank = 0;     // rank: the largest
    int64_t grown = 0;              // bytes added by matrices stored as Q8_0 instead of the file's smaller type
    double rel = 0;                 // the change against the weights, |scale B A| / |W| over all changed matrices
};

// Adds the adapter to f's tensors; f then hands out the changed bytes. scale: on top of the adapter's own alpha / rank.
// Q8_0, F16, BF16 and F32 matrices keep their type, others become Q8_0 (their own type would round the change away).
// Throws, with f as it was, when the file is no LoRA, is for another architecture, names a matrix the model does not
// have or in another shape, or when the matrices would grow by more than max_grow bytes.
AdapterInfo apply_adapter(GGUFFile & f, const std::string & path, float scale = 1.0f, int64_t max_grow = (int64_t) 1 << 30);

// G9_ADAPTER=FILE (G9_ADAPTER_SCALE, default 1): apply_adapter and one line on stderr. Unset, empty or "off": nothing.
bool adapter_from_env(GGUFFile & f);

} // namespace g9
