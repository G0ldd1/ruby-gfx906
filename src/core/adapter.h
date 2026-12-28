// LoRA adapters (GGUF, general.type "adapter"): W + scale * B * A.
// Matrices stored as Q8_0, F16, BF16 or F32 get the change while they are loaded: the speed is the model's own, on every layout
// and split. A smaller type would round it away: the dense Qwen models (arch qwen35: Qwen3.8-27B) multiply B (A x) beside
// such a matrix (GGUFFile::low_rank), the others store the matrix as Q8_0.
#pragma once
#include <string>
#include "gguf_file.h"

namespace g9 {

struct AdapterInfo {
    std::string path, name;
    int matrices = 0, rank = 0;     // rank: the largest
    int beside = 0;                 // matrices whose B (A x) runs beside them
    int64_t beside_bytes = 0;
    int64_t grown = 0;              // bytes added by matrices stored as Q8_0 instead of the file's smaller type
    double rel = 0;                 // the change against the weights, |scale B A| / |W| over all changed matrices
};

// Adds the adapter to f's tensors; f then hands out the changed bytes. scale: on top of the adapter's own alpha / rank.
// Q8_0, F16, BF16 and F32 matrices keep their type, others become Q8_0 (their own type would round the change away).
// Throws, with f as it was, when the file is no LoRA, is for another architecture, names a matrix the model does not
// have or in another shape, or when the matrices would grow by more than max_grow bytes.
// beside: -1 as above, 1 every matrix that can, 0 none.
AdapterInfo apply_adapter(GGUFFile & f, const std::string & path, float scale = 1.0f, int64_t max_grow = (int64_t) 1 << 30, int beside = -1);

// G9_ADAPTER=FILE (G9_ADAPTER_SCALE, default 1; G9_ADAPTER_BESIDE: beside, 0 also lifts max_grow): apply_adapter and one line on stderr. Unset, empty or "off": nothing.
bool adapter_from_env(GGUFFile & f);

// Before the fit check: what adapter_from_env will add to f on the card (GGUFFile::planned_type / planned_beside), from the headers
// alone. Same refusals; f's tensors stay as they are.
void adapter_plan(GGUFFile & f);

struct AdapterSpec { std::string path; float scale = 1.0f; };
float adapter_stack_scale(const std::string & value);
AdapterSpec adapter_stack_spec(const std::string & value);
std::vector<AdapterSpec> adapter_stack_from_env();
void check_adapter_stack_mode(const std::vector<AdapterSpec> & specs, bool incompatible = false);
size_t adapter_stack_budget(const GGUFFile & f, const std::vector<AdapterSpec> & specs);
void apply_adapter_stack(GGUFFile & f, const std::vector<AdapterSpec> & specs);

} // namespace g9
