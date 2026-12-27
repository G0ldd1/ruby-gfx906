// MoE prefill MMQ: Q5_K, plain and G9_R11_PACK
#include "../mv_mmq.cuh"

namespace g9 {
G9_INST_MMQK(GGML_TYPE_Q5_K, false)
G9_INST_MMQK(GGML_TYPE_Q5_K, true)
} // namespace g9
