// MoE prefill MMQ: IQ3_XXS, IQ3_S
#include "../mv_mmq.cuh"

namespace g9 {
G9_INST_MMQK(GGML_TYPE_IQ3_XXS, false)
G9_INST_MMQK(GGML_TYPE_IQ3_S, false)
G9_INST_MMQK(GGML_TYPE_IQ2_XXS, false)
G9_INST_MMQK(GGML_TYPE_IQ2_XS, false)
G9_INST_MMQK(GGML_TYPE_IQ2_S, false)
} // namespace g9
