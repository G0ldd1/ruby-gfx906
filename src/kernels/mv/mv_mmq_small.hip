// MoE prefill MMQ: NVFP4, Q8_0, IQ4_XS, Q2_K, Q3_K
#include "../mv_mmq.cuh"

namespace g9 {
G9_INST_MMQ(GGML_TYPE_NVFP4)
G9_INST_MMQ(GGML_TYPE_Q8_0)
G9_INST_MMQK(GGML_TYPE_IQ4_XS, false)
G9_INST_MMQK(GGML_TYPE_Q2_K, false)
G9_INST_MMQK(GGML_TYPE_Q3_K, false)
} // namespace g9
