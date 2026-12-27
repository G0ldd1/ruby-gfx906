// MoE prefill MMQ: NVFP4, Q8_0, IQ4_XS
#include "../mv_mmq.cuh"

namespace g9 {
G9_INST_MMQ(GGML_TYPE_NVFP4)
G9_INST_MMQ(GGML_TYPE_Q8_0)
G9_INST_MMQK(GGML_TYPE_IQ4_XS, false)
} // namespace g9
