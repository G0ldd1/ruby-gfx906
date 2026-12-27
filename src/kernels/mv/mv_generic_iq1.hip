// Generic v4 matvecs: IQ1_S, IQ1_M
#include "../mv_generic.cuh"

namespace g9 {
G9_INST_GEN_DENSE(GGML_TYPE_IQ1_S)
G9_INST_GEN_MOE(GGML_TYPE_IQ1_S)
G9_INST_GEN_DENSE(GGML_TYPE_IQ1_M)
G9_INST_GEN_MOE(GGML_TYPE_IQ1_M)
} // namespace g9
