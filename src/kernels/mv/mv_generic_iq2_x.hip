// Generic v4 matvecs: IQ2_XXS, IQ2_XS
#include "../mv_generic.cuh"

namespace g9 {
G9_INST_GEN_DENSE(GGML_TYPE_IQ2_XXS)
G9_INST_GEN_MOE(GGML_TYPE_IQ2_XXS)
G9_INST_GEN_DENSE(GGML_TYPE_IQ2_XS)
G9_INST_GEN_MOE(GGML_TYPE_IQ2_XS)
} // namespace g9
