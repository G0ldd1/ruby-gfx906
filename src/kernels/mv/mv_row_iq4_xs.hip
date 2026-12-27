// ROW matvecs: IQ4_XS, one column
#include "../mv_row.cuh"

namespace g9 {
G9_INST_ROW(GGML_TYPE_IQ4_XS, 1)
G9_INST_ROW_GLU(GGML_TYPE_IQ4_XS)
} // namespace g9
