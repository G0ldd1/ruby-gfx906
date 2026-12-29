#include "cpu_expert.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <vector>

namespace g9 {

static const ggml_type_traits_cpu * tcpu(ggml_type t) { return ggml_get_type_traits_cpu(t); }

bool cx_supported(const V4Layout & L) {
    const ggml_type_traits_cpu * tc = tcpu(L.type);
    return !L.r4 && tc && tc->vec_dot && L.K % ggml_blck_size(tc->vec_dot_type) == 0;
}

size_t cx_qx_up(const V4Layout & Lg) { return ggml_row_size(tcpu(Lg.type)->vec_dot_type, Lg.K); }
size_t cx_qx_bytes(const V4Layout & Lg, const V4Layout & Lu) { return cx_qx_up(Lg) + ggml_row_size(tcpu(Lu.type)->vec_dot_type, Lu.K); }

void cx_quant_x(const V4Layout & Lg, const V4Layout & Lu, const float * x, uint8_t * qx) {
    tcpu(tcpu(Lg.type)->vec_dot_type)->from_float(x, qx, Lg.K);
    tcpu(tcpu(Lu.type)->vec_dot_type)->from_float(x, qx + cx_qx_up(Lg), Lu.K);
}

void cx_rows(const V4Layout & L, const uint8_t * mat, int r0, int r1, const uint8_t * q, float * o) {
    thread_local std::vector<uint8_t> buf;   // a v4 row gathered from its lanes (v4_row_buf)
    if (buf.size() < v4_row_buf(L)) buf.resize(v4_row_buf(L));
    const ggml_vec_dot_t dot = tcpu(L.type)->vec_dot;
    for (int r = r0; r < r1; ++r) dot((int) L.K, o + r, 0, v4_gather_row(L, mat, r, buf.data()), 0, q, 0, 1);
}

size_t cx_qh_bytes(const V4Layout & Ld) { return ggml_row_size(tcpu(Ld.type)->vec_dot_type, Ld.K); }

void cx_swiglu_q(const V4Layout & Ld, const float * g, const float * u, uint8_t * qh) {   // SwiGLU as k_swiglu_q8
    const int F = (int) Ld.K;
    thread_local std::vector<float> h;
    h.resize(F);
    for (int i = 0; i < F; ++i) h[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    tcpu(tcpu(Ld.type)->vec_dot_type)->from_float(h.data(), qh, F);
}

void cx_expert(const V4Layout & Lg, const V4Layout & Lu, const V4Layout & Ld, const uint8_t * g, const uint8_t * u,
               const uint8_t * d, const float * x, float * out) {
    const int F = (int) Lg.N, E = (int) Ld.N;
    std::vector<uint8_t> qx(cx_qx_bytes(Lg, Lu)), qh(cx_qh_bytes(Ld));
    std::vector<float> gu((size_t) 2 * F);
    cx_quant_x(Lg, Lu, x, qx.data());
    cx_rows(Lg, g, 0, F, qx.data(), gu.data());
    cx_rows(Lu, u, 0, F, qx.data() + cx_qx_up(Lg), gu.data() + F);
    cx_swiglu_q(Ld, gu.data(), gu.data() + F, qh.data());
    cx_rows(Ld, d, 0, E, qh.data(), out);
}

}  // namespace g9
