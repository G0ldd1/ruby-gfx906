// g9-typetest [TYPE...] [--k K] [--n N]: every weight type x every matvec path a MoE model (Flash-Next) runs, on random
// weights quantised by ggml, against ggml's own CPU dequantiser (fp64 sums). No model file needed.
//   dense   mv_q8 / mv_f32 on one matrix, in every layout the engine may pick: pick_layout's choice, v4, ROW, R4
//   gemm    dq_f16 (the prefill GEMM's dequant) vs to_float -> fp16, element for element
//   ids     mv_q8_ids (MoE decode) on expert matrices in VRAM
//   host    mv_q8_ids on expert matrices in pinned host RAM (the expert tier / cache's host reads)
//   xcache  mv_q8_ids on a VRAM cache filled per expert from the host copy (xc_fill's copies, ids remapped)
//   items   mv_q8_items (MoE prefill)
//   mmq     mv_mmq_items (MoE prefill MMQ, K-quant MMQ on as the Qwen MoE models run it)
//   cpu     the CPU expert tier: v4_gather_row bytes == the GGUF row, and ggml-cpu's vec_dot
// GPU q8 paths compare with the same q8_1 activations the kernels see (nmse_q8, kernel arithmetic: pass < 1e-6); float
// matrices and the CPU tier with full-precision activations (nmse_fp: pass < 1e-6 float, < 5e-3 CPU vec_dot); 5e-6 for the types using the q8_1 block sum.
// A cell is "-" when the engine never runs that path for the type (it falls back to another), "MISSING" when the
// engine has no kernel and no fallback. Exit 1 on any FAIL or MISSING.
#include "repack.h"
#include "mv.h"
#include "gemm.h"
#include "device.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace g9;

static const ggml_type TYPES[] = {
    GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ1_S,
    GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
};

static int n_bad = 0;
static const bool g_trace = getenv("G9_TT_TRACE") != nullptr;   // each stage on stderr (find a crash)
#define TT(stage) do { if (g_trace) { fprintf(stderr, "tt %s %s\n", ggml_type_name(t), stage); fflush(stderr); } } while (0)

static std::string fmt_nmse(double v, double lim, bool * bad) {
    char b[64];
    const bool ok = std::isfinite(v) && v < lim;
    snprintf(b, sizeof b, "%s %.1e", ok ? "ok" : "FAIL", v);
    if (!ok) *bad = true;
    return b;
}
static double nmse(const float * o, const double * r, size_t n) {
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { const double d = o[i] - r[i]; e += d * d; s += r[i] * r[i]; }
    return s > 0 ? e / s : (e > 0 ? INFINITY : 0);
}

int main(int argc, char ** argv) {
    int64_t K = 2560, N = 256;
    const int NM = 4, NT = 8, R = 64;   // experts, dense columns, prefill rows
    std::vector<ggml_type> types;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--k")) K = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--n")) N = atoll(argv[++i]);
        else {
            bool f = false;
            for (ggml_type t : TYPES) if (!strcasecmp(argv[i], ggml_type_name(t))) { types.push_back(t); f = true; }
            if (!f) { fprintf(stderr, "unknown type %s\n", argv[i]); return 2; }
        }
    }
    if (types.empty()) types.assign(std::begin(TYPES), std::end(TYPES));
    ggml_cpu_init();
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);

    // activations: R rows of K floats; q8_1 on the device; the dequantised q8_1 values on the host
    std::vector<float> x((size_t) R * K);
    for (auto & v : x) v = nd(rng);
    DevBuf xd((size_t) R * K * 4), yd(q8_bytes(K) * R);
    G9_CK(hipMemcpyAsync(xd.p, x.data(), xd.n, hipMemcpyHostToDevice, st));
    quantize_q8_1((const float *) xd.p, yd.p, K, R, st);
    std::vector<uint8_t> yh(yd.n);
    G9_CK(hipMemcpyAsync(yh.data(), yd.p, yd.n, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    std::vector<double> xq((size_t) R * K);
    for (int64_t b = 0; b < (int64_t) R * K / QK8; ++b) {
        const uint8_t * blk = yh.data() + (size_t) b * Q8_BYTES;
        const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
        for (int i = 0; i < QK8; ++i) xq[(size_t) b * QK8 + i] = (double) d * (int8_t) blk[4 + i];
    }
    const int64_t ys = K / QK8;

    printf("%-8s %-6s | %-12s %-12s %-12s %-12s | %-6s | %-12s %-12s %-12s | %-12s %-12s | %s\n", "type", "pick", "dense:pick", "dense:v4",
           "dense:row", "dense:r4", "gemm", "ids", "host", "xcache", "items", "mmq", "cpu");
    for (ggml_type t : types) {
        bool bad = false;
        const size_t rs = ggml_row_size(t, K);
        // weights: NM experts x N rows, quantised by ggml (an imatrix of ones where ggml needs one)
        std::vector<float> wf((size_t) NM * N * K);
        for (auto & v : wf) v = nd(rng) * 0.02f;
        std::vector<uint8_t> raw((size_t) NM * N * rs);
        std::vector<float> imat(K, 1.f);
        TT("quantize");
        ggml_quantize_init(t);
        if (t == GGML_TYPE_F32) memcpy(raw.data(), wf.data(), raw.size());   // ggml_quantize_chunk has no F32 case
        else ggml_quantize_chunk(t, wf.data(), raw.data(), 0, NM * N, K, ggml_quantize_requires_imatrix(t) ? imat.data() : nullptr);
        // reference: ggml's dequant of every row
        std::vector<float> deq((size_t) NM * N * K);
        const auto * tt = ggml_get_type_traits(t);
        for (int64_t r = 0; r < NM * N; ++r) tt->to_float(raw.data() + (size_t) r * rs, deq.data() + (size_t) r * K, K);
        auto ref = [&](int e, int64_t row, int col, bool q8) {   // W[e][row] . x[col]
            const float * w = deq.data() + ((size_t) e * N + row) * K;
            double a = 0;
            if (q8) { const double * v = xq.data() + (size_t) col * K; for (int64_t k = 0; k < K; ++k) a += (double) w[k] * v[k]; }
            else { const float * v = x.data() + (size_t) col * K; for (int64_t k = 0; k < K; ++k) a += (double) w[k] * v[k]; }
            return a;
        };
        const bool quant = !(t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16);
        // the types with a block offset or minimum (Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ1_S) use the q8_1 block sum (fp16), which
        // the reference (d * q, exact) does not round: their nmse_q8 sits at 5e-7 - 1.3e-6, so their bound is 5e-6
        const bool qsum = t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_IQ1_S;
        const double lim = qsum ? 5e-6 : 1e-6;
        std::string c_dense[4], c_gemm = "-", c_ids, c_host, c_xc, c_items = "-", c_mmq = "-", c_cpu;
        DevBuf od((size_t) R * N * 4 * NM);
        std::vector<float> o((size_t) R * N * NM);

        // dense, one matrix (expert 0), every layout
        TT("dense");
        V4Layout Lp = pick_layout(t, K, N, 1);
        const char * pick = Lp.r4 ? "r4" : Lp.row ? "row" : "v4";
        for (int li = 0; li < 4; ++li) {
            V4Layout L;
            try {
                if (li == 0) L = Lp;
                else if (li == 1) L = v4_layout(t, K, N, 1);
                else if (li == 2) { if (!quant || !row_possible(t, K, 1)) { c_dense[li] = "-"; continue; } L = row_layout(t, K, N, 1); }
                else { if (!r4_type(t) || K % 256) { c_dense[li] = "-"; continue; } L = row4_layout(t, K, N, 1); }
            } catch (std::exception & e) { c_dense[li] = "MISSING"; bad = true; continue; }
            std::vector<uint8_t> pk(L.bytes + 256, 0);
            v4_pack(L, raw.data(), pk.data());
            DevBuf wd(pk.size());
            G9_CK(hipMemcpyAsync(wd.p, pk.data(), pk.size(), hipMemcpyHostToDevice, st));
            DevMat W; W.L = L; W.d = (const uint8_t *) wd.p;
            if (W.quant()) mv_q8(W, 0, yd.p, ys, (float *) od.p, N, NT, st);
            else mv_f32(W, 0, (const float *) xd.p, K, (float *) od.p, N, NT, st);
            G9_CK(hipMemcpyAsync(o.data(), od.p, (size_t) NT * N * 4, hipMemcpyDeviceToHost, st));
            G9_CK(hipStreamSynchronize(st));
            std::vector<double> r((size_t) NT * N);
            for (int c = 0; c < NT; ++c) for (int64_t n = 0; n < N; ++n) r[(size_t) c * N + n] = ref(0, n, c, W.quant());
            c_dense[li] = fmt_nmse(nmse(o.data(), r.data(), r.size()), lim, &bad);
            if (li == 0 && dq_supported(t)) {   // the prefill GEMM's dequant, in the layout the engine picks
                DevBuf hd((size_t) N * K * 2);
                dq_f16(W, 0, hd.p, false, st);
                std::vector<uint16_t> h((size_t) N * K);
                G9_CK(hipMemcpyAsync(h.data(), hd.p, hd.n, hipMemcpyDeviceToHost, st));
                G9_CK(hipStreamSynchronize(st));
                size_t diff = 0;
                for (size_t i = 0; i < h.size(); ++i) if (h[i] != ggml_fp32_to_fp16(deq[i])) ++diff;
                c_gemm = diff ? "FAIL" : "ok";
                if (diff) { bad = true; fprintf(stderr, "%s gemm: %zu of %zu fp16 values differ\n", ggml_type_name(t), diff, h.size()); }
            }
        }

        // experts: the layout the engine gives a MoE tensor
        TT("experts");
        const V4Layout Le = pick_layout(t, K, N, NM);
        std::vector<uint8_t> pe(Le.bytes + 256, 0);
        v4_pack(Le, raw.data(), pe.data());
        DevBuf ed(pe.size());
        G9_CK(hipMemcpyAsync(ed.p, pe.data(), pe.size(), hipMemcpyHostToDevice, st));
        uint8_t * hp = nullptr, * hdp = nullptr;
        G9_CK(hipHostMalloc((void **) &hp, pe.size(), hipHostMallocMapped | hipHostMallocPortable | hipHostMallocNonCoherent));
        memcpy(hp, pe.data(), pe.size());
        G9_CK(hipHostGetDevicePointer((void **) &hdp, hp, 0));
        // ids: slot z -> expert ids[z], activations row z
        const int NZ = 8;
        int idh[NZ] = {3, 1, 0, 2, 2, 3, 1, 0};
        DevBuf idd(NZ * 4);
        G9_CK(hipMemcpyAsync(idd.p, idh, sizeof idh, hipMemcpyHostToDevice, st));
        std::vector<double> rz((size_t) NZ * N);
        for (int z = 0; z < NZ; ++z) for (int64_t n = 0; n < N; ++n) rz[(size_t) z * N + n] = ref(idh[z], n, z, quant);
        auto run_ids = [&](const uint8_t * d, const int * ids) -> std::string {
            DevMat W; W.L = Le; W.d = d;
            if (!mv_q8_ids(W, ids, NZ, yd.p, ys, (float *) od.p, N, st)) { bad = true; return "MISSING"; }
            G9_CK(hipMemcpyAsync(o.data(), od.p, (size_t) NZ * N * 4, hipMemcpyDeviceToHost, st));
            G9_CK(hipStreamSynchronize(st));
            return fmt_nmse(nmse(o.data(), rz.data(), rz.size()), lim, &bad);
        };
        TT("ids");
        c_ids = run_ids((const uint8_t *) ed.p, (const int *) idd.p);
        c_host = run_ids(hdp, (const int *) idd.p);
        {   // xcache: slots filled from the host copy in reverse expert order (as xc_fill: mat_bytes copies), ids remapped
            DevBuf cd(Le.mat_bytes * NM + 256);
            int slot_of[NM];
            for (int e = 0; e < NM; ++e) {
                slot_of[e] = NM - 1 - e;
                G9_CK(hipMemcpyAsync((uint8_t *) cd.p + (size_t) slot_of[e] * Le.mat_bytes, hp + (size_t) e * Le.mat_bytes, Le.mat_bytes,
                                     hipMemcpyHostToDevice, st));
            }
            int idm[NZ];
            for (int z = 0; z < NZ; ++z) idm[z] = slot_of[idh[z]];
            DevBuf imd(NZ * 4);
            G9_CK(hipMemcpyAsync(imd.p, idm, sizeof idm, hipMemcpyHostToDevice, st));
            c_xc = run_ids((const uint8_t *) cd.p, (const int *) imd.p);
        }

        // MoE prefill: items (expert, first row), nt rows an item; MMQ (expert | rows << 16, first row)
        TT("items");
        DevMat We; We.L = Le; We.d = (const uint8_t *) ed.p;
        auto run_items = [&](bool mmq) -> std::string {
            const int nt = mmq ? mv_mmq_cols(We) : mv_q8_items_nt(We);
            if (nt <= 0) return "-";
            std::vector<int> it;
            std::vector<int> e_of_row(R, -1);
            for (int i = 0; i * nt < R; ++i) {
                const int e = i % NM, r0 = i * nt, rows = std::min(nt, R - r0);
                it.push_back(mmq ? (e | rows << 16) : e); it.push_back(r0);
                for (int r = r0; r < r0 + rows; ++r) e_of_row[r] = e;
            }
            DevBuf itd(it.size() * 4);
            G9_CK(hipMemcpyAsync(itd.p, it.data(), itd.n, hipMemcpyHostToDevice, st));
            G9_CK(hipMemsetAsync(od.p, 0, (size_t) R * N * 4, st));
            const bool ran = mmq ? mv_mmq_items(We, (const int *) itd.p, (int) it.size() / 2, yd.p, ys, (float *) od.p, N, st)
                                 : mv_q8_items(We, (const int *) itd.p, (int) it.size() / 2, yd.p, ys, (float *) od.p, N, st);
            if (!ran) { bad = true; return "MISSING"; }
            G9_CK(hipMemcpyAsync(o.data(), od.p, (size_t) R * N * 4, hipMemcpyDeviceToHost, st));
            G9_CK(hipStreamSynchronize(st));
            std::vector<double> r((size_t) R * N);
            for (int row = 0; row < R; ++row) for (int64_t n = 0; n < N; ++n) r[(size_t) row * N + n] = ref(e_of_row[row], n, row, true);
            char b[24]; snprintf(b, sizeof b, " nt%d", nt);
            return fmt_nmse(nmse(o.data(), r.data(), r.size()), lim, &bad) + b;
        };
        if (quant) {
            mv_set_mmq_k(false);
            c_items = run_items(false);
            mv_set_mmq_k(true);
            c_mmq = run_items(true);
            mv_set_mmq_k(false);
        }

        TT("cpu");
        {   // CPU expert tier: R4 experts are kept v4 when the tier is on (weight_layout)
            const ggml_type_traits_cpu * tc = ggml_get_type_traits_cpu(t);
            if (!tc || !tc->vec_dot || K % ggml_blck_size(tc->vec_dot_type)) { c_cpu = "MISSING"; bad = true; }
            else {
                const V4Layout Lt = Le.r4 ? v4_layout(t, K, N, NM) : Le;
                std::vector<uint8_t> pt(Lt.bytes + 256, 0);
                v4_pack(Lt, raw.data(), pt.data());
                std::vector<uint8_t> buf(v4_row_buf(Lt) + rs), qx(ggml_row_size(tc->vec_dot_type, K));
                const auto * tv = ggml_get_type_traits_cpu(tc->vec_dot_type);
                if (tc->vec_dot_type == GGML_TYPE_F32) memcpy(qx.data(), x.data(), K * 4);
                else tv->from_float(x.data(), qx.data(), K);
                size_t rows_bad = 0;
                std::vector<float> oc((size_t) NM * N);
                std::vector<double> rc((size_t) NM * N);
                for (int e = 0; e < NM; ++e)
                    for (int64_t r = 0; r < N; ++r) {
                        const uint8_t * g = v4_gather_row(Lt, pt.data() + (size_t) e * Lt.mat_bytes, r, buf.data());
                        if (memcmp(g, raw.data() + ((size_t) e * N + r) * rs, rs)) ++rows_bad;
                        tc->vec_dot((int) K, &oc[(size_t) e * N + r], 0, g, 0, qx.data(), 0, 1);
                        rc[(size_t) e * N + r] = ref(e, r, 0, false);
                    }
                c_cpu = fmt_nmse(nmse(oc.data(), rc.data(), rc.size()), 5e-3, &bad);   // vec_dot converts x to its vec_dot_type (Q8_K, Q8_0, BF16, F16)
                if (rows_bad) { c_cpu = "FAIL rows"; bad = true; fprintf(stderr, "%s cpu: %zu rows gathered wrong\n", ggml_type_name(t), rows_bad); }
            }
        }
        G9_CK(hipHostFree(hp));
        if (!quant) { c_ids = "MISSING"; c_host = "MISSING"; c_xc = "MISSING"; }   // float experts: no grouped matvec
        printf("%-8s %-6s | %-12s %-12s %-12s %-12s | %-6s | %-12s %-12s %-12s | %-12s %-12s | %s\n", ggml_type_name(t), pick, c_dense[0].c_str(),
               c_dense[1].c_str(), c_dense[2].c_str(), c_dense[3].c_str(), c_gemm.c_str(), c_ids.c_str(), c_host.c_str(), c_xc.c_str(),
               c_items.c_str(), c_mmq.c_str(), c_cpu.c_str());
        fflush(stdout);
        if (bad) ++n_bad;
    }
    printf("g9-typetest: %d of %zu types with a FAIL or MISSING cell\n", n_bad, types.size());
    return n_bad ? 1 : 0;
}
