// qwen4exp host side: the Qwen35 members used when QwenConfig::qwen4 (Qwen4-35B-A3B), included at the end of qwen35.hip
// (inside namespace g9). DRAFT on qwen4-draft: not compiled or run yet; scratch/v11/qwen4-bringup.md has the steps,
// the test plan and the open questions. Kernels: qwen4.inc.
//
// Per token: R = hc copies of the embedding; per layer: [PLE at ple_layer] mixer -> GDN / QSA -> combine -> mixer ->
// MoE -> combine; h (the MTP input) = R; the final mixer output_hc_* -> lm head. Phase 1 runs the attention layers dense,
// which is upstream's QSA exactly while a token sees at most idx_topk / idx_pool complete blocks (<= 2051 tokens).

static const char * q4_lm(const GGUFFile & f) { return f.find("output.weight") ? "output.weight" : "token_embd.weight"; }

#include "rs_hc.inc"   // G9_RS_HC: k_rshc_f in place of k_q4_hcf<3>

// hinj_ holds two halves (the fused mixer reads the previous inject from one and writes the new one to the other); the
// half with the latest inject
float * Qwen35::q4_inj() { return hinj_.as<float>() + (size_t) hinj_p_ * (hinj_.n / 8); }

// G9_HC_FUSE (default 1): the 2-launch mixer (k_q4_hcdown + k_q4_hcup) where it applies; 0: the 5-launch one.
// G9_HC_DM: down split-K partials a stream (default 3: 12 partials)
static bool q4_hc_fuse() { static const bool on = !getenv("G9_HC_FUSE") || atoi(getenv("G9_HC_FUSE")) != 0; return on; }
static bool q4_hc_b() { static const bool on = !getenv("G9_HC_B") || atoi(getenv("G9_HC_B")) != 0; return on; }   // q4-slotsmax
// the kernels that read a weight once for all columns: a decode_batch step's and (G9_VERIFY_B, default 1) the MTP verify's
static bool q4_cols() { static const bool v = !getenv("G9_VERIFY_B") || atoi(getenv("G9_VERIFY_B")) != 0; return v || g_q4_slots; }
static int q4_hc_dm() { static const int m = getenv("G9_HC_DM") ? std::max(1, std::min(4, atoi(getenv("G9_HC_DM")))) : 3; return m; }
// fn-hcn (G9_FN_HCN, default 1; 0: k_hc_post_norm<256> everywhere, as before): Flash-Next's rows (E 2560 = 10 x 256, hc 4)
// take k_fn_hcnorm (fn_hc.inc), the same numbers bit for bit; every other shape keeps k_hc_post_norm<256>
static void q4_hc_post_norm(hipStream_t st, int hc, int nt, int E, float * R, const float * bo, const float * inj, const float * w,
                            float * y, block_q8_1 * q, float eps) {
    static const bool on = !getenv("G9_FN_HCN") || atoi(getenv("G9_FN_HCN")) != 0;
    if (on && E == 2560 && hc == 4 && ((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w | (uintptr_t) y) % 16 == 0)
        k_fn_hcnorm<<<dim3(hc, nt), 320, 0, st>>>(R, bo, inj, w, y, q, eps);
    else k_hc_post_norm<256><<<dim3(hc, nt), 256, 0, st>>>(R, bo, inj, w, y, q, E, eps);
}

// Only where R6 already owns an inject launch.
void q4_r27_hc(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes,
        float * R, const float * bo, const float * inj, float * inj_new, const float * w, float * part,
        float * scb, float eps, float * xo, block_q8_1 * qo, hipStream_t st);

void Qwen35::hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank;
    // unfused layout (Qwen3.8-Flash-Next): hc_*_down (rank rows) + hc_*_inject (F32 [hc][HW], its own matvec, exact fp32)
    const float * ij = nullptr;
    if (inject) {
        const std::string jn = p + "inject.weight";
        ij = w_.find_vec(jn);
        if (!ij && split_) ij = wf_.find_vec(jn);
        if (!ij && mf_) ij = mw_.find_vec(jn);
    }
    const bool sep = ij != nullptr;
    const std::string dn = p + (inject && !sep ? "down_inject.weight" : "down.weight");
    const DevMat & Wd = M(dn), & Wu = M(p + "up.weight");
    const int NL = (int) Wd.L.N;   // rank (+ hc inject rows)
    static const bool slow = getenv("G9_HC_SLOW") != nullptr;   // A/B: the 8-launch mixer
    if (!slow && !sep && q4_hc_fuse() && nt <= mv_cols_ && E == Q4_E && c.hc == Q4_HC && RK == Q4_RK && NL == RK + (inject ? c.hc : 0) &&
        Wd.L.type == GGML_TYPE_Q8_0 && Wu.L.type == GGML_TYPE_Q8_0 && !Wd.L.row && !Wu.L.row && Wd.L.K == HW && Wd.L.nsb_full == HW / 64 &&
        Wd.L.rem == 0 && Wu.L.K == RK && Wu.L.N == HW && Wu.L.nsb_full == RK / 64 && Wu.L.rem == 0) {
        const int m = q4_hc_dm();
        const int64_t ps = (int64_t) nt * NL;
        float * io = q4_inj(), * inw = hinj_.as<float>() + (size_t) (hinj_p_ ^ 1) * (hinj_.n / 8);
        const float * nw = Vv(p + "norm.weight");
        // hcc_ (decode_batch): columns a block (weights read once for them); 1 everywhere else
        const int Cw = nt > 1 ? std::min(hcc_, nt) : 1, C = Cw >= 8 ? 8 : Cw >= 4 ? 4 : Cw >= 2 ? 2 : 1, nz = (nt + C - 1) / C;
        const dim3 gd((unsigned) Wd.L.n_rg, 4 * m, nz), gu(E / 64, nz);
        float * hl = hli_.as<float>(), * sc = hxn_.as<float>(), * xo = xn_.as<float>();
        block_q8_1 * qo = (block_q8_1 *) q8_.p;
        float * inn = inject ? inw : nullptr;
#define Q4_HC_CASE(M_, C_) \
            k_q4_hcdown<M_, C_><<<gd, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
            k_q4_hcup<4 * M_, C_><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
#define Q4_HC_M(M_) case M_: if (C >= 8) { Q4_HC_CASE(M_, 8) } else if (C >= 4) { Q4_HC_CASE(M_, 4) } else if (C >= 2) { Q4_HC_CASE(M_, 2) } \
                             else { Q4_HC_CASE(M_, 1) } break;
        // G9_HC_P=2: nt > 1 columns side by side, 2 a block (k_q4_hcdown_p / k_q4_hcup_p; each column's numbers are C = 1's)
        static const int hp = getenv("G9_HC_P") ? atoi(getenv("G9_HC_P")) : 0;
        static const bool hf = !getenv("G9_HC_F") || atoi(getenv("G9_HC_F")) != 0;   // one column: k_q4_hcf (one launch); G9_HC_F=0 off
        // Opt in on layer splits, keeping shared streams on the existing path.
        static const bool layer_hc = getenv("G9_LAYER_HC") && atoi(getenv("G9_LAYER_HC")) != 0;
        static const bool r27 = getenv("G9_R27_HC") && atoi(getenv("G9_R27_HC")) == 1;
        static const bool r6 = getenv("G9_R6_HC") && atoi(getenv("G9_R6_HC")) == 1;   // one card only (G9_R6_HC)
        if (hf && !card_shared && nt == 1 && m == 3 && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg * 12 >= Q4_E / 64 && Wd.L.n_rg * 12 <= 60) {
            if (r27 && inject && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == 5)
                q4_r27_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
            else if (r6 && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == (inject ? 5 : 4))
                q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
            else if (!rs_ || !rs_hc_f(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, (int) Wd.L.n_rg, R, bo, io, inn, nw, hl, ps, NL, sc, c.eps, xo, qo, st_))
                k_q4_hcf<3><<<dim3((unsigned) Wd.L.n_rg * 12), 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, (int) Wd.L.n_rg,
                    R, bo, io, inn, nw, hl, ps, NL, sc, c.eps, xo, qo);
        } else if (q4_cols() && nt > 1 && nt <= 8 && m == 3 && q4_hc_b()) {
            // q4-slotsmax: the down half for all B columns at once (k_hc_norm_b + k_hc_down_b, qwen4_slots.inc), then k_q4_hcup
            block_q8_1 * yqd = (block_q8_1 *) hgate_.p;   // [nt][hc][E / 32] q8_1 (hgate_ is the unfused path's; not used here)
            static const int fn = getenv("G9_HC_FN") ? atoi(getenv("G9_HC_FN")) : 3;   // most columns it takes: from 4 (two cards) or 5 the launches below are faster
            static const int r6_max = getenv("G9_R6_MAXNT") ? std::max(1, std::min(5, atoi(getenv("G9_R6_MAXNT")))) : 3;
            if (!r27 && r6 && nt <= r6_max && inject && !card_shared && split_ == 0 && !comm_ && !rs_ && !o_.reader && Wd.L.n_rg == 5) {
                q4_r6_hc(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            }
            if (nt <= fn && inject && !card_shared && (split_ == 0 || layer_hc) && (!comm_ || rs_) && Wd.L.n_rg == 5) {
#define Q4_FN(N_) case N_: k_hcfn<N_><<<60, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, yqd, hl, ps, NL, sc, \
                    c.eps, (block_q8_1 *) q8b_.p, xo, qo); break;
                if ((r27 || r6) && split_ == 0 && !comm_ && !rs_ && !o_.reader && nt <= 3)
                    (r27 ? q4_r27_hc : q4_r6_hc)(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, hl, sc, c.eps, xo, qo, st_);
                else if (!rs_ || !rs_hc_fn(nt, Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, R, bo, io, inn, nw, yqd, hl, ps, NL, sc, c.eps,
                                   (block_q8_1 *) q8b_.p, xo, qo, st_))
                    switch (nt) { Q4_FN(2) Q4_FN(3) Q4_FN(4) Q4_FN(5) Q4_FN(6) Q4_FN(7) default: Q4_FN(8) }
#undef Q4_FN
                hinj_p_ ^= 1;
                q8_src_ = xn_.as<float>();
                return;
            }
            k_hc_norm_b<<<dim3(Q4_HC, nt), 256, 0, st_>>>(R, bo, io, nw, yqd, sc, c.eps);
            const dim3 gdb((unsigned) Wd.L.n_rg, 12);
            if (nt <= 2) k_hc_down_b<3, 2><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else if (nt <= 4) k_hc_down_b<3, 4><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            else k_hc_down_b<3, 8><<<gdb, 256, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, yqd, hl, ps, NL, nt);
            // the up half stays k_q4_hcup (its C columns a block: grid (E / 64, nz) keeps the CUs busy; one block for all
            // columns was 40 us a mixer at B = 8 against 27)
            // G9_HC_UH = columns a block of k_hc_up_h (2 blocks a CU; default 2), 0: k_q4_hcup
            static const int uh = getenv("G9_HC_UH") ? atoi(getenv("G9_HC_UH")) : 2;
            if (uh > 0) {
                const int nc = uh >= 8 ? 8 : uh >= 4 ? 4 : 2;
                const dim3 gh(E / 64, (nt + nc - 1) / nc);
                if (nc == 8) k_hc_up_h<12, 8><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else if (nc == 4) k_hc_up_h<12, 4><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
                else k_hc_up_h<12, 2><<<gh, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            } else if (C >= 8) k_q4_hcup<12, 8><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 4) k_q4_hcup<12, 4><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else if (C >= 2) k_q4_hcup<12, 2><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
            else k_q4_hcup<12, 1><<<gu, 256, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt);
        } else if (hp == 2 && nt > 1) {
            const unsigned nz2 = (unsigned) ((nt + 1) / 2);
            const dim3 gd2((unsigned) Wd.L.n_rg, 4 * m, nz2), gu2(E / 64, nz2);
#define Q4_HCP(M_) case M_: k_q4_hcdown_p<M_, 2><<<gd2, 512, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, nw, hl, ps, NL, sc, c.eps, nt); \
                k_q4_hcup_p<4 * M_, 2><<<gu2, 512, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hl, ps, NL, R, bo, io, inn, nw, sc, xo, qo, nt); break;
            switch (m) { Q4_HCP(1) Q4_HCP(2) Q4_HCP(3) default: Q4_HCP(4) }
#undef Q4_HCP
        } else
        switch (m) {
        Q4_HC_M(1) Q4_HC_M(2) Q4_HC_M(3) default: Q4_HC_M(4)
        }
#undef Q4_HC_M
#undef Q4_HC_CASE
        if (inject) hinj_p_ ^= 1;
        q8_src_ = xn_.as<float>();
        return;
    }
    // fn-hc (G9_FN_HC, default 1; 0: the 5 launches below): Flash-Next GSQ, one column, k_fnhc_down + k_fnhc_up
    // (fn_hc.inc) in place of k_hc_post_norm, the split-K down, k_hc_lo_fused (k_hc_lo for the final mixer), the up and
    // k_hc_mix, the same sums in the same order. Only where those run with the shapes and waves the kernels copy.
    static const int fnhc_v = getenv("G9_FN_HC") ? atoi(getenv("G9_FN_HC")) : 1;
    static const bool fnhc = fnhc_v != 0;
    // G9_FN_HC=2 (debug): k_fnhc_down + k_fnhc_up run, their outputs are kept, R and hinj_ put back, then the old path runs
    // (its results are used) and the two are compared on the host: a line on stderr for each mixer call that differs
    struct FnhcDbg { bool on = false; std::string p; bool inj = false; std::vector<float> xn, hxn, lo2, R, hg, ij; long calls = 0, bad = 0; };
    static thread_local FnhcDbg fd;
    auto fd_get = [&](std::vector<float> & v, const void * src, size_t n) {
        v.resize(n); G9_CK(hipMemcpy(v.data(), src, n * 4, hipMemcpyDeviceToHost)); };
    static const bool fnhc_fu = !getenv("G9_HC_FUSE") || atoi(getenv("G9_HC_FUSE")) != 0;
    static const bool fnhc_sk = !getenv("G9_HC_SPLITK") || atoi(getenv("G9_HC_SPLITK")) != 0;
    if (fnhc && fnhc_fu && fnhc_sk && nt == 1 && !slow && !card_shared && nt <= mv_cols_ && c.qwen4 && E == 2560 && c.hc == 4 &&
        RK == 320 && NL == 320 && HW == 10240 && (inject ? sep && ((uintptr_t) ij | (uintptr_t) hxn_.p) % 16 == 0 : !sep) &&
        Wd.L.type == GGML_TYPE_BF16 && !Wd.L.row && Wd.L.cut == 1 && Wd.L.K == HW && Wd.L.N == 320 && Wd.L.n_rg == 5 && Wd.L.nsb_full == 160 &&
        Wd.L.rem == 0 && Wd.L.W == 32 && mv_f_waves(Wd) == 8 &&
        Wu.L.type == GGML_TYPE_BF16 && !Wu.L.row && Wu.L.cut == 1 && Wu.L.K == 320 && Wu.L.N == HW && Wu.L.n_rg == 160 && Wu.L.nsb_full == 5 &&
        Wu.L.rem == 0 && Wu.L.W == 32 && mv_f_waves(Wu) == 5) {
        static float * fpart[16] = {};
        int dev = 0;
        G9_CK(hipGetDevice(&dev));
        const bool fdbg = fnhc_v == 2;
        std::vector<float> dR, dI;
        if (fdbg) { G9_CK(hipStreamSynchronize(st_)); fd_get(dR, R, (size_t) HW); fd_get(dI, hinj_.p, hinj_.n / 4); }
        if (!fpart[dev]) G9_CK(hipMalloc(&fpart[dev], (size_t) 12 * 320 * sizeof(float)));
        block_q8_1 * qo = (block_q8_1 *) q8_.p;
        float * io = q4_inj(), * inn = inject ? hinj_.as<float>() + (size_t) (hinj_p_ ^ 1) * (hinj_.n / 8) : nullptr;
        // the norm (and the previous block's combine into R) as k_hc_post_norm, a launch of its own: done inside k_fnhc_down
        // (G9_FN_HC_NORM=1, 2 launches) its sums of squares came out an ulp apart in some calls (G9_FN_HC=2: blk.5 and
        // blk.10's hc_attn_ on the first token), and check-n failed 29 of 29 columns on one card and both two-card layouts
        static const bool fnorm = getenv("G9_FN_HC_NORM") && atoi(getenv("G9_FN_HC_NORM")) != 0;
        if (!fnorm) q4_hc_post_norm(st_, c.hc, 1, E, R, bo, io, Vv(p + "norm.weight"), hxn_.as<float>(), qo, c.eps);
        k_fnhc_down<<<dim3(5, 12), 512, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, R, bo, io, Vv(p + "norm.weight"), hxn_.as<float>(), qo,
                                                  fpart[dev], hlo2_.as<float>(), E, c.hc, c.eps, fnorm ? 0 : 1);
        k_fnhc_up<<<160 + (inject ? 1 : 0), 320, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hlo2_.as<float>(), R, fnorm ? bo : nullptr, io, inn, ij, hxn_.as<float>(),
                                                          hgate_.as<float>(), xn_.as<float>(), qo, E, c.hc);
        if (inject) hinj_p_ ^= 1;
        q8_src_ = xn_.as<float>();
        if (!fdbg) return;
        G9_CK(hipStreamSynchronize(st_));
        fd.on = true; fd.p = p; fd.inj = inject;
        fd_get(fd.xn, xn_.p, (size_t) E); fd_get(fd.hxn, hxn_.p, (size_t) HW); fd_get(fd.lo2, hlo2_.p, (size_t) RK);
        fd_get(fd.R, R, (size_t) HW); fd_get(fd.hg, hgate_.p, (size_t) HW);
        if (inject) fd_get(fd.ij, q4_inj(), (size_t) c.hc);
        G9_CK(hipMemcpy(R, dR.data(), (size_t) HW * 4, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(hinj_.p, dI.data(), hinj_.n, hipMemcpyHostToDevice));
        if (inject) hinj_p_ ^= 1;
        q8_src_ = nullptr;
    }
    // fn-vhc (G9_FN_VHC, default 1; 0: the launches below): the same mixer for 2 .. 5 columns (MTP verify) in the nt = 1
    // path's 3 launches, each hc weight read once for all columns: k_hc_post_norm as it is, k_fnhcv_down<nt>,
    // k_fnhcv_up<nt> (fn_vhc.inc). Each column's sums are k_fnhc_down / k_fnhc_up's, so batch = decode bit for bit.
    static const bool vhc = !getenv("G9_FN_VHC") || atoi(getenv("G9_FN_VHC")) != 0;
    if (vhc && fnhc && fnhc_fu && fnhc_sk && nt >= 2 && nt <= 5 && !slow && !card_shared && nt <= mv_cols_ && c.qwen4 && E == 2560 && c.hc == 4 &&
        RK == 320 && NL == 320 && HW == 10240 && (inject ? sep && ((uintptr_t) ij | (uintptr_t) hxn_.p) % 16 == 0 : !sep) &&
        Wd.L.type == GGML_TYPE_BF16 && !Wd.L.row && Wd.L.cut == 1 && Wd.L.K == HW && Wd.L.N == 320 && Wd.L.n_rg == 5 && Wd.L.nsb_full == 160 &&
        Wd.L.rem == 0 && Wd.L.W == 32 && mv_f_waves(Wd) == 8 &&
        Wu.L.type == GGML_TYPE_BF16 && !Wu.L.row && Wu.L.cut == 1 && Wu.L.K == 320 && Wu.L.N == HW && Wu.L.n_rg == 160 && Wu.L.nsb_full == 5 &&
        Wu.L.rem == 0 && Wu.L.W == 32 && mv_f_waves(Wu) == 5) {
        static float * vpart[16] = {};
        int dev = 0;
        G9_CK(hipGetDevice(&dev));
        if (!vpart[dev]) G9_CK(hipMalloc(&vpart[dev], (size_t) 12 * 5 * 320 * sizeof(float)));
        float * io = q4_inj();
        // fn-hc1 (G9_FN_HC1, default 1; 0: the 3 launches below): the whole mixer in one launch (fn_hc1.inc), same numbers.
        // The norm's q8_1 of hxn is not made: this path never read it (hc_*_down is BF16) and the mix writes q8_ after it
        static const bool hc1 = !getenv("G9_FN_HC1") || atoi(getenv("G9_FN_HC1")) != 0;
        const float * nw = Vv(p + "norm.weight");
        if (hc1 && ((uintptr_t) R | (uintptr_t) bo | (uintptr_t) nw) % 16 == 0 && ((uintptr_t) hxn_.p | (uintptr_t) hlo2_.p) % 64 == 0) {
            fn_hc1(Hc1A{Wd.mat(0), Wu.mat(0), Wd.L.rg_bytes, Wu.L.rg_bytes, R, bo, nw, io, inject ? ij : nullptr, hxn_.as<float>(), vpart[dev],
                        hlo2_.as<float>(), xn_.as<float>(), (block_q8_1 *) q8_.p, c.eps, 0}, nt, st_);
            q8_src_ = xn_.as<float>();
            return;
        }
        q4_hc_post_norm(st_, c.hc, nt, E, R, bo, io, nw, hxn_.as<float>(), (block_q8_1 *) q8_.p, c.eps);   // G9_FN_HCN
        float * ijo = inject ? io : nullptr;
#define FN_VHC(N_) case N_: \
            k_fnhcv_down<N_><<<dim3(5, 12), 512, 0, st_>>>(Wd.mat(0), Wd.L.rg_bytes, hxn_.as<float>(), vpart[dev], hlo2_.as<float>(), c.hc); \
            k_fnhcv_up<N_><<<160 + (inject ? N_ : 0), 320, 0, st_>>>(Wu.mat(0), Wu.L.rg_bytes, hlo2_.as<float>(), ijo, ij, hxn_.as<float>(), \
                hgate_.as<float>(), xn_.as<float>(), (block_q8_1 *) q8_.p, E, c.hc); break;
        switch (nt) { FN_VHC(2) FN_VHC(3) FN_VHC(4) default: FN_VHC(5) }
#undef FN_VHC
        q8_src_ = xn_.as<float>();
        return;
    }
    const bool pn = !slow && E % 256 == 0 && E <= 16 * 256;
    // G9_HC_PQ (prompt chunks, the down GEMM on Gemm's int8 path): the norm writes the down GEMM's int8 rows and the scales,
    // k_hc_mix computes the norms again from R and writes the next GEMM's int8 rows of x; hxn is not written (qwen4.inc)
    static const bool pq_on = !getenv("G9_HC_PQ") || atoi(getenv("G9_HC_PQ")) != 0;
    if (pq_on && pn && E == 8 * 256 && nt > mv_cols_ && gemm_ && !gemm_->xjoin && !rs_ && dq_supported(Wd.L.type) && Gemm::int8_path(Wd) &&
        dq_supported(Wu.L.type) && Wd.L.K == HW && Wu.L.K == RK && Wu.L.N == HW && (size_t) nt * c.hc <= hxn_.n / 4) {
        int8_t * xq; float * xd, * xs;
        float * scs = hxn_.as<float>();   // [nt][hc]
        gemm_->qx_for(nt, HW, &xq, &xd, &xs);
        k_hc_post_norm_pq<256, 8><<<dim3(c.hc, nt), 256, 0, st_>>>(R, bo, q4_inj(), Vv(p + "norm.weight"), scs, xq, xd, xs, c.eps);
        gemm_->preq(hxn_.as<float>(), nt, HW);
        q8_src_ = nullptr;
        mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);   // reads the int8 rows above, not hxn
        k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? q4_inj() : nullptr);
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
        const bool xi8 = E % 128 == 0;
        if (xi8) gemm_->qx_for(nt, E, &xq, &xd, &xs);
        static const bool mix4 = !getenv("G9_HC_MIX4") || atoi(getenv("G9_HC_MIX4")) != 0;   // k_hc_mix_pq4, same bits
        if (mix4 && c.hc == 4)
            k_hc_mix_pq4<4><<<dim3(E / 2048, nt), 512, 0, st_>>>(R, scs, Vv(p + "norm.weight"), hgate_.as<float>(), E, xn_.as<float>(),
                (block_q8_1 *) q8_.p, xi8 ? xq : nullptr, xd, xs);
        else k_hc_mix_pq<<<dim3(E / 2048, nt), 256, 0, st_>>>(R, scs, Vv(p + "norm.weight"), hgate_.as<float>(), E, c.hc, xn_.as<float>(),
            (block_q8_1 *) q8_.p, xi8 ? xq : nullptr, xd, xs);
        if (xi8) gemm_->preq(xn_.as<float>(), nt, E);
        q8_src_ = xn_.as<float>();
        return;
    }
    if (pn) q4_hc_post_norm(st_, c.hc, nt, E, R, bo, q4_inj(), Vv(p + "norm.weight"), hxn_.as<float>(),
                            nt <= mv_cols_ ? (block_q8_1 *) q8_.p : nullptr, c.eps);
    else {
        if (bo) k_hc_post<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(R, bo, q4_inj(), E, c.hc);
        k_hc_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, Vv(p + "norm.weight"), hxn_.as<float>(), E, c.eps);
    }
    q8_src_ = nullptr;
    float * ir = nullptr;   // sep: the raw inject rows [nt][hc] (k_router_f32: a wave a row, fp32)
    // Flash-Next GSQ (float hc_*_down, few row groups): the inject rows, the split-K sum and k_hc_lo in one launch
    // (k_hc_lo_fused, the same sums; G9_HC_FUSE=0: three launches)
    static const bool hfu = !getenv("G9_HC_FUSE") || atoi(getenv("G9_HC_FUSE")) != 0;
    static const bool hsk = !getenv("G9_HC_SPLITK") || atoi(getenv("G9_HC_SPLITK")) != 0;
    const bool hsplit = hsk && c.qwen4 && E == 2560 && !Wd.quant() && Wd.L.n_rg <= 8 && nt <= 8;
    const bool hfused = hfu && hsplit && sep && c.hc <= 4 && HW % 2560 == 0 && (nt == 1 || nt == 2 || nt == 4) &&
                        ((uintptr_t) ij | (uintptr_t) hxn_.p) % 16 == 0;
    if (sep && !hfused) { ir = hinjr_.as<float>(); router_f32(c.qwen4 && c.n_embd == 2560, ij, hxn_.as<float>(), HW, c.hc, ir, nt, st_); }
    if (pn && nt <= mv_cols_ && Wd.quant() && Wu.quant() && RK % 64 == 0 && RK <= 1024 && Wd.L.K == HW && Wu.L.K == RK) {
        // decode / forward_n: q8_ is the norm's q8_1; down split-K; partial sum + silu -> q8b_; up
        const int ks = mv_splits(Wd);
        mv_q8(Wd, 0, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, st_, ks, (int64_t) nt * NL);
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), ks, (int64_t) nt * NL, NL, RK, c.hc, (block_q8_1 *) q8b_.p,
                                    inject ? q4_inj() : nullptr, ir);
        mv_q8(Wu, 0, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt, st_);
    } else {
        // Flash-Next GSQ (BF16 hc_*_down, 5 row groups of 64 x K 10240): split K over 12 blocks a group (5 blocks ran ~8 %
        // of the card). G9_HC_SPLITK=0: the one-block-a-group matvec
        constexpr int KS = 12;
        static float * part[16] = {};
        int dev = 0;
        // G9_HC_PART_OWN (default 1): the partials in this instance's own buffer. One buffer a card was shared by every
        // instance on it, so g9-server's prompt reader (its own stream) and the decoding instance wrote it at once (wrong hc
        // values in both). 0: one a card, as before.
        static const bool own = !getenv("G9_HC_PART_OWN") || atoi(getenv("G9_HC_PART_OWN")) != 0;
        if (hsplit) G9_CK(hipGetDevice(&dev));   // the card this runs on: the layer split runs hc_pre on both
        if (hsplit && own) {
            if (!hc_part_[dev].p) hc_part_[dev].alloc((size_t) KS * 4 * NL * sizeof(float));
        } else if (hsplit) {
            if (!part[dev]) G9_CK(hipMalloc(&part[dev], (size_t) KS * 4 * NL * sizeof(float)));
        }
        float * const pbuf = !hsplit ? nullptr : own ? hc_part_[dev].as<float>() : part[dev];
        if (hfused) {
            mv_f32_splitk(Wd, 0, hxn_.as<float>(), HW, hli_.as<float>(), NL, nt, KS, pbuf, st_, false);
            k_hc_lo_fused<<<nt, 256, 0, st_>>>(pbuf, KS, (int64_t) nt * NL, NL, RK, c.hc, hlo2_.as<float>(),
                                              inject ? q4_inj() : nullptr, ij, hxn_.as<float>(), HW);
        } else {
            if (hsplit) mv_f32_splitk(Wd, 0, hxn_.as<float>(), HW, hli_.as<float>(), NL, nt, KS, pbuf, st_);
            else mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);
            k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? q4_inj() : nullptr, ir);
        }
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
    }
    // the block input, fp32 and q8_1 (the next matvecs and layer_moe's shared expert reuse q8_)
    k_hc_mix<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(hxn_.as<float>(), hgate_.as<float>(), E, c.hc, xn_.as<float>(), (block_q8_1 *) q8_.p);
    q8_src_ = xn_.as<float>();
    if (fd.on) {
        fd.on = false;
        G9_CK(hipStreamSynchronize(st_));
        std::vector<float> o;
        char buf[512]; int k = 0; bool any = false;
        auto cmp = [&](const char * nm, const std::vector<float> & a, const void * src) {
            fd_get(o, src, a.size());
            int nd = 0, first = -1; float md = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != o[i]) { if (first < 0) first = (int) i; ++nd; md = std::max(md, std::fabs(a[i] - o[i])); }
            if (nd) any = true;
            k += snprintf(buf + k, sizeof(buf) - k, " %s %d/%zu (max %.3g, first %d)", nm, nd, a.size(), md, first);
        };
        cmp("xn", fd.xn, xn_.p); cmp("hxn", fd.hxn, hxn_.p); cmp("lo2", fd.lo2, hlo2_.p); cmp("R", fd.R, R); cmp("hg", fd.hg, hgate_.p);
        if (fd.inj) cmp("inj", fd.ij, q4_inj());
        ++fd.calls; fd.bad += any;
        if (any || fd.calls <= 2) fprintf(stderr, "fnhc dbg %s call %ld:%s\n", fd.p.c_str(), fd.calls, buf);
    }
}

float * Qwen35::q4_stage(int which, int n) {
    if (!pin_) {
        pin_cap_ = std::max<int>({(int) NMAX, (int) BMAX, pm_});
        G9_CK(hipHostMalloc((void **) &pin_, (size_t) 2 * pin_cap_ * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
        G9_CK(hipEventRecord(pin_ev_, st_));
    }
    if (n > pin_cap_) return nullptr;
    // px_far_pass: the pass's first call (which 0) has waited for the last pass's uploads, of both kinds; waiting here for its
    // own embedding upload would hold the host until the far card is done with the verify before
    if (!(px_pass_ && which == 1)) G9_CK(hipEventSynchronize(pin_ev_));
    return pin_ + (size_t) which * pin_cap_ * c_.n_embd;
}

void Qwen35::hc_post(int nt) {
    k_hc_post<<<dim3((c_.n_embd + 255) / 256, nt), 256, r19_lds(c_.n_embd == 2048 && nt == 2 ? 12 : 0, 256, 0), st_>>>(hres_.as<float>(), t_.as<float>(), q4_inj(), c_.n_embd, c_.hc);
}

void Qwen35::q4_embed(const float * rows, int nt) {
    const int E = c_.n_embd;
    float * pin = q4_stage(0, nt);
    if (pin) {
        memcpy(pin, rows, (size_t) nt * E * 4);
        G9_CK(hipMemcpyAsync(xn_.p, pin, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xn_.p, rows, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
    k_hc_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc);
    q8_src_ = nullptr;
}

// PLE rows (llm_graph_input_qwen4exp_ple::set_input): token i's window is (x_i, x_{i-1}, .., x_{i-ngram+1}); predecessors
// from the committed history ptok_ then the chunk itself; a missing one or an EOS (ple.eos_token_id) cuts the window
// and everything before it reads as EOS (the token's own EOS does not cut). Embedding rows (toks null or < 0) hash as
// the image token. n-gram g (2 .. ngram): mixed = x_i m_0 ^ x_{i-1} m_1 ^ .. (uint64, wrapping); head h of it reads row
// mixed % vocab[h] + offset[h]. The 16 rows of 128 (IQ4_NL, ggml's dequantiser) make the 2048-float input of ple_key /
// ple_value, heads in order.
// host time in ple_gather (printed at exit): the gather reads an mmap, so page faults show here
struct Q4HostTime {
    double ms = 0, mx = 0; long calls = 0, toks = 0;
    ~Q4HostTime() { if (calls) fprintf(stderr, "qwen4 ple gather: %ld calls %ld tokens %.3f ms (%.4f ms a token; max call %.3f ms)\n", calls, toks, ms, ms / toks, mx); }
};
static Q4HostTime q4_ht;
static std::atomic<int64_t> q4_table_us{0};
double Qwen35::table_ms() { return q4_table_us.load() * 1e-3; }

// the table rows of token i of ple_all_ (NP predecessors first): row of head h at rows[h], h < (ngram - 1) heads_per
static void q4_ple_rows(const QwenConfig & c, const int64_t * all, int i, int64_t * rows) {
    const int NP = c.ple_ngram - 1, per = c.ple_heads_per;
    const int64_t eos = c.ple_eos;
    int64_t ctx[8];
    ctx[0] = all[NP + i];
    bool cut = false;
    for (int s = 1; s <= NP; ++s) {
        const int64_t t = cut ? -1 : all[NP + i - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int g = 2; g <= c.ple_ngram; ++g) {
        uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
        for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
        for (int k = 0; k < per; ++k) {
            const int h = (g - 2) * per + k;
            rows[h] = (int64_t) (mixed % (uint64_t) c.ple_vocab[h]) + c.ple_off[h];
        }
    }
}

// G9_PLE_PF (default 1): ple_prep asks the kernel to read the pages of the rows the gather will need (MADV_WILLNEED, no
// wait), so the reads run in parallel while the host launches the layers before the PLE layer. Measured before: a run
// whose table pages had left the page cache spent 5.4 ms a token in the gather (tg128 85 -> 54 tok/s).
static bool q4_ple_pf() {
    static const bool on = !getenv("G9_PLE_PF") || atoi(getenv("G9_PLE_PF")) != 0;
    return on;
}

// asks for the pages of the rows of tokens i0 .. i1 - 1 of all (NP predecessors first)
static void q4_ple_want(const QwenConfig & c, const TensorInfo & t, const uint8_t * base, const int64_t * all, int i0, int i1) {
    const size_t rb = ggml_row_size(t.type, c.ple_dim), pg = 4096;
    const int nh = (c.ple_ngram - 1) * c.ple_heads_per;
    int64_t rows[64];
    for (int i = i0; i < i1; ++i) {
        q4_ple_rows(c, all, i, rows);
        for (int h = 0; h < nh; ++h) {
            const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
            madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
        }
    }
}

void Qwen35::ple_prefetch_tok(int32_t tok) {
    if (!ple_io_ || !ple_ctx_ || !pemb_t_ || c_.ple_layer < 0 || ple_inflight_) return;
    if (ple_hint_inflight_) { (void) ple_ctx_->wait_rows(); ple_hint_inflight_ = false; }
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1, nh = NP * c.ple_heads_per;
    int64_t win[8], rows[64];
    for (int j = 0; j < NP; ++j) win[j] = ptok_[j];
    win[NP] = tok >= 0 ? tok : c.ple_img;
    q4_ple_rows(c, win, 0, rows);
    ple_ctx_->submit_rows(rows, nh);
    ple_hint_inflight_ = true;
}

void Qwen35::ple_prep(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1;
    ple_all_.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) ple_all_[j] = ptok_[j];
    for (int i = 0; i < n; ++i) ple_all_[NP + i] = toks && toks[i] >= 0 ? toks[i] : c.ple_img;
    ple_n_ = n;
    ple_inflight_ = false;
    if (ple_hint_inflight_ && ple_ctx_) {
        (void) ple_ctx_->wait_rows();   // harvest prior async hint into hot RAM cache
        ple_hint_inflight_ = false;
    }
    ple_B_ = 0;
    if (pd_ || pc_) { pd_submit(); return; }   // direct reads (qwen4_pledirect.inc / qwen4_plecache.inc): queued now, ple_gather waits
    if (pla_need_) return;   // a prefill chunk: ple_ahead's thread reads/asks ahead
    if (ple_io_ && ple_ctx_ && pemb_t_ && n <= 64) {
        const auto t0 = std::chrono::steady_clock::now();
        const int nh = NP * c.ple_heads_per;
        int64_t rows[64 * 16];
        for (int i = 0; i < n; ++i) q4_ple_rows(c, ple_all_.data(), i, rows + (size_t) i * nh);
        ple_ctx_->submit_rows(rows, n * nh);
        ple_inflight_ = true;
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    if (q4_ple_pf() && pemb_t_ && n <= 64) {
        const auto t0 = std::chrono::steady_clock::now();
        q4_ple_want(c, *pemb_t_, (pf_ ? *pf_ : f_).data(*pemb_t_), ple_all_.data(), 0, n);
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
}

// G9_PLE_AHEAD (default 1): a prompt's table rows are read / asked for in one go by a host thread as its reading starts.
// With G9_PLE_IO=direct: streams O_DIRECT via io_uring into a small ring buffer (zero page-cache bloat).
bool Qwen35::ple_ahead(const int32_t * toks, int n, PleAhead & ah) {
    static const bool on = q4_ple_pf() && (!getenv("G9_PLE_AHEAD") || atoi(getenv("G9_PLE_AHEAD")) != 0);
    if (!on || !pemb_t_ || c_.ple_layer < 0 || pd_ || pc_) return false;   // direct reads (pd_, pc_) queue their own rows
    const int NP = c_.ple_ngram - 1;
    PleAhead * a = &ah;
    a->all.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) a->all[j] = ptok_[j];
    for (int i = 0; i < n; ++i) a->all[NP + i] = toks[i] >= 0 ? toks[i] : c_.ple_img;
    if (ple_io_) {
        const int nh = NP * c_.ple_heads_per;
        const size_t rb = ggml_row_size(pemb_t_->type, c_.ple_dim);
        a->direct = true;
        a->tok_bytes = (size_t) nh * rb;
        a->ring_cap = std::max(4096, 2 * std::max(1, pm_));
        a->ring.resize((size_t) a->ring_cap * a->tok_bytes);
        a->at.store(0, std::memory_order_relaxed);
        a->consumed.store(0, std::memory_order_relaxed);
        std::shared_ptr<PleDirect> pio = ple_io_;
        a->t = std::thread([this, a, n, nh, rb, pio] {
            PleDirect::IoCtx ctx(*pio, 256);
            constexpr int STEP = 64;
            std::vector<int64_t> rows((size_t) STEP * nh);
            std::vector<uint8_t> tmp((size_t) STEP * nh * rb);
            for (int i = 0; i < n && !a->stop.load(std::memory_order_relaxed);) {
                const int e = std::min(n, i + STEP);
                const int cnt = e - i;
                while (e - a->consumed.load(std::memory_order_acquire) > a->ring_cap) {
                    if (a->stop.load(std::memory_order_relaxed)) return;
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                for (int k = 0; k < cnt; ++k) q4_ple_rows(c_, a->all.data(), i + k, rows.data() + (size_t) k * nh);
                ctx.read_batch_into(rows.data(), cnt * nh, tmp.data());
                for (int k = 0; k < cnt; ++k) {
                    const size_t slot = (size_t) ((i + k) % a->ring_cap);
                    memcpy(a->ring.data() + slot * a->tok_bytes, tmp.data() + (size_t) k * a->tok_bytes, a->tok_bytes);
                }
                a->at.store(e, std::memory_order_release);
                i = e;
            }
        });
        return true;
    }
    const uint8_t * base = (pf_ ? *pf_ : f_).data(*pemb_t_);
    a->t = std::thread([this, a, n, base] {
        for (int i = 0; i < n && !a->stop; i += 32) {
            const int e = std::min(n, i + 32);
            q4_ple_want(c_, *pemb_t_, base, a->all.data(), i, e);
            a->at = e;
        }
    });
    return true;
}

// the n-gram rows of n tokens into dst (n x E floats); all: the NP predecessors, then the n tokens
void Qwen35::ple_rows(const int64_t * all, int n, float * dst) const {
    const QwenConfig & c = c_;
    const int PD = c.ple_dim, E = c.n_embd, nh = (c.ple_ngram - 1) * c.ple_heads_per;
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    int64_t rows[64];
    for (int i = 0; i < n; ++i) {
        q4_ple_rows(c, all, i, rows);
        for (int h = 0; h < nh; ++h) {
            float * d = dst + (size_t) i * E + (size_t) h * PD;
            const uint8_t * src = base + (size_t) rows[h] * rb;
            if (pemb_t_->type == GGML_TYPE_F32) memcpy(d, src, (size_t) PD * 4);
            else tr->to_float(src, d, PD);
        }
    }
}

void Qwen35::ple_gather() {
    const QwenConfig & c = c_;
    const int PD = c.ple_dim, E = c.n_embd, n = ple_n_, nh = (c.ple_ngram - 1) * c.ple_heads_per;
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    float * pin = q4_stage(1, n);
    float * out_buf = pin ? pin : prow_.data();
    const auto t0 = std::chrono::steady_clock::now();

    const float * prepared = ple_B_ ? nullptr : ple_pre_;
    ple_pre_ = nullptr;
    if (pd_ || pc_) {   // direct reads (qwen4_pledirect.inc / qwen4_plecache.inc): the rows pd_submit queued
        if (!pd_sub_) pd_submit();
        if (pc_) pc_->wait(pc_pin_); else pd_->wait();
        pd_sub_ = false;
        for (int i = 0; i < n; ++i) for (int h = 0; h < nh; ++h) {
            float * dst = out_buf + (size_t) i * E + (size_t) h * PD;
            const uint8_t * src = pc_ ? pc_->row(pc_pin_[(size_t) i * nh + h]) : pd_->row((size_t) i * nh + h);
            if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
            else tr->to_float(src, dst, PD);
        }
        if (pc_) pc_->unpin(pc_pin_);
    }
    else if (prepared && !ple_io_) memcpy(out_buf, prepared, (size_t) n * E * sizeof(float));
    else if (ple_io_ && pla_need_ && pla_ && pla_->direct) {
        while (pla_->at.load(std::memory_order_acquire) < pla_need_)
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        const int cap = pla_->ring_cap;
        const size_t tb = pla_->tok_bytes;
        for (int i = 0; i < n; ++i) {
            const uint8_t * tsrc = pla_->ring.data() + (size_t) ((pla_start_ + i) % cap) * tb;
            for (int h = 0; h < nh; ++h) {
                float * dst = out_buf + (size_t) i * E + (size_t) h * PD;
                const uint8_t * src = tsrc + (size_t) h * rb;
                if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
                else tr->to_float(src, dst, PD);
            }
        }
        pla_->consumed.store(pla_need_, std::memory_order_release);
    } else if (ple_io_ && ple_ctx_) {
        const uint8_t * raw = nullptr;
        std::vector<uint8_t> tmp;
        if (ple_inflight_) {
            raw = ple_ctx_->wait_rows();
            ple_inflight_ = false;
        } else {
            const int NP = c.ple_ngram - 1;
            std::vector<int64_t> rows((size_t) n * nh);
            for (int i = 0; i < n; ++i) {
                if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows.data() + (size_t) i * nh);
                else q4_ple_rows(c, ple_all_.data(), i, rows.data() + (size_t) i * nh);
            }
            tmp.resize((size_t) n * nh * rb);
            ple_ctx_->read_batch_into(rows.data(), n * nh, tmp.data());
            raw = tmp.data();
        }
        for (int i = 0; i < n; ++i) {
            for (int h = 0; h < nh; ++h) {
                float * dst = out_buf + (size_t) i * E + (size_t) h * PD;
                const uint8_t * src = raw + ((size_t) i * nh + (size_t) h) * rb;
                if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
                else tr->to_float(src, dst, PD);
            }
        }
    } else {
        int64_t rows[64];
        const int NP = c.ple_ngram - 1;
        if (pla_need_) while (pla_->at < pla_need_) std::this_thread::sleep_for(std::chrono::microseconds(50));
        for (int i = 0; i < n; ++i) {   // decode_batch (ple_B_): column i's own window
            if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows);
            else q4_ple_rows(c, ple_all_.data(), i, rows);
            for (int h = 0; h < nh; ++h) {
                if (h + 4 < nh) __builtin_prefetch(base + (size_t) rows[h + 4] * rb, 0, 1);
                float * dst = out_buf + (size_t) i * E + (size_t) h * PD;
                const uint8_t * src = base + (size_t) rows[h] * rb;
                if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
                else tr->to_float(src, dst, PD);
            }
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    q4_table_us += (int64_t) (ms * 1e3);
    q4_ht.ms += ms; q4_ht.mx = std::max(q4_ht.mx, ms); ++q4_ht.calls; q4_ht.toks += n;
    ple_n_ = 0; ple_B_ = 0;
    if (pin) {
        G9_CK(hipMemcpyAsync(pemb_.p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else {
        G9_CK(hipMemcpyAsync(pemb_.p, prow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
    }
}

void Qwen35::ple_apply(int nt, const int * slots) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    const std::string p = L(c.ple_layer, "ple_");
    if (ple_n_ > 0) ple_gather();   // here, not in ple_prep: the GPU runs the layers before this meanwhile
    mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), nt);     // BF16: mv_f32 (decode), GEMM (prefill)
    mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), nt);
    k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(), Vv(p + "norm_key.weight"),
        Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"), pg_.as<float>(), pn_.as<float>(), E, c.eps);
    if (slots) {   // decode_batch: each column's conv over its own slot's history
        const int keep = slot_;
        for (int b = 0; b < nt; b += vc_) {
            use_slot(slots[b]);
            const size_t o = (size_t) b * HW;
            k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>() + o, pg_.as<float>() + o, pconv_.as<float>() + (size_t) pcp_ * HN * HW,
                Vv(p + "conv1d.weight"), hres_.as<float>() + o, vc_, HW, c.ple_conv, c.ple_ngram);
        }
        use_slot(keep);
        return;
    }
    k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(), pconv_.as<float>() + (size_t) pcp_ * HN * HW,
        Vv(p + "conv1d.weight"), hres_.as<float>(), nt, HW, c.ple_conv, c.ple_ngram);
}

// after a committed tokens (decode 1, a prefill chunk, commit(a) of a forward_n): the conv history takes the last rows of
// pn_ (still the forward_n's: nothing between forward_n and commit runs the PLE layer), the host history the tokens
void Qwen35::ple_commit(const int32_t * toks, int a, int col) {
    const QwenConfig & c = c_;
    const int HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    float * h = pconv_.as<float>();
    const bool home = split_ && !far_;   // the PLE layer's buffers are on the far card
    go_far();
    k_ple_hist<<<(HW + 255) / 256, 256, 0, st_>>>(h + (size_t) pcp_ * HN * HW, pn_.as<float>() + (size_t) col * HW, a, HW, HN, h + (size_t) (pcp_ ^ 1) * HN * HW);
    if (home) go_home();
    ple_advance(toks, a);
}

void Qwen35::ple_advance(const int32_t * toks, int a) {
    pcp_ ^= 1;
    for (int i = 0; i < a; ++i) {
        ptok_.erase(ptok_.begin());
        ptok_.push_back(toks && toks[i] >= 0 ? toks[i] : c_.ple_img);
    }
}

// indexer cache of attention layer il (phase 2 groundwork, G9_QSA_IDX=1): raw keys of the nt tokens at rows pbase ..,
// then the pooled key of every block whose last row is among them (j from pbase / P to (pbase + nt) / P - 1)
void Qwen35::qsa_index(int il, int nt, int pbase, bool defer) {
    const QwenConfig & c = c_;
    const int DI = c.idx_dim, P = c.idx_pool;
    mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), c.n_embd, kidx_.as<float>(), nt);   // BF16: mv_f32, q8_ untouched
    if (defer) return;   // k_q4_r8_prep consumes kidx_ after the independent Q/K/V projections
    k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), pbase, DI, qsa_W_);
    const int j0 = pbase / P, j1 = (pbase + nt) / P;
    if (j1 > j0) {
        RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
        k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                             c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
    }
    // the selection itself: q4_attn (qwen4_qsa.inc)
}

// G9_PF_DUMP=FILE (debug): a prompt chunk's sublayer outputs (t_ after each mixer + GDN / attention and after each MoE, every
// token: il, kind 0 / 1, nt, E, then nt E floats) appended to FILE by rank 0, to find where two layouts part
static void q4_pf_dump(hipStream_t st, int ts_rank, int il, int kind, const float * t, int nt, int E) {
    static const char * path = getenv("G9_PF_DUMP");
    if (!path || ts_rank) return;
    std::vector<float> h((size_t) nt * E);
    G9_CK(hipStreamSynchronize(st));
    G9_CK(hipMemcpy(h.data(), t, h.size() * 4, hipMemcpyDeviceToHost));
    FILE * f = fopen(path, "ab");
    if (!f) return;
    const int hd[4] = {il, kind, nt, E};
    fwrite(hd, 4, 4, f); fwrite(h.data(), 4, h.size(), f); fclose(f);
}

__global__ void k_q4_set_gpos(int * d, int pbase, int pos_off) {
    d[0] = pbase;
    d[1] = pos_off;
}

bool Qwen35::q4_body(int nt, const int pos4[4], int pbase, int mode, int part_, bool run_lm) {
    const QwenConfig & c = c_;
    const int HW = c.hcw();
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;   // dense == upstream's selection up to here
    if (pbase + nt > lim && !qsa_dense_ && !qsa_on_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    q4_record_pool_positions(pbase, nt);
    const bool is_qsa = qsa_on_ && pbase >= lim;
    static const bool g_on = (getenv("G9_Q4_GRAPH") && !strcmp(getenv("G9_Q4_GRAPH"), "1")) &&
                             !getenv("G9_MOE_STAT") && !getenv("G9_R5_CHECK");
    const bool use_graph = g_on && DGraphs::enabled() && !part_ && lora_.empty() && !f_.replaced() && run_lm && mode <= 1 && kv_type_ == KV_TQ4 &&
                           !parts_ && !prof_lm && !split_ && !comm_ && !rs_ && !img_pos_ && !kvh_ && !clef_dst_ && !dfl_ && !o_.reader &&
                           !attn_old_ && !g_q4_slots && nt >= 1 && nt <= 5 && q4_r8_on() && c.ple_layer == 1 &&
                           c.n_head == 16 && c.n_head_kv == 2 && c.head_dim == 256 && (!idx_on_ || (c.idx_dim == 128 && c.idx_pool == 4)) &&
                           (is_qsa || (pbase + nt <= lim && pbase + nt <= attn_nch() * 32));
    if (use_graph) {
        static const int logged = fprintf(stderr, "qwen4: G9_Q4_GRAPH=1 active (HIP Graph layers 1..%d + lm_head)\n", c.n_layer - 1);
        (void) logged;
        // Layer 0 runs outside the graph so ple_gather() overlaps NVMe PLE I/O with Layer 0
        // and hipEventSynchronize(pin_ev_) never executes inside stream capture.
        hc_pre(L(0, "hc_attn_"), hres_.as<float>(), nt, true, nullptr);
        if (c.is_recr(0)) {
            if (mode == 0) layer_gdn(0); else layer_gdn_n(0, nt);
        } else {
            layer_attn(0, pos4, nt, pbase);
        }
        hc_pre(L(0, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
        layer_moe(0, nt);
        if (ple_n_ > 0) ple_gather();
        if (!d_gpos_.p) d_gpos_.alloc(16);
        k_q4_set_gpos<<<1, 1, 0, st_>>>((int *) d_gpos_.p, pbase, pos_off_);
        int bucket = 0;
        if (is_qsa) {
            const int nbm_raw = (pbase + nt) / c.idx_pool;
            bucket = std::max(1, (nbm_raw + 1023) / 1024);
            gpos_nbm_ = bucket * 1024;
            gpos_nch_ = 0;
        } else {
            bucket = std::max(1, (pbase + nt + 255) / 256);
            gpos_nch_ = bucket * 8;
            gpos_nbm_ = 0;
        }
        const int variant = (mode & 1) | ((slot_ & 15) << 1) | ((pcp_ & 1) << 5) | ((hinj_p_ & 1) << 6) |
                            ((n_past_ & 1) << 7) | ((card_shared ? 1 : 0) << 8) | ((is_qsa ? 1 : 0) << 9) |
                            ((q4_pool_pos_.p ? 1 : 0) << 10) | ((hcc_ & 15) << 11) | (bucket << 15);
        const uint64_t gkey = DGraphs::key(nt, variant);
        if (dg_.captures() >= 64 && !dg_.has(gkey)) dg_.invalidate();
        gpos_dev_ = (const int *) d_gpos_.p;
        q8_src_ = nullptr;
        const int hinj_save = hinj_p_;
        dg_.launch(gkey, st_, [&] {
            const float * gp = t_.as<float>();
            for (int il = 1; il < c.n_layer; ++il) {
                if (il == c.ple_layer) { if (gp) hc_post(nt); gp = nullptr; ple_apply(nt); }
                hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, gp);
                if (c.is_recr(il)) {
                    if (mode == 0) layer_gdn(il); else layer_gdn_n(il, nt);
                } else {
                    layer_attn(il, pos4, nt, pbase);
                }
                hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
                layer_moe(il, nt);
                gp = t_.as<float>();
            }
            hc_pre("output_hc_", hres_.as<float>(), nt, false, gp);
            G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_));
            mv(q4_lm(f_), xn_.as<float>(), c.n_embd, logits_.as<float>(), nt);
        });
        gpos_dev_ = nullptr;
        q8_src_ = nullptr;
        hinj_p_ = hinj_save;
        return true;
    }
    // each block's combine (R += out 2 sigmoid(inject)) runs inside the next mixer's norm (hc_pre bo); PLE needs it first
    const float * pend = nullptr;
    part(-nt);
    for (int il = part_ == 2 ? split_ : 0; il < c.n_layer; ++il) {
        if (il && mode == 2) pf_yield(true);
        if (il == c.ple_layer) {
            if (pend) hc_post(nt);
            pend = nullptr;
            if (mode == 2) q4_pf_dump(st_, ts_rank_, il, 7, hres_.as<float>(), nt, HW);   // the residual before PLE
            ple_apply(nt);
            if (mode == 2) {   // PLE's n-gram rows, key (hc E), value (E), and the residual after it
                q4_pf_dump(st_, ts_rank_, il, 3, pemb_.as<float>(), nt, c.n_embd);
                q4_pf_dump(st_, ts_rank_, il, 4, pkey_.as<float>(), nt, HW);
                q4_pf_dump(st_, ts_rank_, il, 5, pval_.as<float>(), nt, c.n_embd);
                q4_pf_dump(st_, ts_rank_, il, 6, hres_.as<float>(), nt, HW);
            }
        }
        if (split_ && il == split_) {   // the combine first (as for PLE), then the hc residual crosses
            if (pend) hc_post(nt);
            pend = nullptr;
            if (part_ == 1) return false;
            hop(hres_, (size_t) nt * HW * 4);
            if (mode == 2) pf_yield(true, true);   // layer split + hop_yield: the other slots get their turn here (pf_yield)
            if (mode == 2 && gemm_) gemm_->begin();
        }
        part(POTHER);
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, pend);
        dfl_tap(il, nt);
        part(PMIX);
        if (c.is_recr(il)) {
            if (mode == 0) layer_gdn(il); else if (mode == 1) layer_gdn_n(il, nt); else layer_gdn_pf(il, nt);
        } else {
            layer_attn(il, pos4, nt, pbase);
        }
        part(c.is_recr(il) ? PGDN : PATT);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        if (mode == 2) q4_pf_dump(st_, ts_rank_, il, 0, t_.as<float>(), nt, c.n_embd);
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
        part(PMIX);
        if (mode == 2) q4_pf_dump(st_, ts_rank_, il, 2, xn_.as<float>(), nt, c.n_embd);
        layer_moe(il, nt);
        part(PFFN);
        ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
        if (mode == 2) q4_pf_dump(st_, ts_rank_, il, 1, t_.as<float>(), nt, c.n_embd);
        pend = t_.as<float>();
    }
    hc_pre("output_hc_", hres_.as<float>(), nt, false, pend);   // the final mixer is the output norm -> xn_ (R combined in place)
    G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_));   // the MTP h (the final residual)
    part(PMIX, true);
    return false;
}

// G9_HC_CV (default 1): hc mixer columns a block in the MTP verify (forward_n) and a multi-pair draft step: the weights
// are read once for C columns (k_q4_hcdown / k_q4_hcup C > 1, decode_batch's; each column's sums are the C = 1 kernel's)
static int q4_hc_cv() { static const int v = getenv("G9_HC_CV") ? std::max(1, atoi(getenv("G9_HC_CV"))) : 1; return v; }
struct HcCols { int & m; int v; HcCols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~HcCols() { m = v; } };

const float * Qwen35::q4_decode(int token, const float * embd, const int * pos4in) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    const int32_t tk = token;
    const bool early = pc_ && c.ple_layer >= 0;   // G9_FN_HST: the table rows asked for first
    if (early) ple_prep(&tk, 1);
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    q4_embed(embd, 1);
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    if (c.ple_layer >= 0 && !early) ple_prep(&tk, 1);
    if (!q4_body(1, pos4, n_past_, 0, 0, pos4in == nullptr))
        mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>());
    if (c.ple_layer >= 0) ple_commit(&tk, 1);
    dfl_feed(0, 1, n_past_);
    ++n_past_;
    kvh_flush();
    return logits_.as<float>();
}

// Hidden extraction based on @tolylee's Clef-2 prototype (discussion #46).
void Qwen35::clef_append(int n) {
    if (n > clef_left_) throw std::runtime_error("Clef hidden row overflow");
    const size_t cells = (size_t)n * c_.n_embd;
    G9_CK(hipMemcpyAsync(clef_dst_, xn_.p, cells * sizeof(float), hipMemcpyDeviceToDevice, st_));
    clef_left_ -= n;
    clef_dst_ += cells;
}

void Qwen35::clef_rows(const clef::Record & record, float * device_rows) {
    const int n = (int)record.ids.size();
    const int32_t * ids = record.ids.data();
    if (f_.arch() != "clef2" || split_ || comm_ || n < 1 || n > o_.n_ctx || !device_rows || clef_dst_)
        throw std::runtime_error("Clef requires one card and one complete record");
    reset();
    clef_dst_ = device_rows;
    clef_left_ = n;
    try {
        int offset = 0;
        for (const auto & im : record.images) {
            const int64_t count = (int64_t)im.nx * im.ny;
            if (im.at < offset || im.nx < 1 || im.ny < 1 || count > n - im.at ||
                im.rows.size() != size_t(count) * c_.n_embd)
                throw std::runtime_error("invalid Clef vision span");
            if (offset < im.at) q4_prefill(ids + offset, im.at-offset, false, nullptr);
            q4_prefill_image(im.rows.data(), im.nx, im.ny, false);
            offset = im.at + int(count);
        }
        if (offset < n) q4_prefill(ids + offset, n-offset, false, nullptr);
        G9_CK(hipStreamSynchronize(st_));
        if (clef_left_) throw std::runtime_error("incomplete Clef hidden rows");
    } catch (...) {
        clef_dst_ = nullptr;
        hipStreamSynchronize(st_);
        throw;
    }
    clef_dst_ = nullptr;
}

void Qwen35::q4_forward_n(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen4: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    const bool rdy = far_ready(toks, n);   // spec_far / forward_far: only the home card's half is left
    px_pend_ = false;
    const bool early = !rdy && pc_ && c.ple_layer >= 0;   // G9_FN_HST: the table rows asked for first
    if (early) ple_prep(toks, n);
    if (!rdy) for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    fwd_toks_.assign(toks, toks + n);
    if (!rdy) {
        q4_embed(hrow_.data(), n);
        if (c.ple_layer >= 0 && !early) ple_prep(toks, n);
    }
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    bool ran_lm = false;
    {
        HcCols hc(hcc_, q4_hc_cv());
        ran_lm = q4_body(n, pos4, n_past_, 1, rdy ? 2 : 0, !rdy && !clef_dst_ && !prof_lm);
    }
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    if (clef_dst_) clef_append(n);
    else if (!ran_lm) mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), n);
    last_n_ = n;
}

bool Qwen35::px_start() {
    const QwenConfig & c = c_;
    if (!c.qwen4 || !split_ || ts_ || comm_ || kvh_ || dfl_ || c.ple_layer < 0 || c.ple_layer >= split_ || !nr_far_ || q4_pool_pos_.p) return false;
    if (px_st_) return px_st_ == 1;
    if (last_n_) return false;
    go_far();
    try {
        px_.ssm.resize(ssm_.size()); px_.conv.resize(conv_.size());
        for (int il = 0; il < split_; ++il) if (c.is_recr(il)) { px_.ssm[il].alloc(ssm_[il].n); px_.conv[il].alloc(conv_[il].n); }
        px_.gsv.alloc(gsv_.n); px_.qkvs.alloc(qkvs_.n); px_.pn.alloc(pn_.n);
        px_st_ = 1;
    } catch (const std::exception & e) {
        fprintf(stderr, "qwen4: overlapped verifies off: %s\n", e.what());
        px_ = PxSide{};
        px_st_ = -1;
    }
    go_home();
    return px_st_ == 1;
}

const DevBuf & Qwen35::px_cl(bool to_other) {
    const QwenConfig & c = c_;
    int f = 0;
    while (!c.is_recr(f)) ++f;
    DevBuf & cl = px_cl_[{ssm_[f].p, (to_other ? px_.ssm : ssm_)[f].p, gsv_.p}];
    if (cl.p) return cl;
    const size_t SV = c.ssm_state, Hv = c.ssm_v_heads, Hk = c.ssm_k_heads, NM = std::max((int) NMAX, (int) VMAX);
    std::vector<GdnCommitRow> tab;
    for (int il = 0, r = 0; il < split_; ++il) {
        if (!c.is_recr(il)) continue;
        float * g = gsv_.as<float>() + gsv_per_ * r;
        tab.push_back({ssm_[il].as<float>(), conv_[il].as<float>(), qkvs_.as<float>() + qkvs_per_ * r, g, g + NM * Hk * SV, g + NM * (Hk * SV + Hv * SV),
                       (to_other ? px_.ssm : ssm_)[il].as<float>(), (to_other ? px_.conv : conv_)[il].as<float>()});
        ++r;
    }
    cl.alloc(tab.size() * sizeof(GdnCommitRow));
    G9_CK(hipMemcpy(cl.p, tab.data(), cl.n, hipMemcpyHostToDevice));
    return cl;
}

void Qwen35::px_canon(bool copy) {
    if (!px_odd_) return;
    const bool home = !far_;
    go_far();   // (also drops a far half that is ready)
    for (int il = 0; il < split_; ++il) if (c_.is_recr(il)) {
        if (copy) {
            G9_CK(hipMemcpyAsync(px_.ssm[il].p, ssm_[il].p, ssm_[il].n, hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(px_.conv[il].p, conv_[il].p, conv_[il].n, hipMemcpyDeviceToDevice, st_));
        }
        std::swap(ssm_[il], px_.ssm[il]); std::swap(conv_[il], px_.conv[il]);
    }
    px_odd_ = false;
    if (home) go_home();
}

void Qwen35::px_flip() {
    for (int il = 0; il < split_; ++il) if (c_.is_recr(il)) { std::swap(ssm_[il], px_.ssm[il]); std::swap(conv_[il], px_.conv[il]); }
    std::swap(gsv_, px_.gsv); std::swap(qkvs_, px_.qkvs); std::swap(pn_, px_.pn);
    std::swap(pin_, px_.pin); std::swap(pin_ev_, px_.pin_ev);
    std::swap(n_past_, px_.n_past); std::swap(pcp_, px_.pcp); std::swap(ptok_, px_.ptok);
}

// the far half of forward_n(toks, n) on the current members; far side active
void Qwen35::px_far_pass(const int32_t * toks, int n) {
    const int E = c_.n_embd, pp0 = n_past_ + pos_off_;
    struct On { bool & b; On(bool & b_) : b(b_) { b = true; } ~On() { b = false; } } on(px_pass_);
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    q4_embed(hrow_.data(), n);
    ple_prep(toks, n);
    const int pos4[4] = {pp0, pp0, pp0, pp0};
    HcCols hc(hcc_, q4_hc_cv());
    q4_body(n, pos4, n_past_, 1, 1);
}

void Qwen35::forward_far(const int32_t * toks, int n) {
    if (px_st_ != 1 || last_n_ || n < 1 || n > NMAX || n_past_ + n > o_.n_ctx) return;
    go_far();
    try { px_far_pass(toks, n); } catch (...) { go_home(); throw; }
    go_home();
    px_toks_.assign(toks, toks + n); px_pos_ = n_past_; px_slot_ = slot_;
    px_rdy_ = true;
}

void Qwen35::spec_far(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int a = last_n_;
    if (px_st_ != 1 || !a || n < 1 || n > NMAX || n_past_ + a + n > o_.n_ctx) return;
    go_far();
    k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr_far_), 512, 0, st_>>>((const GdnCommitRow *) px_cl(true).p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
        (int64_t) c.conv_dim() * (c.ssm_conv - 1), n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_ > 0 ? qst_ : (int64_t) c.conv_dim());
    {   // the PLE history after them: its conv half is the one a commit would write, so a commit after a wrong guess writes it again
        const std::vector<int32_t> pt = ptok_;
        const int pc = pcp_;
        ple_commit(fwd_toks_.data(), a);
        px_.ptok = ptok_; px_.pcp = pcp_;
        ptok_ = pt; pcp_ = pc;
    }
    px_.n_past = n_past_ + a;
    px_flip();
    try { px_far_pass(toks, n); } catch (...) { px_flip(); go_home(); throw; }
    px_flip();
    go_home();
    px_toks_.assign(toks, toks + n); px_pos_ = px_.n_past;
    px_pend_ = true;
}

const float * Qwen35::q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab, HW = c.hcw();
    if (n < 1) throw std::runtime_error("qwen4: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    auto pairs = [&](const float * hrows, int k, const int32_t * tk, int p0) {   // MTP pairs (h_{j-1}, x_j), h rows HW wide
        G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + HW, hrows, (size_t) (k - 1) * HW * 4, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(hpend_.p, hrows + (size_t) (k - 1) * HW, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        mtp_fill(hcat_.as<float>(), tk, k, p0);
    };
    if (pm_ <= 0 || (!all_logits && n < pf_min_)) {   // forward_n chunks (decode's arithmetic)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            q4_forward_n(toks + s, k);
            if (all_logits) {
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) s * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
            commit(k);
            if (!clef_dst_ && s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            if (mtp_on_ && mtp_pairs) pairs(h_n(0), k, toks + s, p0);
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    PleAhead ahead;
    const bool ask = ple_ahead(toks, n, ahead);
    struct Need { int & v; ~Need() { v = 0; } } need{pla_need_};
    // G9_PLE_PIPE (default 0: no steady gain at 16K to 100K tokens): chunk k + 1's n-gram rows are gathered on a host thread while chunk k runs, so the GPU does
    // not wait for the host gather at the PLE layer (64K prompt, measured: 62 gaps of ~11 ms). The same rows, the same bits.
    static const bool ple_pipe = getenv("G9_PLE_PIPE") && atoi(getenv("G9_PLE_PIPE")) != 0;
    const bool ppipe = ple_pipe && !ple_io_ && !pd_ && !pc_ && c.ple_layer >= 0 && pemb_t_ && nch > 1;
    const int PNP = c.ple_ngram - 1;
    const std::vector<int64_t> ptok0(ptok_.end() - std::min<size_t>(ptok_.size(), (size_t) std::max(PNP, 0)), ptok_.end());
    std::vector<float> pbuf[2];
    int pnext = -1, plen = 0;   // the prepared chunk: its first token and its length
    auto prep_rows = [&, toks](int s0, int n0, std::vector<float> & dst) {
        std::vector<int64_t> all((size_t) PNP + n0);
        for (int j = 0; j < PNP + n0; ++j) {
            const int i = s0 - PNP + j;
            all[j] = i >= 0 ? (toks[i] >= 0 ? toks[i] : c.ple_img) : ptok0[(size_t) (PNP + i)];
        }
        if (ask) while (ahead.at < s0 + n0 && !ahead.stop) std::this_thread::sleep_for(std::chrono::microseconds(50));
        dst.resize((size_t) n0 * E);
        ple_rows(all.data(), n0, dst.data());
    };
    std::thread pth;
    struct PJoin { std::thread & t; const float *& pre; ~PJoin() { if (t.joinable()) t.join(); pre = nullptr; } } pjoin{pth, ple_pre_};
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        pla_need_ = 0;   // pf_yield may run a decode round or read another prompt on this object
        if (ci) pf_yield(false);
        P = (n - s + nch - ci - 1) / (nch - ci);
        if (ppipe) {
            const bool ready = pnext == s && plen == P;
            if (pth.joinable()) pth.join();
            ple_pre_ = ready ? pbuf[ci & 1].data() : nullptr;
            if (s + P < n) {
                const int s1 = s + P, P1 = (n - s1 + nch - ci - 2) / (nch - ci - 1);
                std::vector<float> & dst = pbuf[(ci + 1) & 1];
                pth = std::thread([&prep_rows, &dst, s1, P1] { prep_rows(s1, P1, dst); });
                pnext = s1; plen = P1;
            }
        }
        go_far();
        gemm_->begin();
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        q4_embed(hrow_.data(), P);
        if (ask) { pla_ = &ahead; pla_start_ = s; pla_need_ = s + P; }
        if (c.ple_layer >= 0) ple_prep(toks + s, P);
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        q4_body(P, pos4, n_past_, 2);
        if (clef_dst_) clef_append(P);
        if (c.ple_layer >= 0) ple_commit(toks + s, P);
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(q4_lm(f_), xn_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (!clef_dst_ && s + P == n) mv(q4_lm(f_), xn_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);   // before the MTP pass reuses xn_
        if (mtp_on_ && mtp_pairs) pairs(hbuf_.as<float>(), P, toks + s, n_past_);
        if (n - s - P < 2048) dfl_feed(0, P, n_past_);   // a chunk whose rows all leave the drafter's window: skipped
        n_past_ += P;
        if (chunk_done) chunk_done();
        kvh_flush();
    }
    last_n_ = 0;
    return logits_.as<float>();
}

// graph_mtp: per stream s, res_s = eh_proj . [rms(e) enorm ; rms(h_s) hnorm_s] (one column a (token, stream)), then the
// QSA + MoE layer with its mixers; its residual (hc E) is the next draft step's h (mtp_h()); logits: the nextn.hc_head
// mixer on the last pair, then the trunk lm head.
const float * Qwen35::q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), il = c.n_layer, NC = n * c.hc;
    if (!mtp_on_) throw std::runtime_error("qwen4: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen4: mtp 1..NMAX (prefill: chunk) pairs");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (pos0 + n > lim && !qsa_dense_ && !qsa_on_) throw std::runtime_error("qwen4: MTP past the dense-exact range (QSA phase 2)");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    const bool is_qsa = qsa_on_ && pos0 >= lim;
    static const bool mg_on = (getenv("G9_MTP_GRAPH") && !strcmp(getenv("G9_MTP_GRAPH"), "1")) &&
                              !getenv("G9_MOE_STAT") && !getenv("G9_R5_CHECK");
    const bool use_mtp_graph = mg_on && DGraphs::enabled() && lora_.empty() && !f_.replaced() && want_logits && kv_type_ == KV_TQ4 &&
                               !parts_ && !prof_lm && !split_ && !comm_ && !rs_ && !img_pos_ && !kvh_ && !o_.reader &&
                               !attn_old_ && !g_q4_slots && n >= 1 && n <= 5 && q4_r8_on() &&
                               c.n_head == 16 && c.n_head_kv == 2 && c.head_dim == 256 && (!idx_on_ || (c.idx_dim == 128 && c.idx_pool == 4)) &&
                               M(L(il, "attn_output.weight")).quant() &&
                               (is_qsa || (pos0 + n <= lim && pos0 + n <= attn_nch() * 32));
    if (use_mtp_graph) {
        float * pin = q4_stage(0, n);
        if (pin) {
            static const int logged = fprintf(stderr, "qwen4: G9_MTP_GRAPH=1 active (HIP Graph for blk.%d + draft_head)\n", il);
            (void) logged;
            memcpy(pin, embd, (size_t) n * E * 4);
            G9_CK(hipMemcpyAsync(mtpe_.p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
            G9_CK(hipEventRecord(pin_ev_, st_));
            int htag = 3;
            const float * hp = h;
            if (h == mtph_.as<float>()) htag = 0;
            else if (h == hbuf_.as<float>()) htag = 1;
            else if (h == hpend_.as<float>()) htag = 2;
            else {
                G9_CK(hipMemcpyAsync(hcat_.p, h, (size_t) n * HW * 4, hipMemcpyDeviceToDevice, st_));
                hp = hcat_.as<float>();
            }
            q4_record_pool_positions(pos0, n);
            if (!d_gpos_.p) d_gpos_.alloc(16);
            k_q4_set_gpos<<<1, 1, 0, st_>>>((int *) d_gpos_.p, pos0, pos_off_);
            int bucket = 0;
            if (is_qsa) {
                const int nbm_raw = (pos0 + n) / c.idx_pool;
                bucket = std::max(1, (nbm_raw + 1023) / 1024);
                gpos_nbm_ = bucket * 1024;
                gpos_nch_ = 0;
            } else {
                bucket = std::max(1, (pos0 + n + 255) / 256);
                gpos_nch_ = bucket * 8;
                gpos_nbm_ = 0;
            }
            const DevMat & Wo = M(q4_lm(f_));
            const bool red_v = mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1;
            DevMat Wr = Wo;
            if (red_v) {
                if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
                else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
                mtp_nlog_ = (int) Wr.L.N;
            } else {
                mtp_nlog_ = (int) Wo.L.N;
            }
            const int hcv_val = q4_hc_cv();
            const uint32_t mhi = 0x80000000u | ((uint32_t) (n & 7) << 24) | ((uint32_t) mtp_nlog_ & 0xFFFFFFu);
            const uint32_t mlo = (uint32_t) ((htag & 3) | ((slot_ & 15) << 2) | ((hinj_p_ & 1) << 6) |
                                             ((card_shared ? 1 : 0) << 7) | ((is_qsa ? 1 : 0) << 8) |
                                             ((q4_pool_pos_.p ? 1 : 0) << 9) | ((hcv_val & 15) << 10) | (bucket << 14));
            const uint64_t mkey = ((uint64_t) mhi << 32) | (uint64_t) mlo;
            if (dg_.captures() >= 64 && !dg_.has(mkey)) dg_.invalidate();
            const std::string nx = "blk." + std::to_string(il) + ".nextn.";
            int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
            gpos_dev_ = (const int *) d_gpos_.p;
            q8_src_ = nullptr;
            const int hinj_save = hinj_p_;
            dg_.launch(mkey, st_, [&] {
                k_mtp_cat<256><<<dim3(c.hc, n), 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), hp, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
                const int ehc = mv_cols_;
                for (int r = 0; r < NC; r += ehc)
                    mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E, hres_.as<float>() + (size_t) r * E, std::min(ehc, NC - r));
                HcCols hcv(hcc_, hcv_val);
                hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
                layer_attn(il, pos4, n, pos0);
                hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
                layer_moe(il, n);
                float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
                static const bool last_only = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
                if (last_only) {
                    k_hc_post_last<<<dim3((E + 255) / 256, c.hc), 256, 0, st_>>>(
                        hl, t_.as<float>() + (size_t) (n - 1) * E, q4_inj() + (size_t) (n - 1) * c.hc, mtph_.as<float>(), E);
                    hl = mtph_.as<float>();
                } else {
                    hc_post(n);
                    G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
                }
                hc_pre(nx + "hc_head_", hl, 1, false);
                if (red_v) mvq(Wr, mtplog_.as<float>());
                else mv(q4_lm(f_), xn_.as<float>(), E, mtplog_.as<float>(), 1);
            });
            gpos_dev_ = nullptr;
            q8_src_ = nullptr;
            hinj_p_ = hinj_save;
            return mtplog_.as<float>();
        }
    }
    mtp_upload(embd, n);
    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    h = rs_mtp_h(h, (size_t) n * HW);   // rs_mtp.inc: ts_h, or this rank's own copy
    // G9_MTP_HPOOL=1: the hidden half's rms over all hc streams of a token (vLLM's MTP) instead of one a stream (llama.cpp's);
    // default 0 (today's drafts) until its acceptance is measured. Drafts only: the output is the verify's either way
    static const bool hpool = getenv("G9_MTP_HPOOL") && atoi(getenv("G9_MTP_HPOOL")) != 0;
    if (hpool) k_mtp_cat_pool<256><<<dim3(c.hc, n), 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), h, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
    else k_mtp_cat<256><<<dim3(c.hc, n), 256, r19_lds(n == 1 && c.hc == 4 ? 12 : 0, 256, 16), st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), h, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
    // the output rows (t, s) are the residual's layout. A decode's pairs (n <= NMAX: up to 4 NMAX columns) go through matvecs
    // of mv_cols_ columns: past mv_cols_ a call, mv() takes the prefill's path (the whole matrix to fp16, then a rocBLAS GEMM),
    // about 0.75 ms more on gfx900 for each head call with 3 or more pairs (rocprof, MTP code: a draft step 1.18 -> 0.98 ms
    // on average, 151.9 -> 154.3 tok/s). A prefill chunk's pairs keep the GEMM.
    const int ehc = n <= NMAX ? mv_cols_ : mnb_;
    for (int r = 0; r < NC; r += ehc)
        mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E, hres_.as<float>() + (size_t) r * E, std::min(ehc, NC - r));
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    HcCols hcv(hcc_, q4_hc_cv());
    hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
    q4_record_pool_positions(pos0, n);
    layer_attn(il, pos4, n, pos0);
    if (mtp_fill_) return nullptr;   // mtp_fill(): nothing reads this layer's output
    ts_sum(t_.as<float>(), (size_t) n * E);
    hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
    layer_moe(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
    static const bool last_only = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
    if (last_only) {
        k_hc_post_last<<<dim3((E + 255) / 256, c.hc), 256, 0, st_>>>(
            hl, t_.as<float>() + (size_t) (n - 1) * E, q4_inj() + (size_t) (n - 1) * c.hc, mtph_.as<float>(), E);
        hl = mtph_.as<float>();
    } else {
        hc_post(n);
        G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
    }
    if (!want_logits || (ts_rank_ && !rs_)) return nullptr;
    hc_pre(nx + "hc_head_", hl, 1, false);   // -> xn_ row 0
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M(q4_lm(f_));
    mtp_nlog_ = rs_ ? c.n_vocab : (int) Wo.L.N;
    dtail_ = DraftTail();
    ds_n_ = 0;
    if (rs_ && mtp_vocab > 0 && mtp_vocab < c.n_vocab) {
        mtp_nlog_ = std::min<int>((mtp_vocab + 2 * RS_RUN - 1) / (2 * RS_RUN) * (2 * RS_RUN), c.n_vocab);
        rs_lm(xn_.as<float>(), mtplog_.as<float>(), 1, mtp_nlog_);
        return mtplog_.as<float>();
    }
    if (ds_.tab.p && mtp_short) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
        if (ds_head(Wo, x)) return mtplog_.as<float>();
    }
    if (!rs_ && mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1) {   // reduced draft vocab: the first rows of the same matrix (mtp()'s)
        DevMat Wr = Wo;
        if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        if (split_ || comm_ || o_.share || !r19_draft(Wr, q8_.p, mtplog_.as<float>(), r19_jmajor_, r19_source_, st_))
            mvq(Wr, mtplog_.as<float>());   // q8_ holds xn_ row 0 (k_hc_mix)
        mtp_nlog_ = (int) Wr.L.N;
        DevMat Ws;
        if (draft_special(Wo, Wr.L.N, Ws)) { mvq(Ws, mtplog_.as<float>() + mtp_nlog_); mtp_nlog_ += dtail_.n; }
    } else mv(q4_lm(f_), xn_.as<float>(), E, mtplog_.as<float>(), 1);
    return mtplog_.as<float>();
}

// Compiled separately in qwen4_r25.hip. The packed layout checks stay in q4_moe.
void q4_r25_down(int nt, const DevMat & Wd, const DevMat & Sd, const int * ids, const float * wts,
        const float * sg, const block_q8_1 * hq, const block_q8_1 * shq, float * out, hipStream_t st);

// qwen4 MoE FFN for nt <= mv_cols_ (decode, forward_n) in 3 launches: router + route (k_q4_router), k_q4_gu (experts +
// shared gate / up / SwiGLU -> q8_1), k_q4_down (experts + shared down + weighted sum -> t_). G9_MOE_FUSE=0: layer_moe's
// 9-launch path. False when a tensor's type / layout is not the one the kernels take.
bool Qwen35::q4_moe(int il, int nt) {
    static const bool on = !getenv("G9_MOE_FUSE") || atoi(getenv("G9_MOE_FUSE")) != 0;
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, NE = c.n_expert;
    if (!on || c.gate_up_merged || K != 8 || F != 512 || E != Q4_E || nt > mv_cols_) return false;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto kq = [](const DevMat & W, ggml_type t, int64_t K_, int64_t N_) {
        const int G = (t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q3_K) ? 2 : 1;
        return !W.L.row && W.L.type == t && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / (256 * G) && W.L.n_rg == N_ / 64;
    };
    auto q8 = [](const DevMat & W, int64_t K_, int64_t N_) {
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64 && W.L.n_mat == 1;
    };
    auto q8e = [](const DevMat & W, int64_t K_, int64_t N_) {   // Q8_0 routed experts (v4, a matrix an expert)
        return !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.K == K_ && W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / 64 && W.L.n_rg == N_ / 64;
    };
    const bool e8 = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0;   // an all-Q8_0 MTP head file
    // The first fused path changed greedy output for Q5_K_XL's all-Q6_K layers, so they stay on layer_moe,
    // unless q4_r11_names packed them for G9_Q6_EXACT (qwen4_q6x.inc). Readers inherit the owner's layout.
    const bool q6x = tg == GGML_TYPE_Q6_K && Wg.L.r11 && Wu.L.r11 && Wd.L.r11 && td == GGML_TYPE_Q6_K;
    if (tg == GGML_TYPE_Q6_K && !q6x) {
        static const bool requested = getenv("G9_Q6_FUSE") && atoi(getenv("G9_Q6_FUSE")) != 0;
        if (requested) {
            static const int logged = fprintf(stderr, "qwen4: G9_Q6_FUSE requested; Q6_K gate/up use the stock expert path (greedy identity)\n");
            (void) logged;
        }
        return false;
    }
    // The mixed IQ4_XS / Q4_K path must keep layer_moe's router, down and shared expert.
    // Its optional routed gate/up fusion runs there, after the stock route.
    if (tg == GGML_TYPE_IQ4_XS && td == GGML_TYPE_Q4_K) return false;
    static const bool iq_fuse = getenv("G9_IQ4_FUSE") && !strcmp(getenv("G9_IQ4_FUSE"), "1");   // 0: IQ4_XS / Q4_K-down / Q3_K / Q2_K on layer_moe
    if (e8) { if (!q8e(Wg, E, F) || !q8e(Wu, E, F) || !q8e(Wd, F, E) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes) return false; }
    else {
        const bool tg_ok = q6x || tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K ||
                           (iq_fuse && (tg == GGML_TYPE_IQ4_XS || tg == GGML_TYPE_Q3_K || tg == GGML_TYPE_Q2_K));
        const bool td_ok = td == GGML_TYPE_Q5_K || td == GGML_TYPE_Q6_K ||
                           (iq_fuse && (td == GGML_TYPE_IQ4_XS || td == GGML_TYPE_Q4_K));
        if (!tg_ok || !td_ok) return false;
        if (!kq(Wg, tg, E, F) || !kq(Wu, tg, E, F) || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || !kq(Wd, td, F, E)) return false;
    }
    const ggml_type ts = Sg.L.type;   // the shared expert: Q8_0, or Q4_K / Q5_K (blk.40, the MTP layer)
    if (ts == GGML_TYPE_Q8_0) { if (!q8(Sg, E, F) || !q8(Su, E, F) || !q8(Sd, F, E)) return false; }
    else if (e8) return false;
    else if (ts == GGML_TYPE_Q4_K) {
        if (!iq_fuse || (tg != GGML_TYPE_Q4_K) || (td != GGML_TYPE_Q4_K) || !kq(Sg, ts, E, F) || !kq(Su, ts, E, F) || !kq(Sd, ts, F, E)) return false;
    }
    else if (ts != GGML_TYPE_Q5_K || (tg != GGML_TYPE_Q4_K && tg != GGML_TYPE_Q5_K) || (td != GGML_TYPE_Q5_K && td != GGML_TYPE_Q6_K) ||
             !kq(Sg, ts, E, F) || !kq(Su, ts, E, F) || !kq(Sd, ts, F, E)) return false;
    if (Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * K), * sg = wts + (size_t) mnb_ * K;
    static const bool r1 = !getenv("G9_ROUTE1") || atoi(getenv("G9_ROUTE1")) != 0;   // 0: router and route as 2 launches
    if (r1 && q6x && NE <= 256 && nt <= 64)
        q6x_router(nt, Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), c.expert_weights_scale,
                   Vv(L(il, "ffn_gate_inp_shexp.weight")), ids, wts, sg, o_.reader ? 64 : 0, st_);
    else if (r1 && NE <= 256 && nt <= 64)
    {
        const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
        // decode_batch B > 1: k_q4_router_b reads the router weights once for all columns (G9_ROUTER_B=0: k_q4_router)
        static const bool rb = !getenv("G9_ROUTER_B") || atoi(getenv("G9_ROUTER_B")) != 0;
        const int nrb = (NE + (ws ? 1 : 0) + 3) / 4;
        static const bool r5 = getenv("G9_R5_ROUTER") && atoi(getenv("G9_R5_ROUTER")) == 1;
        if (r5 && NE == 256 && ws && !o_.reader && !split_ && !comm_ && !g_q4_slots &&
                (nt == 1 || (nt > 1 && nt <= 8 && rb && q4_cols()))) {
            static const bool check = getenv("G9_R5_CHECK") && atoi(getenv("G9_R5_CHECK")) == 1;
            static const int logged = fprintf(stderr, "qwen4: G9_R5_ROUTER=1 active (first layer %d, nt=%d, bit check=%d)\n",
                                              il, nt, (int) check);
            (void) logged;
            const float * W = Vv(L(il, "ffn_gate_inp.weight"));
            auto * router = r19_ic() ? k_q4_router_r5<true> : k_q4_router_r5<false>;
            router<<<64 + nt, 256, 0, st_>>>(W, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, nt);
            if (check) q4_r5_check(W, x, mlog_.as<float>(), c.expert_weights_scale, ws, ids, wts, sg, msh_.as<int>(), il, nt, st_);
        }
        else if (rb && !o_.reader && q4_cols() && nt > 1 && nt <= 8)
            k_q4_router_b<<<nrb + nt, 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K, c.expert_weights_scale, ws,
                                                     ids, wts, sg, nrb, nt);
        else
        k_q4_router<<<dim3(nrb, nt), 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, NE, mlog_.as<float>(), K,
                                                                           c.expert_weights_scale, ws, ids, wts, sg, o_.reader ? 64 : 0);
    }
    else {
        k_router_f32<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Vv(L(il, "ffn_gate_inp.weight")), x, E, NE, mlog_.as<float>());
        if (NE > 256) k_moe_route2<512><<<nt, 512, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
        else k_moe_route2<256><<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    }
    {   // G9_MOE_STAT=1 (measurement only, syncs): distinct routed experts a layer step for nt columns, printed at exit
        static const bool stat = getenv("G9_MOE_STAT") != nullptr;
        if (stat) {
            static long long ns[65] = {}, nu[65] = {};
            static bool reg = false;
            if (!reg) { reg = true; atexit([] { for (int n = 1; n <= 64; ++n) if (ns[n]) fprintf(stderr, "moe stat: nt %d: %lld layer steps, %.2f distinct experts a layer step (of %d slots)\n", n, ns[n], (double) nu[n] / ns[n], 8 * n); }); }
            std::vector<int> h((size_t) nt * K);
            G9_CK(hipMemcpyAsync(h.data(), ids, h.size() * sizeof(int), hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            std::sort(h.begin(), h.end());
            if (nt <= 64) { ns[nt] += 1; nu[nt] += std::unique(h.begin(), h.end()) - h.begin(); }
        }
    }
    const int nz = nt * K;
    block_q8_1 * hq = (block_q8_1 *) mhq_.p, * shq = (block_q8_1 *) q8b_.p;
    const block_q8_1 * y8 = (const block_q8_1 *) q8_.p;
    float * out = t_.as<float>();
    // The layout belongs to the weights (also for readers sharing them).
    // Cover every fused width before any v4-only grouped, paired or test path.
    if (Wg.L.r11 || Wu.L.r11 || Wd.L.r11) {
        if (!Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11 || e8 || ts != GGML_TYPE_Q8_0)
            throw std::runtime_error("qwen4: incompatible R11 expert layouts");
        if (q6x) {
            q6x_moe(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_);
            return true;
        }
        static const bool r25 = q4_opt("G9_R25_ASM");
        if (r25 && nt == 1 && td == GGML_TYPE_Q6_K && (tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) && r19_ic()) {
            // One column: q4_r11_moe<false, true>'s gate/up, then the same down kernel.
            auto * gu = tg == GGML_TYPE_Q4_K ? k_q4_r11_gu<GGML_TYPE_Q4_K, false, true> : k_q4_r11_gu<GGML_TYPE_Q5_K, false, true>;
            gu<<<dim3(512 / 64, 9), 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
            q4_r25_down(nt, Wd, Sd, ids, wts, sg, hq, shq, out, st_);
            return true;
        }
        if (r25 && nt >= 2 && nt <= 6 && td == GGML_TYPE_Q6_K) {
            // Same cached GU dispatch and occupancy caps as q4_r11_moe<true, false>.
            auto * gu = tg == GGML_TYPE_Q4_K ? k_q4_r11_gu<GGML_TYPE_Q4_K, true, false> :
                        tg == GGML_TYPE_Q5_K ? k_q4_r11_gu<GGML_TYPE_Q5_K, true, false> :
                                               k_q4_r11_gu<GGML_TYPE_Q6_K, true, false>;
            size_t lds = 0;
            if (tg == GGML_TYPE_Q5_K) {
                if (nt <= 3) lds = r19_lds(4, 512, 6656);
            }
            if (tg == GGML_TYPE_Q6_K && nt != 5) lds = r19_lds(24, 512, 6912);
            gu<<<dim3(nt, 9, 512 / 64), 512, lds, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y8,
                                                        Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq);
            q4_r25_down(nt, Wd, Sd, ids, wts, sg, hq, shq, out, st_);
            return true;
        }
        // G9_R19_IC: only the one-column gate/up gains from rolled loops (the cached kernels lose 7-10 %)
        auto * run = nt > 1 ? q4_r11_moe<true, false> : r19_ic() ? q4_r11_moe<false, true> : q4_r11_moe<false, false>;
        run(nt, Wg, Wu, Wd, Sg, Su, Sd, ids, wts, sg, y8, hq, shq, out, st_);
        return true;
    }
    const size_t gu_sm = r19_lds(e8 && nt == 1 ? 16 : 0, 512, 7168);
#define Q4_GU(TG_, TS_) k_q4_gu<TG_, TS_><<<dim3(F / 64, nz + nt), 512, gu_sm, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K,         y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq)
#define Q4_DN(TD_, TS_) k_q4_down<TD_, TS_><<<dim3(E / 64, nt), 64 * (K + 1), 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg,         K, F, hq, Sd.mat(0), Sd.L.rg_bytes, shq, out)
    const bool s8 = ts == GGML_TYPE_Q8_0;
    // q4-slotsmax: decode_batch B > 1 reads each expert's gate / up rows once for all its tokens (k_q4_gu_g, qwen4_slots.inc);
    // G9_GU_G = shared-expert tokens a block (default 2), 0: k_q4_gu
    static const int gug_env = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : -1;
    const int gug = gug_env >= 0 ? gug_env : ((tg == GGML_TYPE_IQ4_XS && s8 && nt <= 5) ? nt : 2);
    static const int gmin_env = getenv("G9_GU_GMIN") ? atoi(getenv("G9_GU_GMIN")) : -1;
    // IQ4_XS + Q8_0 shared expert: LUT-hoisted spill-free k_q4_gu_g<IQ4_XS, Q8_0, 5> wins from nt=4 (nt=2..3 keep R9).
    const int gmin = gmin_env >= 0 ? gmin_env : ((tg == GGML_TYPE_IQ4_XS && s8) ? 4 : 8);
    // G9_DOWN_G (default 0) + G9_DOWN_GMIN (default 4): deduplicated + LUT-hoisted IQ4_XS down + single-read Q8_0 shared expert.
    static const bool down_g_on = getenv("G9_DOWN_G") && !strcmp(getenv("G9_DOWN_G"), "1");
    static const int down_gmin = getenv("G9_DOWN_GMIN") ? atoi(getenv("G9_DOWN_GMIN")) : 4;
    const bool down_g = down_g_on && td == GGML_TYPE_IQ4_XS && s8 && !e8 && nt >= std::max(2, down_gmin) && nt <= 5 && il < c.n_layer &&
                        !split_ && !comm_ && !o_.reader && !g_q4_slots && q4_cols();
    // G9_R3_MOE: 1 both, 2 paired GU only, 3 tiled down only. Keep explicit
    // grouped GU choices. The Q8_0 draft layer is excluded.
    static const int r3 = getenv("G9_R3_MOE") ? atoi(getenv("G9_R3_MOE")) : 0;
    const bool small = r3 >= 1 && r3 <= 3 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 &&
                       (!split_ || fast_split()) && !comm_ && !o_.reader && !g_q4_slots && q4_cols();
    const bool pair_gu = small && r3 != 3 && (tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K || tg == GGML_TYPE_IQ4_XS) &&
                         !(gug > 0 && nt >= std::max(2, gmin));
    const bool tile_dn = small && r3 != 2;
    if (pair_gu || tile_dn) {
        static const int logged = fprintf(stderr, "qwen4: G9_R3_MOE=%d active (first layer %d, nt=%d, paired GU=%d, tiled down=%d)\n",
                                          r3, il, nt, (int) pair_gu, (int) tile_dn);
        (void) logged;
    }
    static const bool r9 = getenv("G9_R9_VER") && atoi(getenv("G9_R9_VER")) == 1;
    if (r9 && nt >= 2 && nt <= 5 && il < c.n_layer && s8 && !e8 && (!split_ || fast_split()) && !comm_ && !rs_ &&
            !o_.reader && !g_q4_slots && q4_cols() && !pair_gu && !(gug > 0 && nt >= std::max(2, gmin)))
        q4_r9_gu(nt, Wg, Wu, ids, y8, Sg, Su, hq, shq, st_);
    else if (gug > 0 && q4_cols() && nt >= std::max(2, gmin) && nt <= 8 && !e8)
        q4_gu_g(tg, ts, Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, K, y8, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, F, hq, shq, nt, std::min(gug, 8), st_);
    else if (pair_gu) {
        const dim3 grid(F / 64, nz + (nt + 1) / 2);
#define Q4_PAIR(T_) k_q4_gu_pair<T_><<<grid, 512, 0, st_>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, nz, y8, \
                                                           Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq)
        if (tg == GGML_TYPE_IQ4_XS) Q4_PAIR(GGML_TYPE_IQ4_XS);
        else if (tg == GGML_TYPE_Q4_K) Q4_PAIR(GGML_TYPE_Q4_K);
        else Q4_PAIR(GGML_TYPE_Q5_K);
#undef Q4_PAIR
    }
    else if (e8) Q4_GU(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_IQ4_XS) Q4_GU(GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q3_K) Q4_GU(GGML_TYPE_Q3_K, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q2_K) Q4_GU(GGML_TYPE_Q2_K, GGML_TYPE_Q8_0);
    else if (tg == GGML_TYPE_Q4_K) {
        if (s8) Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0);
        else if (ts == GGML_TYPE_Q4_K) Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
        else Q4_GU(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K);
    }
    else { if (s8) Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_GU(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    if (down_g) {
        static const int logged = fprintf(stderr, "qwen4: G9_DOWN_G=1 active (deduplicated LUT-hoisted IQ4_XS down, first nt=%d)\n", nt);
        (void) logged;
        q4_down_g(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, nz, hq, Sd.mat(0), Sd.L.rg_bytes, shq,
                  mdn_.as<float>(), msh_.as<float>(), out, nt, st_);
    } else if (tile_dn) {
        const dim3 grid(nt, E / 64);
#define Q4_TILE(T_) k_q4_down_tile<T_><<<grid, 576, 0, st_>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq, \
                                                             Sd.mat(0), Sd.L.rg_bytes, shq, out)
        if (td == GGML_TYPE_IQ4_XS) Q4_TILE(GGML_TYPE_IQ4_XS);
        else if (td == GGML_TYPE_Q4_K) Q4_TILE(GGML_TYPE_Q4_K);
        else if (td == GGML_TYPE_Q5_K) Q4_TILE(GGML_TYPE_Q5_K);
        else Q4_TILE(GGML_TYPE_Q6_K);
#undef Q4_TILE
    }
    else if (e8) Q4_DN(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    else if (td == GGML_TYPE_IQ4_XS) Q4_DN(GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0);
    else if (td == GGML_TYPE_Q4_K) {
        if (s8) Q4_DN(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0);
        else Q4_DN(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K);
    }
    else if (td == GGML_TYPE_Q5_K) { if (s8) Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0); else Q4_DN(GGML_TYPE_Q6_K, GGML_TYPE_Q5_K); }
#undef Q4_GU
#undef Q4_DN
    return true;
}

// GDN decode: qkv and z are row views of one matrix (attn_qkv_gate): one launch over all its rows into qkv_ (z right after
// the conv_dim qkv rows) instead of two. Each row's arithmetic is the same kernel's, so forward_n (two views, NT columns)
// is unchanged against decode. G9_QKVZ=0: two launches. Returns z (null: not applicable, the caller runs the views).
// q4_qkvz_mat: the checks and the one-time tune entry; the merged matrix, or null (not applicable: run the two views).
// Also the verify's (forward_n) entry point (layer_gdn_n: one mv over nt columns, qkv and z at stride C + inner).
const DevMat * Qwen35::q4_qkvz_mat(int il) {
    static const bool on = !getenv("G9_QKVZ") || atoi(getenv("G9_QKVZ")) != 0;
    const QwenConfig & c = c_;
    if (!on || !c.qwen4 || !fuse_) return nullptr;   // the unfused GDN path reads z_
    const DevMat * Wm = (split_ && il < split_ ? wf_ : w_).find_mat(L(il, "attn_qkv_gate.weight"));   // layer split: the far card's layers in wf_
    const int64_t C = c.conv_dim();
    if (!Wm || !Wm->quant() || Wm->L.row || Wm->L.n_mat != 1 || Wm->L.K != c.n_embd || Wm->L.N != C + c.ssm_inner || C % 64 ||
        qkv_.n < (size_t) Wm->L.N * 4 || mv_splits(*Wm) != 1) return nullptr;
    // the same waves a block as each view gets (mv.hip waves_for), so every row sums in the same order as forward_n's
    // two-view matvecs (check-n): the merged shape gets the views' S in the tune table, once
    static int s_ok = -1;
    if (s_ok < 0) {
        const DevMat & Wq = M(L(il, "attn_qkv.weight")), & Wz = M(L(il, "attn_gate.weight"));
        auto rule = [](const V4Layout & V) {
            static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
            int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, (target + V.rgf() - 1) / V.rgf()));
            const int tv = tune_get(TUNE_MV_S, V.type, V.Nf(), V.K);
            if (tv > 0) S = std::min(tv, 8);
            return (int) std::min<int64_t>(S, std::max<int64_t>(1, V.nsb()));
        };
        const int sq = rule(Wq.L), sz = rule(Wz.L);
        s_ok = sq == sz && mv_splits(Wq) == 1 && mv_splits(Wz) == 1 && tune_get(TUNE_MV_S, Wm->L.type, Wm->L.Nf(), Wm->L.K) <= 0 &&
               tune_set("mv_s", std::string(ggml_type_name(Wm->L.type)) + "/" + std::to_string(Wm->L.Nf()) + "x" + std::to_string(Wm->L.K), sq) ? 1 : 0;
        if (rule(Wm->L) != sq) s_ok = 0;
    }
    return s_ok ? Wm : nullptr;
}

float * Qwen35::q4_qkvz(int il) {
    const DevMat * Wm = q4_qkvz_mat(il);
    if (!Wm) return nullptr;
    const QwenConfig & c = c_;
    const int64_t C = c.conv_dim();
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, c.n_embd, 1, st_); q8_src_ = x; }
    mvq(*Wm, qkv_.as<float>());
    return qkv_.as<float>() + C;
}
