// G9_Q4_CHAIN (off by default; 1: the plain step, 2: the check of 1 or 2 drafts, 3: both): Qwen4 on two queues, one card, one chat. Each step of a recurrent layer and of the experts goes to the
// other queue than the step before it, starts while that one still runs, reads its weights and waits for its counter. Same numbers.
// At most two steps are on the card at a time, because a queue holds its next launch back until its last one is done. A step that waits must not keep the
// one it waits for off the card. Free registers in total are not enough: they can be in pieces too small for a wave (a jam on 25 Dec). So a step may start
// early only when it has fewer blocks than the card has CUs (60), or takes one small wave a SIMD (the router, the recurrent step's last part for several
// words). Every other pair is marked "hold": a one-wave launch first waits until the earlier step's last block runs.
#include "qwen4_chain_k.inc"

struct Q4Chain {
    static constexpr int SLOTS = 256;
    hipStream_t s2 = nullptr;
    unsigned long long * cnt = nullptr;      // SLOTS counters of finished blocks, then SLOTS marks of steps that are on the card; a cache line each, never reset
    unsigned long long tot[SLOTS] = {};      // what each counter will reach when everything queued is done
    unsigned long long seq = 0;
    int slot = 0;
    bool w2_dense = false;
    bool open = false, second = false, held = false;   // a chain is running; its last step is on s2; the next one is held back
    Q4Chain() {
        G9_CK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
        G9_CK(hipMalloc(&cnt, 2 * SLOTS * 64)); G9_CK(hipMemset(cnt, 0, 2 * SLOTS * 64));
    }
    ~Q4Chain() { (void) hipStreamSynchronize(s2); (void) hipStreamDestroy(s2); (void) hipFree(cnt); }
    // G9_Q4_CHAIN_CHECK=1: each step alone, and its count compared
    int steps = 0;
    void check(hipStream_t st) {
        static const bool on = getenv("G9_Q4_CHAIN_CHECK") && atoi(getenv("G9_Q4_CHAIN_CHECK")) == 1;
        if (!on || !open) return;
        const hipError_t e = hipGetLastError();
        G9_CK(hipStreamSynchronize(second ? s2 : st));
        unsigned long long v = 0;
        G9_CK(hipMemcpyDtoH(&v, (hipDeviceptr_t) (cnt + slot * 8), 8));
        ++steps;
        if (v == tot[slot] && e == hipSuccess) return;
        fprintf(stderr, "chain check: step %d on queue %d: %llu of %llu blocks counted, launch error %d\n", steps, second ? 2 : 1, v, tot[slot], (int) e);
        exit(3);
    }
    // the next step: its queue and its link. done: counts it makes (0: one a block). hold: see above
    hipStream_t next(hipStream_t st, dim3 g, Link & L, bool hold = false, unsigned done = 0) {
        check(st);
        L = {};
        if (open) { L.prev = cnt + slot * 8; L.want = tot[slot]; }
        second = open && !second;
        hipStream_t s = second ? s2 : st;
        if (held) k_ch_join<<<1, 64, 0, s>>>(Link{cnt + (SLOTS + slot) * 8, seq});
        slot = (slot + 1) % SLOTS;
        if (hold) { L.placed = cnt + (SLOTS + slot) * 8; L.seq = ++seq; L.lx = g.x - 1; L.ly = g.y - 1; L.lz = g.z - 1; }
        held = hold;
        tot[slot] += done ? done : g.x * g.y * g.z;
        L.mine = cnt + slot * 8;
        open = true;
        return s;
    }
    void join(hipStream_t st) {   // from here on the engine's own queue is enough
        check(st);
        if (open && second) k_ch_join<<<1, 64, 0, st>>>(Link{cnt + slot * 8, tot[slot]});
        open = second = held = false;
    }
};

static bool ch_q8(const DevMat & W, int64_t K, int64_t N) {
    const V4Layout & L = W.L;
    return L.type == GGML_TYPE_Q8_0 && !L.row && !L.r11 && !L.rem && L.cut == 1 && L.n_mat == 1 && L.bs == 34 && L.W == 17 && L.K == K && L.N == N && L.nsb_full == K / 64 && !(L.bytes >> 32);
}

bool Qwen35::chain_on(int nt) {
    if (q4_packed_routers_.p) return false;  // chain_moe reads the original FP32 representation
    static const int want = getenv("G9_Q4_CHAIN") ? atoi(getenv("G9_Q4_CHAIN")) : 0;
    const QwenConfig & c = c_;
    if (!(nt == 1 ? want & 1 : nt <= 3 && (want & 2) && r13_gdn() && r20_gdn() && r19_ic()) || split_ || comm_ || rs_ || o_.reader || g_q4_slots || card_shared || !f_.low_rank.empty() || !fuse_) return false;
    if (chain_) return true;
    if (c.n_embd != Q4_E || c.hc != Q4_HC || c.hc_rank != Q4_RK || c.hcw() != Q4_HC * Q4_E || c.n_expert != 256 || c.n_expert_used != 8 || c.expert_ff != 512 ||
        c.ssm_conv != 4 || c.ssm_state != 128 || c.ssm_v_heads != 32 || c.conv_dim() != 8192 || c.ssm_inner != 4096) return false;
    chain_ = std::make_shared<Q4Chain>();
    if (q4_opt("G9_Q4_W2_DENSE") && (want & 2) && mtp_on_ && !dfl_ && !f_.replaced()) {
        const auto type = f_.get_int("general.file_type", -1);
        int device;
        hipDeviceProp_t properties{};
        chain_->w2_dense = (type == LLAMA_FTYPE_MOSTLY_Q4_K_S || type == LLAMA_FTYPE_MOSTLY_Q4_K_M) &&
            hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&properties, device) == hipSuccess &&
            (!strcmp(properties.gcnArchName, "gfx906") || !strncmp(properties.gcnArchName, "gfx906:", 7));
    }
    fprintf(stderr, "qwen4: G9_Q4_CHAIN=%d, steps on two queues\n", want);
    return true;
}
void Qwen35::chain_join() { if (chain_) chain_->join(st_); }

bool Qwen35::chain_mix(const std::string & p, const float * bo, int nt, bool dense) {
    const DevMat & Wd = M(p + "down_inject.weight"), & Wu = M(p + "up.weight");
    if (!bo || Wd.L.type != GGML_TYPE_Q8_0 || Wd.L.row || Wd.L.K != Q4_HC * Q4_E || Wd.L.N != Q4_RK + Q4_HC || Wd.L.rem || Wd.L.nsb_full != 128 || Wd.L.n_rg != 5 || !ch_q8(Wu, Q4_RK, Q4_HC * Q4_E)) return false;
    float * inn = hinj_.as<float>() + (size_t) (hinj_p_ ^ 1) * (hinj_.n / 8);
    auto run = [&](auto * k, unsigned n, bool hold) {
        Link L; hipStream_t s = chain_->next(st_, n, L, hold);
        k<<<n, 256, 0, s>>>(Wd.mat(0), Wd.L.rg_bytes, Wu.mat(0), Wu.L.rg_bytes, hres_.as<float>(), bo, q4_inj(), inn, Vv(p + "norm.weight"),
                            hli_.as<float>(), hxn_.as<float>(), c_.eps, xn_.as<float>(), (block_q8_1 *) q8_.p, L);
    };
    run(nt == 1 ? ch27::e_k_q4_r27_hc<1, true> : nt == 2 ? ch27::e_k_q4_r27_hc<2, true> : ch27::e_k_q4_r27_hc<3, true>, 52, false);
    run(nt == 1 ? ch27::e_k_q4_r27_hc<1, false> : nt == 2 ? ch27::e_k_q4_r27_hc<2, false> : ch27::e_k_q4_r27_hc<3, false>, 32, dense);   // hold: the dense step
    hinj_p_ ^= 1;
    q8_src_ = xn_.as<float>();
    return true;
}

// layer_gdn's three launches, or layer_gdn_n's five for several words; after chain_mix
bool Qwen35::chain_gdn(int il, int nt) {
    const QwenConfig & c = c_;
    const DevMat * Wm = q4_qkvz_mat(il);
    const DevMat & Wo = M(L(il, "ssm_out.weight")), & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    if (!Wm || !ch_q8(*Wm, Q4_E, 12288) || !ch_q8(Wo, 4096, Q4_E) || !Wa.L.row || !Wb.L.row || Wa.L.type != GGML_TYPE_Q8_0 || Wb.L.type != GGML_TYPE_Q8_0) return false;
    const int H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    float * cs = conv_[il].as<float>(), * q = qkv_.as<float>();
    const float * al = (const float *) Vv(g9::L(il, "ssm_dt.bias")), * sa = (const float *) Vv(g9::L(il, "ssm_a")), * cw = Vv(g9::L(il, "ssm_conv1d.weight")), * nw = Vv(g9::L(il, "ssm_norm.weight"));
    const size_t half = (size_t) c.conv_dim() * 3;
    const int p = n_past_ & 1;
    const float sc = 1.0f / sqrtf((float) SV);
    const block_q8_1 * x8 = (const block_q8_1 *) q8_.p;
    block_q8_1 * y8 = (block_q8_1 *) q8b_.p;
    Link L; hipStream_t s;
    if (nt == 1) {
        const size_t cb = (size_t) c.n_layer_all * 320 * 4, need = cb + (size_t) 8 * H * SV * 4;   // as rs_gdn
        if (rsg_.n < need) { chain_join(); rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
        unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 320;
        float * sog = (float *) ((char *) rsg_.p + cb);
        s = chain_->next(st_, 192, L, true);
        e_k_mv_r22<1><<<192, 512, 34816, s>>>(Wm->d, x8, 0, q, 0, 32, L);
        s = chain_->next(st_, 2 * H, L);
        e_k_rsg_head<128, 0, 2, false, true><<<2 * H, 512, 0, s>>>(x8, xn_.as<float>(), Wa.mat(0), Wb.mat(0), Q4_E / 32, (int64_t) Wa.L.row_bytes,
            al, sa, q, cs + p * half, cs + (p ^ 1) * half, cw, c.ssm_conv, c.key_dim(),
            ssm_[il].as<float>(), q + c.conv_dim(), nw, gn_.as<float>(), y8, Hk, c.eps, sc, sog, cnt, ++rsg_gen_, RsgJoin{}, L);
        s = chain_->next(st_, 32, L);
        e_k_mv_r22<1><<<32, 512, 34816, s>>>(Wo.d, y8, 0, t_.as<float>(), 0, 64, L);
        return true;
    }
    if (Hk != 16 || Wa.L.row_bytes != 2176 || Wb.L.row_bytes != 2176 || qkvs_per_ < (size_t) std::max((int) NMAX, (int) VMAX) * 12288 || !gpf_.p) return false;
    int r = 0;
    for (int i = 0; i < il; ++i) r += c.is_recr[i] ? 1 : 0;
    const size_t NM = std::max((int) NMAX, (int) VMAX);
    q = qkvs_.as<float>() + qkvs_per_ * r;
    float * ks = gsv_.as<float>() + gsv_per_ * r, * vs = ks + NM * Hk * SV, * gs = vs + NM * H * SV, * qs = gpf_.as<float>(), * so = qs + (size_t) nt * c.key_dim();
    if (r > 0 && qst_ != 12288) return false;
    qst_ = 12288;
    auto * mv = nt == 2 ? e_k_mv_r22<2> : e_k_mv_r22<3>;
    const size_t ld = (size_t) nt * 2048;
    // qkvs_ still holds the raw rows for R17. The plain qkv_ scratch is
    // free until the chained pre-kernel is done, including on a chain fallback.
    static const char *rsg_commit = getenv("G9_RS_GDN_C");
    const bool w2_dense = nt == 2 && chain_->w2_dense && q4_r17_commit() && !kvh_ &&
        !(rsg_commit && atoi(rsg_commit)) && c.ple_layer >= 0 && c.ple_conv > 1 && c.ple_ngram > 0 &&
        pconv_.p && pn_.p && conv_[il].n >= 2 * half * sizeof(float) && qkv_.n >= 2 * half / 3 * sizeof(float) &&
        Wm->L.n_rg == 192 && Wm->L.rg_bytes == 32 * 4352;
    s = chain_->next(st_, 192, L, true);
    if (w2_dense)
        e_k_mv_r22_w2_dense<<<192, 512, ld, s>>>(Wm->d, x8, q, cs + p * half, cw, qkv_.as<float>(), L);
    else
        mv<<<192, 512, ld, s>>>(Wm->d, x8, 64 * Q8_BYTES, q, 12288, 32, L);
    s = chain_->next(st_, dim3(H, nt), L, true);
    auto *pre = w2_dense ? e_k_gdn_pf_pre<128, 0, true, true, true> : e_k_gdn_pf_pre<128, 0, true, true>;
    pre<<<dim3(H, nt), 512, 0, s>>>(nt, x8, xn_.as<float>(), Wa.mat(0), Wb.mat(0), Q4_E / 32, 2176, al, sa,
        w2_dense ? qkv_.as<float>() : q, c.conv_dim(), cs + p * half,
        cw, c.ssm_conv, c.key_dim(), qs, ks, vs, gs, Hk, H, c.eps, nullptr, 12288, L);
    if (w2_dense) {
        G9_CK(hipGetLastError());
        static const int logged = fprintf(stderr,
            "qwen4: G9_Q4_W2_DENSE=1 dispatched R22+conv and prepared GDN (nt=2, first layer=%d)\n", il);
        (void) logged;
    }
    s = chain_->next(st_, dim3(H, 8), L);
    auto * scan = nt == 2 ? e_k_gdn_pf_scan_c<128, 256, 2, true, true, 2> : e_k_gdn_pf_scan_c<128, 256, 4, true, true, 3>;
    scan<<<dim3(H, 8), 256, 0, s>>>(nt, ssm_[il].as<float>(), qs, ks, vs, gs, so, Hk, H, sc, false, L);
    s = chain_->next(st_, dim3(H, nt), L);
    e_k_gdn_pf_post<128, true><<<dim3(H, nt), 128, 0, s>>>(so, q + c.conv_dim(), nw, gn_.as<float>(), y8, H, c.eps, 12288, L);
    s = chain_->next(st_, 32, L);
    mv<<<32, 512, ld, s>>>(Wo.d, y8, 128 * Q8_BYTES, t_.as<float>(), Q4_E, 64, L);
    return true;
}

// q4_moe's three launches for a layer with packed experts; after chain_mix
bool Qwen35::chain_moe(int il, int nt) {
    const QwenConfig & c = c_;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight")), * wr = Vv(L(il, "ffn_gate_inp.weight"));
    if (!ws || !Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11 || Wu.L.type != tg || !(tg == GGML_TYPE_Q4_K || tg == GGML_TYPE_Q5_K) || !(td == GGML_TYPE_Q5_K || td == GGML_TYPE_Q6_K) ||
        Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || !ch_q8(Sg, Q4_E, 512) || !ch_q8(Su, Q4_E, 512) || !ch_q8(Sd, 512, Q4_E)) return false;
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * 8), * sg = wts + (size_t) mnb_ * 8;
    block_q8_1 * hq = (block_q8_1 *) mhq_.p, * shq = (block_q8_1 *) q8b_.p, * y = (block_q8_1 *) q8_.p;
    static const bool r25 = q4_opt("G9_R25_ASM");
    const bool one = nt == 1, q4k = tg == GGML_TYPE_Q4_K;
    Link L; hipStream_t s = chain_->next(st_, one ? 65 : 65 + nt, L, true, nt);   // only the picking blocks count; hold: the gate/up step
    if (one) e_k_q4_router<<<65, 256, 0, s>>>(wr, xn_.as<float>(), 256, mlog_.as<float>(), 8, c.expert_weights_scale, ws, ids, wts, sg, 0, L);
    else e_k_q4_router_b<<<65 + nt, 256, 0, s>>>(wr, xn_.as<float>(), 256, mlog_.as<float>(), 8, c.expert_weights_scale, ws, ids, wts, sg, 65, nt, L);
    const bool asm_dn = r25 && td == GGML_TYPE_Q6_K;
    const dim3 gg = one ? dim3(8, 9) : dim3(nt, 9, 8), gd = one && !asm_dn ? dim3(32) : dim3(nt, 32);
    s = chain_->next(st_, gg, L, !one);   // hold: the down step
    auto * gu = one ? (q4k ? e_k_q4_r11_gu<GGML_TYPE_Q4_K, false, true> : e_k_q4_r11_gu<GGML_TYPE_Q5_K, false, true>) :
                      (q4k ? e_k_q4_r11_gu<GGML_TYPE_Q4_K, true, false> : e_k_q4_r11_gu<GGML_TYPE_Q5_K, true, false>);
    gu<<<gg, 512, one || q4k ? 0 : r19_lds(4, 512, 6656), s>>>(Wg.d, Wu.d, Wg.L.mat_bytes, Wg.L.rg_bytes, ids, y, Sg.mat(0), Su.mat(0), Sg.L.rg_bytes, hq, shq, L);
    s = chain_->next(st_, gd, L);
    if (asm_dn)
        e_k_q4_r25_down<<<gd, 576, 0, s>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq, Sd.mat(0), Sd.L.rg_bytes, shq, t_.as<float>(), L);
    else {
        auto * dn = one ? (td == GGML_TYPE_Q5_K ? e_k_q4_r11_down<GGML_TYPE_Q5_K, false, false, false> : e_k_q4_r11_down<GGML_TYPE_Q6_K, false, false, false>) :
                          (td == GGML_TYPE_Q5_K ? e_k_q4_r11_down<GGML_TYPE_Q5_K, true, false, true> : e_k_q4_r11_down<GGML_TYPE_Q6_K, true, false, true>);
        dn<<<gd, 576, 0, s>>>(Wd.d, Wd.L.mat_bytes, Wd.L.rg_bytes, ids, wts, sg, hq, Sd.mat(0), Sd.L.rg_bytes, shq, t_.as<float>(), L);
    }
    return true;
}
