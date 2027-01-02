// qwen4exp decode_batch (ruby): one decode step for B (1..BMAX) slots, included at the end of qwen35.hip (inside namespace
// g9) after qwen4_host.inc. The trunk runs on B columns: embedding, hc mixers (hc_pre / hc_post), the PLE key / value
// matvecs and gate, the GDN / attention input and output matvecs, the fused MoE (q4_moe) and the lm head take all B
// columns in one launch each. Per column, on that column's slot (use_slot swaps the state buffers, O(1)): the PLE conv
// and history, the GDN head (conv window, recurrent state), the attention (KV cache, dense or QSA selection) and the
// indexer cache. Every per-column launch is decode()'s with the column's pointers, and the multi-column kernels give
// each column the same sums as one column, so a greedy request gives the same tokens alone or batched.

#include "qwen4_slots_qsa.inc"   // q4-slotsmax: the QSA selection kernels for B columns (generated copies)

// dense attention for B columns at once: the one-column kernels' bodies, a grid dimension over the columns (each
// column's own KV cache, length and position from the table), so the columns' small launches run side by side.
struct AttnBCol { uint8_t * kc, * vc; const __half * K, * V; int pos, n_kv, CH, nch; };
struct AttnBTab { AttnBCol c[8]; };

__global__ void k_attn_prep_b(AttnBTab tab, const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
        const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
        int n_head, int n_head_kv, int hd, float eps, RopeP rp, int q8 = 0) {
    const int b = blockIdx.y;   // the body offsets its rows by blockIdx.y: undo it for the per-column cache rows and positions
    const int64_t back = (int64_t) b * n_head_kv * (q8 ? 16 + hd : 2 * hd);
    const int p = tab.c[b].pos - b;
    attn_prep_body(qg, kin, vin, qn, kn, qout, gate, tab.c[b].kc - back, tab.c[b].vc - back, n_head, n_head_kv, hd, eps, rp, p, p, p, p, q8, nullptr);
}

template <int G, bool Q8 = false, bool UnrollQ = false>
__global__ void __launch_bounds__(256) k_attn_split_b(AttnBTab tab, const float * __restrict__ q, float * __restrict__ part,
        int64_t qs, int64_t ps, int n_head_kv, float scale, int n_head) {
    const int b = blockIdx.z, ch = blockIdx.y;
    const AttnBCol & c = tab.c[b];
    if (ch >= c.nch) return;
    if constexpr (Q8) attn_split_q8_body<G>(q + b * qs, (const uint8_t *)c.K, (const uint8_t *)c.V, part + b * ps,
                                                c.n_kv, n_head_kv, c.CH, scale, n_head, c.nch);
    else attn_split_body<G, UnrollQ>(q + b * qs, c.K, c.V, part + b * ps, c.n_kv, n_head_kv, c.CH, scale, n_head, blockIdx.x, ch, c.nch);
}

__global__ void __launch_bounds__(1024) k_attn_combine_b(AttnBTab tab, const float * __restrict__ part, const float * __restrict__ gate,
        float * __restrict__ out, int64_t qs, int64_t ps, int n_head) {
    const int b = blockIdx.z;
    attn_combine_body<1, 16>(part + b * ps, gate + b * qs, out + b * qs, tab.c[b].nch, n_head, blockIdx.x, blockIdx.y);
}

// Read all 6..8 chunk counts from the existing table. Keep R8's five-entry
// kernel argument and the slot-batch combine unchanged.
__global__ void __launch_bounds__(1024) k_q4_r17_combine_b(AttnBTab tab, const float * part, const float * gate,
        float * out, block_q8_1 * q, int64_t qs, int64_t ps, int nh) {
    const int b = blockIdx.z, h = blockIdx.x, by = blockIdx.y;
    const float v = attn_combine_body<1, 16>(part + b * ps, gate + b * qs, out + b * qs, tab.c[b].nch, nh, h, by);
    if (threadIdx.x < 64) q8_1_store(v, q, b * qs + h * 256 + by * 64 + threadIdx.x);
}

// half (layer split, qwen4_pipe_verify.inc): 1 only the far card's layers, up to the hand-off (nullptr; the far card stays the
// current one), 2 the rest, 0 all of it
const float * Qwen35::q4_decode_batch(const int * slots, const int32_t * toks, int B, int half) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw();
    if (B < 1 || B > BMAX) throw std::runtime_error("qwen4: decode_batch 1..BMAX slots");
    if (last_n_) throw std::runtime_error("qwen4: decode_batch between forward_n and commit");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    for (int b = 0; b < B; ++b) {
        if (slots[b] < 0 || slots[b] >= (int) park_.size()) throw std::runtime_error("qwen4: decode_batch: no such slot");
        for (int j = 0; j < b / vc_ * vc_; ++j) if (slots[j] == slots[b]) throw std::runtime_error("qwen4: decode_batch: a slot twice");
        if (st_np(slots[b]) + vc_ > o_.n_ctx) throw std::runtime_error("qwen4: context full");
        if (st_np(slots[b]) + vc_ > lim && !qsa_dense_ && !qsa_on_)
            throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (G9_QSA_DENSE=1 runs dense)");
    }
    const int keep = slot_;
    struct Slots { Slots() { g_q4_slots = true; } ~Slots() { g_q4_slots = false; } } slots_on;   // q4-slotsmax kernels (qwen4_slots.inc)
    if (half != 2) {
        for (int b = 0; b < B; ++b) embed_row(f_, *emb_, toks[b], hrow_.data() + (size_t) b * E);
        go_far();   // layer split: the first layers' card (no-op on one card)
        q4_embed(hrow_.data(), B);
    }
    struct Cols { int & m; int v; Cols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~Cols() { m = v; } } cols(mv_cols_, BMAX);
    static const int hcc = getenv("G9_HC_C") ? std::max(1, atoi(getenv("G9_HC_C"))) : 2;   // hc mixer columns a block
    Cols hcols(hcc_, hcc);
    if (c.ple_layer >= 0 && half != 2) {   // each column's n-gram window from its slot's token history (ple_gather reads ple_bat_)
        const int NP = c.ple_ngram - 1;
        ple_bat_.resize((size_t) B * (NP + 1));
        for (int b = 0; b < B; ++b) {
            use_slot(slots[b]);
            int64_t * w = ple_bat_.data() + (size_t) b * (NP + 1);
            const int i = b % vc_;   // the window: the slot's history, then its columns before this one
            for (int j = 0; j < NP; ++j) w[j] = j + i < NP ? ptok_[j + i] : toks[b - NP + j];
            w[NP] = toks[b] >= 0 ? toks[b] : c.ple_img;
        }
        ple_B_ = B; ple_n_ = B;
        if (q4_ple_pf() && pemb_t_) {   // as ple_prep: ask for the table pages now, the gather runs at the PLE layer
            const GGUFFile & pf = pf_ ? *pf_ : f_;
            const uint8_t * base = pf.data(*pemb_t_);
            const size_t rb = ggml_row_size(pemb_t_->type, c.ple_dim), pg = 4096;
            const int nh = NP * c.ple_heads_per;
            int64_t rows[64];
            for (int b = 0; b < B; ++b) {
                q4_ple_rows(c, ple_bat_.data() + (size_t) b * (NP + 1), 0, rows);
                for (int h = 0; h < nh; ++h) {
                    const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
                    madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
                }
            }
        }
    }
    for (int b = 0; b < B && half != 2; b += vc_) { use_slot(slots[b]); q4_record_pool_positions(n_past_, vc_); }
    use_slot(keep);
    int offs[BMAX];   // a check's rows after its slot's n_past: q8_0 KV then takes the one-launch dense attention too
    for (int b = 0; b < B; ++b) offs[b] = b % vc_;
    const float * pend = nullptr;
    for (int il = half == 2 ? split_ : 0; il < c.n_layer; ++il) {
        if (il == c.ple_layer) { if (pend) hc_post(B); pend = nullptr; ple_apply(B, slots); }
        if (split_ && il == split_) {   // the combine first, then the hc residual crosses (as q4_body)
            if (pend) hc_post(B);
            pend = nullptr;
            if (half == 1) { hop_out(hres_, (size_t) B * HW * 4); return nullptr; }
            if (half == 2) { hop_in(hres_, (size_t) B * HW * 4); q8_src_ = nullptr; }
            else hop(hres_, (size_t) B * HW * 4);
        }
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), B, true, pend);
        dfl_tap(il, B);
        if (c.is_recr[il]) q4_gdn_b(il, slots, B);
        else q4_attn_b(il, slots, B, half ? offs : nullptr);
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), B, true, t_.as<float>());
        layer_moe(il, B);
        pend = t_.as<float>();
    }
    hc_pre("output_hc_", hres_.as<float>(), B, false, pend);
    G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) B * HW * 4, hipMemcpyDeviceToDevice, st_));
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), B);
    for (int b = 0; vc_ == 1 && b < B; ++b) {   // verify_batch: commit_col
        use_slot(slots[b]);
        if (c.ple_layer >= 0) ple_commit(&toks[b], 1, b);
        dfl_feed(b, 1, n_past_);
        ++n_past_;
        kvh_flush();   // as decode(): without it the ring wraps over rows that never reached host RAM
    }
    use_slot(keep);
    return logits_.as<float>();
}

bool Qwen35::can_verify_batch(int S, int C) const {
    static const bool on = !getenv("G9_MTP_BATCH") || atoi(getenv("G9_MTP_BATCH")) != 0;
    return on && c_.qwen4 && mtp_on_ && S * C <= VMAX && !split_ && !ts_ && !comm_ && (!kvh_ || qsa_S_ >= C * qsa_kb_);
}

// decode_batch's pass with C columns a slot: every per-column launch takes row n_past + i of its slot (the KV and indexer
// rows of all columns are written before any is read), the GDN head is forward_n's (a launch a slot, the state untouched
// until commit_col), the PLE conv runs over the slot's C rows.
void Qwen35::verify_batch(const int * slots, int S, const int32_t * toks, int C) {
    if (!can_verify_batch(S, C)) throw std::runtime_error("qwen4: verify_batch");
    int cs[BMAX];
    for (int b = 0; b < S * C; ++b) cs[b] = slots[b / C];
    struct Vc { int & v; Vc(int & v_, int c) : v(v_) { v = c; } ~Vc() { v = 1; } } vc(vc_, C);
    q4_decode_batch(cs, toks, S * C);
    vtoks_.assign(toks, toks + S * C); vc_last_ = C;
}

// GDN layer il for the B columns: qkv + z as one multi-column matvec (decode's merged attn_qkv_gate shape, else the two
// views), the fused head per column on its slot's conv window and state, ssm_out over the B columns
void Qwen35::q4_gdn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    if (vc_ > 1) {
        int s[BMAX];
        for (int b = 0; b < B; b += vc_) s[b / vc_] = slots[b];
        layer_gdn_n(il, B, s, vc_);
        return;
    }
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state, SI = c.ssm_inner;
    const int64_t C = c.conv_dim();
    const DevMat * Wm = q4_qkvz_mat(il);
    float * qkv = qkv_.as<float>();
    const float * zb;
    int64_t qs, zs;
    if (Wm && qkv_.n >= (size_t) B * Wm->L.N * 4) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, B, st_); q8_src_ = x; }
        mv_q8(*Wm, 0, q8_.p, E / QK8, qkv, Wm->L.N, B, st_);
        qs = zs = Wm->L.N; zb = qkv + C;
    } else {
        mv(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkv, B);
        mv(L(il, "attn_gate.weight"), xn_.as<float>(), E, z_.as<float>(), B);
        qs = C; zs = SI; zb = z_.as<float>();
    }
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen4: decode_batch needs the fused GDN head (ROW alpha, beta)");
    if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, B, st_); q8_src_ = xn_.as<float>(); }
    const size_t half = (size_t) C * (c.ssm_conv - 1);
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                      : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
    static const bool one = !getenv("G9_GDN_B") || atoi(getenv("G9_GDN_B")) != 0;   // 0: a k_gdn_head launch a column (A/B)
    if (one) {   // one launch, grid (H, B): k_gdn_head's blocks on each column's own conv window and state
        GdnBTab tab{};
        for (int b = 0; b < B; ++b) {
            const int s = slots[b], p = st_np(s) & 1;
            float * cs = st_conv(s)[il].as<float>();
            tab.c[b] = {cs + p * half, cs + (p ^ 1) * half, st_ssm(s)[il].as<float>()};
        }
        // q4-slotsmax: B > 1 without the state prefetch (62 VGPRs: two 512-thread blocks a CU; the prefetching body is one;
        // B = 4 +2.7 %, bit-identical). G9_GDN_BPF=1: prefetch at B > 1 too.
        static const bool bpf = getenv("G9_GDN_BPF") && atoi(getenv("G9_GDN_BPF")) != 0;
        auto * kb = gpf && (B == 1 || bpf) ? ((ff32 ? k_gdn_head_b<128, 2, true> : fbf ? k_gdn_head_b<128, 1, true> : k_gdn_head_b<128, 0, true>))
                        : ((ff32 ? k_gdn_head_b<128, 2, false> : fbf ? k_gdn_head_b<128, 1, false> : k_gdn_head_b<128, 0, false>));
        kb<<<dim3(H, B), 512, 0, st_>>>(tab, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv, qs, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), zb, zs,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), SI, (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV));
        out_gdn(il, B);
        return;
    }
    const int keep = slot_;
    for (int b = 0; b < B; ++b) {
        use_slot(slots[b]);
        const int p = n_past_ & 1;
        float * cs = saved(conv_)[il].as<float>();
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p + (size_t) b * (E / 32), xn_.as<float>() + (size_t) b * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv + (size_t) b * qs,
            cs + p * half, cs + (p ^ 1) * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), saved(ssm_)[il].as<float>(),
            zb + (size_t) b * zs, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + (size_t) b * SI,
            (block_q8_1 *) q8b_.p + (size_t) b * (SI / 32), Hk, c.eps, 1.0f / sqrtf((float) SV));
    }
    use_slot(keep);
    out_gdn(il, B);
}

// attention layer il for the B columns: q / k / v (and the indexer's k_proj) over B columns, then per column on its slot
// the indexer cache rows, the KV rows and decode()'s attention (q4_attn_col), attn_output over B columns
void Qwen35::q4_attn_b(int il, const int * slots, int B, const int *offsets) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, DI = c.idx_dim, P = c.idx_pool;
    if (idx_on_) mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), E, kidx_.as<float>(), B);
    mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
        xn_.as<float>(), E, B);
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const int keep = slot_;
    // all columns in the dense range on an f16 cache: their attention runs as one launch a step (G9_ATTN_B=0: off)
    static const bool ab = !getenv("G9_ATTN_B") || atoi(getenv("G9_ATTN_B")) != 0;
    bool dense = ab && (!kvq8_ || offsets) && !attn_old_ && !img_pos_ && c.n_head == 8 * c.n_head_kv && c.n_head <= 48;
    for (int b = 0; dense && b < B; ++b) { use_slot(slots[b]); dense = !(qsa_on_ && (n_past_ + (offsets ? offsets[b] : b % vc_)) + 1 > (P > 0 ? c.idx_topk + P - 1 : o_.n_ctx)); }
    // q4-slotsmax: every column past the dense range: q4_attn_col's selection launches once for all B columns
    // (qwen4_slots_qsa.inc), not once a column; host KV: each column's kvh_get on its slot between top-K and the
    // attention, as before (G9_QSA_B=0: off; 2: VRAM f16 KV only)
    static const int qb = getenv("G9_QSA_B") ? atoi(getenv("G9_QSA_B")) : 1;
    bool selb = qb > 0 && !dense && B > 1 && qsa_on_ && P > 0 && !img_pos_ && !attn_old_ && c.n_head == 8 * c.n_head_kv &&
                (qb == 1 || (!kvh_ && !kvq8_)) && (!kvh_ || qsa_S_ >= qsa_kb_);
    for (int b = 0; selb && b < B; ++b) { use_slot(slots[b]); selb = (n_past_ + (offsets ? offsets[b] : b % vc_)) + 1 > c.idx_topk + P - 1; }
    // q4-slotsmax: the indexer cache rows of all B columns in two launches, not two a column (G9_IDX_B=0: off)
    static const bool ixb = !getenv("G9_IDX_B") || atoi(getenv("G9_IDX_B")) != 0;
    const bool idxb = ixb && idx_on_ && B > 1;
    if (idxb) {
        IdxBTab it{};
        bool pool = false;
        for (int b = 0; b < B; ++b) {
            use_slot(slots[b]);
            const int pb = (n_past_ + (offsets ? offsets[b] : b % vc_)), j0 = pb / P, j1 = (pb + 1) / P;
            it.ik[b] = ik_[il].as<__half>(); it.ip[b] = ip_[il].as<__half>(); it.pp[b] = q4_pool_pos_.as<int>();
            it.pb[b] = pb; it.j0[b] = j1 > j0 ? j0 : -1; it.pos_off[b] = pos_off_;
            pool = pool || j1 > j0;
        }
        use_slot(keep);
        k_idx_raw_b<<<B, DI, 0, st_>>>(it, kidx_.as<float>(), DI, qsa_W_);
        if (pool) k_idx_pool_b<<<dim3(1, B), 128, 0, st_>>>(it, Vv(L(il, "indexer.k_norm.weight")), P, DI, c.eps, rp, qsa_W_);
    }
    for (int b = 0; b < B; ++b) {
        use_slot(slots[b]);
        const int pb = (n_past_ + (offsets ? offsets[b] : b % vc_));
        if (idx_on_ && !idxb) {   // qsa_index for one token at row pb
            k_idx_raw<<<1, DI, 0, st_>>>(kidx_.as<float>() + (size_t) b * DI, ik_[il].as<__half>(), pb, DI, qsa_W_);
            const int j0 = pb / P, j1 = (pb + 1) / P;
            if (j1 > j0)
                k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                                     c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
        }
        if (!dense && !selb) {
            struct At { int & n; int o; At(int & n_, int o_) : n(n_), o(o_) { n += o; } ~At() { n -= o; } } at(n_past_, (offsets ? offsets[b] : b % vc_));
            q4_attn_col(il, b);
        }
    }
    use_slot(keep);
    if (selb) {   // q4_attn_col's selection path (prep at the ring row, indexer query, scores, top-K, attention) for B columns
        const int nh = c.n_head, nkv = c.n_head_kv, NHI = c.idx_heads;
        const size_t rowb = (size_t) nkv * kv_rb_;
        AttnBTab pt{};
        QsaBTab qt{};
        int nbmax = 0;
        for (int b = 0; b < B; ++b) {
            use_slot(slots[b]);
            const int pb = (n_past_ + (offsets ? offsets[b] : b % vc_));
            const size_t row = (size_t) (pb % qsa_W_);
            pt.c[b].kc = (uint8_t *) kv_k_[il].p + row * rowb; pt.c[b].vc = (uint8_t *) kv_v_[il].p + row * rowb;
            pt.c[b].pos = pb + pos_off_;
            qt.ip[b] = ip_[il].as<__half>(); qt.K[b] = (const uint8_t *) kv_k_[il].p; qt.V[b] = (const uint8_t *) kv_v_[il].p;
            qt.pb[b] = pb; qt.pos[b] = pb + pos_off_;
            qt.map[b] = kvh_ ? kmap_[il].as<int>() : nullptr; qt.hcb[b] = kvh_ ? hc_ / P : 0;
            nbmax = std::max(nbmax, (pb + 1) / P);
        }
        use_slot(keep);
        k_attn_prep_b<<<dim3(nh + nkv, B), hd, (hd + 8) * 4, st_>>>(pt, qg_.as<float>(), kk_.as<float>(), vv_.as<float>(), Vv(L(il, "attn_q_norm.weight")),
            Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), nh, nkv, hd, c.eps, rp, kvq8_ ? 1 : 0);
        mv(L(il, "indexer.q_proj.weight"), xn_.as<float>(), E, qir_.as<float>(), B);
        k_idx_q_b<<<dim3(NHI, B), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, qt);
        k_qsa_score_b<4><<<dim3((nbmax + 255) / 256, B), 256, 0, st_>>>(qt, qiq_.as<float>(), qsc_.as<float>(), qsa_ldsc_, P, 1.0f / sqrtf((float) DI));
        k_qsa_topk_b<<<B, 1024, 0, st_>>>(qt, qsc_.as<float>(), qsa_ldsc_, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_);
        if (kvh_) {   // each column's selected blocks into its slot's VRAM cache (S >= KB: kvh_get never splits one query)
            for (int b = 0; b < B; b += vc_) {   // a slot's columns together: one must not evict the other's blocks
                use_slot(slots[b]);
                if (!kvh_get(il, b, vc_)) throw std::runtime_error("qwen4: batched QSA host KV");
            }
            use_slot(keep);
        }
        const int Wb = kvh_ ? qsa_W_ / P : 1;
        if (kvq8_) k_attn_sel_b<8, true><<<dim3(nkv, QSA_NCH, B), 256, 0, st_>>>(q_.as<float>(), qt, qsel_.as<int>(), qsa_ldsel_, qsa_kb_, Wb,
            qpart_.as<float>(), nkv, B * nh, c.attn_scale, nh);
        else k_attn_sel_b<8, false><<<dim3(nkv, QSA_NCH, B), 256, 0, st_>>>(q_.as<float>(), qt, qsel_.as<int>(), qsa_ldsel_, qsa_kb_, Wb,
            qpart_.as<float>(), nkv, B * nh, c.attn_scale, nh);
        // attn_combine picks k_attn_combine<1, 16> for one column's nh <= 48 rows: the same kernel for B nh rows
        k_attn_combine<1, 16><<<dim3(B * nh, 4), 1024, 0, st_>>>(qpart_.as<float>(), gate_.as<float>(), ao_.as<float>(), QSA_NCH, B * nh);
    }
    if (dense && !q4_attn_dense_b(il, slots, B, offsets)) throw std::runtime_error("qwen4: batched attention");
    out_attn(il, B);
}

// q4_attn_col's dense path for B columns (prep, split, combine as one launch each)
bool Qwen35::q4_attn_dense_b(int il, const int * slots, int B, const int *offsets) {
    const QwenConfig & c = c_;
    const int hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    if (B > 8 || hd != 256) return false;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    AttnBTab tab{};
    int ncm = 1;
    const int keep = slot_;
    for (int b = 0; b < B; ++b) {
        use_slot(slots[b]);
        AttnBCol & a = tab.c[b];
        const size_t off = (size_t) (n_past_ + (offsets ? offsets[b] : b % vc_)) * nkv * kv_rb_;
        a.kc = (uint8_t *) kv_k_[il].p + off; a.vc = (uint8_t *) kv_v_[il].p + off;
        a.K = (const __half *) kv_k_[il].p; a.V = (const __half *) kv_v_[il].p;
        a.pos = (n_past_ + (offsets ? offsets[b] : b % vc_)) + pos_off_;
        a.n_kv = (n_past_ + (offsets ? offsets[b] : b % vc_)) + 1;
        a.CH = 32 * (((a.n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
        a.nch = (a.n_kv + a.CH - 1) / a.CH;
        ncm = std::max(ncm, a.nch);
    }
    use_slot(keep);
    const int64_t qs = (int64_t) nh * hd, ps = (int64_t) attn_nch() * nh * (hd + 2);
    k_attn_prep_b<<<dim3(nh + nkv, B), hd, (hd + 8) * 4, st_>>>(tab, qg_.as<float>(), kk_.as<float>(), vv_.as<float>(), Vv(L(il, "attn_q_norm.weight")),
        Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), nh, nkv, hd, c.eps, rp, kvq8_ ? 1 : 0);
    auto split = kvq8_ ? k_attn_split_b<8, true> : q4_r13_attn() ? k_attn_split_b<8, false, true> : k_attn_split_b<8>;
    split<<<dim3(nkv, ncm, B), 256, 0, st_>>>(tab, q_.as<float>(), attn_part_.as<float>(), qs, ps, nkv, c.attn_scale, nh);
    k_attn_combine_b<<<dim3(nh, 4, B), 1024, 0, st_>>>(tab, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), qs, ps, nh);
    return true;
}

// k_q4_r20_combine for 17 to 64 chunks with four waves: a wave makes four of the sixteen sums, its loads go out together. Same sums, same order.
template <int MC>
__global__ void __launch_bounds__(256) k_combine4(const float * part, const float * gate, float * out, block_q8_1 * q, int ps, int n0) {
    __shared__ float weight[64], den, acc[16][64];
    __shared__ int live[64];
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int b = blockIdx.z, h = blockIdx.x, d = blockIdx.y * 64 + lane, nch = (n0 + b + 31) >> 5;
    const float * base = part + b * ps;
    constexpr int K = MC / 16;
    float x[4 * K];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) { const int c = min(wave + 4 * j + 16 * k, nch - 1); x[j * K + k] = base[c * 4096 + h * 256 + d]; }
    if (wave == 0) {
        const float * pm = base + nch * 4096;
        float m = -INFINITY, l = 0.0f;
        if (lane < nch) { m = pm[(lane * 16 + h) * 2]; l = pm[(lane * 16 + h) * 2 + 1]; }
        int P = 1;
        while (P < nch) P <<= 1;
        float mx = m;
        for (int o = P >> 1; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float M = __shfl(mx, 0, 64);
        const bool ok = m != -INFINITY;
        const float w = ok ? expf(m - M) : 0.0f;
        live[lane] = ok; weight[lane] = w;
        float v = ok ? w * l : 0.0f;
        for (int o = P >> 1; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
        if (lane == 0) den = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int g = wave + 4 * j;
        float num = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) { const int c = g + 16 * k; const float y = fmaf(weight[c], x[j * K + k], num); num = live[c] ? y : num; }
        acc[g][lane] = num;
    }
    __syncthreads();
    if (wave == 0) {
        float n = 0.0f;
#pragma unroll
        for (int g = 0; g < 16; ++g) n += acc[g][lane];
        const int i = b * 4096 + h * 256 + d;
        const float v = (n / den) * (1.0f / (1.0f + expf(-gate[i])));
        out[i] = v;
        q8_1_store(v, q, i);
    }
}
// forward_n's dense attention after its prep: every column on the keys up to its own, decode()'s chunks, one launch each for the split
// and the combine. G9_ATTN_COLS=0: two launches a column
bool Qwen35::q4_attn_cols(int il, int nt, int pbase, bool r8) {
    const QwenConfig & c = c_;
    const int hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    static const bool on = !getenv("G9_ATTN_COLS") || atoi(getenv("G9_ATTN_COLS")) != 0;
    // R8 has already checked one-card 16:2 x 256, nt in 1..8, with
    // contiguous dense columns. The longest column bounds every chunk count.
    if (r20_attn() && r8 && !kvq8_ && (nt == 1 || on) && pbase >= 0 && pbase + nt <= 2048 &&
        (pbase + nt + 31) / 32 <= attn_nch()) {
        const int chunks = (pbase + nt + 31) / 32, ps = attn_nch() * 16 * 258;
        const int cap = nt != 1 ? 0 : chunks == 8 ? 8 : chunks == 3 ? 4 : 0;
        // Reserve against the old upper bound (cr[8] can disappear).
        static const bool wide59=!getenv("G9_DROUTE") || atoi(getenv("G9_DROUTE"));
        if((live40 && nt==live40 && (nt==6 || nt==8)) || (wide59 && 2*chunks*nt>120 && nt<=8)){
            static const bool guard59=getenv("G9_LAB_COMPARE40")!=nullptr;
            ++counts59[nt];
            if(guard59){
                if(!saved59){
                    space59=size_t(8)*ps;
                    G9_CK(hipMalloc((void**)&saved59,space59*4));
                    G9_CK(hipMalloc((void**)&bad59,4));
                    G9_CK(hipMemsetAsync(bad59,0,4,st_));
                }
                if(size_t(nt)*ps>space59 || ps<chunks*16*258)throw std::runtime_error("59 size");
        k_q4_r20_split<<<dim3(2, chunks, nt), 256, r19_lds(cap, 256, 9312), st_>>>(q_.as<float>(),
            kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), saved59, ps, pbase + 1, c.attn_scale);
                G9_CK(hipGetLastError());
            }
        k_split59<<<dim3(2, chunks, nt), 256, r19_lds(cap, 256, 9312), st_>>>(q_.as<float>(),
            kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), ps, pbase + 1, c.attn_scale);
            G9_CK(hipGetLastError());
            if(guard59){
                cmp59<<<dim3((chunks*16*258+255)/256,nt),256,0,st_>>>(attn_part_.as<float>(),saved59,bad59,ps,pbase+1);
                G9_CK(hipGetLastError());
                for(int t=0;t<nt;++t)bytes59+=((pbase+1+t+31)>>5)*16*258*4;
            }
        }else{
        k_q4_r20_split<<<dim3(2, chunks, nt), 256, r19_lds(cap, 256, 9312), st_>>>(q_.as<float>(),
            kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), ps, pbase + 1, c.attn_scale);
        }
        static const bool four = getenv("G9_COMBINE4") && atoi(getenv("G9_COMBINE4"));
        const bool small = chunks <= 16 || four;
        auto * combine = chunks <= 16 ? k_q4_r20_combine<4> : !four ? k_q4_r20_combine<16> : chunks <= 32 ? k_combine4<32> : k_combine4<64>;
        combine<<<dim3(16, 4, nt), small ? 256 : 1024, 0, st_>>>(attn_part_.as<float>(), gate_.as<float>(),
            ao_.as<float>(), (block_q8_1 *) q8_.p, ps, pbase + 1);
        q8_src_ = ao_.as<float>();
        return true;
    }
    if (!on || nt < 2 || nt > 8 || hd != 256 || nh != 8 * nkv || kvq8_ || kvh_ || attn_old_) return false;
    AttnBTab tab{};
    for (int b = 0; b < nt; ++b) {
        AttnBCol & a = tab.c[b];
        a.K = (const __half *) kv_k_[il].p; a.V = (const __half *) kv_v_[il].p;
        a.n_kv = pbase + b + 1;
        a.CH = 32 * (((a.n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
        a.nch = (a.n_kv + a.CH - 1) / a.CH;
    }
    const int64_t qs = (int64_t) nh * hd, ps = (int64_t) attn_nch() * nh * (hd + 2);
    int ncm = 1;
    for (int b = 0; b < nt; ++b) ncm = std::max(ncm, tab.c[b].nch);
    auto split = q4_r13_attn() ? k_attn_split_b<8, false, true> : k_attn_split_b<8>;
    split<<<dim3(nkv, ncm, nt), 256, 0, st_>>>(tab, q_.as<float>(), attn_part_.as<float>(), qs, ps, nkv, c.attn_scale, nh);
    // Fuse only the dense combine. Keep the stock prep and QSA routing.
    const bool r17 = q4_r17_attn() && nt >= 6 && nt <= mv_cols_ && !o_.reader && (!split_ || fast_split()) && !comm_ &&
        !rs_ && !g_q4_slots && c.n_embd == Q4_E && nh == 16 && nkv == 2 &&
        M(L(il, "attn_output.weight")).quant();
    if (r17) {
        k_q4_r17_combine_b<<<dim3(nh, 4, nt), 1024, 0, st_>>>(tab, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(),
            (block_q8_1 *) q8_.p, qs, ps, nh);
        q8_src_ = ao_.as<float>();
        static const int logged = fprintf(stderr, "qwen4: G9_R17_ATTN=1 dispatched\n");
        (void) logged;
    } else if (r8 && nt <= 5) {
        Q4R8Chunks chunks{};
        for (int b = 0; b < nt; ++b) chunks.n[b] = tab.c[b].nch;
        q4_r8_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, nh, chunks, nt, ps);
        q8_src_ = ao_.as<float>();
    } else k_attn_combine_b<<<dim3(nh, 4, nt), 1024, 0, st_>>>(tab, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), qs, ps, nh);
    return true;
}

// one token's attention (column col of qg_ / kk_ / vv_ -> q_ / gate_ / ao_) on the current slot at row n_past_: the
// launches decode() runs (layer_attn's per-token path, or q4_attn's selection past the dense-exact range)
void Qwen35::q4_attn_col(int il, int col) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, pb = n_past_, pos = pb + pos_off_;
    const int P = c.idx_pool, lim = P > 0 ? c.idx_topk + P - 1 : o_.n_ctx;
    if (attn_old_ || nh / nkv > 8 || (attn2_on() && nh / nkv == 6)) throw std::runtime_error("qwen4: decode_batch attention path");
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const size_t qo = (size_t) col * nh * hd, rowb = (size_t) nkv * kv_rb_;
    const bool sel = qsa_on_ && pb + 1 > lim;
    const size_t row = sel ? (size_t) (pb % qsa_W_) : (size_t) pb;
    k_attn_prep<<<dim3(nh + nkv, 1), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) col * 2 * nh * hd, kk_.as<float>() + (size_t) col * nkv * hd,
        vv_.as<float>() + (size_t) col * nkv * hd, Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>() + qo,
        gate_.as<float>() + qo, (uint8_t *) kv_k_[il].p + row * rowb, (uint8_t *) kv_v_[il].p + row * rowb, nh, nkv, hd, c.eps, rp,
        pos, pos, pos, pos, kvq8_ ? 1 : 0, img_pos_);
    if (!sel) {
        const int n_kv = pb + 1;
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
        const uint8_t * K = (const uint8_t *) kv_k_[il].p, * V = (const uint8_t *) kv_v_[il].p;
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh); \
                 else k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const __half *) K, (const __half *) V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh)
        switch (nh / nkv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh);
        return;
    }
    // q4_attn for one token (s0 = 0): indexer query, block scores, top-K blocks, attention over the selection
    const int NHI = c.idx_heads, DI = c.idx_dim;
    mv(L(il, "indexer.q_proj.weight"), xn_.as<float>() + (size_t) col * E, E, qir_.as<float>(), 1);
    k_idx_q<<<dim3(NHI, 1), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, pos, img_pos_);
    const int nbm = (pb + 1) / P;
    if (qsa_fast()) qsa_score_small(st_, qiq_.as<float>(), ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, 1, pb, P, 1.0f / sqrtf((float) DI));
    else
    k_qsa_score<4><<<dim3((nbm + 255) / 256, 1), 256, 0, st_>>>(qiq_.as<float>(), ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, 1, pb, P,
                                                               1.0f / sqrtf((float) DI));
    qsa_topk_sel(st_, 1, qsc_.as<float>(), qsa_ldsc_, pb, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_);
    qsa_attn_q(il, col, 0, 1);
}
