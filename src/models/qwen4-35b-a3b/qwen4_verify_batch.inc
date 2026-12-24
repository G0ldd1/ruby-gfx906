// Share the v2.1 slot kernels for the target trunk. A recurrent verify uses
// forward_n's tentative gates, because the siblings may commit different counts.
namespace {
class VerifyView {
    DevBuf &buf;
    void *base;
    size_t bytes;
public:
    VerifyView(DevBuf &b, size_t offset) : buf(b), base(b.p), bytes(b.n) {
        if (offset >= bytes) throw std::logic_error("speculative row offset exceeds buffer");
        buf.p = static_cast<uint8_t *>(base) + offset;
        buf.n -= offset;
    }
    ~VerifyView() { buf.p = base; buf.n = bytes; }
};
class VerifySwap {
    DevBuf &a, &b;
    bool swap_;
public:
    VerifySwap(DevBuf &a_, DevBuf &b_, bool swap = true) : a(a_), b(b_), swap_(swap) {
        if (swap_) std::swap(a, b);
    }
    ~VerifySwap() { if (swap_) std::swap(a, b); }
};
}

bool Qwen35::q4_project_qkvz(const DevMat *w, int rows) {
    if (!w || qkv_.n < (size_t)rows * w->L.N * sizeof(float)) return false;
    const int E = c_.n_embd;
    const float *x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, rows, st_); q8_src_ = x; }
    mv_q8(*w, 0, q8_.p, E / QK8, qkv_.as<float>(), w->L.N, rows, st_);
    return true;
}

const float * Qwen35::project_drafts(float *hidden, int count) {
    if (count < 1 || count > VerifyBatch::max_slots) throw std::invalid_argument("proposal head size");
    float *output = count == 1 ? mtplog_.as<float>() : logits_.as<float>();
    const auto nx = "blk." + std::to_string(c_.n_layer) + ".nextn.";
    hc_pre(nx + "hc_head_", hidden, count, false);
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M(q4_lm(f_));
    mtp_nlog_ = (int) Wo.L.N;
    if (mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1) {   // reduced draft vocab: the first rows of the same matrix (mtp()'s)
        DevMat Wr = Wo;
        if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        mv_q8(Wr, 0, q8_.p, Wr.L.K / QK8, output, Wr.L.N, count, st_);
        lora_add(q4_lm(f_), xn_.as<float>(), c_.n_embd, output, Wr.L.N, count, (int) Wr.L.N);
        mtp_nlog_ = (int) Wr.L.N;
    } else mv(q4_lm(f_), xn_.as<float>(), c_.n_embd, output, count);
    return output;
}

bool Qwen35::enable_verify_batch() {
    if (comm_ || rs_ || dfl_ || !c_.qwen4 || split_ || ts_ || kvh_ || !mtp_on_ || park_.size() < 2 || park_.size() > VerifyBatch::max_slots) return false;
    if (!verify_banks_.empty()) return true;
    static_assert(VerifyBatch::max_rows <= BMAX, "one batch must fit the native buffers");
    const int original = slot_;
    verify_banks_.resize(park_.size());
    // Slot zero can use the native forward_n scratch and its existing commit table.
    for (size_t s = 1; s < verify_banks_.size(); ++s) {
        use_slot(s);
        auto &b = verify_banks_[s];
        b.gates.alloc(gsv_.n);
        b.qkv.alloc(qkvs_.n);
        VerifySwap gates(gsv_, b.gates), qkv(qkvs_, b.qkv);
        build_commit_table(ssm_, conv_, b.table);
    }
    use_slot(original);
    return true;
}

void Qwen35::forward_verify(const VerifyBatch &batch) {
    if (batch.count < 2 || batch.count > (int)verify_banks_.size() || verify_pending_.count || last_n_)
        throw std::logic_error("invalid verify transaction");
    for (int i = 0; i < batch.count; ++i) {
        const auto &lane = batch.lanes[i];
        if ((size_t)lane.slot >= verify_banks_.size() || st_np(lane.slot) + lane.width > o_.n_ctx)
            throw std::invalid_argument("invalid verify lane");
    }
    const int original = slot_, rows = batch.rows, E = c_.n_embd, HW = h_width();
    for (int i = 0; i < rows; ++i) {
        const auto tok = batch.tokens[i];
        if (tok < 0 || tok >= c_.n_vocab) throw std::invalid_argument("invalid verifier input token");
        embed_row(f_, *emb_, tok, hrow_.data() + (size_t)i * E);
    }
    for (int i = 0; i < batch.count; ++i) {
        const auto &l = batch.lanes[i];
        const int lim = c_.idx_pool > 0 ? c_.idx_topk + c_.idx_pool - 1 : o_.n_ctx;
        if (!qsa_dense_ && !qsa_on_ && st_np(l.slot) + l.width > lim)
            throw std::runtime_error("Qwen4 speculative batch exceeds the dense attention range");
        use_slot(l.slot);
        q4_record_pool_positions(n_past_, l.width);
    }
    struct SlotKernels {
        bool old = g_q4_slots;
        SlotKernels() { g_q4_slots = true; }
        ~SlotKernels() { g_q4_slots = old; }
    } kernels;
    HcCols cols(mv_cols_, BMAX), hc(hcc_, q4_hc_cv());
    q4_embed(hrow_.data(), rows);
    const float *pending = nullptr;
    for (int il = 0; il < c_.n_layer; ++il) {
        if (il == c_.ple_layer) {
            if (pending) hc_post(rows);
            pending = nullptr;
            for (int i = 0; i < batch.count; ++i) {
                const auto &l = batch.lanes[i];
                use_slot(l.slot);
                const size_t offset = (size_t)l.first * HW * sizeof(float);
                VerifyView residual(hres_, offset), normalized(pn_, offset);
                ple_prep(batch.tokens.data() + l.first, l.width);
                ple_apply(l.width);
            }
        }
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), rows, true, pending);
        if (c_.is_recr[il]) {
            const DevMat *w = q4_qkvz_mat(il);
            static const bool merged = !getenv("G9_QKVZ_N") || atoi(getenv("G9_QKVZ_N")) != 0;
            const bool joint = merged && w && qkvs_per_ >= (size_t)NMAX * w->L.N && q4_project_qkvz(w, rows);
            if (joint) {
                lora_add(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkv_.as<float>(), w->L.N, rows);
                lora_add(L(il, "attn_gate.weight"), xn_.as<float>(), E, qkv_.as<float>() + c_.conv_dim(), w->L.N, rows);
            }
            const DevMat &out = M(L(il, "ssm_out.weight"));
            for (int i = 0; i < batch.count; ++i) {
                const auto &l = batch.lanes[i];
                use_slot(l.slot);
                auto &bank = verify_banks_[l.slot];
                VerifySwap gates(gsv_, bank.gates, l.slot != 0), qkv(qkvs_, bank.qkv, l.slot != 0);
                const size_t offset = (size_t)l.first * E;
                VerifyView input(xn_, offset * sizeof(float)), output(t_, offset * sizeof(float));
                VerifyView quant(q8_, offset / QK8 * sizeof(block_q8_1));
                VerifyView packed(q8b_, joint ? (size_t)l.first * (out.L.K / QK8) * sizeof(block_q8_1) : 0);
                VerifyView gdn_out(gn_, joint ? (size_t)l.first * c_.ssm_inner * sizeof(float) : 0);
                q8_src_ = joint ? xn_.as<float>() : nullptr;
                layer_gdn_n(il, l.width, nullptr, 0, joint ? qkv_.as<float>() + (size_t)l.first * w->L.N : nullptr);
            }
            if (joint) {
                mv_q8(out, 0, q8b_.p, out.L.K / QK8, t_.as<float>(), out.L.N, rows, st_);
                lora_add(L(il, "ssm_out.weight"), gn_.as<float>(), c_.ssm_inner, t_.as<float>(), out.L.N, rows);
            }
            q8_src_ = nullptr;
        } else {
            q4_attn_b(il, batch.slots.data(), rows, batch.offsets.data());
        }
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), rows, true, t_.as<float>());
        layer_moe(il, rows);
        pending = t_.as<float>();
    }
    hc_pre("output_hc_", hres_.as<float>(), rows, false, pending);
    G9_CK(hipMemcpyAsync(hbuf_.as<float>(), hres_.p, (size_t)rows * HW * sizeof(float), hipMemcpyDeviceToDevice, st_));
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), rows);
    use_slot(original);
    verify_pending_ = batch;
}

void Qwen35::commit_verify(const int *keep) {
    if (!verify_pending_.count) throw std::logic_error("no pending verifier transaction");
    verify_pending_.check_commits(keep);
    const int original = slot_;
    for (int i = 0; i < verify_pending_.count; ++i) {
        const auto &l = verify_pending_.lanes[i];
        use_slot(l.slot);
        VerifySwap table(cl_, verify_banks_[l.slot].table, l.slot != 0);
        VerifyView normalized(pn_, (size_t)l.first * h_width() * sizeof(float));
        const int32_t *input = verify_pending_.tokens.data() + l.first;
        fwd_toks_.assign(input, input + l.width);
        last_n_ = l.width;
        commit(keep[i]);
    }
    use_slot(original);
    verify_pending_ = {};
}
