// Install inside Qwen35::q4_body. A lambda declared here can access private members.
if (mode==1) {
    auto *slot=q4tx::mi50_tx_binding_v1();
    if(!slot || slot->owner!=this)throw std::runtime_error("tx owner unavailable");
    slot->execute=+[](void *raw,q4tx::Request r,q4tx::Receipt &out,uint64_t &live_generation)->int {
        auto &model=*static_cast<Qwen35*>(raw);
out = {};
out.needs_reset = 1;
if (r.strategy != q4tx::NATIVE || !live_generation || live_generation != r.generation)
    return -40;
// Claim before any side effects. A failed attempt may only be followed by
// a fresh RESET ticket or destruction. A different forward cannot reuse this one.
live_generation = 0;
if (!model.c_.qwen4 || model.c_.n_layer != 40 || model.c_.n_embd != 2048 || model.c_.hcw() != 8192 ||
    model.c_.ple_layer != 1 || model.c_.ple_ngram != 3 || model.c_.ple_conv != 4 ||
    model.c_.ssm_k_heads != 16 || model.c_.ssm_v_heads != 32 || model.c_.ssm_state != 128 ||
    model.c_.ssm_conv != 4 || model.c_.conv_dim() != 8192 || model.c_.key_dim() != 2048 ||
    model.c_.idx_pool != 4 || model.c_.idx_topk != 2048 || model.c_.idx_dim != 128 ||
    r.capacity!=147456 || model.o_.n_ctx != 147456 || model.o_.n_slots != 1 || model.o_.replicas != 1 || model.o_.reader ||
    model.o_.share || model.ts_fan() || model.split_ || model.comm_ || model.rs_ || model.dfl_ || model.card_shared ||
    g_q4_slots || model.kvh_ || model.kvq8_ || !model.idx_on_ || !model.qsa_on_ || model.qsa_dense_ ||
    model.qsa_W_ != 147456 || model.pos_off_ || model.img_pos_ || model.q4_pool_pos_.p)
    return -41;
uint64_t actual_mask = 0;
for (int i = 0; i < 40; ++i)
    actual_mask |= uint64_t(bool(model.c_.is_recr[i])) << i;
if (actual_mask != q4tx::MASK) return -42;
if (r.kind != q4tx::RESET) {
    if (model.ptok_.size() != 2 || (model.qst_ != 8192 && model.qst_ != 12288) ||
        !model.cl_.p || !model.pconv_.p || !model.pn_.p || !model.hbuf_.p || !model.hpend_.p ||
        !model.hcat_.p || model.n_recr_ != 30 || model.nr_home_ != 30) return -43;
    // Compare with the previously audited prefix, including canonicalized prompt W1.
    if(r.pcp!=uint32_t(model.pcp_) || r.previous[0]!=model.ptok_[0] || r.previous[1]!=model.ptok_[1])return -48;
    r.qst = uint32_t(model.qst_);
}
auto tx_cb = [&](q4tx::Op op, const q4tx::Request &q, const q4tx::Plan &p) -> int32_t {
    switch (op) {
    case q4tx::CHECK:
        if (q.kind == q4tx::RESET) return 0;
        if (model.n_past_ != int(q.past) || model.last_n_ != int(q.last_n) ||
            model.fwd_toks_.size() != q.last_n || model.qst_ != int64_t(q.qst) ||
            model.pcp_ != int(p.pcp_in) || model.hbuf_.n < size_t(q.last_n) * p.h_row_bytes ||
            model.pn_.n < size_t(q.last_n) * p.h_row_bytes ||
            model.pconv_.n < size_t(18) * p.h_row_bytes) return -44;
        for (unsigned i = 0; i < q.last_n; ++i)
            if (model.fwd_toks_[i] != q.input[i]) return -45;
        return 0;
    case q4tx::COMMIT_NATIVE:
        model.commit(int(q.advance));
        return 0;
    case q4tx::DROP_N:
        model.drop_n();
        return 0;
    case q4tx::RESET_MODEL:
        model.reset();
        return 0;
    case q4tx::AUDIT:
        if (model.n_past_ != int(p.kv_end) || model.last_n_ != 0 || model.pcp_ != int(p.pcp_out) ||
            model.ptok_.size() != 2 || model.ptok_[0] != p.history[0] || model.ptok_[1] != p.history[1])
            return -46;
        return 0;
    default: return -47;
    }
};
return q4tx::run(r, out, tx_cb);

    };
}
