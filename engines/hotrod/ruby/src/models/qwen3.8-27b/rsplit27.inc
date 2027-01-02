// rsplit27.inc (included by qwen35.hip): the two-card row split (G9_RSPLIT=a,b) of Qwen3.8-27B's dense feed-forward and
// its MTP head. The heads, their joins and the lm head are the shared ones (tsplit.inc's rs_slice, out_gdn, out_attn, rs_lm;
// exchanges: TsComm::join). Every matrix row is computed whole by one card in the one-card order, and halves are
// exchanged, never added: the output is the one-card output bit for bit.

// gate, up (half of the hidden rows) -> SwiGLU -> q8_1 -> the other half joined -> down (half of the output rows) -> joined
void Qwen35::ffn_dense_rs(int il, int nt, const char * gate, const char * up, const char * down, float * out) {
    const int E = c_.n_embd;
    const std::string gn = L(il, gate), un = L(il, up), dn = L(il, down);
    const DevMat & Wg = M(gn), & Wu = M(un), & Wd = M(dn);
    const int Fr = (int) Wu.L.N, F = 2 * Fr, Nr = (int) Wd.L.N, n = nt * Fr;
    if (Wd.L.K != F || 2 * Nr != E) throw std::runtime_error("row split: " + dn + " shape");
    float * fh = fh_.as<float>(), * mine = out + (size_t) ts_rank_ * Nr;
    if (!(nt == 1 && q8_src_ == xn_.as<float>() && mv_q8_glu(Wu, Wg, q8_.p, fh, st_))) {
        mvm({{gn, fg_.as<float>()}, {un, fu_.as<float>()}}, xn_.as<float>(), E, nt);
        if (nt > 1 && mv_q8_glu_ok(Wu, Wg)) k_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh, n);
        else k_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh, n);
    }
    q8_src_ = nullptr;
    if (nt <= mv_cols_ && Wd.quant()) {
        quantize_q8_1(fh, q8b_.p, Fr, nt, st_);
        comm_->join(ts_rank_, q8b_.p, Fr / 32 * 9, q8_.p, F / 32 * 9, Fr / 32 * 9, nt, st_);
        mv_q8(Wd, 0, q8_.p, F / QK8, mine, E, nt, st_);
    } else {   // a prompt chunk (the GEMMs write rows Nr apart)
        if (!rs_out_i8(dn, fh, Fr, nt, fu_.as<float>())) {   // no int8 path for this type: floats
            comm_->join(ts_rank_, fh, Fr, fg_.p, F, Fr, nt, st_);
            mv(dn, fg_.as<float>(), F, fu_.as<float>(), nt);
        }
        q8_src_ = nullptr;
        comm_->join(ts_rank_, fu_.as<float>(), Nr, out, E, Nr, nt, st_);
        return;
    }
    comm_->join(ts_rank_, mine, E, out, E, Nr, nt, st_);
}

// draft_head on this card's half of the lm head (topk_rows merges the halves)
const float * Qwen35::rs_draft_head(const float * x) {
    mtp_nlog_ = mtp_vocab > 0 && mtp_vocab < c_.n_vocab ? std::min<int>((mtp_vocab + 2 * RS_RUN - 1) / (2 * RS_RUN) * (2 * RS_RUN), c_.n_vocab) : c_.n_vocab;
    rs_lm(x, mtplog_.as<float>(), 1, mtp_nlog_);
    return mtplog_.as<float>();
}
