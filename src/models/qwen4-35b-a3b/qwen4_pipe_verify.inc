// MTP on a layer split with two groups of slots in flight (G9_PIPE_MTP; the order of the calls: core/pipe_groups.h). A group's
// check is verify_batch's pass (q4_decode_batch, C columns a slot) cut at the hand-off: pipe_far() queues the far card's
// layers, pipe_home() the rest. The same launches, so each column's arithmetic is verify_batch's.
//
// The home card's buffers serve one group at a time (its commits are queued before the other group's pipe_home()). On the
// far card a group's saved GDN rows and n-gram (PLE) rows wait for its commit while the other group's layers run: group 1 has
// its own copy of those three buffers, pipe_bank() exchanges them (only while the far card's buffers are the current ones).

bool Qwen35::enable_pipe_verify() {
    if (pipe_on_) return true;
    if (!split_ || !c_.qwen4 || !mtp_on_ || kvh_ || ts_ || comm_ || dfl_ || o_.reader || park_.size() < 2) return false;
    if (nst_ > 2) {   // two cards only: the passes are cut at one hand-off and group 1 banks one far card's rows
        fprintf(stderr, "qwen4: G9_PIPE_MTP is for a layer split over two cards: the usual rounds on %d\n", nst_);
        return false;
    }
    const size_t gs = gsv_per_ * nr_far_[0] * 4, qk = qkvs_per_ * nr_far_[0] * 4, pn = pn_.n ? (size_t) BMAX * h_width() * 4 : 0;
    DevScope ds(dev_[0]);   // the far layers come first, so their rows are a prefix of the buffers
    size_t fr = 0, tot = 0;
    G9_CK(hipMemGetInfo(&fr, &tot));
    if (fr < gs + qk + pn + ((size_t) 64 << 20)) {
        fprintf(stderr, "qwen4: G9_PIPE_MTP needs %.0f MiB on card %d, %.0f MiB free\n", (gs + qk + pn) / 1048576.0, dev_[0], fr / 1048576.0);
        return false;
    }
    if (gs) { pb_gsv_.alloc(gs); pb_qkvs_.alloc(qk); }
    if (pn) pb_pn_.alloc(pn);
    fprintf(stderr, "qwen4: MTP drafts with two groups in flight: %.1f MiB more on card %d, none on card %d\n", (gs + qk + pn) / 1048576.0, dev_[0], dev_[1]);
    pipe_on_ = true;
    return true;
}

void Qwen35::pipe_bank(int g) {
    if (!g) return;
    if (pb_gsv_.p) { std::swap(gsv_, pb_gsv_); std::swap(qkvs_, pb_qkvs_); }
    if (pb_pn_.p) std::swap(pn_, pb_pn_);
}

void Qwen35::pipe_far(int g, const int * slots, int S, const int32_t * toks, int C) {
    if (!pipe_on_ || g < 0 || g > 1 || S < 1 || C < 2 || S * C > BMAX) throw std::runtime_error("qwen4: pipe_far arguments");
    PipePass & p = pipe_[g];
    if (p.open || pipe_[g ^ 1].at_hop) throw std::logic_error("qwen4: pipe_far before the last pass was finished");
    p.cols.clear();
    for (int b = 0; b < S * C; ++b) p.cols.push_back(slots[b / C]);
    if (pipe_[g ^ 1].open) for (int s : p.cols) for (int o : pipe_[g ^ 1].cols) if (s == o) throw std::logic_error("qwen4: a slot in both groups");
    p.toks.assign(toks, toks + S * C);
    p.C = C;
    struct Vc { int & v; Vc(int & v_, int c) : v(v_) { v = c; } ~Vc() { v = 1; } } vc(vc_, C);
    go_far();
    pipe_bank(g);
    try { q4_decode_batch(p.cols.data(), p.toks.data(), S * C, 1); }
    catch (...) { go_far(); pipe_bank(g); go_home(); throw; }
    pipe_bank(g);
    go_home();
    p.open = S; p.at_hop = true;
}

// after it logits_n(), h_n() and commit_col() are group g's, column C i + k its i-th slot's token k
void Qwen35::pipe_home(int g) {
    PipePass & p = pipe_[g];
    if (!p.at_hop || (pipe_[g ^ 1].open && !pipe_[g ^ 1].at_hop)) throw std::logic_error("qwen4: pipe_home out of turn");
    struct Vc { int & v; Vc(int & v_, int c) : v(v_) { v = c; } ~Vc() { v = 1; } } vc(vc_, p.C);
    p.at_hop = false;
    q4_decode_batch(p.cols.data(), p.toks.data(), (int) p.cols.size(), 2);
    vtoks_ = p.toks; vc_last_ = p.C; pipe_g_ = g;
}

// commit_col's part on the far card: slot s (the current one) keeps a tokens of the last pipe_home()'s group from column col on
void Qwen35::pipe_commit_far(int s, int col, int a) {
    const QwenConfig & c = c_;
    const int g = pipe_g_;
    if (g < 0 || !pipe_[g].open) throw std::logic_error("qwen4: commit_col without a pass");
    go_far();
    pipe_bank(g);
    if (nr_far_[0] > 0) {
        DevBuf & cl = pipe_cl_[{gsv_.p, s, col}];   // by its rows too: a lone chat's look-ahead (px_flip) changes group 0's
        if (!cl.p) commit_table_col(cl, col, 0, split_);
        k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr_far_[0]), 512, 0, st_>>>((const GdnCommitRow *) cl.p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
            (int64_t) c.conv_dim() * (c.ssm_conv - 1), n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_);
    }
    if (c.ple_layer >= 0) ple_commit(vtoks_.data() + col, a, col);
    pipe_bank(g);
    go_home();
    --pipe_[g].open;
}

void Qwen35::pipe_drop() {
    go_home();
    sync_both();
    for (PipePass & p : pipe_) { p.open = 0; p.at_hop = false; }
    pipe_g_ = -1;
    q8_src_ = nullptr;
}
